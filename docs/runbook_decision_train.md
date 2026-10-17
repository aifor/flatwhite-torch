# 决策模型训练 runbook（System-1）

> 范围：`flatwhite_torch/gen/` 决策模型的 GPU 训练全流程。本机 CPU only，
> GPU 步骤未实测，按文档执行。

## 0. 路线总览

| 路径 | 基座 | 训练内容 | 显存（经验值） | 代码 |
|---|---|---|---|---|
| peft SFT | 任意 HF causal LM | LoRA + decision_loss | 0.5B 模型约 8GB | `train_decision_peft` |
| unsloth SFT | Qwen3 系等 | FastLanguageModel + LoRA r=64 | 0.8B 模型约 4GB（unsloth 官方数字） | `train_decision_unsloth` |
| encoder SFT/RLCD | ModernBERT 系 | 全参/LoRA + rlcd_loss | 400M 级约 6GB | `EncoderDecisionModel.choice_loss` |
| DPO 对齐 | SFT 后的决策模型 | 好/坏决策对 | 同 SFT × 1.5（ref 模型） | `dpo_decision_loss` |

## 1. 数据准备（统一 schema）

```python
from flatwhite_torch.gen.decision_data import (
    UnifiedDecisionDataset, from_laya, from_semantic_router, from_unsloth)

# 三家格式任选其一转统一格式
samples = [from_laya(obj) for obj in laya_style_rows]
ds = UnifiedDecisionDataset(samples)
```

统一 schema：`{state, questions:[{name,type,options/levels}], answers:{name:...}}`，
`validate_sample` 会在组装时校验（缺字段/非法类型直接抛错）。

从数仓行格式（parquet/TFRecord/Avro）组装：

```python
ds = UnifiedDecisionDataset.from_parser_rows(
    rows, state_key="state", questions_key="questions", answers_key="answers")
# questions/answers 列存 JSON 字符串时自动解析
```

## 2. peft SFT（CPU 可跑通，GPU 同理）

```python
from flatwhite_torch.gen.decision import (
    DecisionModel, DecisionDataset, train_decision_peft)

model = DecisionModel.from_hf_model(hf_model, tokenizer, lora_rank=16)
train_decision_peft(model, DecisionDataset(items), epochs=3, lr=1e-4,
                    device="cuda")
```

## 3. unsloth SFT（GPU only）

unsloth 的 Triton kernel 不支持 CPU；且对 torch/CUDA 版本有严格配对要求，
按 https://unsloth.ai/docs 的版本矩阵安装（`uv sync --extra gen` 已 pin
`unsloth==2026.10.6`，GPU 机器上装）。

```python
from flatwhite_torch.gen.decision import train_decision_unsloth

train_decision_unsloth("Qwen/Qwen3-0.6B", dataset,
                       max_seq_length=1024, lora_rank=64, epochs=1)
```

**Clef-head（决策头）**：unsloth 文档的决策训练推荐在 base 上挂专用决策头，
而不是只用 LM head。本仓库的对等实现是 `DecisionHead`
（`flatwhite_torch/gen/decision.py`）：

```python
from flatwhite_torch.gen.decision import DecisionHead, score_options_with_head

head = DecisionHead(hidden_size=base.config.hidden_size, pooling="last")
# base 冻结或挂 LoRA，只训练 head 参数
scores = score_options_with_head(base, head, state_ids, option_ids_list)
```

unsloth 路径挂头：在 `FastLanguageModel.get_peft_model` 之后，
把 `head` 参数加入 optimizer（`train_decision_unsloth` 内部已预留，
见代码注释）。

## 4. Encoder 模型训练（laya 风格）

```python
from transformers import AutoModel, AutoTokenizer
from flatwhite_torch.gen.decision_encoder import EncoderDecisionModel

enc = AutoModel.from_pretrained("answerdotai/ModernBERT-base")
tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
m = EncoderDecisionModel(enc, tok)

# RLCD：对严格真值评分规则训练（默认对数规则；brier 更温和）
loss = m.choice_loss(state, options, answer_id="billing", rule="log")

# 训练后校准（laya 微调流程的 calibrate temperatures）
from flatwhite_torch.gen.decision_encoder import (
    TemperatureScaler, expected_calibration_error)
scaler = TemperatureScaler()
print("T =", scaler.fit(val_logits, val_labels))  # 验证集上拟合
print("ECE:", expected_calibration_error(probs, labels))
```

loss 全家桶：
- `rlcd_loss(scores, target, rule="log"/"brier")`：RLCD（严格真值评分规则）
- `noul_loss(p_yes, target)`：BCE
- `score_loss(expected, target, probs, levels, kl_weight)`：MSE + 可选 KL

## 5. DPO 决策对齐

```python
from flatwhite_torch.gen.decision import dpo_decision_loss
import copy

ref = copy.deepcopy(model)  # SFT  checkpoint 冻结为 ref
for p in ref.parameters():
    p.requires_grad = False
loss, info = dpo_decision_loss(model, ref, state_ids, options,
                               chosen_id="a", rejected_id="b", beta=0.1)
# info: margin / reward_acc
```

## 6. Serving

```bash
uv sync --extra serve
uvicorn flatwhite_torch.gen.serve_systemone:app --port 8000
# POST /v1/systemone {"state": "...", "questions": {...}} → {"answers": {...}}
```

app 的 model 通过 `create_systemone_app(model)` 注入
（`DecisionModel` / `EncoderDecisionModel` 均可）。

## 7. 特殊 token 与 mask

```python
from flatwhite_torch.gen.special_tokens import add_decision_tokens
from flatwhite_torch.gen.decision_data import mask_decision_labels

ids = add_decision_tokens(tokenizer, hf_model)  # [DECIDE]/[CHOICE]/[SCORE]/[OPT]/[DMASK]
labels = mask_decision_labels(input_ids, prompt_len)  # prompt 部分 -100
```

## 8. 评估

`eval_decision(model, dataset)`：action 准确率 / 覆盖率；
`expected_calibration_error(probs, labels)`：校准质量。
