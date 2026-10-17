# System-1（快思考）决策模型调研

> 日期：2026-10-17 ｜ 用途：flatwhite-torch 生成式推荐引入单步决策模型（System-1）的前期调研
> 说明：基于公开模型卡、博客与文档的多轮检索整理；厂商自报分数均注明"厂商自报"，检索无法证实的内容标注"待验证"。

## 0. 什么是 System-1 决策模型

区别于 System-2（CoT 推理、token-by-token 生成），System-1 决策模型 = **单次前向、零输出 token，直接返回结构化决策**。标准调用契约（各家趋同，称为 "System One" 格式）：

```
state（上下文：文本/JSON/图像） + questions（具名问题） → answers（结构化概率）
```

三种通用问题原语（`choice` / `noul` / `score`）：

| 类型 | 输入 | 输出 |
|---|---|---|
| `choice` | 命名候选项 + 描述 | 选中项 + 每个选项的概率分布 |
| `noul` | yes/no 问题 | P(yes) 校准概率 |
| `score` | 2–10 级有序量表 | 期望等级 + 等级分布 + 置信度 |

因为输出空间只有概率和数字：不生成文本、不幻觉、schema 永远合法；延迟比生成式调用低 1–2 个数量级。

**与推荐场景的结合点**：单步决策 ≈ 推荐打分/决策的单次前向。`choice` = 候选排序（N 选 1 / TopK），`score` = 相关性打分（重排），`noul` = 点击/转化概率估计。8–50ms 级延迟使其可作为在线重排/决策层。

---

## 1. vllm-sr Decision 3.0 系列

- **HF 集合**：https://huggingface.co/collections/vllm-sr/decision-30
- **GitHub**：https://github.com/vllm-project/semantic-router（vLLM Semantic Router，Decision 3.0 在 Engine 模式原生 serving）
- **定位**：开放决策基础模型（Open Decision Foundation Models）。读上下文 + 候选描述，返回结构化决策与概率分布。
- **成员**（6 个开放多模态模型，0.6B–27B，全支持图像输入）：
  - `vllm-sr/d3`：26.09B，基座 Qwen3.8-27B
  - `vllm-sr/d3-lite`、d3-flash 9B
  - `vllm-sr/Decision-1.0-Kai-0.6B`：0.6B，决策基准 53.52（厂商自报）
  - `vllm-sr/Decision-1.0-Eos-0.8B`：0.8B
- **协议**：Apache-2.0。
- **调用**：`AutoModel.from_pretrained("vllm-sr/Decision-1.0-Eos-0.8B", trust_remote_code=True)` 后 `model.system_one(state=..., questions={...})`，或 `pipeline("decision", ...)`；vLLM Semantic Router 提供 `/v1/systemone` 服务。
- **性能**（厂商自报，AMD MI325X）：d3 文本决策中位延迟 84ms；Kai 0.6B 批量 128 混合问题 163ms（比前代低 58%）。
- **推荐场景可用性**：高。Apache-2.0 可商用；`choice` 原语天然对应候选排序；0.6B/0.8B 小模型适合在线。

## 2. LiquidAI d1-3B / d1-omni-600M

- **HF**：https://huggingface.co/LiquidAI/d1-3B、https://huggingface.co/LiquidAI/d1-omni-600M
- **定位**：开放权重决策模型。"不像生成式 LFM 那样产出 token，而是在单次前向中产出答案"（Liquid AI 原话转述）。
- **架构**：
  - d1-3B（3.12B）：LFM2.5-VL-3B decoder 基座，文本 + 图像输入；
  - d1-omni-600M（587M）：LFM2.5-Encoder-350M 双向 encoder + 94M vision + 112M audio encoder，文本+图像 或 文本+音频（实验性）。
- **协议**：LFM Open License 1.0——Apache-2.0 基座；年收入低于 1000 万美元的 Legal Entity 可免费商用，超限需另行授权（Legal Entity 含共同控制下全部实体；非营利研究豁免；违约自动终止；具体以协议文本为准）。
- **性能**（厂商自报）：d1-3B 单问题 8ms（RTX 4090）、16ms（Jetson AGX Thor）、50ms（Jetson Orin Nano）；Decision Index v0.2.1 得分 48.57，自称"10B 以下最强、与 12 倍大的 Decider 35B-A3B 持平"。
- **调用**：transformers（≥5.14）+ `trust_remote_code`，`model.system_one` / `system_one_batch`；llama.cpp 首日支持。
- **推荐场景可用性**：中高。3B 在边缘设备可跑；但协议非 Apache-2.0，商用注意收入门槛；d1-omni-600M 为实验版本。

## 3. convaiinnovations/laya

- **HF**：https://huggingface.co/convaiinnovations/laya（另有 laya-multilingual、laya-typed-decisions）
- **GitHub**：https://github.com/NandhaKishorM/laya
- **定位**：非自回归 System 1 决策模型，源自 Nandakishor M 2025 年公开的 RL 决策研究。
- **架构**：ModernBERT-large 双向 encoder（421M）+ 决策头；在 `[MASK]` 位置对每个问题的选项打分、问题内 softmax；一次前向回答所有问题。
- **训练方法**：RLCD（用严格真值评分规则训练概率输出，strictly proper scoring rules）——概率校准是其卖点。
- **协议**：Apache-2.0。
- **性能**（厂商自报）：GPU 上 33–38ms；第三方实测 multilingual 版每场景（约 3 个问题）45ms。
- **三检查点**：laya（421M，512 ctx，英文）、laya-multilingual（322M，1024 ctx，100+ 语言）、laya-typed-decisions（421M，1024 ctx）。
- **推荐场景可用性**：高。Apache-2.0；双向 encoder + 概率校准的决策头正是"推荐打分"的形状；421M 可本地部署。

## 4. unsloth 训练决策模型

- **文档**：https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth
- **GitHub**：https://github.com/unslothai/unsloth
- **要点**（Daniel Han 公开分享）：给 LLM 加 "Clef head"（决策/分类头），用 Unsloth + LoRA（r=64）微调 1 个 epoch，把 Qwen3.5 0.8B 在 3 个决策基准上的准确率从 20.7% 提到 74.3%，只需 4GB 显存。
- **标准流程**：`FastLanguageModel.from_pretrained` → `get_peft_model`（LoRA）→ TRL `SFTTrainer`；手写 Triton kernel，号称 0 精度损失加速。
- **约束**：unsloth 强依赖 NVIDIA CUDA（Triton kernel），**CPU 上不可用**；对 torch/CUDA 版本有严格配对要求（安装时按官方文档的版本矩阵来）。
- **推荐场景可用性**：高（GPU 环境）。把任意小 LLM（如 Qwen3-0.6B）+ 决策头微调为推荐决策模型，是 P2 SLM 路线的自然延伸。

## 5. 落地建议（flatwhite-torch）

1. **`gen/decision.py`（已实现）**：`DecisionModel` 统一封装单步决策范式——输入 state + questions，一次前向输出 choice/noul/score 三类结构化决策；可包裹 `SLMRecModel`（加决策头）或直连 HF backbone。
2. **训练**：unsloth 为主（`train_decision()`，FastModel + LoRA + 决策头，GPU），transformers+peft 为备选（CPU 可跑通）；决策偏好对齐复用 `gen/dpo.py` 的 DPOTrainer。
3. **评估**：`eval_decision`（action 准确率/覆盖率）离线可算。
4. **选型建议**：在线重排/决策层优先试 laya（Apache-2.0、421M、概率校准）；需要多模态或更大容量看 d1-3B（注意协议）；自有数据微调走 unsloth Clef-head 路线。

## 6. 落地状态更新（2026-10-17，全面补齐后）

- **laya 全模式**：`gen/decision_encoder.py` 的 `EncoderDecisionModel`（双向 encoder + [MASK] 打分头，单次前向，天然 batch 化）；`rlcd_loss`（log/brier 严格真值评分规则）；`TemperatureScaler` + `expected_calibration_error`（校准）；`noul_loss`（BCE）、`score_loss`（MSE + 可选 KL）。
- **serving**：`gen/serve_systemone.py`，FastAPI `/v1/systemone`（`{state, questions}` → `{answers}`），`DecisionModel`/`EncoderDecisionModel` 通吃。
- **LFM**：`gen/model_io.py`（`load_hf_model_for_decision` 的 trust_remote_code 风险+许可证提示；`load_lfm_text` 文本分支，多模态输入明确拒绝）。
- **unsloth**：`DecisionHead` 真决策头模块（`gen/decision.py`，unsloth/peft 双路径可挂）；GPU 完整流程见 `docs/runbook_decision_train.md`。
- **数据**：`gen/decision_data.py`（统一 schema + 校验 + `from_semantic_router`/`from_laya`/`from_unsloth` + `UnifiedDecisionDataset` + `mask_decision_labels`）；特殊 token 见 `gen/special_tokens.py`。
- **batch 化**：`DecisionModel._option_scores` 已改为单次前向（与逐个打分数学等价，测试覆盖）。

## 参考链接

- https://huggingface.co/collections/vllm-sr/decision-30
- https://huggingface.co/LiquidAI/d1-3B
- https://huggingface.co/LiquidAI/d1-omni-600M
- https://huggingface.co/convaiinnovations/laya
- https://unsloth.ai/docs/basics/train-your-own-decision-model-with-unsloth
- https://github.com/vllm-project/semantic-router
- https://github.com/NandhaKishorM/laya
- https://github.com/unslothai/unsloth
