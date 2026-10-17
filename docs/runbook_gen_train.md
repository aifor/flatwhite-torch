# 生成式推荐 GPU 训练 Runbook（P0 SFT / P1 DPO）

> 本机无 GPU，以下流程在 GPU 机器上执行。P0 的小实现 CPU 可冒烟，见 `tests/test_gen.py`。

## 0. 环境

```bash
uv sync --extra gen          # transformers / peft / trl（pyproject [gen]，需 GPU）
# deepspeed / accelerate 按需：uv pip install "deepspeed==<最新>" accelerate
```

## 1. P0：SFT（TIGER-like 生成式召回）

### 1.1 准备 item 内容 embedding

用现有召回模型导出 item 向量（`infer/Predictor.export_vectors`），或文本 embedding：

```bash
python -m flatwhite_torch.infer.predictor --help   # 看向量导出用法
# 产出：item_embs.npy  (N_items, D)
```

### 1.2 训练 RQ-VAE，产出 semantic ID

```python
import torch, numpy as np
from flatwhite_torch.gen import RQVAE

embs = torch.from_numpy(np.load("item_embs.npy")).float()
rq = RQVAE(input_dim=embs.shape[1], latent_dim=32,
           num_levels=3, codebook_size=256).cuda()
rq.fit(embs.cuda(), epochs=50, batch_size=4096, lr=1e-3, verbose=True)
codes = rq.encode(embs.cuda())          # (N, 3)
rq.save("rqvae.pt")
torch.save({"codes": codes.cpu()}, "item_sids.pt")
```

调参要点：
- 重构 loss 不降：先降 `ema_decay`（0.99→0.95），再加 epoch；小数据（<10 万 item）用 0.95。
- 码本利用率低（大量 code 从未命中）：减小 `codebook_size` 或增大 batch。
- RQ-VAE 实在不稳定：换 `HierarchicalKMeans(num_levels=3, branching=256)`（确定性，无训练）。

### 1.3 组装 SFT 数据

用 `flatwhite_torch.gen.train_gen.build_sft_rows_from_features`
（逻辑已进代码，不用手写）：

```python
import torch
from flatwhite_torch.gen.train_gen import (
    build_sft_rows_from_features, build_sft_rows_from_rqvae)

# 方式一：已有 item SID 映射（item_id -> SID token 序列）
# token_id = 3 + level * K + code（见 docs/design_generative_rec.md §5）
seqs, stats = build_sft_rows_from_features(
    user_item_seqs,   # List[List[int]]：每个用户的历史 item id 序列（时间升序）
    item_sids,        # Dict[int, List[int]]：item_id -> L 个 token 的 SID
)
print(stats)  # {'num_users': ..., 'skipped_items': ..., 'dropped_users': ...}

# 方式二：从 item 内容 embedding 端到端（内部调 RQVAE.encode + token_ids）
seqs, stats = build_sft_rows_from_rqvae(
    user_item_seqs, item_ids, item_embs, rqvae)

payload = {
    "seqs": seqs,
    "vocab_size": 3 + 3 * 256,
    "sid_len": 3,
}
torch.save(payload, "gen_sft_data.pt")
```

### 1.4 启动 SFT

单机单卡：

```bash
python -m flatwhite_torch.gen.train_gen \
    --data gen_sft_data.pt --vocab-size 771 --sid-len 3 \
    --d-model 256 --layers 4 --epochs 10 --batch-size 256 \
    --lr 3e-4 --save-dir ./ckpt/gen_sft
```

多卡 deepspeed（配置模板借鉴 model-fs-chat `fastchat/train/config/ds_z2.json`，
按本仓库路径存放后引用）：

```bash
deepspeed --num_gpus=8 -m flatwhite_torch.gen.train_gen \
    --data gen_sft_data.pt --deepspeed /path/to/ds_z2.json ...
# 注：train_gen.py 当前为单机写法；deepspeed 接入时用
# torch.distributed 初始化 + deepspeed.initialize 包一层（见该模板注释）
```

### 1.5 推理验证（Trie 约束召回）

```python
import torch
from flatwhite_torch.gen import GenerativeRetrieval, build_trie

model = GenerativeRetrieval.load("ckpt/gen_sft/gen_sft.pt",
    {"vocab_size": 771, "d_model": 256,
     "num_encoder_layers": 4, "num_decoder_layers": 4}).cuda()
trie = build_trie([tuple(s) for s in item_sids])   # 全部合法 item SID
items = model.generate(src_tokens.cuda(), trie, beam_size=20, max_len=3)
# items: [(item_idx, score), ...]，必为库内合法 item
```

评估：Recall@K / NDCG@K（用 `train/metrics.py` 的 MetricSet 扩展，或离线脚本）。

## 2. P1：DPO 偏好对齐（已实现：`flatwhite_torch/gen/dpo.py`）

### 2.1 偏好对数据

同一曝光（同一用户、同一请求）下：
- chosen：点击的 item 的 SID 序列
- rejected：曝光未点（同页其他 item）的 SID 序列

`DPOPreferenceDataset` 支持三种构造：
- `DPOPreferenceDataset(pairs)`：内存 pair 列表（`{"prompt","chosen","rejected"}`）
- `from_rows(rows, fields)`：行式 dict（字段名可配）
- `from_parser(parser, fields)`：直接从 parquet / TFRecord / Avro 读（复用 io parser 行格式）

### 2.2 训练（自研 `DPOTrainer`，不依赖 trl）

```bash
# CPU 冒烟（合成数据）
python -m flatwhite_torch.gen.dpo --vocab-size 64 --epochs 3

# 真实数据：先用 SFT 训出 policy，再 DPO
python - <<'EOF'
from torch.utils.data import DataLoader
from flatwhite_torch.gen import GenerativeRetrieval, DPOPreferenceDataset, DPOTrainer
from flatwhite_torch.gen.dpo import collate_dpo
from flatwhite_torch.io.parquet_parser import ParquetParser

policy = GenerativeRetrieval.load("checkpoints_gen/gen_sft.pt",
    config={"vocab_size": V, "d_model": 128, "num_encoder_layers": 2,
            "num_decoder_layers": 2})
parser = ParquetParser(schema, "/data/dpo_pairs")
ds = DPOPreferenceDataset.from_parser(
    parser, fields={"prompt": "hist_sids", "chosen": "click_sid",
                    "rejected": "noclick_sid"})
loader = DataLoader(ds, batch_size=64, shuffle=True, collate_fn=collate_dpo)
trainer = DPOTrainer(policy, beta=0.1, lr=1e-4, device="cuda",
                     sync_ref_steps=0)  # >0 时定期同步 ref（SyncRefModel 语义）
state = trainer.train(loader, epochs=3)
print(state["metrics"])  # reward_acc / margin
EOF
```

要点：
- DPO loss：`-log_sigmoid(beta * ((logp_pi(c)-logp_ref(c)) - (logp_pi(r)-logp_ref(r))))`，`sequence_logprob` 走 teacher-forcing 前向；
- reference model = SFT 模型的冻结深拷贝（`sync_ref_steps>0` 时定期同步，对应 model-fs-chat 的 SyncRefModelCallback）；
- 复用 `train/callbacks.py`（Checkpoint / EarlyStopping / TensorBoard 均可挂）；
- GPU 备选：`uv sync --extra gen` 后用 trl 的 `DPOTrainer`（数据格式兼容：`{"prompt","chosen","rejected"}`）；
- deepspeed ZeRO-3 配置模板见 model-fs-chat `fastchat/train/config/ds_z3.json`（借鉴清单 #4）。

### 2.3 效果判断

- DPO 后在验证集上的 win-rate（相对 SFT 模型，LLM-as-judge 或人工抽检）。
- 线上：Recall@K 不降的前提下，点击率 / 人均时长提升。

## 3. P2：SLM LoRA（已实现）

代码：`flatwhite_torch/gen/slm.py`（`SLMRecModel` / `SLMRecDataset` /
`collate_slm` / `SLMRecTrainer`），注册名 `GEN_MODELS["slm_rec"]`。

### 3.1 环境

```bash
uv sync --extra gen   # transformers==5.20.0 peft==0.21.2（pyproject [gen]）
```

### 3.2 训练（Qwen2-0.5B + LoRA + deepspeed ZeRO-2）

```python
from flatwhite_torch.gen.slm import (
    SLMRecModel, SLMRecDataset, SLMRecTrainer, collate_slm, build_prompt)
from functools import partial
from torch.utils.data import DataLoader

model = SLMRecModel.from_pretrained(
    "Qwen/Qwen2-0.5B", lora_rank=8, lora_alpha=16, torch_dtype="bfloat16")
model.add_sid_tokens(sid_vocab_size=4096)  # 可选：RQ-VAE codebook 进词表
tr, total = model.trainable_params()
print(f"trainable={tr} ({tr/total:.2%})")  # 0.5B 上 rank=8 约 <1%

ds = SLMRecDataset.from_rows(rows, tokenizer=model.tokenizer)  # 行需 prompt/target 字段
loader = DataLoader(ds, batch_size=8, shuffle=True,
                    collate_fn=partial(collate_slm, tokenizer=model.tokenizer,
                                       max_len=512))
trainer = SLMRecTrainer(model.cuda(), lr=2e-4, device="cuda")
trainer.train(loader, epochs=3)
```

deepspeed：配置模板见 model-fs-chat `fastchat/train/config/ds_z2.json`
（借鉴清单 #4，`docs/from_model_fs_chat.md`）；把 `trainer.optimizer` 换成
deepspeed 初始化即可，`train_step` 逻辑不变。

### 3.3 显存估计（bf16，batch=8，seq=512）

- Qwen2-0.5B 基座冻结：~1GB 权重；
- LoRA rank=8（全部 linear）：约 10–20M 参数；
- 激活 + 优化器（AdamW 只存 LoRA 状态）：总量约 4–6GB；
- 单卡 24GB（如 4090）可跑 batch=8；7B 级需 ZeRO-3 + offload。

### 3.4 latency 注意事项（在线重排）

- 重排 `score_candidates` 是 teacher-forcing 前向（非自回归），单次 latency
  远低于生成；候选多时可 batch 拼成 (n_cand, L) 一次前向。
- 生成式场景走 vLLM（协议见借鉴清单 #6，`docs/from_model_fs_chat.md`）；
  P99 < 50ms 的目标值待 GPU 实测验证（见调研文档标注）。
- SID token 进词表后，`generate` 可直接生成 SID 序列，再经 Trie 约束
  （`gen/constrained.py`）保证合法。
