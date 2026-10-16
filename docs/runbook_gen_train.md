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

```python
import torch
# seqs: List[List[List[int]]]，每个用户是 item 序列，每个 item 是 L 个 token 的 SID
# token_id = 3 + level * K + code（见 docs/design_generative_rec.md §5）
payload = {
    "seqs": seqs,                       # 从行为日志 + item_sids.pt 映射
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

## 2. P1：DPO 偏好对齐（设计，代码待实现）

### 2.1 偏好对数据

同一曝光（同一用户、同一请求）下：
- chosen：点击的 item 的 SID 序列
- rejected：曝光未点（同页其他 item）的 SID 序列

格式（trl `DPOTrainer` 兼容）：`{"prompt": src_tokens, "chosen": chosen_tgt, "rejected": rejected_tgt}`。

### 2.2 训练（复用 model-fs-chat `train/rlft/dpo/` 思路）

```bash
uv sync --extra gen   # trl 已含
# 参考 fastchat/train/rlft/dpo/train_dpo.py 改写：
#   - DPOTrainer(model, ref_model, args, train_dataset)
#   - SyncRefModelCallback：定期同步 reference model
#   - deepspeed ZeRO-3 配置：fastchat/train/config/ds_z3.json
```

### 2.3 效果判断

- DPO 后在验证集上的 win-rate（相对 SFT 模型，LLM-as-judge 或人工抽检）。
- 线上：Recall@K 不降的前提下，点击率 / 人均时长提升。

## 3. P2：SLM LoRA（预留）

- 骨干：Qwen2-0.5B / Llama-3.2-1B（`transformers`）。
- `target_modules = find_all_linear_names(model)`（`gen/lora_utils.py`）。
- 训练入口改写 `model-fs-chat` 的 `train_lora.py`；推理走 vLLM（协议见借鉴清单 #6）。
- latency 要求：重排场景 P99 < 50ms（待验证，见调研文档标注）。
