# 生成式推荐架构设计（flatwhite-torch）

> 日期：2026-10-16 ｜ 状态：P0 实现中 ｜ 前置调研：`docs/research_generative_rec.md`

## 1. 总体定位

新增顶层包 `flatwhite_torch/gen/`，与 `models/`（排序/召回/多任务）、`infer/`、`train/`、`export/` 并列。

**为什么独立成包而不塞进 `models/`**：

1. 范式不同：`models/` 是"打分-排序"范式（embedding 查表→特征交互→logit），构造签名 `(schema, config)`；生成式是"序列生成"范式（semantic ID 序列→自回归生成），构造签名完全不同，硬塞会破坏 registry 约定。
2. 依赖不同：P1/P2 需要 transformers/peft/trl（`[gen]` extra，需 GPU），`models/` 保持零重型依赖、CPU 可跑。
3. 数据流不同：生成式的数据是"用户历史 SID 序列→目标 item SID"，不是特征 batch dict。

因此 `gen/` 有独立注册表 `GEN_MODELS`（见 `gen/registry.py`），机制复用同一套 `Registry` 类，只是不与 `MODELS` 混用。P0 的小实现零新增依赖，CPU 可测。

## 2. P0 / P1 / P2 路线

### P0：TIGER-like 生成式召回（本期实现，CPU 可跑）

三件套（对应调研文档 §1）：

```
item 内容 embedding ──▶ RQ-VAE ──▶ semantic ID（每 item L 个 codeword）
                                        │
用户历史 item 序列 ──▶ SID 序列 ──▶ encoder-decoder Transformer ──▶ 自回归生成下一个 item 的 SID
                                                                              │
                                                              Trie 约束 beam search ──▶ 必为库内合法 item
```

- `gen/semantic_id.py`：`RQVAE`（残差量化 VAE）+ 备选 `HierarchicalKMeans`（RQ-VAE 训练不稳定时用）。
- `gen/tiger.py`：`GenerativeRetrieval`（自研小 encoder-decoder，不依赖 transformers，保证 CPU 可测）。
- `gen/constrained.py`：Trie 构建 + constrained beam search（`prefix_allowed_tokens_fn` 语义）。
- `gen/train_gen.py`：SFT 训练入口，复用 `train/callbacks.py` 的 Callback 机制。
- `gen/lora_utils.py`：`find_all_linear_names` 等价实现（为 P2 准备）。

### P1：DPO 偏好对齐（代码就绪，GPU runbook）

- 偏好对构造：同一曝光下"点击 item"（chosen）vs"曝光未点 item"（rejected），均为 SID 序列形式。
- 复用 `model-fs-chat` 的 `train/rlft/dpo/` 思路：trl 的 `DPOTrainer` + reference model 同步；`docs/runbook_gen_train.md` 给完整 GPU 流程。
- 本仓库 P0 先把"偏好对数据集构建器"（`gen/dpo_data.py` 留接口，P1 实现）的位置占好——本次不实现，只留文档说明。

### P2：SLM LoRA 微调做重排/生成（设计预留）

- 骨干：Qwen2-0.5B / Llama-3.2-1B 级 SLM，经 `transformers` 加载。
- `gen/lora_utils.py` 的 `find_all_linear_names` + peft `LoraConfig` 即 P2 的 LoRA 接入点。
- 训练入口复用 `model-fs-chat` 的 `train_lora.py` 改写思路（deepspeed ZeRO 配置模板见借鉴清单 #4）。
- 推理走 vLLM（协议复用借鉴清单 #6）。本机无 GPU，P2 只给设计 + runbook，不实现。

## 3. 数据流

```
现有特征管线（parquet / TFRecord / Avro → parser → dataset）
        │
        ▼
item 内容特征（文本 embedding / 类目 / 统计特征拼接）──▶ numpy/torch tensor (N_items, D)
        │
        ▼
RQVAE.fit(item_embeddings) ──▶ 码本 {level: (K, D)}
        │
        ▼
每 item → SID tuple (c1, c2, ..., cL)；token_id = level * K + code（跨层共享词表，另加 BOS/EOS/PAD）
        │
        ▼
用户行为序列（item_id 序列）──▶ SID token 序列（每 item 展开为 L 个 token）
        │
        ▼
训练样本：(src = 历史 SID 序列, tgt = 下一个 item 的 L 个 token)
        │
        ▼
GenerativeRetrieval.forward(src, tgt) → CE loss（SFT）
        │
        ▼（推理）
model.generate(src) + Trie 约束 → Top-N 合法 item
```

与现有管线衔接点：item 内容 embedding 可由现有召回模型的 `encode_item`（`infer/Predictor.export_vectors`）产出，落盘为 npy/parquet 后喂给 RQ-VAE。

## 4. 与 model-fs-chat 的复用映射

| flatwhite-torch（本仓库） | model-fs-chat 对应 | 复用方式 |
|---|---|---|
| `gen/lora_utils.py::find_all_linear_names` | `fastchat/train/training_utils.py` | 自己实现（等价逻辑，不跨仓库抄文件） |
| `gen/train_gen.py`（P0 SFT） | `fastchat/train/train_lora.py` + `scripts/train_lora.sh` | 思路：分布式初始化、保存流程；P0 用自有 Callback 机制 |
| P1 DPO（runbook） | `fastchat/train/rlft/dpo/`（train_dpo.py、SyncRefModelCallback） | 改写：偏好对 = 点击 vs 曝光未点 |
| P1 reward（预留） | `fastchat/train/rlft/rm/` | 广告/竞价场景 reward 建模时再引入 |
| deepspeed 配置（runbook 引用） | `fastchat/train/config/ds_z*.json` | runbook 里给模板路径，不复制文件 |
| vLLM serving（P2 runbook） | `fastchat/serve/vllm_worker.py` + `protocol/openai_api_protocol.py` | 协议直接搬（P2 时） |

## 5. 词表与解码设计（P0）

- 码本：L 层 × 每层 K 个 codeword；token_id = `level * K + code`，`0`=PAD，`1`=BOS，`2`=EOS，SID token 从 3 开始编号（`3 + level*K + code`）。
- 输入：`[BOS] + 历史 item 的 SID 依次展开 + [EOS?]`；目标：下一个 item 的 L 个 token。
- 解码：beam search + Trie 约束——全部合法 item 的 SID 建前缀树，beam 每步只允许延续合法前缀的 token；L 步后必落到某个合法 item。空结果回退：取 beam 中最长合法前缀对应的 item（文档注明，极少触发）。

## 6. 非目标（本期不做）

- P1 DPO 训练代码、P2 SLM 微调代码（只留接口与 runbook）。
- HSTU 式单阶段大模型、OneRec 式端到端统一模型（超出 P0 范畴，待 P0 验证后再议）。
- GPU 实测（本机无 GPU；`docs/runbook_gen_train.md` 覆盖）。
