# Embedding 模型调研：EmbeddingGemma 2 与通用训练方法论

> 日期：2026-10-17 ｜ 用途：flatwhite-torch 引入 embedding 模型（如 google/embeddinggemma-2 类）的训练与优化支持
> 说明：基于公开资料多轮检索整理；检索无法证实的内容标注"待验证"，不做推断性陈述。

## 1. EmbeddingGemma 2（google/embeddinggemma-2）

**发布**：2026-10-06，Google DeepMind，Apache 2.0 协议（可商用）。上一代 EmbeddingGemma 已有 2000 万+ 下载。

**参数量**（模块化，可按需加载）：
- 文本路径 270M（130M transformer + 140M embedder）
- 视觉 170M、音频 300M，全模态共 740M
- 文本检索只加载 270M；量化后 Pixel 11 Pro 上文本约 191MB、 full 约 567MB 常驻内存

**架构**（文本路径，Gemma 4 形态的 encoder）：
- 24 层**双向** transformer（`is_causal=False`），d=512；local:global = 5:1
  - sliding 层：对称窗口 `|i-j| <= 512`，GQA（4 query / 2 kv heads，head dim 256，RoPE θ=1e4）
  - 每 6 层一个 global 层：全 attention，MQA（4 query / 1 kv head，head dim 512，RoPE θ=1e6）
  - QK-norm + V-norm、attention scale=1、sandwich norms、gated GELU FFN
- per-layer 输入投影（projection-only per-layer embeddings）：token embedding 经投影后逐层混入
- Head：final RMSNorm → linear 512→768 → **mean pooling** → L2 归一化
- 上下文 8K tokens（上一代的 4 倍）；task-specific 文本前缀（如 `query:` / `passage:`）

**训练要点**（公开信息 + 业界通用做法；Google 未公开完整 recipe，细节待验证）：
- **Matryoshka Representation Learning（MRL）**：768/512/256/128 四档嵌套训练，推理时直接截断前 N 维。官方数据：256 维保留多模态检索约 95% 质量、存储降约 6x；128 维在文本/代码上约 90%，多模态检索掉到约 75%
- 对比学习范式（InfoNCE 类）+ hard negative mining（待验证具体配置）
- 多语言（100+ 语言）、约 320B tokens 的混合语料（含合成任务样本）

**评估**（Google 官方报告数）：
- MTEB Code：78.68（上一代 68.76，+9.92）
- MTEB multilingual v2：61.36；MIEB lite：64.64；MMEB v2 图像检索：57.28；视觉文档检索 67.84；视频检索 50.67；MSEB 声音检索 69.54；MAEB 音频 49.39
- 部署：transformers、sentence-transformers 6.1.0+、vLLM、llama.cpp、SGLang、Ollama、LMStudio

## 2. 通用 embedding 模型训练方法论

### 2.1 对比学习（InfoNCE）

标准范式：query q 与正样本 p+ 的相似度应高于与所有负样本的相似度。

```
L = -log exp(sim(q,p+)/τ) / Σ_{p∈{p+}∪neg} exp(sim(q,p)/τ)
```

- `sim` 通常为 cosine（向量先 L2 归一化）或 dot product
- `τ`（temperature）：0.01~0.1 常用；越小分布越 sharp，对难负例更敏感
- 负样本来源三档（效果递增、成本递增）：
  1. **in-batch negatives**：batch 内其他样本的正例当负例，零额外编码成本；batch 越大效果越好（常需 1k~8k batch，靠梯度累积/跨卡 all-gather 模拟）
  2. **显式 hard negatives**：每个 query 配 1~N 个难负例（BM25/上一轮模型检索 top-K 中抽非正例）
  3. **跨设备负样本**：all-gather 各卡 embedding，负样本池 × world_size（需处理重复样本去重）

### 2.2 Hard negative mining（迭代式）

1. 用当前模型（或 BM25）对全库做 ANN 检索，取 top-K
2. 去掉正例，剩余即难负例（可再按分数分层采样，避免 false negative）
3. 加入训练，重复 1~2 轮
- 注意：false negative（未标注的正例混入难负例）是主要噪声源；常用做法是只取排名靠后段或人工规则过滤

### 2.3 Matryoshka Representation Learning（MRL）

Kusupati et al. 2022。训练时对嵌套维度集合 {d1 < d2 < ... < dM=D} 的每个前缀维度同时计算 loss：

```
L_MRL = Σ_{m} c_m · L(emb[:d_m])
```

- 一次训练得到多粒度向量，推理按需截断，无需重训
- 权重 c_m 常取均匀；小维度 loss 保证前缀本身就是好向量
- 与对比 loss 正交，可叠加

### 2.4 其他常用技巧

- **双向 attention + mean pooling**：embedding 任务上 encoder 优于 decoder（Weller et al. 2025）；mean pooling 最常用，CLS / last-token 为备选
- **Task prefixes**：query/passage 加不同前缀，缓解对称/非对称检索的分布差异
- **归一化**：训练时 L2 归一化 + cosine，推理 ANN 索引用内积等价
- **多任务混合**：检索/分类/聚类/STS 按比例混合训练，task prefix 区分

## 3. 落到 flatwhite-torch 的设计

- `embedding/bi_encoder.py`：`BiEncoderModel`（HF AutoModel + pooling + projection + L2）+ `MatryoshkaHead`
  - 放在 `embedding/` 而非 `models/recall/`：它是"向量生产者"，输入是文本 token 而非特征 schema 的 batch dict；`models/recall/` 的模型约定是 `(schema, config)` 构造 + `encode_user/encode_item` 操作特征 id。两者通过一个轻量 adapter 打通（见实现）
- `embedding/contrastive.py`：`InfoNCELoss`（temperature、in-batch + 显式 hard negatives）、`HardNegativeMiner`、`ContrastiveTrainer`（复用 `train/callbacks.py`）、`eval_retrieval`（Recall@K / NDCG@K）
- 依赖：只用 `[gen]` extra 已有的 transformers，不引入 sentence-transformers

## 参考

- https://huggingface.co/google/embeddinggemma-2（模型卡）
- https://github.com/huggingface/blog/blob/HEAD/embeddinggemma.md（HF 官方博客）
- Kusupati et al., "Matryoshka Representation Learning", NeurIPS 2022
- Weller et al., 2025（encoder vs decoder for embeddings），arXiv:2507.11412
