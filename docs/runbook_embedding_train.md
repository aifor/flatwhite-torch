# Embedding 模型训练 Runbook（GPU）

> 对应代码：`flatwhite_torch/embedding/bi_encoder.py`、`contrastive.py`
> 调研依据：`docs/research_embedding_models.md`

## 0. 环境

```bash
uv sync --extra gen        # transformers / peft / trl（sentence-transformers 不需要）
```

基座选择：encoder-only 双向模型（如 EmbeddingGemma 类）；误用 decoder-only 时
`BiEncoderModel.from_pretrained` 会告警。

## 1. 数据格式

训练样本 = `(query, positive, [hard_negatives...])` 三元组。推荐两种组装方式：

- **文本对**：parquet/TFRecord/Avro 三列 `query_text / pos_text / neg_texts(list)`，
  用 `io` parser 读出后按行组 batch；
- **推荐场景**：query = 用户历史文本化（或画像描述），positive = 点击 item 的
  文本（标题/描述），hard negatives = 同曝光未点击 item 文本。

Task prefix 约定（缓解 query/passage 分布差异）：
`DualEncoderAdapter(query_prefix="query: ", item_prefix="passage: ")`。

## 2. 阶段一：in-batch InfoNCE

```python
from flatwhite_torch.embedding.bi_encoder import BiEncoderModel, MatryoshkaHead
from flatwhite_torch.embedding.contrastive import InfoNCELoss, ContrastiveTrainer, matryoshka_loss

model = BiEncoderModel.from_pretrained("google/embeddinggemma-2", pooling="mean")
# 可选：Matryoshka 多粒度
mrl = MatryoshkaHead([128, 256, 512, 768])
loss_fn = InfoNCELoss(temperature=0.05)
trainer = ContrastiveTrainer(model, loss_fn, optimizer, device="cuda",
                             grad_accum_steps=8,   # 模拟大 batch
                             callbacks=[...])      # 复用 train/callbacks.py
```

- temperature：0.01~0.1，先 0.05；
- 有效 batch（accum 后）越大越好：1k~8k 量级；
- lr：2e-5（全参）/ 1e-4（只训 projection+head 时可更大）。

## 3. 阶段二：hard negative 迭代（1~2 轮）

```python
from flatwhite_torch.embedding.contrastive import HardNegativeMiner
miner = HardNegativeMiner(model, batch_size=512, device="cuda")
neg_idx = miner.mine(queries, corpus, positive_idx, top_k=50, num_neg=7)
```

大规模语料（百万级+）：
1. 全库向量离线编码，分片存 npy/parquet；
2. faiss 建库（IVF-PQ），分片检索 top-K；
3. 去正例、按分数分层采样，写回训练数据；
4. 重训一轮。注意 false negative：只取排名中后段或加规则过滤。

## 4. Matryoshka

`MatryoshkaHead([128, 256, 512, 768])` + `matryoshka_loss`（均匀加权）。
推理截断：`MatryoshkaHead.truncate(emb, 256)`。先在验证集上确认
各档位的 Recall@K 衰减符合预期（参考：256 维约 95% 质量）。

## 5. 评估

```python
from flatwhite_torch.embedding.contrastive import eval_retrieval
metrics = eval_retrieval(q_emb, item_emb, ground_truth, ks=(1, 5, 10, 100))
# {"recall@1": ..., "ndcg@10": ...}
```

离线评估跑通后再做在线 A/B（检索链路替换 embedding 即可，ANN 索引重建）。

## 6. 导出

- 向量导出：`BiEncoderModel.encode(corpus)` 分块写 npy/parquet，进 ANN 索引；
- 模型导出：`export/` 的 ONNX 路径（mean pooling 是纯 torch op，可导出）；
- 与现有召回打通：`model.as_dual_encoder()` 得 `encode_user/encode_item`，
  复用 `losses.inbatch_softmax_loss` 做联合微调。
