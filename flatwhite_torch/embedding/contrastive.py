# -*- coding: utf-8 -*-
"""Embedding 对比学习：InfoNCE、hard negative mining、训练器、检索评估。

训练范式（业界通用做法，见 docs/research_embedding_models.md）：
    1. in-batch 负样本 InfoNCE 起步（零额外编码成本）；
    2. HardNegativeMiner 迭代挖难负例（BM25/上一轮模型 ANN top-K 去正例）；
    3. Matryoshka 多粒度 loss 可选叠加；
    4. 大 batch 靠梯度累积模拟（ContrastiveTrainer 的 grad_accum_steps）。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class InfoNCELoss(nn.Module):
    """InfoNCE 对比损失。

    Args:
        temperature: τ，越小分布越 sharp，对难负例更敏感（常用 0.01~0.1）。

    forward(query, positive, negatives=None):
        query:    (B, D) L2 归一化
        positive: (B, D) L2 归一化
        negatives: (B, N, D) 显式 hard negatives，可为 None（纯 in-batch）
    负样本池 = 显式 hard negatives + batch 内其他样本的 positive
    （对角线 mask 掉，避免把自身正例计两次）。
    """

    def __init__(self, temperature: float = 0.05):
        super().__init__()
        if temperature <= 0:
            raise ValueError(f"temperature 必须 > 0，got {temperature}")
        self.temperature = float(temperature)

    def forward(self, query: torch.Tensor, positive: torch.Tensor,
                negatives: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz = query.size(0)
        dev = query.device
        # 正样本相似度 (B, 1)
        pos = (query * positive).sum(dim=-1, keepdim=True) / self.temperature
        parts = [pos]
        if negatives is not None:
            # (B, N)
            hard = torch.bmm(negatives,
                             query.unsqueeze(-1)).squeeze(-1) / self.temperature
            parts.append(hard)
        # in-batch 负样本 (B, B)，对角线 mask
        inbatch = query @ positive.t() / self.temperature
        inbatch = inbatch.masked_fill(
            torch.eye(bsz, dtype=torch.bool, device=dev), float("-inf"))
        parts.append(inbatch)
        logits = torch.cat(parts, dim=1)  # (B, 1 + N + B)
        labels = torch.zeros(bsz, dtype=torch.long, device=dev)
        return F.cross_entropy(logits, labels)


def matryoshka_loss(loss_fn: nn.Module,
                    q_dict: Dict[int, torch.Tensor],
                    p_dict: Dict[int, torch.Tensor],
                    n_dict: Optional[Dict[int, torch.Tensor]] = None,
                    weights: Optional[Dict[int, float]] = None) -> torch.Tensor:
    """Matryoshka 多粒度 loss：各嵌套维度 loss 的加权平均。

    q_dict/p_dict: MatryoshkaHead.forward 的输出 {dim: (B, d)}。
    weights 缺省时均匀加权。
    """
    dims = sorted(q_dict.keys())
    if weights is None:
        weights = {d: 1.0 / len(dims) for d in dims}
    total, wsum = 0.0, 0.0
    for d in dims:
        w = float(weights.get(d, 0.0))
        if w == 0:
            continue
        neg = n_dict.get(d) if n_dict else None
        total = total + w * loss_fn(q_dict[d], p_dict[d], neg)
        wsum += w
    return total / max(wsum, 1e-12)


class HardNegativeMiner:
    """难负例挖掘器：用当前模型做 ANN 检索，top-K 去正例后采样。

    小规模 CPU 可直接跑；大规模语料走 docs/runbook_embedding_train.md
    的离线流程（faiss 建库 + 分片检索）。
    """

    def __init__(self, encoder, batch_size: int = 256,
                 device: Optional[torch.device] = None):
        """
        Args:
            encoder: 有 `encode(texts, batch_size, convert_to_numpy)`
                方法的对象（如 BiEncoderModel）。
        """
        self.encoder = encoder
        self.batch_size = int(batch_size)
        self.device = device

    @torch.no_grad()
    def mine(self, queries: List[str], corpus: List[str],
             positive_idx: List[int], top_k: int = 50,
             num_neg: int = 7, seed: int = 0) -> List[List[int]]:
        """每个 query 返回 num_neg 个难负例的 corpus 下标。

        逻辑：corpus 全量编码 -> query-corpus 相似度 -> 每行取 top_k ->
        去掉正例 -> 随机采样 num_neg 个（不足则全取）。
        """
        import numpy as np
        rng = np.random.RandomState(seed)
        c_emb = self.encoder.encode(
            corpus, batch_size=self.batch_size, convert_to_numpy=False,
            device=self.device)  # (C, D)，已 L2 归一化
        q_emb = self.encoder.encode(
            queries, batch_size=self.batch_size, convert_to_numpy=False,
            device=self.device)  # (Q, D)
        sims = q_emb @ c_emb.t()  # (Q, C)
        k = min(top_k, sims.size(1))
        topk = sims.topk(k, dim=1).indices.cpu().tolist()
        out = []
        for qi, cands in enumerate(topk):
            pos = positive_idx[qi]
            pool = [c for c in cands if c != pos]
            if len(pool) > num_neg:
                pool = rng.choice(pool, num_neg, replace=False).tolist()
            out.append(pool)
        return out


class ContrastiveTrainer:
    """对比学习训练器（复用 train/callbacks.py 的 Callback 机制）。

    数据 batch 约定：{"query_emb", "pos_emb", "neg_emb"(可选)}，
    均为已编码的 L2 归一化向量；或 {"q_dict", "p_dict", "n_dict"(可选)}
    走 Matryoshka 多粒度（此时 loss 用 matryoshka_loss）。
    """

    def __init__(self, model: nn.Module, loss_fn: nn.Module,
                 optimizer: torch.optim.Optimizer,
                 device: Optional[torch.device] = None,
                 grad_accum_steps: int = 1,
                 callbacks=None):
        from ..train.callbacks import CallbackList
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.device = device or torch.device("cpu")
        self.grad_accum_steps = max(1, int(grad_accum_steps))
        self.callbacks = (callbacks if isinstance(callbacks, CallbackList)
                           else CallbackList(callbacks))

    def _batch_loss(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        if "q_dict" in batch:  # Matryoshka 路径
            return matryoshka_loss(self.loss_fn, batch["q_dict"],
                                   batch["p_dict"], batch.get("n_dict"))
        return self.loss_fn(batch["query_emb"], batch["pos_emb"],
                            batch.get("neg_emb"))

    def train_epoch(self, loader, epoch: int = 0) -> Dict[str, float]:
        self.model.train()
        total, n = 0.0, 0
        self.optimizer.zero_grad()
        for step, batch in enumerate(loader):
            b = {k: (v.to(self.device) if isinstance(v, torch.Tensor) else
                     {d: t.to(self.device) for d, t in v.items()})
                 for k, v in batch.items()}
            loss = self._batch_loss(b) / self.grad_accum_steps
            loss.backward()
            if (step + 1) % self.grad_accum_steps == 0:
                self.optimizer.step()
                self.optimizer.zero_grad()
            total += loss.item() * self.grad_accum_steps
            n += 1
            self.callbacks.on_batch_end(
                {"epoch": epoch, "batch": step, "loss": loss.item(),
                 "model": self.model, "optimizer": self.optimizer})
        if n % self.grad_accum_steps != 0:  # 收尾残余梯度
            self.optimizer.step()
            self.optimizer.zero_grad()
        return {"loss": total / max(n, 1)}

    def fit(self, loader, epochs: int = 3) -> Dict[str, float]:
        state = {"model": self.model, "optimizer": self.optimizer,
                 "epochs": epochs}
        self.callbacks.on_train_begin(state)
        metrics = {}
        for epoch in range(epochs):
            self.callbacks.on_epoch_begin({**state, "epoch": epoch})
            metrics = self.train_epoch(loader, epoch)
            self.callbacks.on_epoch_end(
                {**state, "epoch": epoch, **metrics})
            if state.get("stop_training"):
                break
        self.callbacks.on_train_end({**state, **metrics})
        return metrics


def eval_retrieval(query_embs: torch.Tensor, item_embs: torch.Tensor,
                   ground_truth: List[List[int]],
                   ks: Tuple[int, ...] = (1, 5, 10)) -> Dict[str, float]:
    """检索离线评估：Recall@K / NDCG@K。

    Args:
        query_embs: (Q, D)，item_embs: (C, D)，均为 L2 归一化向量。
        ground_truth: 每个 query 的相关 item 下标列表。
        ks: 评估的 K 档位。

    Returns:
        {"recall@1": ..., "ndcg@5": ..., ...}，query 间宏平均。
    """
    sims = query_embs @ item_embs.t()  # (Q, C)
    max_k = min(max(ks), sims.size(1))
    _, rank_idx = sims.topk(max_k, dim=1)  # (Q, max_k)
    rank_idx = rank_idx.cpu().tolist()
    out: Dict[str, float] = {}
    qn = len(ground_truth)
    for k in ks:
        kk = min(k, max_k)
        r_sum, ndcg_sum = 0.0, 0.0
        for qi, rel in enumerate(ground_truth):
            rel_set = set(rel)
            hits = [i for i, c in enumerate(rank_idx[qi][:kk])
                    if c in rel_set]
            r_sum += len(hits) / max(len(rel_set), 1)
            dcg = sum(1.0 / _log2(i + 2) for i in hits)
            ideal = sum(1.0 / _log2(i + 2)
                        for i in range(min(len(rel_set), kk)))
            ndcg_sum += dcg / max(ideal, 1e-12)
        out[f"recall@{k}"] = r_sum / max(qn, 1)
        out[f"ndcg@{k}"] = ndcg_sum / max(qn, 1)
    return out


def _log2(x: float) -> float:
    import math
    return math.log2(x)
