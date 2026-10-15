# -*- coding: utf-8 -*-
"""动态哈希 embedding：key 空间无界、存储稀疏的 embedding 表。

对应原库 tl/deepcxr/layers/dy_embedding.py 的动态 embedding 语义
（TFRA dynamic embedding：无哈希冲突、按需分配），torch 版实现。

适用场景：
    - key 总规模可达 20 亿以上（int64 key 空间，不做 hash_bucket 截断）；
    - 但实际出现的 key 稀疏：只为训练中见过的 key 分配存储行；
    - 推理前可按 key 覆盖度（频次）裁剪低频 key，压缩 serving 体积。

与其它后端对比：
    torch 后端      ：nn.Embedding(num_buckets)，hash 截断，有冲突，大小固定；
    torchrec 后端   ：TBE，大表 + GPU，大小固定；
    dynamic 后端    ：本模块，key 无界、存储稀疏、动态增长、可裁剪，CPU 可用。

稀疏梯度：emb 使用 sparse=True，反向得到稀疏梯度；训练请配合
稀疏优化器（如 torch.optim.SparseAdam），稠密 Adam 会把稀疏梯度
densify 从而失去稀疏优势。

注意（扩容与优化器）：
    容量翻倍扩容时会替换底层的 nn.Embedding 参数对象；若在训练中途
    发生扩容，优化器仍持有旧参数引用——请在扩容前把 init_capacity
    设得足够大，或扩容后重建优化器（或为新参数 add_param_group）。
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn

from .base import BaseEmbeddingTable


class DynamicEmbeddingTable(BaseEmbeddingTable):
    """动态哈希 embedding 表。

    Args:
        num_buckets: 兼容基类签名；dynamic 后端忽略（key 空间无界）。
        embedding_dim: 向量维度。
        padding_idx: 视为 padding 的 id（默认 0），不参与 pooling，
            也不分配存储行。
        config: 可选配置：
            dynamic_init_capacity: 初始容量（默认 1024），满时翻倍扩容；
            dynamic_init_std: 新行初始化 trunc_normal 的 std（默认 0.01）。
        name: 表名（日志/导出用）。
    """

    backend = "dynamic"

    def __init__(self, num_buckets: int = 0, embedding_dim: int = 8,
                 padding_idx: int = 0,
                 config: Optional[Dict] = None,
                 name: str = "table"):
        super().__init__(0, embedding_dim, padding_idx)
        cfg = config or {}
        self.table_name = str(name)
        self._init_std = float(cfg.get("dynamic_init_std", 0.01))
        init_cap = max(16, int(cfg.get("dynamic_init_capacity", 1024)))
        self._frozen = False
        # 稀疏存储：只为见过的 key 建映射
        self._key_to_idx: Dict[int, int] = {}
        self._freq: Dict[int, int] = {}
        self._used = 0
        self.emb = nn.Embedding(init_cap, self.embedding_dim, sparse=True)
        nn.init.trunc_normal_(self.emb.weight, std=self._init_std)

    # ---------------- 基本属性 ----------------
    @property
    def num_keys(self) -> int:
        """已分配存储行的 key 数量。"""
        return len(self._key_to_idx)

    @property
    def capacity(self) -> int:
        """当前紧凑表容量。"""
        return self.emb.num_embeddings

    @property
    def frozen(self) -> bool:
        return self._frozen

    def freeze(self) -> "DynamicEmbeddingTable":
        """冻结增长并转推理模式：unseen key 映射为零向量，不再分配新行。"""
        self._frozen = True
        return self

    def unfreeze(self) -> "DynamicEmbeddingTable":
        """解冻：恢复训练时的动态分配行为。"""
        self._frozen = False
        return self

    # ---------------- 动态分配 ----------------
    def _grow(self, need: int = 1) -> None:
        """容量不足时翻倍扩容并拷贝权重。"""
        cap = self.emb.num_embeddings
        while self._used + need > cap:
            cap *= 2
        if cap == self.emb.num_embeddings:
            return
        old = self.emb
        new = nn.Embedding(cap, self.embedding_dim, sparse=True)
        nn.init.trunc_normal_(new.weight, std=self._init_std)
        with torch.no_grad():
            new.weight[:old.num_embeddings] = old.weight
        # 注意：替换参数对象后，训练中途需重建优化器（见模块 docstring）
        self.emb = new

    def _lookup_rows(self, uniq: torch.Tensor, alloc: bool) -> List[int]:
        """unique key -> 紧凑表行号；-1 表示输出零向量（padding/未见）。"""
        rows: List[int] = []
        for k in uniq.detach().cpu().tolist():
            k = int(k)
            if k == self.padding_idx:
                rows.append(-1)
                continue
            idx = self._key_to_idx.get(k)
            if idx is None:
                if not alloc:
                    rows.append(-1)
                    continue
                self._grow(1)
                idx = self._used
                self._key_to_idx[k] = idx
                self._freq[k] = 0
                self._used += 1
            rows.append(idx)
        return rows

    # ---------------- 前向 ----------------
    def forward(self, ids: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """查表 + masked mean pooling（与基类语义一致）。

        batch 内先 torch.unique 去重，只对 unique 值查 dict；
        训练模式（未冻结）下 unseen key 分配新行，频次累加；
        推理/冻结模式下 unseen key 输出零向量。
        """
        ids = ids.to(torch.long)
        bsz, seqlen = ids.shape
        flat = ids.reshape(-1)
        uniq, inverse = torch.unique(flat, return_inverse=True)
        alloc = self.training and not self._frozen
        rows_list = self._lookup_rows(uniq, alloc)
        rows = torch.tensor(rows_list, dtype=torch.long, device=flat.device)
        valid = rows >= 0
        vecs = self.emb(rows.clamp(min=0))          # (U, D)
        vecs = vecs * valid.to(vecs.dtype).unsqueeze(-1)
        out = vecs[inverse].reshape(bsz, seqlen, self.embedding_dim)

        if alloc:
            counts = torch.bincount(inverse)
            for k, r, c in zip(uniq.tolist(), rows_list,
                               counts.tolist()):
                if r >= 0:
                    kk = int(k)
                    self._freq[kk] = self._freq.get(kk, 0) + int(c)

        mask = (ids != self.padding_idx).to(out.dtype).unsqueeze(-1)
        summed = (out * mask).sum(dim=1)            # (B, D)
        denom = mask.sum(dim=1).clamp(min=1.0)      # (B, 1)
        return summed / denom

    # ---------------- 裁剪 ----------------
    def prune(self, min_freq: Optional[int] = None,
              keep_ratio: Optional[float] = None) -> Dict:
        """按 key 覆盖度（频次）裁剪低频 key，紧凑重建表。

        min_freq / keep_ratio 二选一：
            min_freq  ：只保留频次 >= min_freq 的 key；
            keep_ratio：按频次从高到低保留 keep_ratio 比例的 key。

        返回裁剪统计：num_before / num_after / coverage
        （coverage = 保留 key 的频次和 / 全部频次和）。
        """
        if (min_freq is None) == (keep_ratio is None):
            raise ValueError("min_freq 与 keep_ratio 二选一")
        ranked = sorted(self._freq.items(), key=lambda kv: kv[1],
                        reverse=True)
        n_before = len(ranked)
        total = sum(f for _, f in ranked)
        if min_freq is not None:
            kept = [(k, f) for k, f in ranked if f >= int(min_freq)]
        else:
            ratio = float(keep_ratio)
            if not 0.0 < ratio <= 1.0:
                raise ValueError(f"keep_ratio 须在 (0, 1]，实际 {ratio}")
            kept = ranked[:max(1, int(n_before * ratio))]
        kept_sum = sum(f for _, f in kept)

        new_cap = max(len(kept), 16)
        new_emb = nn.Embedding(new_cap, self.embedding_dim, sparse=True)
        nn.init.trunc_normal_(new_emb.weight, std=self._init_std)
        old_w = self.emb.weight.data
        new_map: Dict[int, int] = {}
        new_freq: Dict[int, int] = {}
        with torch.no_grad():
            for ni, (k, f) in enumerate(kept):
                new_emb.weight[ni] = old_w[self._key_to_idx[k]]
                new_map[k] = ni
                new_freq[k] = f
        self._key_to_idx, self._freq = new_map, new_freq
        self.emb = new_emb
        self._used = len(kept)
        # 注意：同扩容，替换参数对象后训练中途需重建优化器
        return {"num_before": n_before, "num_after": len(kept),
                "coverage": (kept_sum / total) if total else 1.0}

    # ---------------- 导出 / 存取 ----------------
    def export_mapping(self, path: str) -> str:
        """导出 key->idx 映射 + 频次（JSON），供 serving 端加载。"""
        payload = {
            "table": self.table_name,
            "embedding_dim": self.embedding_dim,
            "num_keys": len(self._key_to_idx),
            "mapping": {str(k): {"idx": i, "freq": self._freq.get(k, 0)}
                        for k, i in self._key_to_idx.items()},
        }
        with open(path, "w", encoding="utf-8") as fp:
            json.dump(payload, fp)
        return path

    def save(self, path: str) -> str:
        """保存权重 + 映射 + 频次（torch.save 单文件）。"""
        torch.save({
            "state_dict": self.state_dict(),
            "key_to_idx": dict(self._key_to_idx),
            "freq": dict(self._freq),
            "used": self._used,
            "meta": {"table": self.table_name,
                     "embedding_dim": self.embedding_dim,
                     "padding_idx": self.padding_idx,
                     "init_std": self._init_std,
                     "frozen": self._frozen},
        }, path)
        return path

    @classmethod
    def load(cls, path: str, map_location: str = "cpu",
             config: Optional[Dict] = None,
             name: Optional[str] = None) -> "DynamicEmbeddingTable":
        """从 save() 的文件恢复（含映射与频次）。"""
        blob = torch.load(path, map_location=map_location,
                          weights_only=False)
        meta = blob["meta"]
        sd = blob["state_dict"]
        saved_cap = int(sd["emb.weight"].shape[0])
        obj = cls(embedding_dim=meta["embedding_dim"],
                  padding_idx=meta["padding_idx"],
                  config=config,
                  name=name or meta["table"])
        obj._init_std = float(meta.get("init_std", 0.01))
        # 按保存时的容量重建，避免 shape mismatch
        obj.emb = nn.Embedding(saved_cap, obj.embedding_dim, sparse=True)
        obj.load_state_dict(sd)
        obj._key_to_idx = {int(k): int(i)
                           for k, i in blob["key_to_idx"].items()}
        obj._freq = {int(k): int(f) for k, f in blob["freq"].items()}
        obj._used = int(blob["used"])
        if meta.get("frozen"):
            obj.freeze()
        return obj
