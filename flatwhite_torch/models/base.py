# -*- coding: utf-8 -*-
"""模型统一基类 ModelBase（torch 版）。

所有模型的公共地基，构造签名 (schema: FeatureSchema, config: dict)，
与 models/registry.py 的注册约定一致。

本模块收敛三类重复逻辑（原先散落在 rank/base.py、recall/base.py、
models/wdl.py、models/dssm.py）：
    - 取数：_ids_for / _emb_pooled / _seq_embeds / _seq_mask /
      _seq_lengths / _dense_vec
    - 组装：_tower_input（embedding concat + 连续特征，可选 MissValue 缩放）
    - 线性：_linear_part（稀疏标量权重 + 连续特征线性层，对齐 TF 语义）

batch 的 key 格式与 data/dataset.collate_batch 一致：
    sparse:<name> (B, L)、sparse:<name>:len、dense (B, Nd)、
    seq:<name> (B, L)、seq:<name>:mask、identity (B, Ni)、label。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..features.schema import FeatureSchema, FeatureSpec, FeatureType


class ModelBase(nn.Module):
    """所有 flatwhite_torch 模型的基类。

    forward 约定：返回 dict，至少含 "logit"（(B,1)，训练用）；
    二分类任务另含 "prob"（(B,1)，推理用）。召回模型另含
    "user_vec"/"item_vec"，并提供 encode_user/encode_item 独立导出接口。
    """

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__()
        self.schema = schema
        self.cfg = config
        self.task = config.get("task", "binary")
        self.embedding_dim = int(config.get("embedding_dim", 8))

    # ---------------- spec 校验 ----------------
    def _spec(self, name: str, ftype: FeatureType) -> FeatureSpec:
        spec = self.schema.get(name)
        if spec is None or spec.feature_type != ftype:
            raise ValueError(f"特征 {name!r} 不存在或不是 {ftype} 类型")
        return spec

    def _sparse_spec(self, name: str) -> FeatureSpec:
        return self._spec(name, FeatureType.SPARSE)

    def _seq_spec(self, name: str) -> FeatureSpec:
        return self._spec(name, FeatureType.SEQ)

    # ---------------- 取数 ----------------
    def _ids_for(self, spec: FeatureSpec,
                 batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """某特征的 id tensor：sparse -> (B, L)；identity -> (B, 1)。"""
        if spec.feature_type == FeatureType.SPARSE:
            return batch[f"sparse:{spec.name}"]
        idx = self.schema.identity.index(spec)
        return (batch["identity"][:, idx] % spec.hash_bucket).unsqueeze(1)

    def _make_table(self, spec: FeatureSpec, backend_name: str):
        """按 embedding 工厂建表（torch/torchrec 后端自动选择）。"""
        from ..embedding import build_embedding_table
        return build_embedding_table(spec.hash_bucket, self.embedding_dim,
                                     self.cfg, name=backend_name)

    def _emb_pooled(self, table, spec: FeatureSpec,
                    batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """单个特征的 (B, D) 向量。

        sparse/identity：查表后 masked mean pooling；
        seq：查表后按位置 pooling（与 SparseEmbedding 语义一致）。
        """
        if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
            ids = self._ids_for(spec, batch)
            lengths = (batch.get(f"sparse:{spec.name}:len")
                       if spec.feature_type == FeatureType.SPARSE else None)
            return table(ids, lengths)
        return table(batch[f"seq:{spec.name}"])

    def _seq_embeds_from_table(self, table, name: str,
                               batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """序列逐位置 embedding：(B, T, D)，padding 位置为 0 向量。"""
        return table.emb(batch[f"seq:{name}"])

    def _seq_mask(self, name: str,
                  batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """序列 mask：(B, T) float，1=有效，0=padding。

        batch 缺失 mask 列时回退为 ids != 0 推导。
        """
        m = batch.get(f"seq:{name}:mask")
        if m is None:
            m = (batch[f"seq:{name}"] != 0).float()
        return m

    def _seq_lengths(self, name: str,
                     batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """序列有效长度：(B,) long，至少为 1（pack_padded 用）。"""
        return self._seq_mask(name, batch).sum(dim=1).long().clamp(min=1)

    def _dense_vec(self, batch: Dict[str, torch.Tensor],
                   names: List[str]) -> Optional[torch.Tensor]:
        """连续特征子集：(B, len(names))；names 为空返回 None。"""
        if not names:
            return None
        idx = [self.schema.dense.index(self.schema.get(n)) for n in names]
        return batch["dense"][:, idx]

    # ---------------- 组装 ----------------
    def _tower_input(self, batch: Dict[str, torch.Tensor],
                     specs: List[FeatureSpec],
                     emb_dict: nn.ModuleDict,
                     seq_emb_dict: nn.ModuleDict,
                     dense_names: Optional[List[str]] = None,
                     miss_w: Optional[torch.Tensor] = None) -> torch.Tensor:
        """通用 tower 输入：embedding concat + 连续特征。

        dense_names 为空时不拼连续特征；miss_w 给出时对连续特征做
        逐特征可学习缩放（对齐 TF MissValueLayer，x·w2，w2 init 1.0）。
        """
        parts = []
        for spec in specs:
            if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
                parts.append(self._emb_pooled(emb_dict[spec.name], spec,
                                              batch))
            elif spec.feature_type == FeatureType.SEQ:
                parts.append(self._emb_pooled(seq_emb_dict[spec.name], spec,
                                              batch))
        if dense_names:
            d = self._dense_vec(batch, list(dense_names))
            if miss_w is not None:
                d = d * miss_w
            parts.append(d)
        return torch.cat(parts, dim=1)

    def _linear_part(self, batch: Dict[str, torch.Tensor],
                     linear_specs: List[FeatureSpec],
                     linear_sparse_emb: nn.ModuleDict,
                     linear_dense_w: Optional[nn.Module],
                     miss_w_linear: Optional[torch.Tensor]) -> torch.Tensor:
        """linear logit：稀疏标量权重求和 + 连续特征线性层。

        对齐 TF 语义：padding id（0）不计入；dense 先过 MissValue 缩放。
        """
        terms = []
        for spec in linear_specs:
            if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
                ids = self._ids_for(spec, batch)                       # (B, L)
                w = linear_sparse_emb[spec.name](ids).squeeze(-1)       # (B, L)
                mask = (ids != 0).float()
                terms.append((w * mask).sum(dim=1, keepdim=True))
        dense_specs = [s for s in linear_specs
                       if s.feature_type == FeatureType.DENSE]
        if dense_specs and linear_dense_w is not None:
            idx = [self.schema.dense.index(s) for s in dense_specs]
            d = batch["dense"][:, idx]
            if miss_w_linear is not None:
                d = d * miss_w_linear  # 对齐 TF MissValueLayer
            terms.append(linear_dense_w(d))
        if not terms:
            bsz = batch["label"].shape[0]
            return torch.zeros(bsz, 1, device=batch["label"].device)
        return torch.stack(terms, dim=0).sum(dim=0)  # (B, 1)
