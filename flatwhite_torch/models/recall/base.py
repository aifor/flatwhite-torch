# -*- coding: utf-8 -*-
"""召回模型公共基类（torch 版）。

约定（对齐 models/dssm.py 与数据链路 batch 键名）：
    - batch[f"sparse:{name}"]：(B, L) 稀疏 id；batch[f"sparse:{name}:len"]
    - batch[f"seq:{name}"]：(B, T) 序列 id；batch[f"seq:{name}:mask"]：(B, T)
    - batch["dense"]：(B, F) 连续特征（按 schema.dense 顺序）
    - config["user_features"]：用户侧稀疏画像特征名列表
    - config["item_feature"]：单个 item id 特征名（默认 "item_id"）
    - config["sequence_features"]：用户行为序列特征名列表（SEQ 类型）

子类实现 encode_user / encode_item（离线导出召回向量用），
forward 返回 {"user_vec", "item_vec", "score"}，训练时用
losses.inbatch_softmax_loss(user_vec, item_vec) 做 batch 内 softmax。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema, FeatureSpec, FeatureType
from ...embedding import build_embedding_table


class RecallModelBase(nn.Module):
    """召回双塔模型的公共 embedding 与序列工具。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__()
        self.schema = schema
        self.cfg = config
        self.embedding_dim = int(config.get("embedding_dim", 16))
        self.temperature = float(config.get("temperature", 0.05))
        self.loss_type = config.get("loss_type", "softmax")

        self.user_feature_names: List[str] = list(
            config.get("user_features", []))
        self.seq_feature_names: List[str] = list(
            config.get("sequence_features", []))
        self.item_feature_name: str = str(
            config.get("item_feature", "item_id"))

        d = self.embedding_dim
        self.user_emb = nn.ModuleDict()
        for n in self.user_feature_names:
            spec = self._sparse_spec(n)
            self.user_emb[n] = build_embedding_table(spec.hash_bucket, d, self.cfg, name="recall")
        self.seq_emb = nn.ModuleDict()
        for n in self.seq_feature_names:
            spec = self._seq_spec(n)
            self.seq_emb[n] = build_embedding_table(spec.hash_bucket, d, self.cfg, name="recall")
        item_spec = self._sparse_spec(self.item_feature_name)
        self.item_emb = build_embedding_table(item_spec.hash_bucket, d, self.cfg, name="recall")

    # ---- schema 校验 ----
    def _sparse_spec(self, name: str) -> FeatureSpec:
        spec = self.schema.get(name)
        if spec is None or spec.feature_type != FeatureType.SPARSE:
            raise ValueError(f"特征 {name!r} 不存在或不是 SPARSE 类型")
        return spec

    def _seq_spec(self, name: str) -> FeatureSpec:
        spec = self.schema.get(name)
        if spec is None or spec.feature_type != FeatureType.SEQ:
            raise ValueError(f"特征 {name!r} 不存在或不是 SEQ 类型")
        return spec

    # ---- batch 取数 ----
    def _sparse_vec(self, name: str,
                    batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """稀疏画像特征的 masked mean pooling：(B, D)。"""
        ids = batch[f"sparse:{name}"]
        lengths = batch.get(f"sparse:{name}:len")
        return self.user_emb[name](ids, lengths)

    def _seq_embeds(self, name: str,
                    batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """序列逐位置 embedding：(B, T, D)，padding 位置为 0 向量。"""
        return self.seq_emb[name].emb(batch[f"seq:{name}"])

    def _seq_mask(self, name: str,
                  batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """序列有效 mask：(B, T)，1=有效。"""
        m = batch.get(f"seq:{name}:mask")
        if m is None:
            ids = batch[f"seq:{name}"]
            m = (ids != 0).float()
        return m

    def _seq_lengths(self, name: str,
                     batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return self._seq_mask(name, batch).sum(dim=1).long().clamp(min=1)

    def _dense_vec(self, batch: Dict[str, torch.Tensor],
                   names: Optional[List[str]] = None) -> Optional[torch.Tensor]:
        """连续特征子集：(B, len(names))；无则返回 None。"""
        names = names or [s.name for s in self.schema.dense]
        if not names:
            return None
        idx = [self.schema.dense.index(self.schema.get(n)) for n in names]
        return batch["dense"][:, idx]

    def _user_profile_vec(self, batch: Dict[str, torch.Tensor]
                          ) -> Optional[torch.Tensor]:
        """用户画像（稀疏+连续）concat；无画像特征返回 None。"""
        parts = [self._sparse_vec(n, batch)
                 for n in self.user_feature_names]
        dense = self._dense_vec(batch)
        if dense is not None:
            parts.append(dense)
        return torch.cat(parts, dim=1) if parts else None

    # ---- 双塔导出接口（子类实现） ----
    def encode_user(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        raise NotImplementedError

    def encode_item(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        ids = batch[f"sparse:{self.item_feature_name}"]
        lengths = batch.get(f"sparse:{self.item_feature_name}:len")
        return self.item_emb(ids, lengths)
