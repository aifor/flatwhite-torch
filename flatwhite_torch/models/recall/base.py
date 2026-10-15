# -*- coding: utf-8 -*-
"""召回模型公共基类（torch 版）。

继承 models/base.py 的 ModelBase，取数逻辑已收敛到基类；
本类只保留召回场景的双塔 embedding 表管理与导出接口约定。

约定（对齐 models/recall/dssm.py 与数据链路 batch 键名）：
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
from ..base import ModelBase


class RecallModelBase(ModelBase):
    """召回双塔模型的公共 embedding 与序列工具。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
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
            self.user_emb[n] = self._make_table(spec, "recall")
        self.seq_emb = nn.ModuleDict()
        for n in self.seq_feature_names:
            spec = self._seq_spec(n)
            self.seq_emb[n] = self._make_table(spec, "recall")
        item_spec = self._sparse_spec(self.item_feature_name)
        self.item_emb = self._make_table(item_spec, "recall")

    # ---- batch 取数（签名保持不变，逻辑收敛到 ModelBase） ----
    def _sparse_vec(self, name: str,
                    batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """稀疏画像特征的 masked mean pooling：(B, D)。"""
        return self._emb_pooled(self.user_emb[name],
                               self._sparse_spec(name), batch)

    def _seq_embeds(self, name: str,
                    batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """序列逐位置 embedding：(B, T, D)，padding 位置为 0 向量。"""
        spec = self._seq_spec(name)
        return self._seq_embeds_from_table(self.seq_emb[spec.name], name,
                                           batch)

    def _dense_vec(self, batch: Dict[str, torch.Tensor],
                   names: Optional[List[str]] = None) -> Optional[torch.Tensor]:
        """连续特征子集：(B, len(names))；无则返回 None。

        names 为空时默认取全部连续特征（与原实现一致）。
        """
        if names is None:
            names = [s.name for s in self.schema.dense]
        return super()._dense_vec(batch, names)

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
