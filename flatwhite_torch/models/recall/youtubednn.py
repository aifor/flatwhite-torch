# -*- coding: utf-8 -*-
"""YouTube DNN 召回模型（torch 版）。

移植原 flatwhite tl/deepmatch/models/youtubednn.py 语义：
    - user tower：用户画像（稀疏 embedding + 连续特征）与行为序列
      （逐位置 embedding 做 masked mean pooling）concat，进 DNN，
      输出 L2 归一化得到 user_vec。
    - item tower：单个 item id 特征的 embedding（原实现要求
      len(item_feature_columns) == 1），L2 归一化得到 item_vec。
    - 训练打分：user_vec · item_vec / temperature；
      loss_type="softmax" 用 batch 内 softmax（InfoNCE），
      loss_type="logistic" 用 sigmoid 二分类。

配置（config dict）：
    embedding_dim、user_features（画像稀疏特征名列表）、
    sequence_features（行为序列特征名列表，mean pooling）、
    item_feature（默认 "item_id"）、user_dnn_hidden_units、
    dnn_activation、dnn_dropout、dnn_use_bn、temperature、loss_type。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import DNN, PredictionLayer, l2_normalize
from .base import RecallModelBase


@MODELS.register("youtubednn")
class YouTubeDNN(RecallModelBase):
    """YouTube 推荐 DNN：用户塔 + item id 塔。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)

        def _tower_dim() -> int:
            d = self.embedding_dim
            n = len(self.user_feature_names) + len(self.seq_feature_names)
            n_dense = len(self.schema.dense)
            return d * n + n_dense

        user_hidden = list(config.get("user_dnn_hidden_units", [64, 32]))
        self.user_dnn = DNN(
            user_hidden,
            activation=config.get("dnn_activation", "swish"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            output_activation="linear",
            input_dim=_tower_dim(),
        )
        self.pred = PredictionLayer(task="binary", use_bias=False)

    def _seq_pooled(self, name: str,
                    batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """行为序列的 masked mean pooling：(B, D)。"""
        embs = self._seq_embeds(name, batch)              # (B, T, D)
        mask = self._seq_mask(name, batch).unsqueeze(-1)  # (B, T, 1)
        summed = (embs * mask).sum(dim=1)
        denom = mask.sum(dim=1).clamp(min=1.0)
        return summed / denom

    def encode_user(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """user 塔前向（推理/召回向量导出用）。"""
        parts = [self._sparse_vec(n, batch)
                 for n in self.user_feature_names]
        parts += [self._seq_pooled(n, batch)
                  for n in self.seq_feature_names]
        dense = self._dense_vec(batch)
        if dense is not None:
            parts.append(dense)
        x = torch.cat(parts, dim=1)
        return l2_normalize(self.user_dnn(x))

    def encode_item(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """item 塔前向：单个 item id embedding，L2 归一化。"""
        return l2_normalize(super().encode_item(batch))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        user_vec = self.encode_user(batch)   # (B, D)
        item_vec = self.encode_item(batch)   # (B, D)
        score = (user_vec * item_vec).sum(dim=-1, keepdim=True) \
            / self.temperature               # (B, 1)
        out = {"user_vec": user_vec, "item_vec": item_vec,
               "score": score}
        if self.loss_type == "logistic":
            out["prob"] = self.pred(score)
        return out
