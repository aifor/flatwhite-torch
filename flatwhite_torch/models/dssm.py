# -*- coding: utf-8 -*-
"""DSSM 双塔模型（torch 版）。

移植原 flatwhite tl/deepmatch/models/dssm.py 的 DSSM 语义：

    - user tower / item tower：各自的稀疏 embedding + 连续特征，
      concat 后进 DNN，输出做 L2 归一化得到 user_vec / item_vec。
    - 训练打分：user_vec 与 item_vec 内积 / temperature。
    - loss_type="logistic"：sigmoid 二分类；
      loss_type="softmax"：batch 内 softmax（InfoNCE，见 losses）。

返回 user_model / item_model 的拆分逻辑：推理时只需要单塔，
这里直接暴露 encode_user / encode_item 方法，调用方可分别导出。
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ..features.schema import FeatureSchema, FeatureSpec, FeatureType
from .layers import DNN, PredictionLayer, l2_normalize
from ..embedding import build_embedding_table


class DSSM(nn.Module):
    """双塔召回模型。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__()
        self.schema = schema
        self.cfg = config
        self.temperature = float(config.get("temperature", 0.05))
        self.loss_type = config.get("loss_type", "softmax")
        embedding_dim = int(config.get("embedding_dim", 16))

        user_names = set(config.get("user_features", []))
        item_names = set(config.get("item_features", []))
        self.user_specs = [f for f in schema.features if f.name in user_names]
        self.item_specs = [f for f in schema.features if f.name in item_names]

        self.user_emb = nn.ModuleDict()
        self.user_seq_emb = nn.ModuleDict()
        for spec in self.user_specs:
            if spec.feature_type == FeatureType.SPARSE:
                self.user_emb[spec.name] = build_embedding_table(
                    spec.hash_bucket, embedding_dim, self.cfg, name="dssm")
            elif spec.feature_type == FeatureType.SEQ:
                self.user_seq_emb[spec.name] = build_embedding_table(
                    spec.hash_bucket, embedding_dim, self.cfg, name="dssm")
        self.item_emb = nn.ModuleDict()
        self.item_seq_emb = nn.ModuleDict()
        for spec in self.item_specs:
            if spec.feature_type == FeatureType.SPARSE:
                self.item_emb[spec.name] = build_embedding_table(
                    spec.hash_bucket, embedding_dim, self.cfg, name="dssm")
            elif spec.feature_type == FeatureType.SEQ:
                self.item_seq_emb[spec.name] = build_embedding_table(
                    spec.hash_bucket, embedding_dim, self.cfg, name="dssm")

        def _tower_dim(specs):
            n_emb = sum(1 for s in specs if s.feature_type in
                        (FeatureType.SPARSE, FeatureType.SEQ))
            n_dense = sum(1 for s in specs
                          if s.feature_type == FeatureType.DENSE)
            return embedding_dim * n_emb + n_dense

        user_hidden = list(config.get("user_dnn_hidden_units", [64, 32]))
        self.user_dnn = DNN(
            user_hidden,
            activation=config.get("dnn_activation", "swish"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            output_activation="linear",
            input_dim=_tower_dim(self.user_specs),
        )
        item_hidden = list(config.get("item_dnn_hidden_units", [64, 32]))
        self.item_dnn = (DNN(item_hidden,
                             activation=config.get("dnn_activation", "swish"),
                             output_activation="linear",
                             input_dim=_tower_dim(self.item_specs))
                         if item_hidden else nn.Identity())
        self.pred = PredictionLayer(task="binary", use_bias=False)

        # ---- MissValue：对齐原 TF DSSM 每个塔的 MissValueLayer ----
        # TF 侧 user 塔 / item 塔各有一个独立实例（w2 init 1.0），
        # 对各塔 dense 特征做逐特征可学习缩放 x·w2。
        n_user_dense = sum(1 for s in self.user_specs
                           if s.feature_type == FeatureType.DENSE)
        n_item_dense = sum(1 for s in self.item_specs
                           if s.feature_type == FeatureType.DENSE)
        self.miss_w_user = (nn.Parameter(torch.ones(n_user_dense))
                            if n_user_dense else None)
        self.miss_w_item = (nn.Parameter(torch.ones(n_item_dense))
                            if n_item_dense else None)

    def _tower_input(self, batch: Dict[str, torch.Tensor],
                     specs: List[FeatureSpec],
                     emb_dict: nn.ModuleDict,
                     seq_emb_dict: nn.ModuleDict,
                     miss_w: torch.Tensor | None) -> torch.Tensor:
        parts = []
        for spec in specs:
            if spec.feature_type == FeatureType.SPARSE:
                ids = batch[f"sparse:{spec.name}"]
                lengths = batch[f"sparse:{spec.name}:len"]
                parts.append(emb_dict[spec.name](ids, lengths))
            elif spec.feature_type == FeatureType.SEQ:
                ids = batch[f"seq:{spec.name}"]
                parts.append(seq_emb_dict[spec.name](ids))
        dense_names = [s.name for s in specs
                       if s.feature_type == FeatureType.DENSE]
        if dense_names:
            idx = [self.schema.dense.index(self.schema.get(n))
                   for n in dense_names]
            d = batch["dense"][:, idx]
            if miss_w is not None:
                d = d * miss_w  # 对齐 TF MissValueLayer
            parts.append(d)
        return torch.cat(parts, dim=1)

    def encode_user(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """user 塔前向（推理/召回向量导出用）。"""
        x = self._tower_input(batch, self.user_specs,
                              self.user_emb, self.user_seq_emb,
                              self.miss_w_user)
        return l2_normalize(self.user_dnn(x))

    def encode_item(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """item 塔前向（推理/召回向量导出用）。"""
        x = self._tower_input(batch, self.item_specs,
                              self.item_emb, self.item_seq_emb,
                              self.miss_w_item)
        return l2_normalize(self.item_dnn(x))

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
