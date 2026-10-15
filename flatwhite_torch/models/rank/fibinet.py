# -*- coding: utf-8 -*-
"""FiBiNET 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/fibinet.py 语义：
    final_logit = linear_logit + proj(DNN(flatten(
        concat(bilinear(senet(emb)), bilinear(emb))) + dense)))

    - SENETLayer：特征重要性加权（reduction_ratio 降维）
    - BilinearInteraction：双线性交互，bilinear_type 可选
      'all' / 'each' / 'interaction'（默认 'interaction'）
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema, FeatureType
from ..registry import MODELS
from ..layers import DNN, BilinearInteraction, PredictionLayer, SENETLayer
from .base import RankModelBase


@MODELS.register("fibinet")
class FiBiNET(RankModelBase):
    """FiBiNET：SENet 特征加权 + 双线性交互 + DNN。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        bilinear_type = str(config.get("bilinear_type", "interaction"))
        reduction_ratio = int(config.get("reduction_ratio", 3))
        field_size = len(self.fm_specs)
        if field_size < 2:
            raise ValueError("FiBiNET 需要至少 2 个 fm 特征")

        self.senet = SENETLayer(field_size, reduction_ratio)
        bi_args = dict(field_size=field_size,
                       embedding_dim=self.embedding_dim)
        self.bi_senet = BilinearInteraction(bilinear_type=bilinear_type,
                                            **bi_args)
        self.bi_raw = BilinearInteraction(bilinear_type=bilinear_type,
                                          **bi_args)

        n_pairs = field_size * (field_size - 1) // 2
        self.dense_specs: List = [s for s in self.dnn_specs
                                  if s.feature_type == FeatureType.DENSE]
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=False,                       # 原实现 dnn 部分不用 BN
            input_dim=2 * n_pairs * self.embedding_dim +
            len(self.dense_specs),
        )
        self.dnn_out = nn.Linear(dnn_hidden[-1], 1, bias=False)
        # use_bias=True 对齐原 TF 实现 PredictionLayer(task) 的默认行为
        self.pred = PredictionLayer(task=self.task, use_bias=True)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        linear_logit = self._linear_part(batch)                 # (B, 1)
        emb = self._embed_stack(batch)                          # (B, F, D)
        senet_emb = self.senet(emb)
        bi = torch.cat([self.bi_senet(senet_emb),
                        self.bi_raw(emb)], dim=1)               # (B, 2P, D)
        parts = [bi.flatten(start_dim=1)]
        if self.dense_specs:
            idx = [self.schema.dense.index(s) for s in self.dense_specs]
            d = batch["dense"][:, idx]
            if self.miss_w_dnn is not None:
                d = d * self.miss_w_dnn  # 对齐 TF MissValueLayer
            parts.append(d)
        dnn_logit = self.dnn_out(self.dnn(torch.cat(parts, dim=1)))
        logit = linear_logit + dnn_logit
        return {"logit": logit, "prob": self.pred(logit)}
