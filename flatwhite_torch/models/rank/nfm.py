# -*- coding: utf-8 -*-
"""NFM 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/nfm.py 语义：
    final_logit = linear_logit + proj(DNN(dropout(BiInteraction(emb)) + dense)))

    - BiInteraction：FM 风格的二阶交叉压缩成 (B, D)
    - DNN 输入：BiInteraction 输出 + 连续特征（与原 combined_dnn_input 一致）
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema, FeatureType
from ..registry import MODELS
from ..layers import DNN, BiInteractionPooling, PredictionLayer
from .base import RankModelBase


@MODELS.register("nfm")
class NFM(RankModelBase):
    """NFM：Bi-Interaction 池化显式二阶交叉 + DNN。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        self.dense_specs: List = [s for s in self.dnn_specs
                                  if s.feature_type == FeatureType.DENSE]
        self.bi = BiInteractionPooling()
        self.bi_dropout = nn.Dropout(float(config.get("bi_dropout", 0.0)))
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=False,                       # 原实现 dnn 部分不用 BN
            input_dim=self.embedding_dim + len(self.dense_specs),
        )
        self.dnn_out = nn.Linear(dnn_hidden[-1], 1, bias=False)
        # use_bias=True 对齐原 TF 实现 PredictionLayer(task) 的默认行为
        self.pred = PredictionLayer(task=self.task, use_bias=True)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        linear_logit = self._linear_part(batch)                 # (B, 1)
        bi_out = self.bi_dropout(self.bi(self._embed_stack(batch)))  # (B, D)
        parts = [bi_out]
        if self.dense_specs:
            idx = [self.schema.dense.index(s) for s in self.dense_specs]
            d = batch["dense"][:, idx]
            if self.miss_w_dnn is not None:
                d = d * self.miss_w_dnn  # 对齐 TF MissValueLayer
            parts.append(d)
        dnn_logit = self.dnn_out(self.dnn(torch.cat(parts, dim=1)))
        logit = linear_logit + dnn_logit
        return {"logit": logit, "prob": self.pred(logit)}
