# -*- coding: utf-8 -*-
"""PNN 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/pnn.py 语义：
    deep_input = concat(linear_signal, [inner_product], [outer_product])
    final_logit = proj(DNN(deep_input + dense))

    - linear_signal：各特征 embedding 展平 concat（原 Reshape 语义）
    - inner_product：pairwise 内积 (B, P)
    - outer_product：kernel_type 可选 'mat' / 'vec' / 'num'
    - 原实现没有 linear 部分，这里保持一致
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema, FeatureType
from ..registry import MODELS
from ..layers import DNN, InnerProductLayer, OuterProductLayer, PredictionLayer
from .base import RankModelBase


@MODELS.register("pnn")
class PNN(RankModelBase):
    """PNN：乘积层（内积/外积）+ DNN。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        self.use_inner = bool(config.get("use_inner", True))
        self.use_outer = bool(config.get("use_outer", False))
        kernel_type = str(config.get("kernel_type", "mat"))
        if kernel_type not in ("mat", "vec", "num"):
            raise ValueError("kernel_type 必须是 mat/vec/num")

        field_size = len(self.fm_specs)
        if field_size < 2 and (self.use_inner or self.use_outer):
            raise ValueError("PNN 乘积层需要至少 2 个 fm 特征")

        self.inner = InnerProductLayer() if self.use_inner else None
        self.outer = (OuterProductLayer(kernel_type, field_size,
                                        self.embedding_dim)
                      if self.use_outer else None)

        n_pairs = field_size * (field_size - 1) // 2
        self.dense_specs: List = [s for s in self.dnn_specs
                                  if s.feature_type == FeatureType.DENSE]
        deep_in = (field_size * self.embedding_dim
                   + (n_pairs if self.use_inner else 0)
                   + (n_pairs if self.use_outer else 0)
                   + len(self.dense_specs))
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=False,                       # 原实现 dnn 部分不用 BN
            input_dim=deep_in,
        )
        self.dnn_out = nn.Linear(dnn_hidden[-1], 1, bias=False)
        # use_bias=True 对齐原 TF 实现 PredictionLayer(task) 的默认行为
        self.pred = PredictionLayer(task=self.task, use_bias=True)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        emb = self._embed_stack(batch)                          # (B, F, D)
        parts = [emb.flatten(start_dim=1)]                      # linear_signal
        if self.inner is not None:
            parts.append(self.inner(emb))
        if self.outer is not None:
            parts.append(self.outer(emb))
        if self.dense_specs:
            idx = [self.schema.dense.index(s) for s in self.dense_specs]
            d = batch["dense"][:, idx]
            if self.miss_w_dnn is not None:
                d = d * self.miss_w_dnn  # 对齐 TF MissValueLayer
            parts.append(d)
        logit = self.dnn_out(self.dnn(torch.cat(parts, dim=1)))
        return {"logit": logit, "prob": self.pred(logit)}
