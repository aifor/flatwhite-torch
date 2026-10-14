# -*- coding: utf-8 -*-
"""FGCNN 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/fgcnn.py 语义：
    1. linear_logit：linear 特征的线性部分（基类提供）
    2. new_features = FGCNNLayer(fm embedding 栈)：CNN 生成的组合特征
    3. inner_product：fm 栈的 pairwise 内积（PNN 式）
    4. dnn_input = concat([展平的 fm 栈, new_features, inner_product])
    5. final_logit = linear_logit + DNN(dnn_input)

注意：原实现对 fm 栈和新特征做了"域"维度的拼接后再做内积；
torch 版把三部分直接拼进 DNN 输入，语义等价且更直接。

配置（config dict）：
    embedding_dim、linear_features、dnn_features、fm_features、
    conv_kernel_width、conv_filters、new_maps、pooling_width、
    dnn_hidden_units、dnn_activation、dnn_dropout、dnn_use_bn、task。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import DNN, FGCNNLayer, InnerProductLayer, PredictionLayer
from .base import RankModelBase


@MODELS.register("fgcnn")
class FGCNN(RankModelBase):
    """Feature Generation by CNN：卷积生成组合特征 + DNN。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        field_num = len(self.fm_specs)
        if field_num < 2:
            raise ValueError(
                f"FGCNN 需要至少 2 个 fm 特征域，实际: {field_num}")
        self.fgcnn = FGCNNLayer(
            field_num, self.embedding_dim,
            conv_kernel_width=tuple(config.get("conv_kernel_width",
                                               (7, 7, 7, 7))),
            conv_filters=tuple(config.get("conv_filters", (14, 16, 18, 20))),
            new_maps=tuple(config.get("new_maps", (3, 3, 3, 3))),
            pooling_width=tuple(config.get("pooling_width", (2, 2, 2, 2))),
        )
        self.inner = InnerProductLayer()
        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        pair_num = field_num * (field_num - 1) // 2
        dnn_in_dim = (field_num * self.embedding_dim
                      + self.fgcnn.output_dim + pair_num)
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            input_dim=dnn_in_dim,
        )
        self.dnn_out = nn.Linear(dnn_hidden[-1], 1, bias=False)
        self.pred = PredictionLayer(task=self.task, use_bias=False)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        linear_logit = self._linear_part(batch)          # (B, 1)
        stack = self._embed_stack(batch)                 # (B, F, D)
        new_feats = self.fgcnn(stack)                    # (B, N)
        inner = self.inner(stack)                        # (B, P)
        dnn_in = torch.cat([stack.flatten(start_dim=1), new_feats, inner],
                           dim=1)
        dnn_logit = self.dnn_out(self.dnn(dnn_in))
        logit = linear_logit + dnn_logit
        return {"logit": logit, "prob": self.pred(logit)}
