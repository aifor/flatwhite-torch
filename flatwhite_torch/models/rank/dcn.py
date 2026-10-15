# -*- coding: utf-8 -*-
"""DCN（Deep & Cross Network）排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/dcn.py 语义：
    - Deep & Cross：deep_out = DNN(dnn_input)，
      cross_out = CrossNet(dnn_input)，concat 后 Linear(1, bias=False)
    - Only Deep：dnn_hidden_units 非空、cross_num == 0
    - Only Cross：dnn_hidden_units 为空、cross_num > 0
    - final_logit = branch_logit + linear_logit

配置（config dict）：
    embedding_dim、linear_features、dnn_features、cross_num、
    cross_parameterization（vector/matrix）、dnn_hidden_units、
    dnn_activation、dnn_dropout、dnn_use_bn、task。
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import DNN, CrossNet, PredictionLayer
from .base import RankModelBase


@MODELS.register("dcn")
class DCN(RankModelBase):
    """DCN：CrossNet 显式交叉 + DNN 隐式交叉，可单独启用任一分支。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        dnn_hidden: List[int] = list(config.get("dnn_hidden_units", [256, 128]))
        cross_num = int(config.get("cross_num", 2))
        if not dnn_hidden and cross_num == 0:
            raise ValueError("dnn_hidden_units 与 cross_num 不能同时为空")

        in_dim = self._dnn_input_dim()
        self.dnn = None
        self.dnn_out_dim = 0
        if dnn_hidden:
            self.dnn = DNN(
                dnn_hidden,
                activation=config.get("dnn_activation", "relu"),
                dropout=float(config.get("dnn_dropout", 0.0)),
                use_bn=bool(config.get("dnn_use_bn", False)),
                input_dim=in_dim,
            )
            self.dnn_out_dim = dnn_hidden[-1]
        self.cross = None
        if cross_num > 0:
            self.cross = CrossNet(
                in_dim, layer_num=cross_num,
                parameterization=config.get("cross_parameterization",
                                            "vector"))
        self.final = nn.Linear(self.dnn_out_dim + in_dim * bool(self.cross),
                                1, bias=False)
        # use_bias=True 对齐原 TF 实现 PredictionLayer(task) 的默认行为
        # （global_bias，可学习标量，初始化为 0）
        self.pred = PredictionLayer(task=self.task, use_bias=True)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        dnn_in = self._dnn_input(batch)
        parts = []
        # concat 顺序对齐原 TF 实现：Concatenate()([cross_out, deep_out])
        if self.cross is not None:
            parts.append(self.cross(dnn_in))
        if self.dnn is not None:
            parts.append(self.dnn(dnn_in))
        branch_logit = self.final(torch.cat(parts, dim=1))  # (B, 1)
        logit = branch_logit + self._linear_part(batch)
        return {"logit": logit, "prob": self.pred(logit)}
