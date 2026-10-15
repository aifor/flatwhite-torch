# -*- coding: utf-8 -*-
"""xDeepFM 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/xdeepfm.py 语义：
    final_logit = linear_logit + dnn_logit + cin_logit

    - linear_logit：linear 特征的线性部分（基类提供）
    - dnn_logit：DNN(dnn 输入) -> Linear(1, bias=False)
    - cin_logit：CIN(fm embedding 栈) -> Linear(1, 有 bias，
      对齐原实现 exFM_logit 的 Dense(1))
    - cin_layer_size 为空时退化为 linear + dnn

配置（config dict）：
    embedding_dim、linear_features、dnn_features、fm_features、
    dnn_hidden_units、dnn_activation、dnn_dropout、dnn_use_bn、
    cin_layer_size、cin_split_half、cin_activation、task。
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import CIN, DNN, PredictionLayer
from .base import RankModelBase


@MODELS.register("xdeepfm")
class xDeepFM(RankModelBase):
    """xDeepFM：CIN 显式高阶交叉 + DNN 隐式交叉 + linear。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        dnn_hidden: List[int] = list(config.get("dnn_hidden_units", [256, 128]))
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            input_dim=self._dnn_input_dim(),
        )
        self.dnn_out = nn.Linear(dnn_hidden[-1], 1, bias=False)

        cin_layer_size = list(config.get("cin_layer_size", [64, 64]))
        self.cin = None
        self.cin_out = None
        if cin_layer_size:
            self.cin = CIN(
                field_size=len(self.fm_specs),
                layer_size=tuple(cin_layer_size),
                activation=config.get("cin_activation", "relu"),
                split_half=bool(config.get("cin_split_half", True)),
            )
            self.cin_out = nn.Linear(self.cin.output_dim, 1)  # 有 bias
        # use_bias=True 对齐原 TF 实现 PredictionLayer(task) 的默认行为
        # （global_bias，可学习标量，初始化为 0）
        self.pred = PredictionLayer(task=self.task, use_bias=True)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        logit = self._linear_part(batch) + \
            self.dnn_out(self.dnn(self._dnn_input(batch)))
        if self.cin is not None:
            logit = logit + self.cin_out(self.cin(self._embed_stack(batch)))
        return {"logit": logit, "prob": self.pred(logit)}
