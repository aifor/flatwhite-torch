# -*- coding: utf-8 -*-
"""DeepFM 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/deepfm.py 语义：
    final_logit = linear_logit + fm_logit + dnn_logit

    - linear_logit：linear 特征的线性部分（基类提供）
    - fm_logit：FM 二阶交叉项，对 fm_features 的 embedding 栈计算
    - dnn_logit：DNN(dnn 输入) -> Linear(1, bias=False)
    - 输出经 PredictionLayer 得到 prob

配置（config dict）：
    embedding_dim、linear_features、dnn_features、fm_features（可省，
    默认等于 dnn_features 中的非 dense 特征）、dnn_hidden_units、
    dnn_activation、dnn_dropout、dnn_use_bn、task。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import DNN, FM, PredictionLayer
from .base import RankModelBase


@MODELS.register("deepfm")
class DeepFM(RankModelBase):
    """DeepFM：FM 显式二阶交叉 + DNN 隐式高阶交叉。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            input_dim=self._dnn_input_dim(),
        )
        self.dnn_out = nn.Linear(dnn_hidden[-1], 1, bias=False)
        self.fm = FM()
        # use_bias=True 对齐原 TF 实现 PredictionLayer(task) 的默认行为
        # （global_bias，可学习标量，初始化为 0）
        self.pred = PredictionLayer(task=self.task, use_bias=True)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        linear_logit = self._linear_part(batch)            # (B, 1)
        fm_logit = self.fm(self._embed_stack(batch))       # (B, 1)
        dnn_logit = self.dnn_out(self.dnn(self._dnn_input(batch)))
        logit = linear_logit + fm_logit + dnn_logit
        return {"logit": logit, "prob": self.pred(logit)}
