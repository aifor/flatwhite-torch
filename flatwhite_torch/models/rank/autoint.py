# -*- coding: utf-8 -*-
"""AutoInt 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/autoint.py 语义：
    final_logit = linear_logit + proj(concat(att_out_flat, dnn_out))

    - linear_logit：基类提供
    - att：att_layer_num 层 InteractingLayer（多头自注意力 + 残差 + ReLU）
    - dnn：DNN(dnn 输入)；att_layer_num=0 时只有 deep，dnn 为空时只有 interacting
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ..registry import MODELS
from ..layers import DNN, InteractingLayer, PredictionLayer
from .base import RankModelBase


@MODELS.register("autoint")
class AutoInt(RankModelBase):
    """AutoInt：自注意力显式特征交互 + DNN。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        self.att_layer_num = int(config.get("att_layer_num", 2))
        att_dim = int(config.get("att_embedding_size", 8))
        att_heads = int(config.get("att_head_num", 2))
        att_res = bool(config.get("att_res", True))
        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))

        if not dnn_hidden and self.att_layer_num <= 0:
            raise ValueError("dnn_hidden_units 与 att_layer_num 不能同时为空")

        self.interact = nn.Sequential(*[
            InteractingLayer(att_dim, att_heads, att_res)
            for _ in range(self.att_layer_num)
        ]) if self.att_layer_num > 0 else None
        self.att_out_dim = (att_dim * att_heads *
                            len(self.fm_specs)) if self.att_layer_num else 0

        self.dnn = None
        if dnn_hidden:
            self.dnn = DNN(
                dnn_hidden,
                activation=config.get("dnn_activation", "relu"),
                dropout=float(config.get("dnn_dropout", 0.0)),
                use_bn=bool(config.get("dnn_use_bn", False)),
                input_dim=self._dnn_input_dim(),
            )
        final_in = self.att_out_dim + (dnn_hidden[-1] if dnn_hidden else 0)
        self.final = nn.Linear(final_in, 1, bias=False)
        # use_bias=True 对齐原 TF 实现 PredictionLayer(task) 的默认行为
        self.pred = PredictionLayer(task=self.task, use_bias=True)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        linear_logit = self._linear_part(batch)                 # (B, 1)
        parts = []
        if self.interact is not None:
            att_out = self.interact(self._embed_stack(batch))   # (B, F, D')
            parts.append(att_out.flatten(start_dim=1))
        if self.dnn is not None:
            parts.append(self.dnn(self._dnn_input(batch)))
        logit = self.final(torch.cat(parts, dim=1)) + linear_logit
        return {"logit": logit, "prob": self.pred(logit)}
