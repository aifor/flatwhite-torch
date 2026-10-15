# -*- coding: utf-8 -*-
"""SharedBottom 多任务模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/multitask/sharedbottom.py 语义：
    - 所有任务共享一个 bottom DNN
    - 每个任务有独立的 tower DNN + 输出头
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...registry import MODELS
from ..layers import DNN, PredictionLayer
from .base import MultiTaskModelBase


@MODELS.register("sharedbottom")
class SharedBottom(MultiTaskModelBase):
    """共享 bottom + 多 tower 的多任务模型。"""

    def __init__(self, schema, config: Dict):
        super().__init__(schema, config)
        dnn_input_dim = self._dnn_input_dim()
        dnn_cfg = dict(
            activation=config.get("dnn_activation", "swish"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
        )
        self.bottom = DNN(list(config.get("bottom_dnn_hidden_units",
                                          [256, 128])),
                          input_dim=dnn_input_dim, **dnn_cfg)
        bottom_dim = (list(config.get("bottom_dnn_hidden_units",
                                      [256, 128])) or [dnn_input_dim])[-1]
        tower_units = list(config.get("tower_dnn_hidden_units", [64]))
        self.towers = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        self.preds = nn.ModuleDict()
        for name, ttype in zip(self.task_names, self.task_types):
            self.towers[name] = DNN(tower_units, input_dim=bottom_dim,
                                    **dnn_cfg)
            tower_dim = (tower_units or [bottom_dim])[-1]
            self.heads[name] = nn.Linear(tower_dim, 1, bias=False)
            self.preds[name] = PredictionLayer(ttype)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        shared = self.bottom(self._dnn_input(batch))
        out = {}
        for name in self.task_names:
            tower_out = self.towers[name](shared)
            logit = self.heads[name](tower_out)
            out[f"{name}_logit"] = logit
            out[name] = self.preds[name](logit)
        return out
