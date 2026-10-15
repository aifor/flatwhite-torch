# -*- coding: utf-8 -*-
"""MMOE 多任务模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/multitask/mmoe.py 语义
（Ma et al., KDD 2018）：
    - num_experts 个 expert DNN，输入都是 dnn_input
    - 每个任务有一个独立的 gate（可选 gate DNN + softmax），
      对 expert 输出做加权融合
    - 每个任务有独立的 tower DNN + 输出头
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...registry import MODELS
from ..layers import DNN, PredictionLayer
from .base import MultiTaskModelBase


@MODELS.register("mmoe")
class MMOE(MultiTaskModelBase):
    """多门控混合专家（Multi-gate Mixture-of-Experts）。"""

    def __init__(self, schema, config: Dict):
        super().__init__(schema, config)
        num_experts = int(config.get("num_experts", 3))
        if num_experts < 2:
            raise ValueError("mmoe 的 num_experts 必须 > 1")
        self.num_experts = num_experts
        dnn_input_dim = self._dnn_input_dim()
        dnn_cfg = dict(
            activation=config.get("dnn_activation", "swish"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
        )
        expert_units = list(config.get("expert_dnn_hidden_units", [256, 128]))
        self.experts = nn.ModuleList(
            [DNN(expert_units, input_dim=dnn_input_dim, **dnn_cfg)
             for _ in range(num_experts)])
        expert_dim = (expert_units or [dnn_input_dim])[-1]
        self.expert_dim = expert_dim

        gate_units = list(config.get("gate_dnn_hidden_units", []))
        self.gate_nets = nn.ModuleDict()
        self.gate_softmax = nn.ModuleDict()
        for name in self.task_names:
            if gate_units:
                self.gate_nets[name] = DNN(gate_units,
                                           input_dim=dnn_input_dim, **dnn_cfg)
                gate_dim = gate_units[-1]
            else:
                self.gate_nets[name] = nn.Identity()
                gate_dim = dnn_input_dim
            self.gate_softmax[name] = nn.Linear(gate_dim, num_experts,
                                                bias=False)

        tower_units = list(config.get("tower_dnn_hidden_units", [64]))
        self.towers = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        self.preds = nn.ModuleDict()
        for name, ttype in zip(self.task_names, self.task_types):
            self.towers[name] = DNN(tower_units, input_dim=expert_dim,
                                    **dnn_cfg)
            tower_dim = (tower_units or [expert_dim])[-1]
            self.heads[name] = nn.Linear(tower_dim, 1, bias=False)
            self.preds[name] = PredictionLayer(ttype)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        dnn_input = self._dnn_input(batch)
        # (B, E, D)
        expert_outs = torch.stack([e(dnn_input) for e in self.experts], dim=1)
        out = {}
        for name in self.task_names:
            gate = self.gate_nets[name](dnn_input)          # (B, G)
            w = F.softmax(self.gate_softmax[name](gate), dim=1)  # (B, E)
            fused = (expert_outs * w.unsqueeze(-1)).sum(dim=1)  # (B, D)
            tower_out = self.towers[name](fused)
            logit = self.heads[name](tower_out)
            out[f"{name}_logit"] = logit
            out[name] = self.preds[name](logit)
        return out
