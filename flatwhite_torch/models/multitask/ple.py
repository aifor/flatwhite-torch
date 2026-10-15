# -*- coding: utf-8 -*-
"""PLE 多任务模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/multitask/ple.py 语义
（Tang et al., RecSys 2020, Progressive Layered Extraction）：
    - num_levels 层 CGC（Customized Gate Control）
    - 每层：每个任务有 specific_expert_num 个任务特定 expert，
      另有 shared_expert_num 个共享 expert
    - 任务门：对（本任务特定 expert + 共享 expert）做 softmax 加权
    - 共享门（非最后一层）：对全部 expert 加权，输出给下一层的共享输入
    - 最后一层只保留任务门，然后接各任务 tower
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

from ...registry import MODELS
from ..layers import DNN, PredictionLayer
from .base import MultiTaskModelBase


class _CGCLevel(nn.Module):
    """单层 CGC。"""

    def __init__(self, num_tasks: int, in_dim: int,
                 specific_expert_num: int, shared_expert_num: int,
                 expert_units: List[int], gate_units: List[int],
                 dnn_cfg: Dict, is_last: bool = False):
        super().__init__()
        self.num_tasks = num_tasks
        self.specific_expert_num = specific_expert_num
        self.shared_expert_num = shared_expert_num
        self.is_last = is_last
        expert_dim = (expert_units or [in_dim])[-1]
        self.expert_dim = expert_dim

        # 任务特定 expert：task i 的 expert 只吃 inputs[i]
        self.specific_experts = nn.ModuleList([
            nn.ModuleList([DNN(expert_units, input_dim=in_dim, **dnn_cfg)
                           for _ in range(specific_expert_num)])
            for _ in range(num_tasks)
        ])
        # 共享 expert：吃 inputs[-1]
        self.shared_experts = nn.ModuleList(
            [DNN(expert_units, input_dim=in_dim, **dnn_cfg)
             for _ in range(shared_expert_num)])

        def _gate(gate_in_dim: int, n_experts: int):
            net = (DNN(gate_units, input_dim=gate_in_dim, **dnn_cfg)
                   if gate_units else nn.Identity())
            dim = (gate_units[-1] if gate_units else gate_in_dim)
            return net, nn.Linear(dim, n_experts, bias=False)

        self.task_gates = nn.ModuleList()
        for _ in range(num_tasks):
            net, proj = _gate(in_dim, specific_expert_num + shared_expert_num)
            self.task_gates.append(nn.ModuleList([net, proj]))
        if not is_last:
            n_all = num_tasks * specific_expert_num + shared_expert_num
            net, proj = _gate(in_dim, n_all)
            self.shared_gate = nn.ModuleList([net, proj])
        else:
            self.shared_gate = None

    def forward(self, inputs: List[torch.Tensor]) -> List[torch.Tensor]:
        # inputs: [task1, ..., taskN, shared]
        specific_outs = [[expert(inputs[i])
                          for expert in self.specific_experts[i]]
                         for i in range(self.num_tasks)]
        shared_outs = [expert(inputs[-1]) for expert in self.shared_experts]

        task_reprs = []
        for i in range(self.num_tasks):
            cur = specific_outs[i] + shared_outs          # 本任务候选 expert
            stacked = torch.stack(cur, dim=1)             # (B, E, D)
            net, proj = self.task_gates[i]
            w = F.softmax(proj(net(inputs[i])), dim=1)    # (B, E)
            task_reprs.append((stacked * w.unsqueeze(-1)).sum(dim=1))

        if self.is_last:
            return task_reprs
        all_experts = [e for outs in specific_outs for e in outs] + shared_outs
        stacked = torch.stack(all_experts, dim=1)
        net, proj = self.shared_gate
        w = F.softmax(proj(net(inputs[-1])), dim=1)
        shared_repr = (stacked * w.unsqueeze(-1)).sum(dim=1)
        return task_reprs + [shared_repr]


@MODELS.register("ple")
class PLE(MultiTaskModelBase):
    """渐进式分层抽取（Progressive Layered Extraction）。"""

    def __init__(self, schema, config: Dict):
        super().__init__(schema, config)
        num_tasks = len(self.task_names)
        num_levels = int(config.get("num_levels", 2))
        specific_expert_num = int(config.get("specific_expert_num", 1))
        shared_expert_num = int(config.get("shared_expert_num", 1))
        if num_levels < 1:
            raise ValueError("ple 的 num_levels 必须 >= 1")
        dnn_cfg = dict(
            activation=config.get("dnn_activation", "swish"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
        )
        expert_units = list(config.get("expert_dnn_hidden_units", [256]))
        gate_units = list(config.get("gate_dnn_hidden_units", []))
        in_dim = self._dnn_input_dim()
        self.levels = nn.ModuleList()
        for lv in range(num_levels):
            self.levels.append(_CGCLevel(
                num_tasks, in_dim, specific_expert_num, shared_expert_num,
                expert_units, gate_units, dnn_cfg,
                is_last=(lv == num_levels - 1)))
            in_dim = self.levels[-1].expert_dim

        tower_units = list(config.get("tower_dnn_hidden_units", [64]))
        self.towers = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        self.preds = nn.ModuleDict()
        for name, ttype in zip(self.task_names, self.task_types):
            self.towers[name] = DNN(tower_units, input_dim=in_dim, **dnn_cfg)
            tower_dim = (tower_units or [in_dim])[-1]
            self.heads[name] = nn.Linear(tower_dim, 1, bias=False)
            self.preds[name] = PredictionLayer(ttype)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        dnn_input = self._dnn_input(batch)
        # 第一层输入：[task1, ..., taskN, shared] 都是 dnn_input
        inputs = [dnn_input] * (len(self.task_names) + 1)
        for level in self.levels:
            inputs = level(inputs)
        out = {}
        for name, rep in zip(self.task_names, inputs):
            logit = self.heads[name](self.towers[name](rep))
            out[f"{name}_logit"] = logit
            out[name] = self.preds[name](logit)
        return out
