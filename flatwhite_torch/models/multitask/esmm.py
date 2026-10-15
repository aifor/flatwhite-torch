# -*- coding: utf-8 -*-
"""ESMM 多任务模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/multitask/esmm.py 语义
（Ma et al., SIGIR 2018, Entire Space Multi-Task Model）：
    - 两个 tower：CTR tower 和 CVR tower，共享 dnn_input
    - pCTR = sigmoid(ctr_logit)，pCVR = sigmoid(cvr_logit)
    - pCTCVR = pCTR * pCVR（全空间建模，消除样本选择偏差）
    - 训练监督：ctr_label 监督 pCTR，ctcvr_label 监督 pCTCVR；
      CVR tower 只通过 CTCVR 乘积间接学到（这正是 ESMM 的核心 trick）

要求：恰好 2 个任务，且都是 binary。
默认任务名 ("ctr", "ctcvr")，默认标签列 ("ctr_label", "ctcvr_label")。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...registry import MODELS
from ..layers import DNN
from .base import MultiTaskModelBase


@MODELS.register("esmm")
class ESMM(MultiTaskModelBase):
    """全空间多任务模型（点击率 × 转化率联合建模）。"""

    def __init__(self, schema, config: Dict):
        # 默认任务名/标签列与原实现一致
        config = dict(config)
        config.setdefault("task_names", ["ctr", "ctcvr"])
        config.setdefault("task_label_names", ["ctr_label", "ctcvr_label"])
        super().__init__(schema, config)
        if len(self.task_names) != 2:
            raise ValueError("esmm 要求恰好 2 个任务")
        for t in self.task_types:
            if t != "binary":
                raise ValueError(f"esmm 只支持 binary 任务，{t} 非法")
        dnn_input_dim = self._dnn_input_dim()
        dnn_cfg = dict(
            activation=config.get("dnn_activation", "swish"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
        )
        tower_units = list(config.get("tower_dnn_hidden_units",
                                      [256, 128, 64]))
        self.towers = nn.ModuleDict()
        self.heads = nn.ModuleDict()
        for name in self.task_names:
            self.towers[name] = DNN(tower_units, input_dim=dnn_input_dim,
                                    **dnn_cfg)
            tower_dim = (tower_units or [dnn_input_dim])[-1]
            self.heads[name] = nn.Linear(tower_dim, 1, bias=False)
        # 注意：输出概率直接用 sigmoid（与原实现一致），不经过 PredictionLayer

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        dnn_input = self._dnn_input(batch)
        ctr_name, cvr_name = self.task_names[0], self.task_names[1]
        ctr_logit = self.heads[ctr_name](self.towers[ctr_name](dnn_input))
        cvr_logit = self.heads[cvr_name](self.towers[cvr_name](dnn_input))
        p_ctr = torch.sigmoid(ctr_logit)
        p_cvr = torch.sigmoid(cvr_logit)
        # 全空间 CTCVR：注意这里输出的是概率（两个 sigmoid 的乘积），
        # loss 侧用 binary_cross_entropy 而不是 with_logits（见 MultiTaskLoss
        # 的 prob_tasks 参数）。
        p_ctcvr = p_ctr * p_cvr
        return {
            f"{ctr_name}_logit": ctr_logit,
            ctr_name: p_ctr,
            f"{cvr_name}_logit": cvr_logit,
            cvr_name: p_ctcvr,  # 第二个任务输出即 CTCVR
            "cvr_prob": p_cvr,  # 诊断用：隐式学到的 CVR
        }
