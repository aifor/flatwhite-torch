# -*- coding: utf-8 -*-
"""AFM 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/afm.py 语义：
    final_logit = linear_logit + afm_logit

    - afm_logit：AFMLayer 对 fm 特征栈的 pairwise 交互做注意力加权
    - use_attention=False 时退化为标准 FM（与原实现一致）
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ..registry import MODELS
from ..layers import AFMLayer, FM, PredictionLayer
from .base import RankModelBase


@MODELS.register("afm")
class AFM(RankModelBase):
    """AFM：注意力加权 FM 二阶交互 + linear。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        self.use_attention = bool(config.get("use_attention", True))
        if len(self.fm_specs) < 2:
            raise ValueError("AFM 需要至少 2 个 fm 特征")
        if self.use_attention:
            self.afm = AFMLayer(
                attention_factor=int(config.get("attention_factor", 8)),
                dropout=float(config.get("afm_dropout", 0.0)),
            )
        else:
            self.fm = FM()
        # use_bias=True 对齐原 TF 实现 PredictionLayer(task) 的默认行为
        self.pred = PredictionLayer(task=self.task, use_bias=True)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        linear_logit = self._linear_part(batch)                 # (B, 1)
        stack = self._embed_stack(batch)                        # (B, F, D)
        fm_logit = self.afm(stack) if self.use_attention else self.fm(stack)
        logit = linear_logit + fm_logit
        return {"logit": logit, "prob": self.pred(logit)}
