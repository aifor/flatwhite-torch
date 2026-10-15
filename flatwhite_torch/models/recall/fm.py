# -*- coding: utf-8 -*-
"""FM 召回模型（torch 版）。

移植原 flatwhite tl/deepmatch/models/fm.py 语义：
    - user 侧：各稀疏特征 embedding 求和 -> L2 归一化
    - item 侧：item embedding -> L2 归一化
    - 打分：内积 / temperature
    - loss_type="logistic"：sigmoid 二分类；
      loss_type="softmax"：batch 内 softmax（InfoNCE，见 losses）

简化说明：原实现支持多个 item 特征列；torch 版对齐
RecallModelBase 约定，item 侧用单个 item_feature（默认 "item_id"）。
"""

from __future__ import annotations

from typing import Dict

import torch

from ...registry import MODELS
from ..layers import PredictionLayer, l2_normalize
from .base import RecallModelBase


@MODELS.register("fm_recall")
class FMRecall(RecallModelBase):
    """FM 双塔召回：特征 embedding 求和 + 内积打分。"""

    def __init__(self, schema, config: Dict):
        super().__init__(schema, config)
        self.pred = PredictionLayer(task="binary", use_bias=False)

    def encode_user(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """user 向量：各稀疏特征向量求和后 L2 归一化。"""
        vecs = [self._sparse_vec(n, batch) for n in self.user_feature_names]
        if not vecs:
            raise ValueError("fm_recall 需要至少一个 user_features")
        summed = torch.stack(vecs, dim=0).sum(dim=0)
        return l2_normalize(summed)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        user_vec = self.encode_user(batch)   # (B, D)
        item_vec = self.encode_item(batch)   # (B, D)
        item_vec = l2_normalize(item_vec)
        score = (user_vec * item_vec).sum(dim=-1, keepdim=True) \
            / self.temperature               # (B, 1)
        out = {"user_vec": user_vec, "item_vec": item_vec,
               "score": score}
        if self.loss_type == "logistic":
            out["prob"] = self.pred(score)
        elif self.loss_type != "softmax":
            raise ValueError(f"不支持的 loss_type: {self.loss_type}")
        return out
