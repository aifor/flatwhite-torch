# -*- coding: utf-8 -*-
"""losses 包导出（统一走 flatwhite_torch.registry.LOSSES 注册）。"""

from ..registry import LOSSES
from .losses import (
    MultiTaskLoss,
    binary_ce_with_logits,
    focal_loss,
    bound_bce,
    mse_loss,
    huber_loss,
    inbatch_softmax_loss,
)

LOSSES.add("binary_ce", binary_ce_with_logits)
LOSSES.add("focal", focal_loss)
LOSSES.add("bound_bce", bound_bce)
LOSSES.add("mse", mse_loss)
LOSSES.add("huber", huber_loss)
LOSSES.add("inbatch_softmax", inbatch_softmax_loss)
LOSSES.add("multitask", MultiTaskLoss)

__all__ = [
    "MultiTaskLoss",
    "binary_ce_with_logits",
    "focal_loss",
    "bound_bce",
    "mse_loss",
    "huber_loss",
    "inbatch_softmax_loss",
]
