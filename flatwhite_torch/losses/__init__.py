# -*- coding: utf-8 -*-
"""losses 包导出（统一走 flatwhite_torch.models.registry.LOSSES 注册）。"""

from ..models.registry import LOSSES
from .losses import (
    MultiTaskLoss,
    bce_with_aux,
    binary_ce_with_logits,
    dien_aux_loss,
    focal_loss,
    bound_bce,
    mse_loss,
    huber_loss,
    inbatch_softmax_loss,
)

LOSSES.add("binary_ce", binary_ce_with_logits)
LOSSES.add("bce", binary_ce_with_logits)  # 别名：configs/*.yaml 里写的 loss: bce
LOSSES.add("bce_with_aux", bce_with_aux)
LOSSES.add("focal", focal_loss)
LOSSES.add("bound_bce", bound_bce)
LOSSES.add("mse", mse_loss)
LOSSES.add("huber", huber_loss)
LOSSES.add("inbatch_softmax", inbatch_softmax_loss)
LOSSES.add("multitask", MultiTaskLoss)

__all__ = [
    "MultiTaskLoss",
    "bce_with_aux",
    "binary_ce_with_logits",
    "dien_aux_loss",
    "focal_loss",
    "bound_bce",
    "mse_loss",
    "huber_loss",
    "inbatch_softmax_loss",
]
