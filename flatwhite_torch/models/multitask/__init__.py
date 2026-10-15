# -*- coding: utf-8 -*-
"""多任务模型包（tl/deepcxr/models/multitask 迁移）。

    sharedbottom：共享 bottom DNN + 各任务独立 tower
    mmoe：多 expert + 每个任务独立 gate 加权
    ple：共享 expert + 任务特定 expert + CGC 分层抽取
    esmm：CTR/CVR 双 tower，pCTCVR = pCTR * pCVR 全空间建模

全部走 flatwhite_torch.models.registry.MODELS 注册，构造签名
(schema: FeatureSchema, config: dict)。多任务 loss 见
flatwhite_torch.losses.MultiTaskLoss。
"""

from ..registry import MODELS
from .base import MultiTaskModelBase
from .esmm import ESMM
from .mmoe import MMOE
from .ple import PLE
from .sharedbottom import SharedBottom

__all__ = ["MultiTaskModelBase", "ESMM", "MMOE", "PLE", "SharedBottom"]
