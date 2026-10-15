# -*- coding: utf-8 -*-
"""models 包导出。

目录结构：
    base.py      统一基类 ModelBase（取数/组装/linear 公共逻辑）
    registry.py  注册机制（@MODELS.register + build_model）
    layers/      通用算子（activation/interaction/normalization/sequence/core）
    rank/        排序模型（tl/deepcxr）：wdl / deepfm / dcn / xdeepfm / ...
    recall/      召回模型（tl/deepmatch）：dssm / youtubednn / mind / ...
    multitask/   多任务（esmm / mmoe / ple / sharedbottom）

所有模型统一走 flatwhite_torch.models.registry.MODELS 注册，
构造签名均为 (schema: FeatureSchema, config: dict)。
"""

from .registry import MODELS
from . import rank  # noqa: F401 触发排序模型注册
from . import recall  # noqa: F401 触发召回模型注册
from . import multitask  # noqa: F401 触发多任务模型注册
from .rank import WideAndDeep
from .recall import DSSM

__all__ = ["MODELS", "WideAndDeep", "DSSM", "rank", "recall", "multitask"]
