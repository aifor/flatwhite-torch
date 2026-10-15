# -*- coding: utf-8 -*-
"""models 包导出。

子包规划（tl 迁移）：
    rank/      排序模型（tl/deepcxr）：deepfm / dcn / xdeepfm / autoint / ... 
    recall/    召回模型（tl/deepmatch）：dssm（已迁，见 dssm.py）/ youtubednn / mind / ...
    multitask/ 多任务（esmm / mmoe / ple / sharedbottom）
所有模型统一走 flatwhite_torch.registry.MODELS 注册。
"""

from ..registry import MODELS
from .wdl import WideAndDeep
from .dssm import DSSM
from . import rank  # noqa: F401 触发排序模型注册
from . import recall  # noqa: F401 触发召回模型注册
from . import multitask  # noqa: F401 触发多任务模型注册

MODELS.add("wdl", WideAndDeep)
MODELS.add("dssm", DSSM)

__all__ = ["WideAndDeep", "DSSM"]
