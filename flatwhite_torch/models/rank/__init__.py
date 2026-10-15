# -*- coding: utf-8 -*-
"""排序模型（tl/deepcxr 迁移目标）。

迁移批次（按业界常用度）：
    第一批：deepfm / dcn / xdeepfm（特征交互经典三件套）✅ 已迁移
    第二批：autoint / fibinet / nfm / pnn / afm / difm ✅ 已迁移
    第三批：序列类 din / dien / bst / dsin / fgcnn ✅ 已迁移

每个模型：实现 models/rank/<name>.py（构造签名为 (schema, config)），
然后用 @MODELS.register("<name>") 注册进来。
通用组件（activation / interaction / normalization / sequence）
从 tl 两套 layers 提炼，放在 models/layers/ 供各模型拼装。
"""

from .afm import AFM
from .autoint import AutoInt
from .base import RankModelBase
from .bst import BST
from .dcn import DCN
from .deepfm import DeepFM
from .dien import DIEN
from .difm import DIFM
from .din import DIN
from .dsin import DSIN
from .fgcnn import FGCNN
from .fibinet import FiBiNET
from .nfm import NFM
from .pnn import PNN
from .wdl import WideAndDeep
from .xdeepfm import xDeepFM

__all__ = [
    "RankModelBase",
    "AFM", "AutoInt", "DCN", "DeepFM", "DIFM", "FiBiNET", "NFM", "PNN",
    "WideAndDeep", "xDeepFM",
    "BST", "DIEN", "DIN", "DSIN", "FGCNN",
]
