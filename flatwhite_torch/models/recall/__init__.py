# -*- coding: utf-8 -*-
"""召回模型包（tl/deepmatch 迁移）。

    dssm：双塔（user/item tower + L2 归一化），配合 inbatch_softmax 损失
    youtubednn：YouTube DNN 双塔
    mind：多兴趣胶囊 + 动态路由
    comirec：多兴趣（SA/DR 两种抽取器）
    sdm：长短期序列门控融合
    fm_recall：FM 双塔（特征 embedding 求和 + 内积）
    ncf：GMF + MLP 融合

全部走 flatwhite_torch.models.registry.MODELS 注册，构造签名
(schema: FeatureSchema, config: dict)。
"""

from ..registry import MODELS
from .base import RecallModelBase
from .comirec import ComiRec
from .dssm import DSSM
from .fm import FMRecall
from .mind import MIND
from .ncf import NCF
from .sdm import SDM
from .youtubednn import YouTubeDNN

__all__ = ["RecallModelBase", "DSSM", "YouTubeDNN", "MIND", "ComiRec", "SDM",
           "FMRecall", "NCF"]
