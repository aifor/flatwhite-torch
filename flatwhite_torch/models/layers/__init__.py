# -*- coding: utf-8 -*-
"""通用网络层包。

由原 flatwhite_torch/models/layers.py 升级而来（单文件 -> 包），
__init__ 重新导出旧名字，保证 `from .layers import DNN` 等旧 import 不变。
新增：activation（Dice/PSwish/HSwish/Mish/Gelu2）、interaction
（FM/CrossNet/CIN）、normalization、sequence（DIN attention 池化）。
"""

from .activation import Dice, PSwish, get_activation, gelu2, h_swish, mish
from .core import DNN, PredictionLayer, SparseEmbedding, l2_normalize
from .interaction import (AFMLayer, CIN, FM, BiInteractionPooling, BilinearInteraction,
                          CrossNet, InnerProductLayer, InteractingLayer,
                          OuterProductLayer, SENETLayer)
from .normalization import LayerNorm
from .sequence import (ActivationUnit, AUGRU, AUGRUCell, AuxiliaryNet,
                       CapsuleLayer, DynamicMultiRNN, FGCNNLayer,
                       LabelAwareAttention, QueryAttentionPooling,
                       SelfMultiHeadAttention, SinusoidalPositionEncoding,
                       TransformerBlock, UserAttention, adaptive_interest_num,
                       attention_pooling, mask_user_embedding, squash)

__all__ = [
    # activation
    "Dice", "PSwish", "get_activation", "gelu2", "h_swish", "mish",
    # core
    "DNN", "PredictionLayer", "SparseEmbedding", "l2_normalize",
    # interaction
    "CIN", "FM", "CrossNet", "BiInteractionPooling", "BilinearInteraction",
    "InnerProductLayer", "InteractingLayer", "OuterProductLayer", "SENETLayer",
    "AFMLayer",
    # normalization
    "LayerNorm",
    # sequence
    "ActivationUnit", "attention_pooling", "AUGRUCell", "AUGRU",
    "AuxiliaryNet",
    "TransformerBlock", "FGCNNLayer", "CapsuleLayer", "LabelAwareAttention",
    "QueryAttentionPooling", "SelfMultiHeadAttention",
    "SinusoidalPositionEncoding", "DynamicMultiRNN", "UserAttention",
    "adaptive_interest_num", "mask_user_embedding", "squash",
]
