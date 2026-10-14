# -*- coding: utf-8 -*-
"""通用网络层。

对齐原 flatwhite tl/deepcxr/layers/core.py 与 modular/layers 的语义：
    - DNN：多层全连接 + BN/Dropout/激活
    - SparseEmbedding：哈希 id -> embedding，变长多值做 masked mean pooling
    - PredictionLayer：binary（sigmoid）/ regression（linear）输出头
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_ACTIVATIONS = {
    "relu": nn.ReLU,
    "swish": nn.SiLU,   # swish == SiLU
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "gelu": nn.GELU,
    "linear": nn.Identity,
}


def get_activation(name: str) -> nn.Module:
    cls = _ACTIVATIONS.get(str(name).lower())
    if cls is None:
        raise ValueError(f"不支持的激活函数: {name}")
    return cls()


class DNN(nn.Module):
    """多层感知机：Linear -> [BN] -> Activation -> [Dropout] 逐层堆叠。

    Args:
        input_dim: 输入维度；为 None 时用 LazyLinear（不推荐 DDP 场景）。
    """

    def __init__(self, hidden_units: List[int], activation: str = "relu",
                 dropout: float = 0.0, use_bn: bool = False,
                 output_activation: Optional[str] = None,
                 input_dim: Optional[int] = None):
        super().__init__()
        layers = []
        in_dim = input_dim
        for units in hidden_units:
            lin = nn.Linear(in_dim, units) if in_dim else nn.LazyLinear(units)
            layers.append(lin)
            if use_bn:
                layers.append(nn.BatchNorm1d(units) if in_dim
                              else nn.LazyBatchNorm1d())
            layers.append(get_activation(activation))
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = units
        self.net = nn.Sequential(*layers)
        self.output_activation = get_activation(output_activation or "linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.output_activation(self.net(x))


class SparseEmbedding(nn.Module):
    """稀疏特征 embedding：id -> 向量，变长多值做 masked mean pooling。

    Args:
        num_buckets: 哈希桶大小（对应 FeatureSpec.hash_bucket）
        embedding_dim: 向量维度
        padding_idx: 0 视为 padding，不参与 pooling
    """

    def __init__(self, num_buckets: int, embedding_dim: int,
                 padding_idx: int = 0):
        super().__init__()
        self.emb = nn.Embedding(num_buckets, embedding_dim,
                                padding_idx=padding_idx)
        nn.init.trunc_normal_(self.emb.weight, std=0.01)

    def forward(self, ids: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        vec = self.emb(ids)                      # (B, L, D)
        mask = (ids != self.emb.padding_idx).float().unsqueeze(-1)
        summed = (vec * mask).sum(dim=1)         # (B, D)
        denom = mask.sum(dim=1).clamp(min=1.0)   # (B, 1)
        return summed / denom


class PredictionLayer(nn.Module):
    """输出头：binary -> sigmoid 概率；regression -> 原始值。"""

    def __init__(self, task: str = "binary", use_bias: bool = True):
        super().__init__()
        if task not in ("binary", "regression"):
            raise ValueError(f"不支持的 task: {task}")
        self.task = task
        self.use_bias = use_bias
        self.bias = nn.Parameter(torch.zeros(1)) if use_bias else None

    def forward(self, logit: torch.Tensor) -> torch.Tensor:
        if self.use_bias:
            logit = logit + self.bias
        if self.task == "binary":
            return torch.sigmoid(logit)
        return logit


def l2_normalize(x: torch.Tensor, eps: float = 1e-12) -> torch.Tensor:
    """L2 归一化（对齐原 flatwhite tl/deepmatch/utils.py 的 l2_normalize）。"""
    return F.normalize(x, p=2, dim=-1, eps=eps)
