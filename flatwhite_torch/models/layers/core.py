# -*- coding: utf-8 -*-
"""核心网络层。

由原 flatwhite_torch/models/layers.py 平移而来（该文件已升级为 layers/ 包，
本模块是它的新家；包 __init__ 会重新导出，保证旧 import 不变）：
    - DNN：多层全连接 + BN/Dropout/激活（激活注册表见 activation.py，
      支持 dice/pswish 等需要维度的激活）
    - SparseEmbedding：哈希 id -> embedding，变长多值做 masked mean pooling
    - PredictionLayer：binary（sigmoid）/ regression（linear）输出头

大规模稀疏 embedding：
    动态哈希 embedding 已落地：flatwhite_torch/embedding/dynamic.py 的
    DynamicEmbeddingTable（int64 key 空间 20 亿+、只存见过的 key、
    按频次裁剪、sparse 梯度；映射后端 Rust > C++ > Python 自动降级）。
    选择后端走 flatwhite_torch/embedding/factory.py：
    embedding_backend="dynamic" 显式指定；"auto" 按桶数阈值
    在 torch / torchrec 间自动选择（torchrec TBE 需 GPU，见
    docs/runbook_torchrec_gpu.md）。
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from .activation import get_activation
from ...embedding.base import BaseEmbeddingTable

# 需要显式维度的激活（可学习参数按特征维）
_DIM_ACTIVATIONS = {"dice", "pswish"}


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
        n = len(hidden_units)
        for i, units in enumerate(hidden_units):
            lin = nn.Linear(in_dim, units) if in_dim else nn.LazyLinear(units)
            layers.append(lin)
            if use_bn:
                layers.append(nn.BatchNorm1d(units) if in_dim
                              else nn.LazyBatchNorm1d())
            # 对齐原 TF DNN：最后一层的激活由 output_activation 决定
            # （output_activation=None 时与 activation 相同），而不是
            # 在 hidden activation 之上再叠加一层。
            is_last = (i == n - 1)
            act_name = (output_activation or activation) if is_last else activation
            act_dim = units if str(act_name).lower() in _DIM_ACTIVATIONS \
                else None
            layers.append(get_activation(act_name, input_dim=act_dim))
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = units
        self.net = nn.Sequential(*layers)
        # output_activation 已并入 net 最后一层；保留属性供外部读取
        self.output_activation = get_activation(output_activation or "linear")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SparseEmbedding(BaseEmbeddingTable):
    """稀疏特征 embedding：id -> 向量，变长多值做 masked mean pooling。

    torch 后端的默认实现（见 flatwhite_torch.embedding.factory，
    大表可按配置切换为 torchrec TBE 后端）。

    Args:
        num_buckets: 哈希桶大小（对应 FeatureSpec.hash_bucket）
        embedding_dim: 向量维度
        padding_idx: 0 视为 padding，不参与 pooling
    """

    backend = "torch"

    def __init__(self, num_buckets: int, embedding_dim: int,
                 padding_idx: int = 0):
        super().__init__(num_buckets, embedding_dim, padding_idx)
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
