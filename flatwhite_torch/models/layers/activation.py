# -*- coding: utf-8 -*-
"""激活函数。

移植原 flatwhite tl/deepcxr/layers/activation.py 语义：
    - Dice：DIN 的数据自适应激活。原实现 = BatchNormalization(axis=-1,
      center=False, scale=False) + sigmoid 门控 + 可学习 alpha；
      torch 版对 2D 输入用 BatchNorm1d(affine=False) 等价实现。
    - PSwish：x * sigmoid(beta * x)，beta 可学习，初始化为 1。
    - HSwish：x * relu6(x + 3) / 6，无参数。
    - Mish：x * tanh(softplus(x))，无参数。
    - Gelu2：tanh 近似的 GELU（原实现公式），无参数。
torch 原生已有的（relu/swish/tanh/sigmoid/gelu）直接映射，不重复造轮子。
"""

from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


class Dice(nn.Module):
    """Dice 激活：alpha * (1 - sigmoid(BN(x))) * x + sigmoid(BN(x)) * x。

    对齐原 TF 实现：BN 不学 center/scale，alpha 初始化为 0。
    仅支持 2D 输入 (B, D)，BN 在特征维上做。
    """

    def __init__(self, input_dim: int, epsilon: float = 1e-9):
        super().__init__()
        self.bn = nn.BatchNorm1d(input_dim, affine=False, eps=epsilon)
        self.alphas = nn.Parameter(torch.zeros(input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(f"Dice 仅支持 2D 输入，实际: {tuple(x.shape)}")
        x_norm = self.bn(x)
        x_p = torch.sigmoid(x_norm)
        return self.alphas * (1.0 - x_p) * x + x_p * x


class PSwish(nn.Module):
    """PSwish：x * sigmoid(beta * x)，beta 为可学习参数（初始化 1）。"""

    def __init__(self, input_dim: int):
        super().__init__()
        self.beta = nn.Parameter(torch.ones(input_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * torch.sigmoid(self.beta * x)


def h_swish(x: torch.Tensor) -> torch.Tensor:
    """HSwish：x * relu6(x + 3) / 6。"""
    return x * F.relu6(x + 3.0) / 6.0


def mish(x: torch.Tensor) -> torch.Tensor:
    """Mish：x * tanh(softplus(x))。"""
    return x * torch.tanh(F.softplus(x))


def gelu2(x: torch.Tensor) -> torch.Tensor:
    """Gelu2：tanh 近似的 GELU（对齐原 TF 实现的公式）。"""
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608 * (x + 0.044715 * x ** 3)))


class _HSwish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return h_swish(x)


class _Mish(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return mish(x)


class _Gelu2(nn.Module):
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return gelu2(x)


_STATELESS = {
    "relu": nn.ReLU,
    "swish": nn.SiLU,
    "silu": nn.SiLU,
    "tanh": nn.Tanh,
    "sigmoid": nn.Sigmoid,
    "gelu": nn.GELU,
    "hswish": _HSwish,
    "h_swish": _HSwish,
    "mish": _Mish,
    "gelu2": _Gelu2,
    "linear": nn.Identity,
}


def get_activation(name: str,
                   input_dim: Optional[int] = None) -> nn.Module:
    """按名字取激活层。

    Args:
        name: relu/swish/tanh/sigmoid/gelu/linear/hswish/mish/gelu2/
              dice/pswish。
        input_dim: dice/pswish 需要（可学习参数的维度），其余忽略。
    """
    key = str(name).lower()
    if key == "dice":
        if input_dim is None:
            raise ValueError("dice 激活需要传入 input_dim")
        return Dice(input_dim)
    if key == "pswish":
        if input_dim is None:
            raise ValueError("pswish 激活需要传入 input_dim")
        return PSwish(input_dim)
    cls = _STATELESS.get(key)
    if cls is None:
        raise ValueError(f"不支持的激活函数: {name}")
    return cls()
