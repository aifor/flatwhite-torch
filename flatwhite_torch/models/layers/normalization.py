# -*- coding: utf-8 -*-
"""归一化层。

原 tl/deepcxr/layers/normalization.py 主要是 LayerNorm 封装；
torch 原生 nn.LayerNorm 已足够，这里只做一层薄封装以便统一管理。
"""

from __future__ import annotations

import torch
import torch.nn as nn


class LayerNorm(nn.Module):
    """LayerNorm 薄封装（eps 默认 1e-6，对齐原实现）。"""

    def __init__(self, normalized_dim: int, eps: float = 1e-6):
        super().__init__()
        self.norm = nn.LayerNorm(normalized_dim, eps=eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.norm(x)
