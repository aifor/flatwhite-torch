# -*- coding: utf-8 -*-
"""序列建模组件（DIN 类 attention 池化）。

注意：原 tl/deepcxr/contrib/rnn.py 是 TF 的 RNN 封装，torch 原生
nn.GRU/nn.LSTM/nn.Transformer 已覆盖，不搬。序列模型（DIN/DIEN/BST）
真正依赖的是"目标 attention 池化"，这里只实现这一块。

    - ActivationUnit：DIN 的 attention 打分网络，
      输入 concat(query, key, query-key, query*key) -> MLP -> sigmoid
    - attention_pooling：对行为序列做加权池化，支持 padding mask
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from .activation import get_activation


class ActivationUnit(nn.Module):
    """DIN attention 打分：a(e_j, v_a) = sigmoid(MLP([v_a, e_j, v_a-e_j, v_a*e_j]))。

    Args:
        embedding_dim: 序列向量维度 D
        hidden_units: 打分 MLP 的隐层
        activation: 隐层激活（默认 dice，对齐 DIN 原论文）
    """

    def __init__(self, embedding_dim: int,
                 hidden_units: List[int] = (64, 32),
                 activation: str = "dice", dropout: float = 0.0):
        super().__init__()
        layers = []
        in_dim = embedding_dim * 4
        for units in hidden_units:
            layers.append(nn.Linear(in_dim, units))
            act_dim = units if str(activation).lower() in ("dice", "pswish") \
                else None
            layers.append(get_activation(activation, input_dim=act_dim))
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = units
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, query: torch.Tensor,
                keys: torch.Tensor) -> torch.Tensor:
        """query: (B, 1, D) 目标向量；keys: (B, T, D) 行为序列。

        返回 (B, T, 1) 的 attention 打分（sigmoid 后）。
        """
        q = query.expand_as(keys)                    # (B, T, D)
        x = torch.cat([q, keys, q - keys, q * keys], dim=-1)
        return torch.sigmoid(self.mlp(x))            # (B, T, 1)


def attention_pooling(query: torch.Tensor, keys: torch.Tensor,
                      mask: Optional[torch.Tensor] = None,
                      att_unit: Optional[ActivationUnit] = None
                      ) -> torch.Tensor:
    """对行为序列做目标 attention 加权池化。

    Args:
        query: (B, D) 目标 item 向量
        keys: (B, T, D) 行为序列向量
        mask: (B, T) 有效位置为 1 的 mask；None 表示全有效
        att_unit: 复用外部 ActivationUnit；None 则内部新建（需 embedding_dim）
    返回 (B, D) 的池化向量。
    """
    if att_unit is None:
        att_unit = ActivationUnit(keys.shape[-1])
    scores = att_unit(query.unsqueeze(1), keys)      # (B, T, 1)
    if mask is not None:
        scores = scores.masked_fill(mask.unsqueeze(-1) < 0.5, -1e9)
    weights = torch.softmax(scores, dim=1)          # (B, T, 1)
    return (weights * keys).sum(dim=1)              # (B, D)
