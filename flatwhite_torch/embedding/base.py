# -*- coding: utf-8 -*-
"""稀疏 embedding 表的统一接口。

所有 embedding 后端（nn.Embedding / torchrec TBE）都实现本接口，
上层模型只依赖接口，不依赖具体后端：

    table = build_embedding_table(num_buckets, dim, config, name="f1")
    vec = table(ids, lengths)          # (B, D)，变长多值做 masked mean pooling

语义约定（与原 SparseEmbedding 一致）：
    - padding_idx（默认 0）视为 padding，不参与 pooling；
    - lengths 为 None 时按 padding mask 自动推导；
    - 全 padding 的样本输出全零向量（不出现 NaN）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Optional

import torch
import torch.nn as nn


class BaseEmbeddingTable(nn.Module, ABC):
    """embedding 表抽象基类。"""

    #: 后端标识：torch / torchrec
    backend: str = "base"

    def __init__(self, num_buckets: int, embedding_dim: int,
                 padding_idx: int = 0):
        super().__init__()
        self.num_buckets = int(num_buckets)
        self.embedding_dim = int(embedding_dim)
        self.padding_idx = int(padding_idx)

    @abstractmethod
    def forward(self, ids: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        """查表 + mean pooling。

        Args:
            ids: (B, L) 整数 id，padding 位为 padding_idx。
            lengths: (B,) 每样本有效长度；None 时按 mask 推导。

        Returns:
            (B, embedding_dim) 池化后的向量。
        """
