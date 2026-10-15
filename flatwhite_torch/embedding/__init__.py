# -*- coding: utf-8 -*-
"""embedding 后端包：大规模稀疏 embedding 的统一入口。

    from flatwhite_torch.embedding import build_embedding_table

    table = build_embedding_table(hash_bucket, dim, config, name="f1")
    vec = table(ids, lengths)   # (B, D)

后端选择见 factory.build_embedding_table。
"""

from .base import BaseEmbeddingTable
from .dynamic import DynamicEmbeddingTable
from .factory import build_embedding_table
from .torchrec_backend import TORCHREC_AVAILABLE, TorchRecEmbeddingBag

__all__ = [
    "BaseEmbeddingTable",
    "DynamicEmbeddingTable",
    "build_embedding_table",
    "TORCHREC_AVAILABLE",
    "TorchRecEmbeddingBag",
]
