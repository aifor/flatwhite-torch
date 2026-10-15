# -*- coding: utf-8 -*-
"""torchrec 后端：基于 EmbeddingBagCollection（TBE）的大规模 embedding 表。

适用场景：hash_bucket 达到百万/亿级、单机 nn.Embedding 显存放不下时。
生产环境要求：GPU + fbgemm-gpu；大规模多卡训练时配合 torchrec 的
分布式分片（EmbeddingBagCollectionSharder）使用，见 README 说明。

本机 CPU 说明：torchrec 的 TBE 依赖 fbgemm-gpu 的 split-table 算子；
fbgemm-gpu 官方 wheel 为 CUDA 构建，CPU 环境无法运行，因此本模块在
torchrec 不可用时不会被实例化（factory 会降级），此处代码按 torchrec
官方 API 编写，未在本机实测，部署到 GPU 环境后请先跑
tests/test_torchrec_embedding.py 的 torchrec 分支验证。
"""

from __future__ import annotations

from typing import Optional

import torch

from .base import BaseEmbeddingTable


def is_torchrec_available() -> bool:
    """torchrec（含 TBE 所需的 fbgemm-gpu）是否可用。"""
    try:
        import torchrec  # noqa: F401
        from torchrec.modules.embedding_modules import (  # noqa: F401
            EmbeddingBagCollection)
        return True
    except Exception:
        return False


TORCHREC_AVAILABLE = is_torchrec_available()

#: 量化配置映射：config 中的字符串 -> torchrec DataType
_QUANT_MAP = {
    "fp32": "FP32",
    "fp16": "FP16",
    "int8": "INT8",
}


class TorchRecEmbeddingBag(BaseEmbeddingTable):
    """torchrec EmbeddingBagCollection 封装的 embedding 表。

    单表对应一个 EmbeddingBagConfig，pooling 固定为 MEAN，
    与 torch 后端的 masked mean pooling 语义对齐。

    Args:
        num_buckets: 表大小（num_embeddings）。
        embedding_dim: 向量维度。
        name: 表名（torchrec EBC 的 key）。
        quant: 量化类型，fp32 / fp16 / int8。
        padding_idx: padding id，forward 时据此推导 lengths。
        device: EBC 所在设备，默认 CPU。
    """

    backend = "torchrec"

    def __init__(self, num_buckets: int, embedding_dim: int,
                 name: str = "table", quant: str = "fp32",
                 padding_idx: int = 0,
                 device: Optional[torch.device] = None):
        super().__init__(num_buckets, embedding_dim, padding_idx)
        if not TORCHREC_AVAILABLE:
            raise RuntimeError(
                "torchrec 不可用：需要安装 torchrec + fbgemm-gpu "
                "（GPU 环境），或将 embedding_backend 设为 torch / auto")
        if quant not in _QUANT_MAP:
            raise ValueError(f"不支持的量化类型: {quant}，可选 {list(_QUANT_MAP)}")
        self.table_name = name
        self.quant = quant

        from torchrec.modules.embedding_configs import (
            DataType, EmbeddingBagConfig, PoolingType)
        from torchrec.modules.embedding_modules import EmbeddingBagCollection

        ebc = EmbeddingBagCollection(
            tables=[
                EmbeddingBagConfig(
                    name=name,
                    embedding_dim=embedding_dim,
                    num_embeddings=num_buckets,
                    feature_names=[name],
                    pooling=PoolingType.MEAN,
                    data_type=DataType[_QUANT_MAP[quant]],
                )
            ],
            device=device or torch.device("cpu"),
        )
        # 与 torch 后端对齐的初始化：trunc_normal std=0.01
        with torch.no_grad():
            for _name, param in ebc.state_dict().items():
                if "weight" in _name and param.dim() == 2:
                    torch.nn.init.trunc_normal_(param, std=0.01)
        self._ebc = ebc

    def forward(self, ids: torch.Tensor,
                lengths: Optional[torch.Tensor] = None) -> torch.Tensor:
        from torchrec.sparse.jagged_tensor import KeyedJaggedTensor

        ids = ids.to(torch.long)
        if lengths is None:
            lengths = (ids != self.padding_idx).sum(dim=1)
        kjt = KeyedJaggedTensor(
            keys=[self.table_name],
            values=ids.reshape(-1),
            lengths=lengths.reshape(-1).to(torch.int64),
        )
        out = self._ebc(kjt)
        return out[self.table_name]
