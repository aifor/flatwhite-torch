# -*- coding: utf-8 -*-
"""embedding 后端工厂：按配置在 torch / torchrec 之间选择。

配置项（模型 config dict）：
    embedding_backend: torch | torchrec | dynamic | auto（默认 auto）
    torchrec_min_buckets: auto 模式下切到 torchrec 的桶数阈值（默认 1000000）
    torchrec_fallback: torchrec 不可用时是否降级为 torch（默认 True；
        设为 False 则直接报错，避免静默用了错误的后端）
    torchrec_quant: torchrec 量化类型 fp32 / fp16 / int8（默认 fp32）
    torchrec_device: torchrec EBC 设备，如 "cpu" / "cuda"（默认 cpu）
    dynamic_init_capacity: dynamic 后端初始容量（默认 1024），满时翻倍扩容
    dynamic_init_std: dynamic 后端新行初始化 trunc_normal 的 std（默认 0.01）
    dynamic_backend: dynamic 后端映射实现 auto（默认，优先级 rust > cpp > python）/ rust / cpp / python

默认行为（auto + 小表）与原来完全一致：走 nn.Embedding，
旧测试、旧权重全部不受影响。dynamic 需显式指定 backend='dynamic'，
auto 模式不自动选择 dynamic。
"""

from __future__ import annotations

import logging
from typing import Dict, Optional

import torch

from .base import BaseEmbeddingTable
from .torchrec_backend import TORCHREC_AVAILABLE, TorchRecEmbeddingBag

log = logging.getLogger("flatwhite-embedding")


def build_embedding_table(num_buckets: int, embedding_dim: int,
                          config: Optional[Dict] = None,
                          name: str = "table",
                          padding_idx: int = 0) -> BaseEmbeddingTable:
    """构建 embedding 表，后端按配置自动选择。

    Returns:
        BaseEmbeddingTable 子类实例；torch 后端即原 SparseEmbedding。
    """
    # 延迟导入，避免 embedding 包与 models.layers 的循环依赖
    from ..models.layers.core import SparseEmbedding

    cfg = config or {}
    backend = str(cfg.get("embedding_backend", "auto")).lower()
    threshold = int(cfg.get("torchrec_min_buckets", 1_000_000))
    fallback = bool(cfg.get("torchrec_fallback", True))

    if backend == "torch":
        return SparseEmbedding(num_buckets, embedding_dim, padding_idx)

    if backend == "torchrec":
        if TORCHREC_AVAILABLE:
            return _build_torchrec(num_buckets, embedding_dim, name,
                                   cfg, padding_idx)
        msg = (f"embedding 表 {name!r} 指定 backend='torchrec'，"
               f"但 torchrec 不可用（需 GPU + torchrec + fbgemm-gpu）")
        if fallback:
            log.warning("%s，降级为 torch 后端", msg)
            return SparseEmbedding(num_buckets, embedding_dim, padding_idx)
        raise RuntimeError(msg + "；或设置 torchrec_fallback=true 允许降级")

    if backend == "dynamic":
        from .dynamic import DynamicEmbeddingTable
        return DynamicEmbeddingTable(
            num_buckets, embedding_dim, padding_idx=padding_idx,
            config=cfg, name=name)

    if backend != "auto":
        raise ValueError(
            f"不支持的 embedding_backend: {backend}，"
            "可选 torch/torchrec/dynamic/auto")

    # auto：大表 + torchrec 可用 -> torchrec；否则 torch（默认行为不变）
    if num_buckets >= threshold and TORCHREC_AVAILABLE:
        log.info("embedding 表 %r 桶数 %d >= 阈值 %d，使用 torchrec 后端",
                 name, num_buckets, threshold)
        return _build_torchrec(num_buckets, embedding_dim, name,
                               cfg, padding_idx)
    return SparseEmbedding(num_buckets, embedding_dim, padding_idx)


def _build_torchrec(num_buckets: int, embedding_dim: int, name: str,
                    cfg: Dict, padding_idx: int) -> TorchRecEmbeddingBag:
    quant = str(cfg.get("torchrec_quant", "fp32")).lower()
    device_str = cfg.get("torchrec_device", "cpu")
    device = torch.device(device_str)
    return TorchRecEmbeddingBag(
        num_buckets, embedding_dim, name=name, quant=quant,
        padding_idx=padding_idx, device=device)
