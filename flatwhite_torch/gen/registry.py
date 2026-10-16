# -*- coding: utf-8 -*-
"""gen 独立注册表 GEN_MODELS。

为什么不用 models.MODELS：MODELS 约定构造签名为 (schema: FeatureSchema, config: dict)
（打分-排序范式）；生成式模型的构造签名完全不同（如 GenerativeRetrieval(vocab_size, ...)，
RQVAE(input_dim, ...)），硬塞会破坏约定。机制复用同一套 Registry 类。
"""

from __future__ import annotations

from typing import Dict

from ..models.registry import Registry, build_loss, build_optimizer

GEN_MODELS = Registry("gen_model")

__all__ = ["GEN_MODELS", "build_loss", "build_optimizer"]
