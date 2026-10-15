# -*- coding: utf-8 -*-
"""兼容 shim：registry 已移入 flatwhite_torch.models.registry。

旧导入路径 `from flatwhite_torch.registry import MODELS` 仍可用，
新代码请使用 `from flatwhite_torch.models.registry import MODELS`。
"""

from .models.registry import (
    LOSSES,
    MODELS,
    OPTIMIZERS,
    Registry,
    build_from_config,
    build_loss,
    build_model,
    build_optimizer,
)

__all__ = [
    "Registry", "MODELS", "LOSSES", "OPTIMIZERS",
    "build_model", "build_loss", "build_optimizer", "build_from_config",
]
