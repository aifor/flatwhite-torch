# -*- coding: utf-8 -*-
"""兼容 shim：WideAndDeep 已移入 flatwhite_torch.models.rank.wdl。

旧导入路径 `from flatwhite_torch.models.wdl import WideAndDeep` 仍可用，
新代码请使用 `from flatwhite_torch.models.rank.wdl import WideAndDeep`
或 `from flatwhite_torch.models import WideAndDeep`。
"""

from .rank.wdl import WideAndDeep

__all__ = ["WideAndDeep"]
