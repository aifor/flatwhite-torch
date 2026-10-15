# -*- coding: utf-8 -*-
"""兼容 shim：DSSM 已移入 flatwhite_torch.models.recall.dssm。

旧导入路径 `from flatwhite_torch.models.dssm import DSSM` 仍可用，
新代码请使用 `from flatwhite_torch.models.recall.dssm import DSSM`
或 `from flatwhite_torch.models import DSSM`。
"""

from .recall.dssm import DSSM

__all__ = ["DSSM"]
