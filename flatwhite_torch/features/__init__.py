# -*- coding: utf-8 -*-
"""特征 schema 抽象层：框架无关的特征定义。"""

from .schema import (
    FeatureType,
    ValueType,
    FeatureSpec,
    LabelSpec,
    FeatureSchema,
)
from .transforms import DENSE_TRANSFORMS, apply_dense_transform

__all__ = [
    "FeatureType",
    "ValueType",
    "FeatureSpec",
    "LabelSpec",
    "FeatureSchema",
    "DENSE_TRANSFORMS",
    "apply_dense_transform",
]
