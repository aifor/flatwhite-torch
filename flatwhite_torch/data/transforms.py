# -*- coding: utf-8 -*-
"""CPU 预处理变换。

对齐原 flatwhite data_io/base_dataparser.py 的语义：

    - _pad_or_trunc：序列截断/补齐。原实现：超长从头部截断
      （tf.slice(t, [0], [max_len])），不足在尾部补 0/空串。
    - 稀疏特征：字符串 id 做稳定哈希映射到 [0, hash_bucket)；
      整数 id 直接对 hash_bucket 取模（保证非负）。
    - 连续特征：按 FeatureSpec.transform 做变换（features/transforms.py）。
"""

from __future__ import annotations

import hashlib
from typing import List

import numpy as np

from ..features.schema import FeatureSpec, ValueType
from ..features.transforms import apply_dense_transform


def stable_hash(s: str) -> int:
    """稳定的字符串哈希（跨进程一致，不同于 python 内置 hash）。"""
    return int(hashlib.md5(s.encode("utf-8")).hexdigest(), 16)


def hash_sparse_ids(values: List, spec: FeatureSpec) -> List[int]:
    """把稀疏特征的原始 id 映射到 [0, hash_bucket) 的整数 id。"""
    bucket = max(int(spec.hash_bucket), 1)
    out = []
    for v in values:
        if v is None:
            out.append(0)
        elif spec.value_type == ValueType.STRING:
            out.append(stable_hash(str(v)) % bucket)
        else:
            out.append(int(v) % bucket)
    return out


def pad_or_trunc(values: List, max_len: int, pad_value=0) -> List:
    """序列截断/补齐：超长取前 max_len 个，不足在尾部补 pad_value。

    对齐原 flatwhite BaseDataParser._pad_or_trunc 的语义。
    """
    values = list(values) if values is not None else []
    if len(values) > max_len:
        return values[:max_len]
    if len(values) < max_len:
        return values + [pad_value] * (max_len - len(values))
    return values


def transform_dense(values: List, spec: FeatureSpec) -> np.ndarray:
    """连续特征变换，返回 float32 一维数组。"""
    return apply_dense_transform(values, spec.transform, spec.transform_params)


def parse_seq(values, spec: FeatureSpec) -> List[int]:
    """序列特征解析：字符串 id 先哈希，整数 id 取模，然后 pad/trunc。"""
    ids = hash_sparse_ids(list(values) if values is not None else [], spec)
    return pad_or_trunc(ids, spec.max_len, pad_value=0)
