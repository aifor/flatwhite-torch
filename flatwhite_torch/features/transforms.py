# -*- coding: utf-8 -*-
"""连续特征的变换函数。

对齐原 flatwhite helper/config/dense_deal_type.py 的语义：
    LOG=0, SIGMOID=1, BK_AVG=2, BK_EXP=3, IDENTITY=4, NORM=5, POWER=6, TANH=7, LOG_NORM=8

这里用 numpy 实现（在 Dataset 的 CPU 预处理阶段执行），避免把这些
逐元素 op 放进模型图里。
"""

from __future__ import annotations

import numpy as np


def _log(x: np.ndarray, params: dict) -> np.ndarray:
    return np.log1p(np.maximum(x, 0.0))


def _sigmoid(x: np.ndarray, params: dict) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _bk_avg(x: np.ndarray, params: dict) -> np.ndarray:
    """分桶平均：把连续值映射到预设分桶边界，返回桶内均值编码。"""
    boundaries = np.asarray(params.get("boundaries", [0.0, 1.0]))
    idx = np.clip(np.digitize(x, boundaries) - 1, 0, len(boundaries) - 1)
    means = np.asarray(params.get("bucket_means", [0.0] * len(boundaries)),
                       dtype=np.float64)
    return means[idx]


def _bk_exp(x: np.ndarray, params: dict) -> np.ndarray:
    """分桶指数编码：返回桶序号的归一化值。"""
    boundaries = np.asarray(params.get("boundaries", [0.0, 1.0]))
    idx = np.digitize(x, boundaries) - 1
    return np.clip(idx / max(len(boundaries) - 1, 1), 0.0, 1.0)


def _identity(x: np.ndarray, params: dict) -> np.ndarray:
    return x.astype(np.float32)


def _norm(x: np.ndarray, params: dict) -> np.ndarray:
    """z-score 标准化。"""
    mean = float(params.get("mean", 0.0))
    std = float(params.get("std", 1.0))
    return (x - mean) / max(std, 1e-8)


def _power(x: np.ndarray, params: dict) -> np.ndarray:
    return np.power(np.maximum(x, 0.0), float(params.get("p", 2.0)))


def _tanh(x: np.ndarray, params: dict) -> np.ndarray:
    return np.tanh(x)


def _log_norm(x: np.ndarray, params: dict) -> np.ndarray:
    """log1p 后再 z-score。"""
    return _norm(_log(x, params), params)


DENSE_TRANSFORMS = {
    "log": _log,
    "sigmoid": _sigmoid,
    "bk_avg": _bk_avg,
    "bk_exp": _bk_exp,
    "identity": _identity,
    "norm": _norm,
    "power": _power,
    "tanh": _tanh,
    "log_norm": _log_norm,
}


def apply_dense_transform(values, transform: str, params: dict) -> np.ndarray:
    """对一维连续特征数组应用变换，返回 float32 数组。"""
    fn = DENSE_TRANSFORMS.get(transform)
    if fn is None:
        raise ValueError(f"未知的 dense transform: {transform}")
    arr = np.asarray(values, dtype=np.float64).reshape(-1)
    return fn(arr, params or {}).astype(np.float32)
