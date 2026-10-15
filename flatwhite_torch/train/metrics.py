# -*- coding: utf-8 -*-
"""流式评估指标：update / compute / reset，支持大数据量累积。

用法：
    auc = build_metric("auc")
    for batch in loader:
        out = model(batch)
        auc.update(batch["label"], out["prob"])
    print(auc.compute())

多任务：用 MetricSet 按 label:<name> 分别统计。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

from ..models.registry import Registry


class Metric:
    """指标基类：子类实现 _update_batch / _compute / _reset。"""

    def update(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> None:
        self._update_batch(y_true.detach().reshape(-1).float().cpu(),
                           y_pred.detach().reshape(-1).float().cpu())

    def compute(self) -> float:
        return self._compute()

    def reset(self) -> None:
        self._reset()

    def _update_batch(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> None:
        raise NotImplementedError

    def _compute(self) -> float:
        raise NotImplementedError

    def _reset(self) -> None:
        raise NotImplementedError


class AUC(Metric):
    """二分类 AUC（Mann-Whitney rank 方法，ties 取平均 rank）。"""

    def __init__(self):
        self._reset()

    def _reset(self):
        self._scores: List[float] = []
        self._labels: List[float] = []

    def _update_batch(self, y_true, y_pred):
        self._scores.extend(y_pred.tolist())
        self._labels.extend(y_true.tolist())

    def _compute(self) -> float:
        s = torch.tensor(self._scores)
        y = torch.tensor(self._labels)
        n_pos = int((y == 1).sum())
        n_neg = int((y == 0).sum())
        if n_pos == 0 or n_neg == 0:
            return float("nan")
        order = torch.argsort(s, stable=True)
        sorted_y = y[order]
        # 平均 rank 处理 ties：rank 从 1 开始
        ranks = torch.empty(len(s), dtype=torch.float64)
        i = 0
        vals = s[order]
        while i < len(s):
            j = i
            while j + 1 < len(s) and vals[j + 1] == vals[i]:
                j += 1
            avg_rank = (i + 1 + j + 1) / 2.0
            ranks[i:j + 1] = avg_rank
            i = j + 1
        rank_sum_pos = float(ranks[sorted_y == 1].sum())
        return (rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)


class LogLoss(Metric):
    """二分类 logloss，prob 做 eps 裁剪。"""

    def __init__(self, eps: float = 1e-7):
        self.eps = eps
        self._reset()

    def _reset(self):
        self._sum = 0.0
        self._n = 0

    def _update_batch(self, y_true, y_pred):
        p = y_pred.clamp(self.eps, 1 - self.eps).double()
        y = y_true.double()
        self._sum += float((-(y * p.log() + (1 - y) * (1 - p).log())).sum())
        self._n += y.numel()

    def _compute(self) -> float:
        return self._sum / max(self._n, 1)


class _ConfusionMixin:
    def _reset_cm(self):
        self._tp = 0
        self._fp = 0
        self._tn = 0
        self._fn = 0

    def _update_cm(self, y_true, y_pred_bin):
        y = (y_true == 1)
        p = (y_pred_bin == 1)
        self._tp += int((y & p).sum())
        self._fp += int((~y & p).sum())
        self._tn += int((~y & ~p).sum())
        self._fn += int((y & ~p).sum())


class Accuracy(Metric, _ConfusionMixin):
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._reset()

    def _reset(self):
        self._reset_cm()

    def _update_batch(self, y_true, y_pred):
        self._update_cm(y_true, (y_pred >= self.threshold).float())

    def _compute(self) -> float:
        n = self._tp + self._tn + self._fp + self._fn
        return (self._tp + self._tn) / max(n, 1)


class Precision(Metric, _ConfusionMixin):
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._reset()

    def _reset(self):
        self._reset_cm()

    def _update_batch(self, y_true, y_pred):
        self._update_cm(y_true, (y_pred >= self.threshold).float())

    def _compute(self) -> float:
        d = self._tp + self._fp
        return self._tp / d if d else 0.0


class Recall(Metric, _ConfusionMixin):
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._reset()

    def _reset(self):
        self._reset_cm()

    def _update_batch(self, y_true, y_pred):
        self._update_cm(y_true, (y_pred >= self.threshold).float())

    def _compute(self) -> float:
        d = self._tp + self._fn
        return self._tp / d if d else 0.0


class F1(Metric, _ConfusionMixin):
    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self._reset()

    def _reset(self):
        self._reset_cm()

    def _update_batch(self, y_true, y_pred):
        self._update_cm(y_true, (y_pred >= self.threshold).float())

    def _compute(self) -> float:
        d = 2 * self._tp + self._fp + self._fn
        return 2 * self._tp / d if d else 0.0


class MSE(Metric):
    """回归均方误差（y_pred 取原始输出）。"""

    def __init__(self):
        self._reset()

    def _reset(self):
        self._sum = 0.0
        self._n = 0

    def _update_batch(self, y_true, y_pred):
        self._sum += float(((y_pred.double() - y_true.double()) ** 2).sum())
        self._n += y_true.numel()

    def _compute(self) -> float:
        return self._sum / max(self._n, 1)


class MAE(Metric):
    def __init__(self):
        self._reset()

    def _reset(self):
        self._sum = 0.0
        self._n = 0

    def _update_batch(self, y_true, y_pred):
        self._sum += float((y_pred.double() - y_true.double()).abs().sum())
        self._n += y_true.numel()

    def _compute(self) -> float:
        return self._sum / max(self._n, 1)


class MetricSet:
    """多指标组合：{name: metric}，一次 update 喂给所有指标。"""

    def __init__(self, metrics: Dict[str, Metric]):
        self.metrics = metrics

    def update(self, y_true: torch.Tensor, y_pred: torch.Tensor) -> None:
        for m in self.metrics.values():
            m.update(y_true, y_pred)

    def compute(self) -> Dict[str, float]:
        return {k: m.compute() for k, m in self.metrics.items()}

    def reset(self) -> None:
        for m in self.metrics.values():
            m.reset()


def multitask_metric_sets(names: List[str],
                          metric_names: List[str]) -> Dict[str, MetricSet]:
    """多任务：每个 label:<name> 一套 MetricSet。"""
    return {n: MetricSet({m: build_metric(m) for m in metric_names})
            for n in names}


METRICS = Registry("metric")
METRICS.add("auc", AUC)
METRICS.add("logloss", LogLoss)
METRICS.add("log_loss", LogLoss)
METRICS.add("accuracy", Accuracy)
METRICS.add("acc", Accuracy)
METRICS.add("precision", Precision)
METRICS.add("recall", Recall)
METRICS.add("f1", F1)
METRICS.add("mse", MSE)
METRICS.add("mae", MAE)


def build_metric(name: str, **params) -> Metric:
    """按注册名构建指标。"""
    cls = METRICS.get(name)
    return cls(**params)
