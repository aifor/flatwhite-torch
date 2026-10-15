# -*- coding: utf-8 -*-
"""多任务模型基类（torch 版）。

对齐原 flatwhite tl/deepcxr/models/multitask/* 的公共语义：
    - 多个任务共享同一套 embedding / dnn_input（RankModelBase 提供）
    - config 约定：
        task_names: 任务名列表，如 ["ctr", "cvr"]
        task_types: 每个任务的输出类型，"binary" / "regression"
        task_label_names: 每个任务对应的标签列名（默认 = task_names，
            主标签列走 batch["label"]，其余走 batch["label:<name>"]，
            见 features/schema.py 的 extra_labels）
        task_loss_weights: 每个任务的 loss 权重（默认全 1）
    - forward 返回 dict：{task_name: prob/回归值, f"{task_name}_logit": logit}
"""

from __future__ import annotations

from typing import Dict, List

import torch

from ..rank.base import RankModelBase


class MultiTaskModelBase(RankModelBase):
    """多任务模型基类，构造签名 (schema, config)，与 registry 约定一致。"""

    def __init__(self, schema, config: Dict):
        super().__init__(schema, config)
        self.task_names: List[str] = list(config.get("task_names", []))
        if len(self.task_names) < 2:
            raise ValueError("多任务模型至少需要 2 个任务")
        task_types = config.get("task_types",
                                ["binary"] * len(self.task_names))
        if len(task_types) != len(self.task_names):
            raise ValueError("task_types 长度必须与 task_names 一致")
        for t in task_types:
            if t not in ("binary", "regression"):
                raise ValueError(f"不支持的 task_type: {t}")
        self.task_types: List[str] = list(task_types)
        label_names = config.get("task_label_names") or list(self.task_names)
        if len(label_names) != len(self.task_names):
            raise ValueError("task_label_names 长度必须与 task_names 一致")
        self.task_label_names: List[str] = list(label_names)
        weights = config.get("task_loss_weights",
                             [1.0] * len(self.task_names))
        if len(weights) != len(self.task_names):
            raise ValueError("task_loss_weights 长度必须与 task_names 一致")
        self.task_loss_weights: List[float] = [float(w) for w in weights]

    def task_labels(self, batch: Dict[str, torch.Tensor]
                    ) -> Dict[str, torch.Tensor]:
        """取出每个任务的标签：{task_name: (B,) tensor}。"""
        out = {}
        for task, col in zip(self.task_names, self.task_label_names):
            key = "label" if col == self.schema.label.name else f"label:{col}"
            if key not in batch:
                raise KeyError(
                    f"任务 {task!r} 的标签列 {col!r} 不在 batch 中 "
                    f"(key={key!r})，请检查 schema.extra_labels")
            out[task] = batch[key].float()
        return out
