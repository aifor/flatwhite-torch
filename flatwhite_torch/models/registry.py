# -*- coding: utf-8 -*-
"""注册机制 + YAML config 驱动：tl 模型迁移的架构地基。

约定：
    - 模型：nn.Module 子类，构造签名为 (schema: FeatureSchema, config: dict)。
      后续从 tl 搬过来的模型只要实现这个签名 + 注册 + 写个 YAML，
      就能被训练入口直接拉起，不会越搬越乱。
    - 损失：callable(pred, label, **params)。
    - 优化器：callable(params, **params)。

注册都发生在各子包的 __init__.py 里（models/__init__.py、losses/__init__.py），
本模块只定义机制，不依赖任何业务模块，避免循环导入。
"""

from __future__ import annotations

from functools import partial
from typing import Any, Callable, Dict, List, Optional

import torch


class Registry:
    """最简注册表：register(name) 装饰器 / get / list。"""

    def __init__(self, kind: str):
        self.kind = kind
        self._store: Dict[str, Any] = {}

    def register(self, name: str) -> Callable:
        """装饰器用法：@MODELS.register("deepfm")。"""
        def deco(obj: Any) -> Any:
            if name in self._store:
                raise KeyError(f"{self.kind} 注册名冲突: {name!r} 已存在")
            self._store[name] = obj
            return obj
        return deco

    def add(self, name: str, obj: Any) -> None:
        """函数式注册：MODELS.add("wdl", WideAndDeep)。"""
        if name in self._store:
            raise KeyError(f"{self.kind} 注册名冲突: {name!r} 已存在")
        self._store[name] = obj

    def get(self, name: str) -> Any:
        try:
            return self._store[name]
        except KeyError:
            raise KeyError(
                f"未知的 {self.kind} {name!r}，已注册: {self.list()}") from None

    def list(self) -> List[str]:
        return sorted(self._store.keys())

    def __contains__(self, name: str) -> bool:
        return name in self._store


MODELS = Registry("model")
LOSSES = Registry("loss")
OPTIMIZERS = Registry("optimizer")


def build_model(name: str, schema, config: Optional[Dict] = None):
    """按注册名构建模型。config 传给模型构造器的超参数字典。"""
    cls = MODELS.get(name)
    return cls(schema, config or {})


def build_loss(name: str, **params) -> Callable:
    """按注册名构建损失函数。params 绑定为损失的超参数（如 focal 的 gamma）。"""
    fn = LOSSES.get(name)
    return partial(fn, **params) if params else fn


def build_optimizer(name: str, parameters, **params) -> torch.optim.Optimizer:
    """按注册名构建优化器。"""
    opt_cls = OPTIMIZERS.get(name)
    return opt_cls(parameters, **params)


def build_from_config(cfg: Dict, schema, parameters=None) -> Dict[str, Any]:
    """从一份 YAML 解析出的 dict 构建整套训练组件。

    cfg 示例：
        model:
          name: wdl
          params: {embedding_dim: 8, region_number: 2, ...}
        loss:
          name: binary_ce
        optimizer:
          name: adam
          params: {lr: 0.001}
    """
    model_cfg = cfg.get("model", {})
    loss_cfg = cfg.get("loss", {"name": "binary_ce"})
    opt_cfg = cfg.get("optimizer", {"name": "adam", "params": {"lr": 1e-3}})

    model = build_model(model_cfg.get("name", "wdl"), schema,
                        model_cfg.get("params", {}))
    loss_fn = build_loss(loss_cfg.get("name", "binary_ce"),
                         **loss_cfg.get("params", {}))
    result = {"model": model, "loss": loss_fn}
    if parameters is not None:
        result["optimizer"] = build_optimizer(
            opt_cfg.get("name", "adam"), parameters,
            **opt_cfg.get("params", {"lr": 1e-3}))
    return result


# ---- 内置优化器（torch 原生，无业务依赖）----
OPTIMIZERS.add("adam", torch.optim.Adam)
OPTIMIZERS.add("adamw", torch.optim.AdamW)
OPTIMIZERS.add("sgd", torch.optim.SGD)
OPTIMIZERS.add("adagrad", torch.optim.Adagrad)  # 原 flatwhite 常用 Adagrad
