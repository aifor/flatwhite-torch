# -*- coding: utf-8 -*-
"""训练 Callback 机制。

state 约定（dict，在各 hook 间透传）：
    epoch / batch_idx / loss / model / optimizer /
    metrics（dict[str, float]，epoch 结束时填）/
    logs（dict[str, float]，各 callback 可写入）/
    stop_training（bool，EarlyStopping 置 True 即停）

用法：
    cbs = [LoggingCallback(), EarlyStopping(patience=3),
           CheckpointCallback("./ckpts")]
    train_one_epoch(model, loader, opt, device, loss_name, {},
                    callbacks=cbs, metrics={"auc": build_metric("auc")})
"""

from __future__ import annotations

import os
import warnings
from typing import Callable, Dict, List, Optional, Union

import torch


class Callback:
    """Callback 基类：按需重写 hook。"""

    def on_train_begin(self, state: Dict) -> None:
        pass

    def on_train_end(self, state: Dict) -> None:
        pass

    def on_epoch_begin(self, state: Dict) -> None:
        pass

    def on_epoch_end(self, state: Dict) -> None:
        pass

    def on_batch_end(self, state: Dict) -> None:
        pass


class CallbackList:
    """把多个 callback 按顺序触发。"""

    def __init__(self, callbacks: Optional[List[Callback]] = None):
        self.callbacks = list(callbacks or [])

    def _fire(self, hook: str, state: Dict) -> None:
        for cb in self.callbacks:
            getattr(cb, hook)(state)

    def on_train_begin(self, state): self._fire("on_train_begin", state)

    def on_train_end(self, state): self._fire("on_train_end", state)

    def on_epoch_begin(self, state): self._fire("on_epoch_begin", state)

    def on_epoch_end(self, state): self._fire("on_epoch_end", state)

    def on_batch_end(self, state): self._fire("on_batch_end", state)


class LoggingCallback(Callback):
    """结构化打印：每 epoch 一行；log_every_n_batches>0 时每 N 个 batch 一行。"""

    def __init__(self, log_every_n_batches: int = 0):
        self.log_every_n_batches = log_every_n_batches

    def on_batch_end(self, state):
        if self.log_every_n_batches and state["batch_idx"] % self.log_every_n_batches == 0:
            print(f"[batch] epoch={state['epoch']} "
                  f"batch={state['batch_idx']} loss={state['loss']:.4f}",
                  flush=True)

    def on_epoch_end(self, state):
        m = " ".join(f"{k}={v:.4f}" for k, v in state.get("metrics", {}).items())
        print(f"[epoch] epoch={state['epoch']} loss={state['loss']:.4f} {m}",
              flush=True)


class CheckpointCallback(Callback):
    """存 ckpt：save_best 按 monitor 最优存 best.pt；save_last 每 epoch 存 last.pt。

    monitor 从 state["metrics"][name] 取，取不到则回退到 state["loss"]。
    """

    def __init__(self, save_dir: str, monitor: str = "loss", mode: str = "min",
                 save_best: bool = True, save_last: bool = True,
                 save_optimizer: bool = False):
        self.save_dir = save_dir
        self.monitor = monitor
        self.mode = mode
        self.save_best = save_best
        self.save_last = save_last
        self.save_optimizer = save_optimizer
        self.best = float("inf") if mode == "min" else float("-inf")

    def _current(self, state) -> float:
        if self.monitor in state.get("metrics", {}):
            return state["metrics"][self.monitor]
        return state["loss"]

    def _is_better(self, v: float) -> bool:
        return v < self.best if self.mode == "min" else v > self.best

    def _save(self, state, name: str):
        os.makedirs(self.save_dir, exist_ok=True)
        raw = state["model"]
        if hasattr(raw, "module"):  # DDP 包裹
            raw = raw.module
        payload = {"model": raw.state_dict(), "epoch": state["epoch"]}
        if self.save_optimizer:
            payload["optimizer"] = state["optimizer"].state_dict()
        torch.save(payload, os.path.join(self.save_dir, name))

    def on_epoch_end(self, state):
        if self.save_last:
            self._save(state, "last.pt")
        if self.save_best and self._is_better(self._current(state)):
            self.best = self._current(state)
            self._save(state, "best.pt")


class EarlyStopping(Callback):
    """monitor 指标 patience 个 epoch 无改善（超 min_delta 才算）即停。"""

    def __init__(self, monitor: str = "loss", patience: int = 3,
                 min_delta: float = 0.0, mode: str = "min"):
        self.monitor = monitor
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.best = float("inf") if mode == "min" else float("-inf")
        self.bad_epochs = 0

    def _current(self, state) -> float:
        if self.monitor in state.get("metrics", {}):
            return state["metrics"][self.monitor]
        return state["loss"]

    def on_epoch_end(self, state):
        v = self._current(state)
        improved = (v < self.best - self.min_delta) if self.mode == "min" \
            else (v > self.best + self.min_delta)
        if improved:
            self.best = v
            self.bad_epochs = 0
        else:
            self.bad_epochs += 1
        if self.bad_epochs >= self.patience:
            state["stop_training"] = True


class LRSchedulerCallback(Callback):
    """包 torch lr scheduler。

    scheduler: 已构造的 scheduler，或 callable(optimizer)->scheduler。
    step_on: "epoch"（默认）或 "batch"。
    """

    def __init__(self, scheduler: Union[torch.optim.lr_scheduler.LRScheduler,
                                        Callable],
                 step_on: str = "epoch"):
        if step_on not in ("epoch", "batch"):
            raise ValueError(f"step_on 只能是 epoch/batch: {step_on}")
        self._scheduler = scheduler
        self.step_on = step_on
        self.scheduler = None

    def on_train_begin(self, state):
        s = self._scheduler
        self.scheduler = s(state["optimizer"]) if callable(s) else s

    def on_epoch_end(self, state):
        if self.step_on == "epoch" and self.scheduler is not None:
            self.scheduler.step()
            state["logs"]["lr"] = self.scheduler.get_last_lr()[0]

    def on_batch_end(self, state):
        if self.step_on == "batch" and self.scheduler is not None:
            self.scheduler.step()


class TensorBoardCallback(Callback):
    """每个 epoch 写 loss / lr / metrics；on_train_begin 写 hparams。

    tensorboard 不可用时 warn 一次并跳过，不中断训练。
    """

    def __init__(self, log_dir: str = "./runs",
                 hparams: Optional[Dict] = None):
        self.log_dir = log_dir
        self.hparams = hparams or {}
        self.writer = None
        self._warned = False

    def _ensure_writer(self):
        if self.writer is not None or self._warned:
            return
        try:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(self.log_dir)
        except Exception as e:  # tensorboard 未安装等
            warnings.warn(f"TensorBoard 不可用，跳过 tb 日志: {e}")
            self._warned = True

    def on_train_begin(self, state):
        self._ensure_writer()
        if self.writer is not None and self.hparams:
            try:
                self.writer.add_hparams(
                    {k: (v if isinstance(v, (int, float, str, bool))
                         else str(v))
                     for k, v in self.hparams.items()},
                    {})
            except Exception as e:
                warnings.warn(f"写 hparams 失败: {e}")

    def on_epoch_end(self, state):
        self._ensure_writer()
        if self.writer is None:
            return
        ep = state["epoch"]
        self.writer.add_scalar("train/loss", state["loss"], ep)
        for k, v in state.get("metrics", {}).items():
            self.writer.add_scalar(f"train/{k}", v, ep)
        for k, v in state.get("logs", {}).items():
            if isinstance(v, (int, float)):
                self.writer.add_scalar(f"train/{k}", v, ep)
        self.writer.flush()

    def on_train_end(self, state):
        if self.writer is not None:
            self.writer.close()
            self.writer = None
