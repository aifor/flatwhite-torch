# -*- coding: utf-8 -*-
"""torch 版训练入口骨架。

用法（单机）：
    python -m flatwhite_torch.train.train \
        --schema configs/example_schema.yaml \
        --data-root /data/train \
        --model wdl --epochs 3 --batch-size 1024

registry + YAML 驱动（推荐，搬新模型就走这条）：
    python -m flatwhite_torch.train.train \
        --schema configs/example_schema.yaml \
        --data-root /data/train \
        --train-config configs/example_model.yaml --epochs 3

分布式（DDP）：
    torchrun --nproc_per_node=8 -m flatwhite_torch.train.train \
        --schema ... --data-root ... --distributed

DDP 说明：
    - 每个 rank 读不同的文件分片：通过 --rank/--world-size 传入后，
      在 build 阶段对 parser.plan_row_groups() 的计划按 rank 取模分片
      （与 DataLoader worker 分片正交：rank 分大片、worker 分小片）。
    - 模型用 DistributedDataParallel 包裹；IterableDataset 本身不需要
      DistributedSampler（sampler 只对 map-style dataset 有效）。
    - 梯度同步、学习率 warmup、checkpoint 等按常规 DDP 写法扩展。
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..models.registry import (MODELS, build_from_config, build_loss,
                         build_model, build_optimizer)
from ..models import DSSM, WideAndDeep  # noqa: F401（触发模型注册）
from .callbacks import Callback, CallbackList
from .dataloader import build_from_schema, build_parser, loader_kwargs
from .metrics import MetricSet, build_metric
from ..data.dataset import BaseIterableDataset, collate_batch
from ..features.config import schema_from_yaml
from functools import partial
from torch.utils.data import DataLoader

# 损失名 -> 从 batch/model 输出取值的映射（新增损失时在这里加一行即可）
RANK_LOSSES = {"binary_ce", "bce", "bce_with_aux", "focal", "bound_bce",
               "mse", "huber"}
DEFAULT_LOSS = {"wdl": "binary_ce", "dssm": "inbatch_softmax"}


def build_loader_for_rank(schema_path: str, data_root: str, batch_size: int,
                          num_workers: int, rank: int, world_size: int,
                          partitions=None, data_format: str = "parquet",
                          prefetch_factor: int = 2,
                          pin_memory: Optional[bool] = None,
                          persistent_workers: Optional[bool] = None,
                          pin_memory_device: str = "") -> DataLoader:
    """按 rank 对读取计划做分片，避免多卡重复读同一数据。"""
    from ..features.schema import FeatureSchema  # noqa
    schema = schema_from_yaml(schema_path)
    parser = build_parser(schema, data_root, data_format)
    dataset = BaseIterableDataset(parser, schema, partitions=partitions)
    # rank 级分片：重写 _my_plan 的分片逻辑
    full_plan = parser.plan_row_groups(partitions)
    rank_plan = full_plan[rank::world_size]

    orig_my_plan = dataset._my_plan

    def _ranked_plan():
        plan = rank_plan
        worker = torch.utils.data.get_worker_info()
        if worker is not None and worker.num_workers > 1:
            plan = plan[worker.id::worker.num_workers]
        return plan

    dataset._my_plan = _ranked_plan
    return DataLoader(dataset, batch_size=batch_size, num_workers=num_workers,
                      collate_fn=partial(collate_batch, schema=schema),
                      **loader_kwargs(num_workers, prefetch_factor, pin_memory,
                                      persistent_workers, pin_memory_device))


def _compute_loss(model_out, batch, loss_fn, loss_name, aux_w):
    """按 loss 名从模型输出/batch 取值算 loss（供 train/eval 共用）。"""
    if loss_name in RANK_LOSSES:
        if loss_name == "bce_with_aux" and "aux_loss" in model_out:
            # DIEN auxiliary loss：模型在 out["aux_loss"] 里给出，
            # 这里按 aux_loss_weight 加权并入主损失
            return loss_fn(model_out["logit"], batch["label"],
                           aux_loss=model_out["aux_loss"],
                           aux_loss_weight=aux_w)
        return loss_fn(model_out["logit"], batch["label"])
    elif loss_name == "inbatch_softmax":
        return loss_fn(model_out["user_vec"], model_out["item_vec"])
    else:
        raise ValueError(f"不支持的损失: {loss_name}")


def _update_metrics(metrics, out, batch, extra_label_names):
    """把一个 batch 的输出喂给指标。out 含 prob/logit；多任务按 label:<name> 分开。"""
    if not metrics:
        return
    with torch.no_grad():
        if extra_label_names:
            for name in extra_label_names:
                ms = metrics.get(name)
                if ms is None:
                    continue
                key = f"label:{name}"
                score = out.get(name, out.get("prob", out.get("logit")))
                ms.update(batch[key], score)
        else:
            score = out.get("prob", out.get("logit"))
            for m in (metrics.values() if isinstance(metrics, dict)
                      else [metrics]):
                if isinstance(m, MetricSet):
                    m.update(batch["label"], score)
                else:
                    m.update(batch["label"], score)


def train_one_epoch(model: nn.Module, loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device, loss_name: str,
                    loss_params: dict, epoch: int = 0,
                    callbacks=None,
                    metrics=None,
                    extra_label_names=None) -> float:
    """训练一个 epoch。loss_name 走 LOSSES 注册表，不再按模型名硬编码。

    callbacks: Callback 列表（可选；不传则行为与旧版一致）。
    metrics: {name: Metric} 或 {label_name: MetricSet}（可选）。
    返回本 epoch 平均 loss；EarlyStopping 触发时 state 会带 stop 标记，
    由调用方（main）检查并中断。
    """
    cbs = CallbackList(callbacks)
    model.train()
    # aux_loss_weight 单独取出，避免和 loss_params 里同名参数双绑定
    loss_params = dict(loss_params)
    aux_w = float(loss_params.pop("aux_loss_weight", 1.0))
    loss_fn = build_loss(loss_name, **loss_params)
    state = {"epoch": epoch, "batch_idx": 0, "loss": 0.0, "model": model,
             "optimizer": optimizer, "metrics": {}, "logs": {},
             "stop_training": False}
    cbs.on_epoch_begin(state)
    total_loss, n_batches = 0.0, 0
    for batch_idx, batch in enumerate(loader):
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch)
        loss = _compute_loss(out, batch, loss_fn, loss_name, aux_w)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
        state["batch_idx"] = batch_idx
        state["loss"] = loss.item()
        _update_metrics(metrics, out, batch, extra_label_names)
        cbs.on_batch_end(state)
    avg_loss = total_loss / max(n_batches, 1)
    state["loss"] = avg_loss
    if metrics:
        flat: Dict[str, float] = {}
        items = metrics.items() if isinstance(metrics, dict) else [("metric", metrics)]
        for k, m in items:
            if isinstance(m, MetricSet):
                for sk, sv in m.compute().items():
                    flat[f"{k}/{sk}"] = sv
            else:
                flat[k] = m.compute()
        state["metrics"] = flat
    cbs.on_epoch_end(state)
    return avg_loss, state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", required=True, help="特征 schema YAML")
    ap.add_argument("--data-root", required=True, help="parquet 数据根目录")
    ap.add_argument("--model", default="wdl", choices=list(MODELS.list()))
    ap.add_argument("--model-config", default="",
                    help="模型超参 JSON 文件（可选；与 --train-config 二选一）")
    ap.add_argument("--train-config", default="",
                    help="训练整套配置 YAML（model/loss/optimizer，走 registry）")
    ap.add_argument("--loss", default="", help="损失注册名（默认按模型取）")
    ap.add_argument("--optimizer", default="adam",
                    choices=["adam", "adamw", "sgd", "adagrad"])
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=1024)
    ap.add_argument("--num-workers", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--distributed", action="store_true")
    ap.add_argument("--save-dir", default="./checkpoints")
    # --- callback / metric / tensorboard（可选；不传则行为与旧版一致）---
    ap.add_argument("--metrics", default="",
                    help="逗号分隔的指标名，如 auc,logloss（走 METRICS 注册表）")
    ap.add_argument("--tensorboard-dir", default="",
                    help="tensorboard log 目录；留空则不写 tb 日志")
    ap.add_argument("--early-stopping-patience", type=int, default=0,
                    help=">0 时启用 EarlyStopping（monitor=train loss）")
    ap.add_argument("--checkpoint-dir", default="",
                    help="Callback 式 ckpt 目录；留空则用旧的每 epoch 存 save-dir 逻辑")
    ap.add_argument("--checkpoint-best", action="store_true",
                    help="配合 --checkpoint-dir：按最优 loss 存 best.pt")
    # --- 数据格式 / DataLoader 预读取（可选；不传则与旧版一致）---
    ap.add_argument("--data-format", default="parquet",
                    choices=["parquet", "tfrecord"], help="输入数据格式")
    ap.add_argument("--prefetch-factor", type=int, default=2,
                    help="每个 DataLoader worker 预取的 batch 数")
    ap.add_argument("--pin-memory", dest="pin_memory", action="store_true",
                    default=None, help="启用 pin_memory（默认：有 CUDA 才启用）")
    ap.add_argument("--no-pin-memory", dest="pin_memory", action="store_false",
                    help="禁用 pin_memory")
    ap.add_argument("--persistent-workers", dest="persistent_workers",
                    action="store_true", default=None,
                    help="worker 常驻（默认：num_workers>0 时启用）")
    ap.add_argument("--no-persistent-workers", dest="persistent_workers",
                    action="store_false", help="每个 epoch 重启 worker")
    ap.add_argument("--pin-memory-device", default="",
                    help="pin_memory 的目标设备，如 cuda:0（留空用默认）")
    args = ap.parse_args()

    rank, world_size = 0, 1
    if args.distributed:
        # 由 torchrun 注入环境变量
        dist.init_process_group(backend="nccl")
        rank = dist.get_rank()
        world_size = dist.get_world_size()
        torch.cuda.set_device(rank)
    device = torch.device(
        f"cuda:{rank}" if torch.cuda.is_available() else "cpu")

    import json
    import yaml
    schema = schema_from_yaml(args.schema)
    loss_name, loss_params = "", {}
    if args.train_config:
        # 整套走 registry + YAML：新模型只需实现 + 注册 + 写 yaml
        with open(args.train_config, encoding="utf-8") as fp:
            train_cfg = yaml.safe_load(fp)
        built = build_from_config(train_cfg, schema)
        model = built["model"].to(device)
        loss_name = train_cfg.get("loss", {}).get("name", "binary_ce")
        loss_params = train_cfg.get("loss", {}).get("params", {})
        opt_cfg = train_cfg.get("optimizer", {})
        opt_params = dict(opt_cfg.get("params", {}))
        opt_params.setdefault("lr", args.lr)
        optimizer = build_optimizer(opt_cfg.get("name", "adam"),
                                    model.parameters(), **opt_params)
    else:
        model_cfg = {}
        if args.model_config:
            with open(args.model_config, encoding="utf-8") as fp:
                model_cfg = json.load(fp)
        model = build_model(args.model, schema, model_cfg).to(device)
        loss_name = args.loss or DEFAULT_LOSS.get(args.model, "binary_ce")
        optimizer = build_optimizer(args.optimizer, model.parameters(),
                                    lr=args.lr)
    if args.distributed:
        model = DDP(model, device_ids=[rank])

    loader = build_loader_for_rank(
        args.schema, args.data_root, args.batch_size, args.num_workers,
        rank, world_size, data_format=args.data_format,
        prefetch_factor=args.prefetch_factor, pin_memory=args.pin_memory,
        persistent_workers=args.persistent_workers,
        pin_memory_device=args.pin_memory_device)

    if args.train_config:
        save_name = train_cfg.get("model", {}).get("name", args.model)
    else:
        save_name = args.model

    # --- 组装 callbacks / metrics（不配则为空，训练流程与旧版一致）---
    from .callbacks import (CheckpointCallback, EarlyStopping, LoggingCallback,
                           TensorBoardCallback)
    callbacks: list = []
    metrics = None
    if args.metrics:
        metrics = {m.strip(): build_metric(m.strip())
                   for m in args.metrics.split(",") if m.strip()}
    hparams = {"model": save_name, "loss": loss_name, "lr": args.lr,
               "batch_size": args.batch_size}
    if args.tensorboard_dir:
        callbacks.append(TensorBoardCallback(args.tensorboard_dir,
                                            hparams=hparams))
    if args.early_stopping_patience > 0:
        callbacks.append(EarlyStopping(
            patience=args.early_stopping_patience))
    use_cb_ckpt = bool(args.checkpoint_dir)
    callbacks.append(LoggingCallback())  # 每 epoch 打印（与旧版一致）
    if use_cb_ckpt:
        callbacks.append(CheckpointCallback(
            args.checkpoint_dir, save_best=args.checkpoint_best))
    # else 分支：默认行为（与旧版一致），每 epoch 存 ckpt 到 save-dir，
    # 由下面的 `if rank == 0 and not use_cb_ckpt` 处理。

    cbs = CallbackList(callbacks)
    train_state = {"epoch": -1, "model": model, "optimizer": optimizer,
                   "metrics": {}, "logs": {}, "stop_training": False,
                   "loss": 0.0, "batch_idx": 0}
    cbs.on_train_begin(train_state)
    for epoch in range(args.epochs):
        avg_loss, state = train_one_epoch(
            model, loader, optimizer, device, loss_name, loss_params,
            epoch=epoch, callbacks=callbacks, metrics=metrics)
        if rank == 0 and not use_cb_ckpt:
            # 旧版默认行为：打印 + 每 epoch 存 ckpt（CheckpointCallback 接管时跳过）
            os.makedirs(args.save_dir, exist_ok=True)
            raw = model.module if args.distributed else model
            torch.save(raw.state_dict(),
                       os.path.join(args.save_dir, f"{save_name}_e{epoch}.pt"))
        if state.get("stop_training"):
            if rank == 0:
                print(f"early stopping at epoch={epoch}", flush=True)
            break
    cbs.on_train_end(train_state)

    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
