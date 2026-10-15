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

import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel as DDP

from ..models.registry import (MODELS, build_from_config, build_loss,
                         build_model, build_optimizer)
from ..models import DSSM, WideAndDeep  # noqa: F401（触发模型注册）
from .dataloader import build_from_schema
from ..data.dataset import ParquetIterableDataset, collate_batch
from ..features.config import schema_from_yaml
from ..io.parquet_parser import ParquetParser
from functools import partial
from torch.utils.data import DataLoader

# 损失名 -> 从 batch/model 输出取值的映射（新增损失时在这里加一行即可）
RANK_LOSSES = {"binary_ce", "bce", "bce_with_aux", "focal", "bound_bce",
               "mse", "huber"}
DEFAULT_LOSS = {"wdl": "binary_ce", "dssm": "inbatch_softmax"}


def build_loader_for_rank(schema_path: str, data_root: str, batch_size: int,
                          num_workers: int, rank: int, world_size: int,
                          partitions=None) -> DataLoader:
    """按 rank 对 row group 计划做分片，避免多卡重复读同一数据。"""
    from ..features.schema import FeatureSchema  # noqa
    schema = schema_from_yaml(schema_path)
    parser = ParquetParser(schema, data_root)
    dataset = ParquetIterableDataset(parser, schema, partitions=partitions)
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
                      collate_fn=partial(collate_batch, schema=schema))


def train_one_epoch(model: nn.Module, loader: DataLoader,
                    optimizer: torch.optim.Optimizer,
                    device: torch.device, loss_name: str,
                    loss_params: dict) -> float:
    """训练一个 epoch。loss_name 走 LOSSES 注册表，不再按模型名硬编码。"""
    model.train()
    # aux_loss_weight 单独取出，避免和 loss_params 里同名参数双绑定
    loss_params = dict(loss_params)
    aux_w = float(loss_params.pop("aux_loss_weight", 1.0))
    loss_fn = build_loss(loss_name, **loss_params)
    total_loss, n_batches = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch)
        if loss_name in RANK_LOSSES:
            if loss_name == "bce_with_aux" and "aux_loss" in out:
                # DIEN auxiliary loss：模型在 out["aux_loss"] 里给出，
                # 这里按 aux_loss_weight 加权并入主损失
                loss = loss_fn(out["logit"], batch["label"],
                               aux_loss=out["aux_loss"],
                               aux_loss_weight=aux_w)
            else:
                loss = loss_fn(out["logit"], batch["label"])
        elif loss_name == "inbatch_softmax":
            loss = loss_fn(out["user_vec"], out["item_vec"])
        else:
            raise ValueError(f"train_one_epoch 不支持的损失: {loss_name}")
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        n_batches += 1
    return total_loss / max(n_batches, 1)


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
        rank, world_size)

    if args.train_config:
        save_name = train_cfg.get("model", {}).get("name", args.model)
    else:
        save_name = args.model
    for epoch in range(args.epochs):
        avg_loss = train_one_epoch(model, loader, optimizer, device,
                                   loss_name, loss_params)
        if rank == 0:
            print(f"epoch={epoch} avg_loss={avg_loss:.4f}", flush=True)
            os.makedirs(args.save_dir, exist_ok=True)
            raw = model.module if args.distributed else model
            torch.save(raw.state_dict(),
                       os.path.join(args.save_dir, f"{save_name}_e{epoch}.pt"))

    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
