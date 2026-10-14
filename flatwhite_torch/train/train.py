# -*- coding: utf-8 -*-
"""torch 版训练入口骨架。

用法（单机）：
    python -m flatwhite_torch.train.train \
        --schema configs/example_schema.yaml \
        --data-root /data/train \
        --model wdl --epochs 3 --batch-size 1024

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

from ..losses import binary_ce_with_logits, inbatch_softmax_loss
from ..models import DSSM, WideAndDeep
from .dataloader import build_from_schema
from ..data.dataset import ParquetIterableDataset, collate_batch
from ..features.config import schema_from_yaml
from ..io.parquet_parser import ParquetParser
from functools import partial
from torch.utils.data import DataLoader

MODEL_BUILDERS = {
    "wdl": WideAndDeep,
    "dssm": DSSM,
}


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
                    device: torch.device, model_name: str) -> float:
    model.train()
    total_loss, n_batches = 0.0, 0
    for batch in loader:
        batch = {k: v.to(device) for k, v in batch.items()}
        out = model(batch)
        if model_name == "wdl":
            loss = binary_ce_with_logits(out["logit"], batch["label"])
        elif model_name == "dssm":
            loss = inbatch_softmax_loss(out["user_vec"], out["item_vec"])
        else:
            raise ValueError(model_name)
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
    ap.add_argument("--model", default="wdl", choices=list(MODEL_BUILDERS))
    ap.add_argument("--model-config", default="",
                    help="模型超参 JSON 文件（可选）")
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
    schema = schema_from_yaml(args.schema)
    model_cfg = {}
    if args.model_config:
        with open(args.model_config, encoding="utf-8") as fp:
            model_cfg = json.load(fp)
    model = MODEL_BUILDERS[args.model](schema, model_cfg).to(device)
    if args.distributed:
        model = DDP(model, device_ids=[rank])

    loader = build_loader_for_rank(
        args.schema, args.data_root, args.batch_size, args.num_workers,
        rank, world_size)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

    for epoch in range(args.epochs):
        avg_loss = train_one_epoch(model, loader, optimizer, device,
                                   args.model)
        if rank == 0:
            print(f"epoch={epoch} avg_loss={avg_loss:.4f}", flush=True)
            os.makedirs(args.save_dir, exist_ok=True)
            raw = model.module if args.distributed else model
            torch.save(raw.state_dict(),
                       os.path.join(args.save_dir, f"{args.model}_e{epoch}.pt"))

    if args.distributed:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
