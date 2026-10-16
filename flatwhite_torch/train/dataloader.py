# -*- coding: utf-8 -*-
"""训练数据流水线组装：schema -> parser -> dataset -> DataLoader。

用法：
    from flatwhite_torch.train.dataloader import build_dataloader
    loader = build_dataloader("configs/example_schema.yaml",
                              "/data/train", batch_size=1024, num_workers=4)
    for batch in loader:
        ...  # batch: dict of tensors

数据格式：data_format="parquet"（默认）、"tfrecord" 或 "avro"；
TFRecord 时 data_root 可以是目录或单个 .tfrecord 文件，
字段映射走 schema.tfrecord_fields（YAML 可配）。
"""

from __future__ import annotations

from functools import partial
from typing import List, Optional

import torch
from torch.utils.data import DataLoader

from ..data.dataset import BaseIterableDataset, collate_batch
from ..features.config import schema_from_yaml
from ..features.schema import FeatureSchema
from ..io.base_parser import BaseParser
from ..io.parquet_parser import ParquetParser
from ..io.tfrecord_parser import TFRecordParser
from ..io.avro_parser import AvroParser


def resolve_pin_memory(pin_memory: Optional[bool]) -> bool:
    """pin_memory=None 时：有 CUDA 则 True，否则 False。"""
    if pin_memory is None:
        return torch.cuda.is_available()
    return bool(pin_memory)


def loader_kwargs(num_workers: int,
                  prefetch_factor: int = 2,
                  pin_memory: Optional[bool] = None,
                  persistent_workers: Optional[bool] = None,
                  pin_memory_device: str = "") -> dict:
    """组装 DataLoader 的预读取相关参数。

    - prefetch_factor：每个 worker 预取的 batch 数（num_workers=0 时不可设）。
    - pin_memory：默认有 CUDA 时 True，否则 False（锁页内存加速 H2D 拷贝）。
    - persistent_workers：默认 num_workers>0 时 True（worker 常驻，
      避免每个 epoch 重启进程的开销；IterableDataset 多 epoch 训练建议开）。
    """
    kw: dict = {}
    if num_workers and num_workers > 0:
        kw["prefetch_factor"] = prefetch_factor
        kw["persistent_workers"] = (num_workers > 0
                                    if persistent_workers is None
                                    else bool(persistent_workers))
    kw["pin_memory"] = resolve_pin_memory(pin_memory)
    if pin_memory_device:
        kw["pin_memory_device"] = pin_memory_device
    return kw


def build_parser(schema: FeatureSchema, data_root: str,
                 data_format: str = "parquet",
                 parser_kwargs: Optional[dict] = None) -> BaseParser:
    """按数据格式构建 parser。"""
    parser_kwargs = parser_kwargs or {}
    if data_format == "parquet":
        return ParquetParser(schema, data_root, **parser_kwargs)
    if data_format == "tfrecord":
        return TFRecordParser(schema, data_root, **parser_kwargs)
    if data_format == "avro":
        return AvroParser(schema, data_root, **parser_kwargs)
    raise ValueError(f"不支持的 data_format: {data_format}")


def build_dataloader(schema_path: str, data_root: str,
                     batch_size: int = 1024,
                     num_workers: int = 4,
                     partitions: Optional[List[str]] = None,
                     batch_rows: int = 4096,
                     shuffle_files: bool = True,
                     data_format: str = "parquet",
                     parser_kwargs: Optional[dict] = None,
                     prefetch_factor: int = 2,
                     pin_memory: Optional[bool] = None,
                     persistent_workers: Optional[bool] = None,
                     pin_memory_device: str = "") -> DataLoader:
    """组装完整的训练 DataLoader。"""
    schema = schema_from_yaml(schema_path)
    parser = build_parser(schema, data_root, data_format, parser_kwargs)
    dataset = BaseIterableDataset(
        parser, schema,
        batch_rows=batch_rows,
        partitions=partitions,
        shuffle_files=shuffle_files,
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=partial(collate_batch, schema=schema),
        # IterableDataset 不支持 shuffle=True；文件级 shuffle 由 dataset 负责
        **loader_kwargs(num_workers, prefetch_factor, pin_memory,
                        persistent_workers, pin_memory_device),
    )


def build_from_schema(schema: FeatureSchema, data_root: str,
                      batch_size: int = 1024,
                      num_workers: int = 4,
                      partitions: Optional[List[str]] = None,
                      data_format: str = "parquet",
                      parser_kwargs: Optional[dict] = None,
                      prefetch_factor: int = 2,
                      pin_memory: Optional[bool] = None,
                      persistent_workers: Optional[bool] = None,
                      pin_memory_device: str = "") -> DataLoader:
    """直接用 FeatureSchema 对象组装 DataLoader（不经过 YAML）。"""
    parser = build_parser(schema, data_root, data_format, parser_kwargs)
    dataset = BaseIterableDataset(parser, schema, partitions=partitions)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=partial(collate_batch, schema=schema),
        **loader_kwargs(num_workers, prefetch_factor, pin_memory,
                        persistent_workers, pin_memory_device),
    )
