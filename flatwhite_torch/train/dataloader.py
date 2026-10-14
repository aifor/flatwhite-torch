# -*- coding: utf-8 -*-
"""训练数据流水线组装：schema -> parser -> dataset -> DataLoader。

用法：
    from flatwhite_torch.train.dataloader import build_dataloader
    loader = build_dataloader("configs/example_schema.yaml",
                              "/data/train", batch_size=1024, num_workers=4)
    for batch in loader:
        ...  # batch: dict of tensors
"""

from __future__ import annotations

from functools import partial
from typing import List, Optional

from torch.utils.data import DataLoader

from ..data.dataset import ParquetIterableDataset, collate_batch
from ..features.config import schema_from_yaml
from ..features.schema import FeatureSchema
from ..io.parquet_parser import ParquetParser


def build_dataloader(schema_path: str, data_root: str,
                     batch_size: int = 1024,
                     num_workers: int = 4,
                     partitions: Optional[List[str]] = None,
                     batch_rows: int = 4096,
                     shuffle_files: bool = True) -> DataLoader:
    """组装完整的训练 DataLoader。"""
    schema = schema_from_yaml(schema_path)
    parser = ParquetParser(schema, data_root)
    dataset = ParquetIterableDataset(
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
    )


def build_from_schema(schema: FeatureSchema, data_root: str,
                      batch_size: int = 1024,
                      num_workers: int = 4,
                      partitions: Optional[List[str]] = None) -> DataLoader:
    """直接用 FeatureSchema 对象组装 DataLoader（不经过 YAML）。"""
    parser = ParquetParser(schema, data_root)
    dataset = ParquetIterableDataset(parser, schema, partitions=partitions)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        num_workers=num_workers,
        collate_fn=partial(collate_batch, schema=schema),
    )
