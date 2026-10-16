# -*- coding: utf-8 -*-
"""torch IterableDataset：从 parser 流式读取并做 CPU 预处理。

设计要点：
    1. 多 worker 并行：每个 worker 在 __iter__ 里用
       torch.utils.data.get_worker_info() 取 worker_id / num_workers，
       对 parser.plan_row_groups() 的读取计划按 worker 分片，
       每个 worker 只读属于自己的计划单元子集
       （parquet 按 (文件, row_group) 分片；TFRecord 按文件分片）。
    2. 单 worker / num_workers=0 时读全量计划。
    3. 每行经过 transforms 做 CPU 预处理：
       sparse -> 哈希 id 列表；dense -> transform 后 float；
       seq -> pad/trunc 到 max_len；identity -> int。
    4. collate_batch 把一个样本列表拼成模型输入的 batch dict：
       sparse  -> (B, Ls) LongTensor + lengths（变长多值，按 batch 内最大长度 pad）
       dense   -> (B, Nd) FloatTensor
       seq     -> (B, max_len) LongTensor + mask
       identity-> (B, Ni) LongTensor
       label   -> (B,) FloatTensor（主标签）
       label:<name> -> (B,) FloatTensor（extra_labels，多任务用）

parser 只需产出与 ParquetParser 相同的行格式（Dict[str, list]，
key 为 schema 特征名/标签名），并实现 plan_row_groups/iter_plan。
"""

from __future__ import annotations

from typing import Dict, Iterator, List, Optional

import numpy as np
import torch
from torch.utils.data import IterableDataset

from ..features.schema import FeatureSchema, FeatureSpec, FeatureType, ValueType
from ..io.base_parser import BaseParser
from . import transforms as T


def _to_int_list(values, spec: FeatureSpec) -> List[int]:
    return T.hash_sparse_ids(list(values) if values is not None else [], spec)


class BaseIterableDataset(IterableDataset):
    """通用流式数据集：parser + schema + CPU 预处理。

    ParquetIterableDataset 是它的历史名称（别名保留）；
    TFRecord 用 TFRecordIterableDataset（同样是别名）。
    """

    def __init__(self, parser: BaseParser, schema: FeatureSchema,
                 batch_rows: int = 4096,
                 partitions: Optional[List[str]] = None,
                 row_groups_per_task: int = 1,
                 shuffle_files: bool = False):
        super().__init__()
        self.parser = parser
        self.schema = schema
        self.batch_rows = batch_rows
        self.partitions = partitions
        self.row_groups_per_task = row_groups_per_task
        self.shuffle_files = shuffle_files

    def _my_plan(self):
        plan = self.parser.plan_row_groups(
            self.partitions, self.row_groups_per_task)
        worker = torch.utils.data.get_worker_info()
        if worker is not None and worker.num_workers > 1:
            plan = plan[worker.id::worker.num_workers]
        if self.shuffle_files:
            import random
            random.shuffle(plan)
        return plan

    def __iter__(self) -> Iterator[Dict]:
        for raw in self.parser.iter_plan(self._my_plan(), self.batch_rows):
            n = len(raw[self.schema.label.name])
            for i in range(n):
                yield self._parse_row(raw, i)

    def _parse_row(self, raw: Dict[str, list], i: int) -> Dict:
        row = {"label": float(raw[self.schema.label.name][i])}
        # 多任务标签：batch["label:<name>"]
        for ls in self.schema.extra_labels:
            row[f"label:{ls.name}"] = float(raw[ls.name][i])
        for spec in self.schema.features:
            v = raw[spec.name][i]
            if spec.feature_type == FeatureType.SPARSE:
                row[spec.name] = _to_int_list(v, spec)
            elif spec.feature_type == FeatureType.DENSE:
                row[spec.name] = T.transform_dense(v, spec)
            elif spec.feature_type == FeatureType.SEQ:
                row[spec.name] = T.parse_seq(v, spec)
            elif spec.feature_type == FeatureType.IDENTITY:
                row[spec.name] = int(v) if v is not None else 0
        return row


class ParquetIterableDataset(BaseIterableDataset):
    """向后兼容别名：原 parquet 数据集类名，行为与 BaseIterableDataset 一致。"""


class TFRecordIterableDataset(BaseIterableDataset):
    """TFRecord 数据集别名（parser 传 TFRecordParser），行为与基类一致。"""


class AvroIterableDataset(BaseIterableDataset):
    """Avro 数据集别名（parser 传 AvroParser），行为与基类一致。"""


def collate_batch(rows: List[Dict], schema: FeatureSchema) -> Dict[str, torch.Tensor]:
    """把样本列表拼成 batch tensor dict。"""
    batch: Dict[str, torch.Tensor] = {}
    batch["label"] = torch.tensor([r["label"] for r in rows],
                                  dtype=torch.float32)
    for ls in schema.extra_labels:
        key = f"label:{ls.name}"
        batch[key] = torch.tensor([r[key] for r in rows], dtype=torch.float32)

    for spec in schema.sparse:
        seqs = [r[spec.name] for r in rows]
        max_l = max(1, max(len(s) for s in seqs))
        padded = [s + [0] * (max_l - len(s)) for s in seqs]
        batch[f"sparse:{spec.name}"] = torch.tensor(padded, dtype=torch.long)
        batch[f"sparse:{spec.name}:len"] = torch.tensor(
            [len(s) for s in seqs], dtype=torch.long)

    if schema.dense:
        dense = np.stack(
            [np.concatenate([np.atleast_1d(r[s.name]).astype(np.float32)
                             for s in schema.dense]) for r in rows]
        )
        batch["dense"] = torch.from_numpy(dense)

    for spec in schema.seq:
        seqs = [r[spec.name] for r in rows]  # 已在 dataset 侧 pad 到 max_len
        batch[f"seq:{spec.name}"] = torch.tensor(seqs, dtype=torch.long)
        mask = [[1 if x != 0 else 0 for x in s] for s in seqs]
        batch[f"seq:{spec.name}:mask"] = torch.tensor(mask, dtype=torch.float32)

    if schema.identity:
        ident = [[r[s.name] for s in schema.identity] for r in rows]
        batch["identity"] = torch.tensor(ident, dtype=torch.long)

    return batch
