# -*- coding: utf-8 -*-
"""parquet 数据解析器。

基于 pyarrow.dataset 实现，对齐原 flatwhite 的 tfrecord/avro parser 语义，
同时利用 parquet 的列式存储优势：

    1. 分区裁剪（partition pruning）：只扫描指定的 hive 分区目录，
       原 flatwhite 的"样本目录日期通配"逻辑在这里落地。
    2. 投列裁剪（column projection）：只读取 schema 中定义的列，
       不读整行。
    3. 谓词下推（predicate pushdown）：schema.filters 中的样本过滤条件
       （如 is_train == 1）直接下推到 parquet 读取层，
       原 flatwhite 的 use_filter 语义。
    4. 按 row group 批读：一次读一个或多个 row group，
       减少 IO 请求次数；同时暴露 row group 级别的分片信息，
       供 torch DataLoader 的多 worker 并行读取（见 data/dataset.py）。

分区目录约定（hive 风格）：
    <data_root>/dt=2026-10-14/part-0000.parquet
"""

from __future__ import annotations

import os
from typing import Dict, Iterator, List, Optional, Tuple

import pyarrow as pa
import pyarrow.dataset as ds
import pyarrow.parquet as pq

from ..features.schema import FeatureSchema
from .base_parser import BaseParser

# 过滤操作符 -> pyarrow dataset 表达式
_OPS = {
    "==": lambda f, v: f == v,
    "!=": lambda f, v: f != v,
    ">": lambda f, v: f > v,
    ">=": lambda f, v: f >= v,
    "<": lambda f, v: f < v,
    "<=": lambda f, v: f <= v,
}


def build_filter_expr(filters: List[tuple]):
    """把 [(列, 操作符, 值)] 转成 pyarrow 的 filter 表达式。"""
    expr = None
    for col, op, val in filters:
        if op not in _OPS:
            raise ValueError(f"不支持的过滤操作符: {op}")
        term = _OPS[op](ds.field(col), val)
        expr = term if expr is None else (expr & term)
    return expr


class ParquetParser(BaseParser):
    """parquet 解析器。"""

    def __init__(self, schema: FeatureSchema, data_root: str,
                 partitioning: str = "hive"):
        super().__init__(schema, data_root)
        self._dataset = ds.dataset(
            data_root,
            format="parquet",
            partitioning=partitioning,
        )
        self._columns = schema.to_arrow_projection()
        # hive 分区列是目录编码的，不在 parquet 文件内部，读文件时要剔除
        self._file_columns = [c for c in self._columns
                              if c not in set(schema.partition_cols)]
        self._filter = build_filter_expr(schema.filters) if schema.filters else None

    # ------------------------------------------------------------------
    # 分区相关
    # ------------------------------------------------------------------
    def list_partitions(self) -> List[str]:
        """列出数据根目录下的分区目录（hive 风格，如 dt=2026-10-14）。"""
        parts = []
        for name in sorted(os.listdir(self.data_root)):
            full = os.path.join(self.data_root, name)
            if os.path.isdir(full) and "=" in name:
                parts.append(name)
        return parts

    # ------------------------------------------------------------------
    # row group 级别的读取计划（供多 worker 分片）
    # ------------------------------------------------------------------
    def plan_row_groups(self, partitions: Optional[List[str]] = None,
                        row_groups_per_task: int = 1) -> List[Tuple[str, List[int]]]:
        """生成读取计划：[(parquet 文件路径, [row_group 索引...]), ...]。

        Dataset 的每个 worker 按计划分片，实现并行读取。
        """
        plan: List[Tuple[str, List[int]]] = []
        for frag in self._dataset.get_fragments(filter=self._filter):
            path = frag.path
            if partitions:
                # 只保留指定分区的文件
                rel = os.path.relpath(path, self.data_root)
                part_dir = rel.split(os.sep)[0]
                if part_dir not in partitions:
                    continue
            n_rg = frag.num_row_groups
            groups = list(range(n_rg))
            for i in range(0, len(groups), row_groups_per_task):
                plan.append((path, groups[i:i + row_groups_per_task]))
        return plan

    # ------------------------------------------------------------------
    # 批读
    # ------------------------------------------------------------------
    def iter_batches(self, batch_rows: int = 4096,
                     partitions: Optional[List[str]] = None) -> Iterator[Dict[str, list]]:
        """按批次产出原始行（dict：列名 -> 值列表）。"""
        plan = self.plan_row_groups(partitions)
        yield from self._iter_plan(plan, batch_rows)

    def iter_plan(self, plan: List[Tuple[str, List[int]]],
                 batch_rows: int = 4096) -> Iterator[Dict[str, list]]:
        """按指定的 row group 计划产出批次（供多 worker 分片使用）。"""
        yield from self._iter_plan(plan, batch_rows)

    def _iter_plan(self, plan: List[Tuple[str, List[int]]],
                   batch_rows: int) -> Iterator[Dict[str, list]]:
        for path, row_groups in plan:
            pf = pq.ParquetFile(path)
            table = pf.read_row_groups(row_groups, columns=self._file_columns)
            table = self._attach_partition_cols(table, path)
            if self._filter is not None:
                table = table.filter(self._filter)
            if table.num_rows == 0:
                continue
            offset = 0
            while offset < table.num_rows:
                sl = table.slice(offset, batch_rows)
                yield {name: sl.column(name).to_pylist()
                       for name in sl.column_names}
                offset += batch_rows

    def _attach_partition_cols(self, table, path: str):
        """把 hive 分区列（如 dt=2026-10-14）作为常量列补回 table。"""
        if not self.schema.partition_cols:
            return table
        rel = os.path.relpath(path, self.data_root)
        kv = {}
        for part in rel.split(os.sep)[:-1]:
            if "=" in part:
                k, v = part.split("=", 1)
                kv[k] = v
        for col in self.schema.partition_cols:
            if col not in table.column_names and col in kv:
                table = table.append_column(
                    col, pa.array([kv[col]] * table.num_rows))
        return table

    def row_count(self, partitions: Optional[List[str]] = None) -> int:
        """返回（过滤后的）样本总数。"""
        plan = self.plan_row_groups(partitions)
        total = 0
        for path, row_groups in plan:
            pf = pq.ParquetFile(path)
            table = pf.read_row_groups(
                row_groups, columns=self._file_columns)
            table = self._attach_partition_cols(table, path)
            if self._filter is not None:
                table = table.filter(self._filter)
            total += table.num_rows
        return total
