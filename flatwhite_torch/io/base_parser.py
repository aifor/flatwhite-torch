# -*- coding: utf-8 -*-
"""数据解析器抽象。

对齐原 flatwhite data_io/base_dataparser.py 的 BaseDataParser 语义：
负责"读数据、解析单行、过滤样本"，但把框架（TF）相关的部分剥离，
只保留和框架无关的接口：

    - list_partitions()  -> 可用的数据分区
    - iter_batches()      -> 按批次产出原始行（dict of column -> list）
    - parse_row()         -> 单行解析/变换（由具体 parser 实现）

多 worker 并行读取约定（data/dataset.py 依赖）：
    - plan_row_groups()   -> 读取计划 [(单元标识, [单元内分片...]), ...]，
      Dataset 按计划分片，每个 worker 只读自己的单元子集
      （parquet 按 row group 分片；TFRecord 按文件分片，
      其 row_groups_per_task 参数语义为 files_per_task）
    - iter_plan()         -> 按指定计划产出批次
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterator, List, Optional, Tuple

from ..features.schema import FeatureSchema


class BaseParser(ABC):
    """数据解析器基类。"""

    def __init__(self, schema: FeatureSchema, data_root: str):
        self.schema = schema
        self.data_root = data_root

    @abstractmethod
    def list_partitions(self) -> List[str]:
        """列出可用的数据分区（如 hive 分区目录）。"""

    @abstractmethod
    def iter_batches(self, batch_rows: int = 4096,
                     partitions: Optional[List[str]] = None) -> Iterator[Dict[str, list]]:
        """按批次产出原始行。

        每个 batch 是一个 dict：列名 -> 该列本 batch 的值列表。
        包含特征列、标签列和分区列。
        """

    def row_count(self, partitions: Optional[List[str]] = None) -> Optional[int]:
        """返回样本总数（可选实现）。"""
        return None

    def plan_row_groups(self, partitions: Optional[List[str]] = None,
                        row_groups_per_task: int = 1
                        ) -> List[Tuple[str, List[int]]]:
        """生成读取计划（多 worker 分片用），见模块 docstring。

        默认抛 NotImplementedError；需要多 worker 并行的 parser 实现它。
        """
        raise NotImplementedError(
            f"{type(self).__name__} 未实现 plan_row_groups")

    def iter_plan(self, plan: List[Tuple[str, List[int]]],
                 batch_rows: int = 4096) -> Iterator[Dict[str, list]]:
        """按 plan_row_groups 的计划产出批次。默认实现退化为全量 iter_batches。"""
        yield from self.iter_batches(batch_rows=batch_rows)
