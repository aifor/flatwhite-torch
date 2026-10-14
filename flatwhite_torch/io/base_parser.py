# -*- coding: utf-8 -*-
"""数据解析器抽象。

对齐原 flatwhite data_io/base_dataparser.py 的 BaseDataParser 语义：
负责"读数据、解析单行、过滤样本"，但把框架（TF）相关的部分剥离，
只保留和框架无关的接口：

    - list_partitions()  -> 可用的数据分区
    - iter_batches()      -> 按批次产出原始行（dict of column -> list）
    - parse_row()         -> 单行解析/变换（由具体 parser 实现）
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, Iterator, List, Optional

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
