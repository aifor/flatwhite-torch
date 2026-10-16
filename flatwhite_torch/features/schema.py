# -*- coding: utf-8 -*-
"""框架无关的特征 schema 定义。

对应原 flatwhite（TF 版）中 helper/config/fea_types.py 的特征类型语义，
以及 data_io/fea_conf/*.py 的特征配置语义，但不依赖任何深度学习框架。

特征类型：
    SPARSE    - 稀疏类别特征（可多值），parquet 中存为 list<int64> 或 list<string>
    DENSE     - 连续数值特征，parquet 中存为 list<float> 或标量 float
    SEQ       - 变长序列特征，parquet 中存为 list<int64>（变长），读取后 pad/trunc
    IDENTITY  - 整数 ID 特征，parquet 中存为标量 int64
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import IntEnum
from typing import Any, Dict, List, Optional


class FeatureType(IntEnum):
    """特征大类，对齐原 flatwhite fea_types.py。"""
    SPARSE = 0
    DENSE = 1
    SEQ = 2
    IDENTITY = 3


class ValueType(IntEnum):
    """特征值的数据类型。"""
    INT64 = 0
    FLOAT32 = 1
    STRING = 2


@dataclass
class FeatureSpec:
    """单个特征的定义。

    Attributes:
        name: 特征名，对应 parquet 列名。
        feature_type: 特征大类。
        value_type: 特征值类型。
        group: 特征分组（如 user_profile / obj_info 等），用于模型侧按组组织。
        hash_bucket: 稀疏特征的哈希桶大小（类别特征做 embedding 时用）。
        max_len: 序列特征的最大长度，超长截断、不足补 0。
        transform: 连续特征的变换方式（见 features/transforms.py，如 "log"）。
        transform_params: 变换的额外参数。
        is_label / is_treat: 是否为标签/实验分组列。
    """
    name: str
    feature_type: FeatureType
    value_type: ValueType = ValueType.INT64
    group: str = "default"
    hash_bucket: int = 100000
    max_len: int = 20
    transform: str = "identity"
    transform_params: Dict[str, Any] = field(default_factory=dict)
    dtype_str: str = ""  # 可选：强制指定输出 dtype（如 "int32"）


@dataclass
class LabelSpec:
    """标签列定义。"""
    name: str = "label"
    value_type: ValueType = ValueType.FLOAT32
    task: str = "binary"  # binary / regression / multiclass


@dataclass
class FeatureSchema:
    """一整套特征配置。

    包含：特征列表、标签定义、分区列、过滤条件。
    由 configs/*.yaml 加载（见 features/config.py）。

    多任务场景：主标签用 label，其余任务的标签列放在 extra_labels，
    数据链路会把它们拼成 batch["label:<name>"]。
    """
    features: List[FeatureSpec] = field(default_factory=list)
    label: LabelSpec = field(default_factory=LabelSpec)
    extra_labels: List[LabelSpec] = field(default_factory=list)
    partition_cols: List[str] = field(default_factory=list)
    # 样本过滤条件：[(列名, 操作符, 值)]，如 [("is_train", "==", 1)]
    # 会被下推到 parquet 读取层做谓词过滤。
    filters: List[tuple] = field(default_factory=list)
    # TFRecord 字段映射（TFRecordParser 用）：
    #   {<schema 特征/标签名>: {"key": <Example 内 key>,
    #                          "kind": "bytes"|"int"|"float",
    #                          "multi": true|false}}
    # 未配置的特征走默认映射（key=特征名，kind 按 value_type 推导）。
    # Avro 字段映射（AvroParser 用）：
    #   {<schema 特征/标签名>: {"field": <record 内字段名>,
    #                          "kind": "bytes"|"int"|"float",
    #                          "multi": true|false}}
    # 未配置的特征走默认映射（field=特征名，kind 按 value_type 推导）。
    tfrecord_fields: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    avro_fields: Dict[str, Dict[str, Any]] = field(default_factory=dict)

    def get(self, name: str) -> Optional[FeatureSpec]:
        for f in self.features:
            if f.name == name:
                return f
        return None

    def by_type(self, feature_type: FeatureType) -> List[FeatureSpec]:
        return [f for f in self.features if f.feature_type == feature_type]

    @property
    def sparse(self) -> List[FeatureSpec]:
        return self.by_type(FeatureType.SPARSE)

    @property
    def dense(self) -> List[FeatureSpec]:
        return self.by_type(FeatureType.DENSE)

    @property
    def seq(self) -> List[FeatureSpec]:
        return self.by_type(FeatureType.SEQ)

    @property
    def identity(self) -> List[FeatureSpec]:
        return self.by_type(FeatureType.IDENTITY)

    @property
    def feature_names(self) -> List[str]:
        return [f.name for f in self.features]

    @property
    def label_names(self) -> List[str]:
        """全部标签列名：主标签 + extra_labels（多任务用）。"""
        return [self.label.name] + [l.name for l in self.extra_labels]

    def to_arrow_projection(self) -> List[str]:
        """返回读取 parquet 时需要投列的列名（含标签列和分区列）。"""
        cols = self.feature_names + self.label_names
        for c in self.partition_cols:
            if c not in cols:
                cols.append(c)
        return cols
