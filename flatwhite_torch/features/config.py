# -*- coding: utf-8 -*-
"""从 YAML 配置文件加载 FeatureSchema。

YAML 格式示例（见 configs/example_schema.yaml）：

    label:
      name: label
      task: binary
    partition_cols: [dt]
    filters:
      - [is_train, "==", 1]
    features:
      - name: user_id
        type: sparse
        value_type: int64
        group: user_profile
        hash_bucket: 1000000
      - name: click_seq
        type: seq
        value_type: int64
        max_len: 50
"""

from __future__ import annotations

from typing import Any, Dict

import yaml

from .schema import FeatureSchema, FeatureSpec, FeatureType, LabelSpec, ValueType

_TYPE_MAP = {
    "sparse": FeatureType.SPARSE,
    "dense": FeatureType.DENSE,
    "seq": FeatureType.SEQ,
    "identity": FeatureType.IDENTITY,
}

_VALUE_MAP = {
    "int64": ValueType.INT64,
    "int": ValueType.INT64,
    "float32": ValueType.FLOAT32,
    "float": ValueType.FLOAT32,
    "string": ValueType.STRING,
    "str": ValueType.STRING,
}


def _as_feature_type(v: Any) -> FeatureType:
    if isinstance(v, FeatureType):
        return v
    return _TYPE_MAP[str(v).lower()]


def _as_value_type(v: Any) -> ValueType:
    if isinstance(v, ValueType):
        return v
    return _VALUE_MAP[str(v).lower()]


def schema_from_dict(cfg: Dict[str, Any]) -> FeatureSchema:
    """从 dict 构建 FeatureSchema。"""
    label_cfg = cfg.get("label", {}) or {}
    label = LabelSpec(
        name=label_cfg.get("name", "label"),
        value_type=_as_value_type(label_cfg.get("value_type", "float32")),
        task=label_cfg.get("task", "binary"),
    )
    features = []
    for f in cfg.get("features", []) or []:
        features.append(
            FeatureSpec(
                name=f["name"],
                feature_type=_as_feature_type(f["type"]),
                value_type=_as_value_type(f.get("value_type", "int64")),
                group=f.get("group", "default"),
                hash_bucket=int(f.get("hash_bucket", 100000)),
                max_len=int(f.get("max_len", 20)),
                transform=str(f.get("transform", "identity")),
                transform_params=dict(f.get("transform_params", {}) or {}),
                dtype_str=str(f.get("dtype_str", "")),
            )
        )
    filters = [tuple(x) for x in (cfg.get("filters", []) or [])]
    extra_labels = []
    for lc in cfg.get("extra_labels", []) or []:
        extra_labels.append(
            LabelSpec(
                name=lc.get("name", "label"),
                value_type=_as_value_type(lc.get("value_type", "float32")),
                task=lc.get("task", "binary"),
            )
        )
    return FeatureSchema(
        features=features,
        label=label,
        extra_labels=extra_labels,
        partition_cols=list(cfg.get("partition_cols", []) or []),
        filters=filters,
        tfrecord_fields=dict(cfg.get("tfrecord_fields", {}) or {}),
        avro_fields=dict(cfg.get("avro_fields", {}) or {}),
    )


def schema_from_yaml(path: str) -> FeatureSchema:
    """从 YAML 文件构建 FeatureSchema。"""
    with open(path, "r", encoding="utf-8") as fp:
        cfg = yaml.safe_load(fp)
    return schema_from_dict(cfg or {})
