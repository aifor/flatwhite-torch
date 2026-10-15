# -*- coding: utf-8 -*-
"""TFRecord 数据解析器（纯 Python 实现，不依赖 tensorflow）。

背景：原 flatwhite 训练数据是 TFRecord；torch 迁移后只支持了 parquet，
这里补上 TFRecord 读取能力，下游 dataset/collate 零改动。

文件格式（与 TF 一致）：
    每条 record = uint64 LE 数据长度 + uint32 LE 长度 masked-CRC +
                 数据 + uint32 LE 数据 masked-CRC。
    masked-CRC 语义：mask(crc32(x)) = ((crc>>15)|(crc<<17)) + 0xA282EAD8。

Example 解析：手写最小 protobuf wire 解析器，只支持
tf.train.Example / Features / Feature / BytesList / FloatList / Int64List，
不依赖 protobuf/tensorflow 包。

字段映射：FeatureSchema.tfrecord_fields（YAML 可配）：
    tfrecord_fields:
      user_id: {key: user_id, kind: bytes}   # kind: bytes|int|float
      price:   {key: price,   kind: float}
    未配置的特征走默认映射：key = schema 特征名，
    kind 按 value_type 推导（string->bytes，int64->int，float32->float）；
    sparse/seq/dense 取多值（list），identity/label 取单值（标量）。

分片：TFRecord 没有 row group，按文件分片。
plan_row_groups 的 row_groups_per_task 参数在此语义为 files_per_task
（每个 plan 单元含多少个文件），供 DataLoader 多 worker 按单元分片。
"""

from __future__ import annotations

import binascii
import os
import struct
from typing import Dict, Iterator, List, Optional, Tuple

from ..features.schema import FeatureSchema, FeatureType, ValueType
from .base_parser import BaseParser

# TF masked-CRC 常量
_CRC_MASK_DELTA = 0xA282EAD8


def masked_crc32(data: bytes) -> int:
    """TF 的 masked crc32：((crc>>15)|(crc<<17)) + 0xA282EAD8（uint32）。"""
    crc = binascii.crc32(data) & 0xFFFFFFFF
    return (((crc >> 15) | (crc << 17)) + _CRC_MASK_DELTA) & 0xFFFFFFFF


# ----------------------------------------------------------------------
# 最小 protobuf wire 解析器（只够解析 tf.train.Example）
# ----------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("varint 截断")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift >= 64:
            raise ValueError("varint 过长")


def _read_fields(buf: bytes):
    """产出 (field_number, wire_type, payload)。

    wire_type: 0 -> varint（payload 为 int）；
               2 -> LEN（payload 为 bytes）；
               5 -> 32-bit（payload 为 4 字节）；
               1 -> 64-bit（payload 为 8 字节）。
    """
    pos, n = 0, len(buf)
    while pos < n:
        key, pos = _read_varint(buf, pos)
        field, wt = key >> 3, key & 0x7
        if wt == 0:
            v, pos = _read_varint(buf, pos)
            yield field, wt, v
        elif wt == 2:
            ln, pos = _read_varint(buf, pos)
            if pos + ln > n:
                raise ValueError("LEN 字段越界")
            yield field, wt, bytes(buf[pos:pos + ln])
            pos += ln
        elif wt == 5:
            if pos + 4 > n:
                raise ValueError("32-bit 字段越界")
            yield field, wt, bytes(buf[pos:pos + 4])
            pos += 4
        elif wt == 1:
            if pos + 8 > n:
                raise ValueError("64-bit 字段越界")
            yield field, wt, bytes(buf[pos:pos + 8])
            pos += 8
        else:
            raise ValueError(f"不支持的 wire_type: {wt}")


def _to_int64(v: int) -> int:
    """无符号 varint 转有符号 int64。"""
    return v - (1 << 64) if v >= (1 << 63) else v


def _parse_feature(payload: bytes) -> Tuple[str, list]:
    """解析 Feature -> (kind, values)，kind 为 bytes|float|int。"""
    for f, wt, p in _read_fields(payload):
        if f == 1:  # BytesList{repeated bytes value = 1}
            vals = [v for ff, ww, v in _read_fields(p) if ff == 1 and ww == 2]
            return "bytes", vals
        if f == 2:  # FloatList{repeated float value = 1 [packed=true]}
            vals = []
            for ff, ww, v in _read_fields(p):
                if ff != 1:
                    continue
                if ww == 5:
                    vals.append(struct.unpack("<f", v)[0])
                elif ww == 2:
                    if len(v) % 4:
                        raise ValueError("FloatList packed 长度不是 4 的倍数")
                    vals.extend(struct.unpack("<%df" % (len(v) // 4), v))
            return "float", vals
        if f == 3:  # Int64List{repeated int64 value = 1 [packed=true]}
            vals = []
            for ff, ww, v in _read_fields(p):
                if ff != 1:
                    continue
                if ww == 0:
                    vals.append(_to_int64(v))
                elif ww == 2:
                    pos = 0
                    while pos < len(v):
                        vv, pos = _read_varint(v, pos)
                        vals.append(_to_int64(vv))
            return "int", vals
    return "int", []


def parse_example(data: bytes) -> Dict[str, Tuple[str, list]]:
    """解析一条 tf.train.Example -> {key: (kind, values)}。"""
    out: Dict[str, Tuple[str, list]] = {}
    for f, wt, payload in _read_fields(data):
        if f != 1 or wt != 2:  # Example{Features features = 1}
            continue
        for ef, ewt, entry in _read_fields(payload):
            if ef != 1 or ewt != 2:  # Features{map<string,Feature> feature = 1}
                continue
            key, feat = None, None
            for kf, kwt, kpayload in _read_fields(entry):
                if kf == 1 and kwt == 2:
                    key = kpayload.decode("utf-8")
                elif kf == 2 and kwt == 2:
                    feat = kpayload
            if key is not None and feat is not None:
                out[key] = _parse_feature(feat)
    return out


# ----------------------------------------------------------------------
# TFRecord 文件读取
# ----------------------------------------------------------------------

def iter_tfrecord(path: str, on_crc_error: str = "raise") -> Iterator[bytes]:
    """逐条产出 TFRecord 文件中的 record 数据（bytes）。

    on_crc_error: "raise" 校验失败抛错；"skip" 跳过该条继续。
    """
    if on_crc_error not in ("raise", "skip"):
        raise ValueError(f"on_crc_error 只支持 raise/skip: {on_crc_error}")
    with open(path, "rb") as fp:
        while True:
            hdr = fp.read(8)
            if not hdr:
                return
            if len(hdr) < 8:
                msg = f"{path}: 文件尾残缺的长度头"
                if on_crc_error == "raise":
                    raise ValueError(msg)
                return
            (length,) = struct.unpack("<Q", hdr)
            len_crc_raw = fp.read(4)
            data = fp.read(length)
            data_crc_raw = fp.read(4)
            if len(len_crc_raw) < 4 or len(data) < length or len(data_crc_raw) < 4:
                msg = f"{path}: record 截断"
                if on_crc_error == "raise":
                    raise ValueError(msg)
                return
            (len_crc,) = struct.unpack("<I", len_crc_raw)
            (data_crc,) = struct.unpack("<I", data_crc_raw)
            if len_crc != masked_crc32(hdr):
                # 长度头损坏：无法定位下一条 record，只能停止
                if on_crc_error == "raise":
                    raise ValueError(f"{path}: 长度 CRC 校验失败")
                return
            if data_crc != masked_crc32(data):
                if on_crc_error == "raise":
                    raise ValueError(f"{path}: 数据 CRC 校验失败")
                continue
            yield data


class TFRecordParser(BaseParser):
    """TFRecord 解析器。

    data_root 可以是单个 .tfrecord 文件，也可以是目录
    （目录下所有 .tfrecord/.tfrecords 文件；支持一层 hive 风格分区子目录）。

    产出的行格式与 ParquetParser 完全一致（Dict[str, list]，key 为
    schema 特征名/标签名），下游 dataset/collate 零改动。
    """

    def __init__(self, schema: FeatureSchema, data_root: str,
                 field_map: Optional[Dict[str, Dict]] = None,
                 on_crc_error: str = "raise",
                 file_suffixes: Tuple[str, ...] = (".tfrecord", ".tfrecords")):
        super().__init__(schema, data_root)
        self.on_crc_error = on_crc_error
        self.file_suffixes = file_suffixes
        # 字段映射：显式 field_map 优先，否则用 schema.tfrecord_fields（YAML 可配）
        merged = dict(getattr(schema, "tfrecord_fields", {}) or {})
        merged.update(field_map or {})
        self._specs = self._build_field_specs(merged)
        # plan 单元：首文件 -> 该单元的文件列表（iter_plan 用）
        self._plan_chunks: Dict[str, List[str]] = {}

    # ------------------------------------------------------------------
    # 字段映射
    # ------------------------------------------------------------------
    def _default_kind(self, value_type: ValueType) -> str:
        if value_type == ValueType.STRING:
            return "bytes"
        if value_type == ValueType.FLOAT32:
            return "float"
        return "int"

    def _build_field_specs(self, field_map: Dict[str, Dict]) -> Dict[str, Dict]:
        specs: Dict[str, Dict] = {}
        for spec in self.schema.features:
            multi = spec.feature_type in (FeatureType.SPARSE, FeatureType.SEQ,
                                          FeatureType.DENSE)
            cfg = field_map.get(spec.name, {})
            specs[spec.name] = {
                "key": cfg.get("key", spec.name),
                "kind": cfg.get("kind", self._default_kind(spec.value_type)),
                "multi": bool(cfg.get("multi", multi)),
            }
        for ls in [self.schema.label] + list(self.schema.extra_labels):
            cfg = field_map.get(ls.name, {})
            specs[ls.name] = {
                "key": cfg.get("key", ls.name),
                "kind": cfg.get("kind", self._default_kind(ls.value_type)),
                "multi": bool(cfg.get("multi", False)),
            }
        return specs

    @property
    def out_columns(self) -> List[str]:
        """产出的列名（与 ParquetParser 的列集合一致）。"""
        return list(self._specs.keys())

    # ------------------------------------------------------------------
    # 文件发现 / 分区
    # ------------------------------------------------------------------
    def _list_files(self, partitions: Optional[List[str]] = None) -> List[str]:
        if os.path.isfile(self.data_root):
            return [self.data_root]
        targets: List[str] = []
        subdirs = sorted(
            d for d in os.listdir(self.data_root)
            if os.path.isdir(os.path.join(self.data_root, d)))
        part_dirs = [d for d in subdirs if "=" in d]
        if part_dirs:
            for d in part_dirs:
                if partitions is None or d in partitions:
                    targets.append(os.path.join(self.data_root, d))
        else:
            targets.append(self.data_root)
        files = []
        for t in targets:
            for name in sorted(os.listdir(t)):
                full = os.path.join(t, name)
                if (os.path.isfile(full)
                        and name.endswith(self.file_suffixes)):
                    files.append(full)
        return files

    def list_partitions(self) -> List[str]:
        """列出分区子目录（hive 风格）；平铺目录返回 []。"""
        if os.path.isfile(self.data_root):
            return []
        return sorted(
            d for d in os.listdir(self.data_root)
            if os.path.isdir(os.path.join(self.data_root, d)) and "=" in d)

    # ------------------------------------------------------------------
    # 读取计划（按文件分片；row_groups_per_task 语义为 files_per_task）
    # ------------------------------------------------------------------
    def plan_row_groups(self, partitions: Optional[List[str]] = None,
                        row_groups_per_task: int = 1) -> List[Tuple[str, List[int]]]:
        """生成读取计划：[(单元首文件, [单元内文件偏移...]), ...]。

        files_per_task（即 row_groups_per_task）个文件合并为一个 plan 单元，
        DataLoader 的 worker 按单元分片。iter_plan 会按单元内文件顺序读取。
        """
        files = self._list_files(partitions)
        files_per_task = max(int(row_groups_per_task), 1)
        plan: List[Tuple[str, List[int]]] = []
        self._plan_chunks = {}
        for i in range(0, len(files), files_per_task):
            chunk = files[i:i + files_per_task]
            plan.append((chunk[0], list(range(len(chunk)))))
            self._plan_chunks[chunk[0]] = chunk
        return plan

    def _extract(self, ex: Dict[str, Tuple[str, list]],
                 spec: Dict) -> object:
        """从解析后的 Example 按映射抽取值（multi->list，单值->标量）。"""
        key, kind, multi = spec["key"], spec["kind"], spec["multi"]
        if key not in ex:
            return None
        _, vals = ex[key]
        if kind == "bytes":
            vals = [v.decode("utf-8") if isinstance(v, (bytes, bytearray)) else v
                    for v in vals]
        elif kind == "float":
            vals = [float(v) for v in vals]
        else:
            vals = [int(v) for v in vals]
        if multi:
            return vals
        return vals[0] if vals else None

    def _iter_file(self, path: str,
                   batch_rows: int) -> Iterator[Dict[str, list]]:
        cols = {name: [] for name in self._specs}
        n = 0
        for raw in iter_tfrecord(path, self.on_crc_error):
            ex = parse_example(raw)
            for name, spec in self._specs.items():
                cols[name].append(self._extract(ex, spec))
            n += 1
            if n >= batch_rows:
                yield cols
                cols = {name: [] for name in self._specs}
                n = 0
        if n:
            yield cols

    def iter_plan(self, plan: List[Tuple[str, List[int]]],
                 batch_rows: int = 4096) -> Iterator[Dict[str, list]]:
        """按 plan 单元顺序读取文件并产出批次（供多 worker 分片使用）。"""
        for path, _offsets in plan:
            chunk = self._plan_chunks.get(path, [path])
            for f in chunk:
                yield from self._iter_file(f, batch_rows)

    def iter_batches(self, batch_rows: int = 4096,
                     partitions: Optional[List[str]] = None) -> Iterator[Dict[str, list]]:
        """按批次产出原始行（dict：列名 -> 值列表），与 ParquetParser 一致。"""
        yield from self.iter_plan(self.plan_row_groups(partitions), batch_rows)

    def row_count(self, partitions: Optional[List[str]] = None) -> int:
        """返回样本总数（逐文件扫 record 数）。"""
        total = 0
        for path in self._list_files(partitions):
            for _ in iter_tfrecord(path, self.on_crc_error):
                total += 1
        return total
