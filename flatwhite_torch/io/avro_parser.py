# -*- coding: utf-8 -*-
"""Avro 二进制容器文件解析器（纯 Python 实现，零新增依赖）。

背景：第九批的 avro_cypher 只是列名映射语义（落在 parquet 上），
Avro 二进制容器格式本身从未实现；这里补上，下游 dataset/collate 零改动。

容器文件格式（Avro 规范子集）：
    文件头：magic "Obj\\x01" + metadata(map: string->bytes，含
             "avro.schema"(JSON)、"avro.codec") + 16 字节 sync marker；
    数据块循环：long count + long block_size + 序列化数据 + 16 字节 sync。
    codec 支持 "null"（无压缩）和 "deflate"（zlib），其他抛清晰错误。

datum 二进制解码支持：record（含嵌套）/ array / map / union /
enum / fixed / null / boolean / int / long / float / double /
bytes / string，含具名类型引用（{"type": "SomeRecord"}）。
long/int 用 zigzag varint，float/double 小端。

字段映射：FeatureSchema.avro_fields（YAML 可配）：
    avro_fields:
      user_id: {field: user_id, kind: bytes}   # kind: bytes|int|float
    未配置的特征走默认映射：field = schema 特征名，
    kind 按 value_type 推导（string->bytes，float32->float，其余->int）；
    sparse/seq/dense 取多值（list），identity/label 取单值（标量）。

分片：Avro 是行式存储，按文件分片；plan_row_groups 的
row_groups_per_task 参数在此语义为 files_per_task。
"""

from __future__ import annotations

import json
import os
import struct
import zlib
from typing import Any, Dict, Iterator, List, Optional, Tuple

from ..features.schema import FeatureSchema, FeatureType, ValueType
from .base_parser import BaseParser

_MAGIC = b"Obj\x01"
_SYNC_SIZE = 16


# ----------------------------------------------------------------------
# 底层：varint / zigzag / 顺序读取器（内存版与文件流版同接口）
# ----------------------------------------------------------------------

def _read_varint(buf: bytes, pos: int) -> Tuple[int, int]:
    result = 0
    shift = 0
    while True:
        if pos >= len(buf):
            raise ValueError("avro varint 截断")
        b = buf[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if not (b & 0x80):
            return result, pos
        shift += 7
        if shift >= 70:
            raise ValueError("avro varint 过长")


def _zigzag_decode(v: int) -> int:
    return (v >> 1) ^ -(v & 1)


class _Reader:
    """内存 bytes 缓冲区顺序读取器。"""

    __slots__ = ("buf", "pos")

    def __init__(self, buf: bytes):
        self.buf = buf
        self.pos = 0

    def read(self, n: int) -> bytes:
        if self.pos + n > len(self.buf):
            raise ValueError("avro 数据截断")
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def varint(self) -> int:
        v, self.pos = _read_varint(self.buf, self.pos)
        return v

    def long(self) -> int:
        return _zigzag_decode(self.varint())


class _FileReader:
    """文件流顺序读取器（与 _Reader 同接口，供 _decode 复用）。"""

    __slots__ = ("fp", "path")

    def __init__(self, fp, path: str):
        self.fp = fp
        self.path = path

    def read(self, n: int) -> bytes:
        data = self.fp.read(n)
        if len(data) < n:
            raise ValueError(f"{self.path}: 文件截断（读 {n} 字节只拿到 "
                             f"{len(data)} 字节）")
        return data

    def varint(self) -> int:
        result = 0
        shift = 0
        while True:
            chunk = self.fp.read(1)
            if not chunk:
                raise ValueError(f"{self.path}: 文件截断（varint 未结束）")
            b = chunk[0]
            result |= (b & 0x7F) << shift
            if not (b & 0x80):
                return result
            shift += 7
            if shift >= 70:
                raise ValueError(f"{self.path}: avro varint 过长")

    def long(self) -> int:
        return _zigzag_decode(self.varint())


# ----------------------------------------------------------------------
# schema 解析：把 JSON schema 规范化为类型树
# ----------------------------------------------------------------------
# 类型树用 dict 表示：
#   {"kind": "primitive", "type": "int"|"long"|...}
#   {"kind": "record", "name": ..., "fields": [(name, type), ...]}
#   {"kind": "array", "items": t}
#   {"kind": "map", "values": t}
#   {"kind": "union", "branches": [t, ...]}
#   {"kind": "fixed", "name": ..., "size": n}
#   {"kind": "enum", "name": ..., "symbols": [...]}

_PRIMITIVES = {"null", "boolean", "int", "long", "float", "double",
               "bytes", "string"}


def _parse_schema(node: Any, names: Dict[str, dict],
                  namespace: Optional[str] = None) -> dict:
    """解析 schema JSON 节点 -> 类型树；names 登记具名类型。"""
    if isinstance(node, str):
        if node in _PRIMITIVES:
            return {"kind": "primitive", "type": node}
        full = node if "." in node else (
            f"{namespace}.{node}" if namespace else node)
        if full not in names and node not in names:
            raise ValueError(f"avro 未知的具名类型引用: {node!r}")
        return names.get(full, names[node])
    if isinstance(node, list):
        return {"kind": "union",
                "branches": [_parse_schema(b, names, namespace)
                              for b in node]}
    if not isinstance(node, dict):
        raise ValueError(f"avro 非法的 schema 节点: {node!r}")
    t = node.get("type")
    if isinstance(t, (dict, list)):
        return _parse_schema(t, names, namespace)
    if t in _PRIMITIVES:
        return {"kind": "primitive", "type": t}
    ns = node.get("namespace", namespace)
    name = node.get("name", "")
    full = name if "." in name or not ns else f"{ns}.{name}"
    if t == "record":
        rec = {"kind": "record", "name": full, "fields": []}
        names[full] = rec
        if name:
            names[name] = rec
        for f in node.get("fields", []):
            rec["fields"].append(
                (f["name"], _parse_schema(f["type"], names, ns)))
        return rec
    if t == "array":
        return {"kind": "array",
                "items": _parse_schema(node["items"], names, ns)}
    if t == "map":
        return {"kind": "map",
                "values": _parse_schema(node["values"], names, ns)}
    if t == "fixed":
        return {"kind": "fixed", "name": full, "size": int(node["size"])}
    if t == "enum":
        return {"kind": "enum", "name": full,
                "symbols": list(node["symbols"])}
    if isinstance(t, str):  # {"type": "SomeRecord"} 具名引用
        return _parse_schema(t, names, ns)
    raise ValueError(f"avro 不支持的 schema 类型: {t!r}")


def parse_avro_schema(schema_json: Any) -> dict:
    """解析 avro.schema JSON（str 或已 loads 的对象）-> 类型树。"""
    node = json.loads(schema_json) if isinstance(schema_json, str) else schema_json
    return _parse_schema(node, {})


# ----------------------------------------------------------------------
# datum 二进制解码（reader 只需 read(n)/long() 接口）
# ----------------------------------------------------------------------

def _decode(r, st: dict) -> Any:
    kind = st["kind"]
    if kind == "primitive":
        t = st["type"]
        if t == "null":
            return None
        if t == "boolean":
            return r.read(1) != b"\x00"
        if t in ("int", "long"):
            return r.long()
        if t == "float":
            return struct.unpack("<f", r.read(4))[0]
        if t == "double":
            return struct.unpack("<d", r.read(8))[0]
        if t in ("bytes", "string"):
            n = r.long()
            if n < 0:
                raise ValueError("avro bytes/string 负长度")
            data = r.read(n)
            return data.decode("utf-8") if t == "string" else data
        raise ValueError(f"avro 不支持的 primitive: {t}")
    if kind == "record":
        out = {}
        for fname, ftype in st["fields"]:
            out[fname] = _decode(r, ftype)
        return out
    if kind == "array":
        items = []
        while True:
            count = r.long()
            if count == 0:
                return items
            if count < 0:
                r.long()  # block_size，解码时不需要
                count = -count
            for _ in range(count):
                items.append(_decode(r, st["items"]))
    if kind == "map":
        out = {}
        while True:
            count = r.long()
            if count == 0:
                return out
            if count < 0:
                r.long()
                count = -count
            for _ in range(count):
                k = _decode(r, {"kind": "primitive", "type": "string"})
                out[k] = _decode(r, st["values"])
    if kind == "union":
        idx = r.long()
        if idx < 0 or idx >= len(st["branches"]):
            raise ValueError(f"avro union 分支越界: {idx}")
        return _decode(r, st["branches"][idx])
    if kind == "fixed":
        return r.read(st["size"])
    if kind == "enum":
        idx = r.long()
        syms = st["symbols"]
        if idx < 0 or idx >= len(syms):
            raise ValueError(f"avro enum 下标越界: {idx}")
        return syms[idx]
    raise ValueError(f"avro 不支持的类型 kind: {kind}")


def _decode_metadata(r: _FileReader) -> Dict[str, bytes]:
    """解码文件头 metadata map（string -> bytes）。"""
    out = {}
    while True:
        count = r.long()
        if count == 0:
            return out
        if count < 0:
            r.long()
            count = -count
        for _ in range(count):
            k = _decode(r, {"kind": "primitive", "type": "string"})
            v = _decode(r, {"kind": "primitive", "type": "bytes"})
            out[k] = v


# ----------------------------------------------------------------------
# 容器文件读取
# ----------------------------------------------------------------------

def iter_avro_records(path: str) -> Iterator[dict]:
    """逐条产出 Avro 容器文件中的 record（dict）。

    sync marker 不匹配或文件截断时抛 ValueError（信息含文件名）。
    """
    with open(path, "rb") as fp:
        r = _FileReader(fp, path)
        if r.read(4) != _MAGIC:
            raise ValueError(f"{path}: 不是 Avro 容器文件（magic 错误）")
        meta = _decode_metadata(r)
        sync = r.read(_SYNC_SIZE)
        if "avro.schema" not in meta:
            raise ValueError(f"{path}: 文件头缺少 avro.schema")
        schema = parse_avro_schema(meta["avro.schema"].decode("utf-8"))
        codec = meta.get("avro.codec", b"null").decode("utf-8")
        if codec not in ("null", "deflate"):
            raise ValueError(f"{path}: 不支持的 avro.codec: {codec!r} "
                             f"(只支持 null/deflate)")
        while True:
            count_raw = fp.read(1)
            if not count_raw:
                return  # 正常结束
            # 把已读的 1 字节推回：用 _Reader 包装剩余流式读取不方便，
            # 改为：count 必然是 varint，从该字节开始手动解
            first = count_raw[0]
            if first & 0x80:
                # 多字节 varint：继续从 fp 读
                buf = bytearray(count_raw)
                while buf[-1] & 0x80:
                    chunk = fp.read(1)
                    if not chunk:
                        raise ValueError(f"{path}: block 头截断")
                    buf += chunk
                count, _ = _read_varint(bytes(buf), 0)
            else:
                count = first
            count = _zigzag_decode(count)
            block_size = r.long()
            if block_size < 0:
                raise ValueError(f"{path}: block_size 为负")
            data = r.read(block_size)
            if codec == "deflate":
                try:
                    data = zlib.decompress(data)
                except zlib.error as e:
                    raise ValueError(f"{path}: deflate 解压失败: {e}")
            br = _Reader(data)
            for _ in range(count):
                yield _decode(br, schema)
            marker = r.read(_SYNC_SIZE)
            if marker != sync:
                raise ValueError(f"{path}: block sync marker 不匹配 "
                                 f"(文件损坏或被截断)")


class AvroParser(BaseParser):
    """Avro 二进制容器文件解析器。

    data_root 可以是单个 .avro 文件，也可以是目录
    （目录下所有 .avro 文件；支持一层 hive 风格分区子目录）。

    产出的行格式与 ParquetParser / TFRecordParser 完全一致
    （Dict[str, list]，key 为 schema 特征名/标签名），
    下游 dataset/collate 零改动。record 的 schema 从文件头自带。
    """

    def __init__(self, schema: FeatureSchema, data_root: str,
                 field_map: Optional[Dict[str, Dict]] = None,
                 file_suffixes: Tuple[str, ...] = (".avro",)):
        super().__init__(schema, data_root)
        self.file_suffixes = file_suffixes
        # 字段映射：显式 field_map 优先，否则用 schema.avro_fields（YAML 可配）
        merged = dict(getattr(schema, "avro_fields", {}) or {})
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
                "field": cfg.get("field", spec.name),
                "kind": cfg.get("kind", self._default_kind(spec.value_type)),
                "multi": bool(cfg.get("multi", multi)),
            }
        for ls in [self.schema.label] + list(self.schema.extra_labels):
            cfg = field_map.get(ls.name, {})
            specs[ls.name] = {
                "field": cfg.get("field", ls.name),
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
        """生成读取计划：[(单元首文件, [单元内文件偏移...]), ...]。"""
        files = self._list_files(partitions)
        files_per_task = max(int(row_groups_per_task), 1)
        plan: List[Tuple[str, List[int]]] = []
        self._plan_chunks = {}
        for i in range(0, len(files), files_per_task):
            chunk = files[i:i + files_per_task]
            plan.append((chunk[0], list(range(len(chunk)))))
            self._plan_chunks[chunk[0]] = chunk
        return plan

    def _extract(self, rec: dict, spec: Dict) -> object:
        """从解码后的 record 按映射抽取值（multi->list，单值->标量）。"""
        field, kind, multi = spec["field"], spec["kind"], spec["multi"]
        if field not in rec:
            return None
        v = rec[field]
        if v is None:
            return None
        if kind == "bytes":
            conv = (lambda x: x.decode("utf-8")
                    if isinstance(x, (bytes, bytearray)) else x)
        elif kind == "float":
            conv = float
        else:
            conv = int
        if isinstance(v, list):
            vals = [conv(x) for x in v]
        else:
            vals = [conv(v)]
        if multi:
            return vals
        return vals[0] if vals else None

    def _iter_file(self, path: str,
                   batch_rows: int) -> Iterator[Dict[str, list]]:
        cols = {name: [] for name in self._specs}
        n = 0
        for rec in iter_avro_records(path):
            for name, spec in self._specs.items():
                cols[name].append(self._extract(rec, spec))
            n += 1
            if n >= batch_rows:
                yield cols
                cols = {name: [] for name in self._specs}
                n = 0
        if n:
            yield cols

    def iter_batches(self, batch_rows: int = 4096,
                     partitions: Optional[List[str]] = None
                     ) -> Iterator[Dict[str, list]]:
        for path in self._list_files(partitions):
            yield from self._iter_file(path, batch_rows)

    def iter_plan(self, plan: List[Tuple[str, List[int]]],
                 batch_rows: int = 4096) -> Iterator[Dict[str, list]]:
        """按 plan 单元顺序读取文件并产出批次（供多 worker 分片使用）。"""
        for path, _offsets in plan:
            chunk = self._plan_chunks.get(path, [path])
            for f in chunk:
                yield from self._iter_file(f, batch_rows)
