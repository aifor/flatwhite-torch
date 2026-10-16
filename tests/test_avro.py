# -*- coding: utf-8 -*-
"""Avro 二进制容器文件解析器测试（纯 Python 实现，零新增依赖）。

自带最小 Avro container 写入器（与 io/avro_parser.py 的手写解码对应），覆盖：
    1. 编解码 roundtrip：record 嵌套、array、map、union(null,X)、enum、
       fixed、long 大数/负数、bytes、float/double、具名类型引用
    2. deflate codec roundtrip
    3. 坏 magic / 坏 sync / 截断文件 / 不支持 codec 抛清晰错误
    4. AvroParser 行格式：列名/值与写入一致
    5. avro_fields 字段映射（YAML/schema 级别）
    6. 端到端：Avro -> dataset -> collate_batch，与 parquet 路径 batch 逐列一致
    7. plan_row_groups 文件分片（files_per_task）+ 多 worker DataLoader
    8. build_from_schema(data_format="avro")
"""

from __future__ import annotations

import json
import os
import struct
import sys
import tempfile
import zlib

sys.path.insert(0, ".")

import torch
from torch.utils.data import DataLoader
from functools import partial

from flatwhite_torch.data.dataset import (
    AvroIterableDataset,
    BaseIterableDataset,
    collate_batch,
)
from flatwhite_torch.features.schema import (
    FeatureSchema,
    FeatureSpec,
    FeatureType,
    LabelSpec,
    ValueType,
)
from flatwhite_torch.io.avro_parser import (
    AvroParser,
    iter_avro_records,
    parse_avro_schema,
)


def check(name: str, cond: bool):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        raise AssertionError(name)


def check_raises(name: str, fn):
    try:
        fn()
    except ValueError as e:
        print(f"[PASS] {name}（{e}）")
        return
    except Exception as e:  # noqa: BLE001 - 其他异常也算失败
        raise AssertionError(f"{name}: 期望 ValueError，实际 {type(e).__name__}: {e}")
    raise AssertionError(f"{name}: 未抛错")


# ----------------------------------------------------------------------
# 最小 Avro container 写入器（纯 Python，与解析器对应）
# ----------------------------------------------------------------------

def _enc_varint(v: int) -> bytes:
    out = bytearray()
    while True:
        b = v & 0x7F
        v >>= 7
        if v:
            out.append(b | 0x80)
        else:
            out.append(b)
            return bytes(out)


def _enc_long(n: int) -> bytes:
    zz = (n << 1) ^ (n >> 63) if n >= -(1 << 63) else (-n) * 2 - 1
    return _enc_varint(zz & ((1 << 64) - 1))


def _enc_bytes_raw(b: bytes) -> bytes:
    return _enc_long(len(b)) + b


def _enc_datum(st: dict, v) -> bytes:
    kind = st["kind"]
    if kind == "primitive":
        t = st["type"]
        if t == "null":
            return b""
        if t == "boolean":
            return b"\x01" if v else b"\x00"
        if t in ("int", "long"):
            return _enc_long(int(v))
        if t == "float":
            return struct.pack("<f", float(v))
        if t == "double":
            return struct.pack("<d", float(v))
        if t == "bytes":
            return _enc_bytes_raw(bytes(v))
        if t == "string":
            return _enc_bytes_raw(str(v).encode("utf-8"))
        raise ValueError(t)
    if kind == "record":
        return b"".join(_enc_datum(ft, v[fname])
                         for fname, ft in st["fields"])
    if kind == "array":
        items = b"".join(_enc_datum(st["items"], x) for x in v)
        return _enc_long(len(v)) + items + _enc_long(0) if v else _enc_long(0)
    if kind == "map":
        items = b"".join(_enc_bytes_raw(k.encode("utf-8"))
                         + _enc_datum(st["values"], vv)
                         for k, vv in v.items())
        return _enc_long(len(v)) + items + _enc_long(0) if v else _enc_long(0)
    if kind == "union":
        for i, br in enumerate(st["branches"]):
            bt = br["type"] if br["kind"] == "primitive" else None
            if (bt == "null" and v is None) or (bt != "null" and v is not None):
                return _enc_long(i) + _enc_datum(br, v)
        raise ValueError(f"union 无匹配分支: {v!r}")
    if kind == "fixed":
        b = bytes(v)
        assert len(b) == st["size"], (len(b), st["size"])
        return b
    if kind == "enum":
        return _enc_long(st["symbols"].index(v))
    raise ValueError(kind)


def write_avro(path: str, schema_json, records: list,
               codec: str = "null", block_records: int = 0,
               sync: bytes = None):
    """写 Avro 容器文件。block_records=0 表示单个 block。"""
    schema = parse_avro_schema(schema_json)
    sync = sync if sync is not None else os.urandom(16)
    assert len(sync) == 16
    meta = {b"avro.schema": json.dumps(schema_json).encode("utf-8"),
            b"avro.codec": codec.encode("utf-8")}
    meta_enc = _enc_long(len(meta))
    for k, v in meta.items():
        meta_enc += _enc_bytes_raw(k) + _enc_bytes_raw(v)
    meta_enc += _enc_long(0)
    header = b"Obj\x01" + meta_enc + sync
    blocks = []
    chunks = ([records[i:i + block_records]
               for i in range(0, len(records), block_records)]
              if block_records else [records])
    for ch in chunks:
        data = b"".join(_enc_datum(schema, r) for r in ch)
        if codec == "deflate":
            data = zlib.compress(data)
        elif codec != "null":
            pass  # 按原样写，让解析器去报错（测试不支持 codec 用）
        blocks.append(_enc_long(len(ch)) + _enc_long(len(data)) + data + sync)
    with open(path, "wb") as fp:
        fp.write(header + b"".join(blocks))


FULL_SCHEMA = {
    "type": "record", "name": "Rec",
    "fields": [
        {"name": "f_null", "type": "null"},
        {"name": "f_bool", "type": "boolean"},
        {"name": "f_int", "type": "int"},
        {"name": "f_long", "type": "long"},
        {"name": "f_float", "type": "float"},
        {"name": "f_double", "type": "double"},
        {"name": "f_bytes", "type": "bytes"},
        {"name": "f_string", "type": "string"},
        {"name": "f_arr", "type": {"type": "array", "items": "long"}},
        {"name": "f_strarr", "type": {"type": "array", "items": "string"}},
        {"name": "f_empty_arr", "type": {"type": "array", "items": "long"}},
        {"name": "f_map", "type": {"type": "map", "values": "long"}},
        {"name": "f_union", "type": ["null", "long"]},
        {"name": "f_union2", "type": ["null", "string"]},
        {"name": "f_fixed",
         "type": {"type": "fixed", "name": "Fx", "size": 4}},
        {"name": "f_enum",
         "type": {"type": "enum", "name": "En", "symbols": ["A", "B", "C"]}},
        {"name": "f_nested",
         "type": {"type": "record", "name": "Inner",
                   "fields": [{"name": "x", "type": "long"},
                              {"name": "s", "type": "string"}]}},
        {"name": "f_ref", "type": "Inner"},
    ],
}


def _full_records():
    return [
        {"f_null": None, "f_bool": True, "f_int": -7, "f_long": 2 ** 62,
         "f_float": 1.5, "f_double": -3.14159265358979,
         "f_bytes": b"\x00\xff\x01", "f_string": "你好avro",
         "f_arr": [1, -2, 2 ** 40], "f_strarr": ["a", "b"],
         "f_empty_arr": [], "f_map": {"k1": 5, "k2": -6},
         "f_union": 42, "f_union2": None,
         "f_fixed": b"abcd", "f_enum": "B",
         "f_nested": {"x": -99, "s": "n"},
         "f_ref": {"x": 2 ** 63 - 1, "s": ""}},
        {"f_null": None, "f_bool": False, "f_int": 0, "f_long": -(2 ** 62),
         "f_float": 0.0, "f_double": 0.0,
         "f_bytes": b"", "f_string": "",
         "f_arr": [], "f_strarr": [],
         "f_empty_arr": [], "f_map": {},
         "f_union": None, "f_union2": "hi",
         "f_fixed": b"\x00\x00\x00\x00", "f_enum": "C",
         "f_nested": {"x": 0, "s": ""},
         "f_ref": {"x": -(2 ** 63), "s": "z"}},
    ]


def _recs_equal(a: dict, b: dict) -> bool:
    if set(a) != set(b):
        return False
    for k in a:
        x, y = a[k], b[k]
        if isinstance(x, float) or isinstance(y, float):
            if abs(x - y) > 1e-6:
                return False
        elif x != y:
            return False
    return True


# ----------------------------------------------------------------------
# 1. 编解码 roundtrip（全类型）
# ----------------------------------------------------------------------

def test_codec_roundtrip():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.avro")
        recs = _full_records()
        write_avro(p, FULL_SCHEMA, recs, codec="null", block_records=1)
        got = list(iter_avro_records(p))
        check("record 条数", len(got) == 2)
        check("全类型 roundtrip",
              all(_recs_equal(g, r) for g, r in zip(got, recs)))
        check("long 大数", got[0]["f_long"] == 2 ** 62)
        check("long 负数", got[1]["f_long"] == -(2 ** 62))
        check("int64 边界",
              got[0]["f_ref"]["x"] == 2 ** 63 - 1
              and got[1]["f_ref"]["x"] == -(2 ** 63))
        check("union null/long",
              got[0]["f_union"] == 42 and got[1]["f_union"] is None)
        check("union null/string",
              got[0]["f_union2"] is None and got[1]["f_union2"] == "hi")
        check("具名类型引用", got[0]["f_ref"] == {"x": 2 ** 63 - 1, "s": ""})
        check("bytes 原样", got[0]["f_bytes"] == b"\x00\xff\x01")
        check("fixed/enum", got[0]["f_fixed"] == b"abcd"
              and got[1]["f_enum"] == "C")
        check("空 array/map", got[1]["f_arr"] == [] and got[1]["f_map"] == {})


def test_deflate_codec():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.avro")
        recs = _full_records()
        write_avro(p, FULL_SCHEMA, recs, codec="deflate")
        got = list(iter_avro_records(p))
        check("deflate roundtrip 条数", len(got) == 2)
        check("deflate roundtrip 内容",
              all(_recs_equal(g, r) for g, r in zip(got, recs)))


def test_multi_block():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.avro")
        recs = _full_records() * 3
        write_avro(p, FULL_SCHEMA, recs, codec="null", block_records=2)
        got = list(iter_avro_records(p))
        check("多 block 条数", len(got) == 6)


# ----------------------------------------------------------------------
# 2. 错误路径
# ----------------------------------------------------------------------

def test_error_paths():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.avro")
        write_avro(p, FULL_SCHEMA, _full_records()[:1])

        bad = os.path.join(d, "bad_magic.avro")
        with open(p, "rb") as f, open(bad, "wb") as g:
            data = f.read()
            g.write(b"XXXX" + data[4:])
        check_raises("坏 magic 抛错",
                     lambda: list(iter_avro_records(bad)))

        bad2 = os.path.join(d, "bad_sync.avro")
        with open(p, "rb") as f, open(bad2, "wb") as g:
            data = f.read()
            g.write(data[:-1] + (b"\x00" if data[-1:] != b"\x00" else b"\x01"))
        check_raises("sync marker 损坏抛错",
                     lambda: list(iter_avro_records(bad2)))

        trunc = os.path.join(d, "trunc.avro")
        with open(p, "rb") as f, open(trunc, "wb") as g:
            g.write(f.read()[:20])
        check_raises("截断文件抛错",
                     lambda: list(iter_avro_records(trunc)))

        unsupported = os.path.join(d, "unsupported.avro")
        write_avro(unsupported, FULL_SCHEMA, _full_records()[:1],
                   codec="snappy")
        check_raises("不支持的 codec 抛错",
                     lambda: list(iter_avro_records(unsupported)))

        empty_tail = os.path.join(d, "empty.avro")
        with open(empty_tail, "wb") as g:
            g.write(b"Obj\x01")
        check_raises("只有 magic 的文件抛错",
                     lambda: list(iter_avro_records(empty_tail)))


# ----------------------------------------------------------------------
# 3. AvroParser 行格式
# ----------------------------------------------------------------------

def make_schema(**kw) -> FeatureSchema:
    return FeatureSchema(
        features=[
            FeatureSpec(name="user_id", feature_type=FeatureType.SPARSE,
                        value_type=ValueType.STRING, hash_bucket=1000),
            FeatureSpec(name="item_id", feature_type=FeatureType.SPARSE,
                        value_type=ValueType.INT64, hash_bucket=1000),
            FeatureSpec(name="price", feature_type=FeatureType.DENSE,
                        value_type=ValueType.FLOAT32),
            FeatureSpec(name="click_seq", feature_type=FeatureType.SEQ,
                        value_type=ValueType.INT64, max_len=4),
            FeatureSpec(name="scene_id", feature_type=FeatureType.IDENTITY,
                        value_type=ValueType.INT64, hash_bucket=100),
        ],
        label=LabelSpec(name="label", value_type=ValueType.FLOAT32),
        **kw,
    )


ROW_SCHEMA = {
    "type": "record", "name": "Row",
    "fields": [
        {"name": "user_id", "type": {"type": "array", "items": "string"}},
        {"name": "item_id", "type": {"type": "array", "items": "long"}},
        {"name": "price", "type": "double"},
        {"name": "click_seq", "type": {"type": "array", "items": "long"}},
        {"name": "scene_id", "type": "long"},
        {"name": "label", "type": "float"},
        {"name": "maybe", "type": ["null", "string"]},
    ],
}


def make_rows(n: int, start: int = 0) -> list:
    out = []
    for i in range(start, start + n):
        out.append({
            "user_id": [f"u{i % 5}", f"u{(i + 1) % 5}"],
            "item_id": [100 + i, 200 + i],
            "price": 10.5 + i,
            "click_seq": [i, i + 1, i + 2][: (i % 3) + 1],
            "scene_id": i % 3,
            "label": float(i % 2),
            "maybe": None if i % 2 else f"m{i}",
        })
    return out


def test_parser_rows():
    schema = make_schema()
    n = 10
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.avro")
        write_avro(p, ROW_SCHEMA, make_rows(n))
        parser = AvroParser(schema, p)
        batches = list(parser.iter_batches(batch_rows=4))
        check("batch 数", len(batches) == 3)
        all_rows = [r for b in batches for r in
                    zip(*[b[c] for c in parser.out_columns])]
        cols = parser.out_columns
        rows = [dict(zip(cols, r)) for r in all_rows]
        check("行数", len(rows) == n)
        check("sparse 多值", rows[0]["user_id"] == ["u0", "u1"])
        check("dense 标量转多值", rows[3]["price"] == [13.5])
        check("identity 单值", rows[2]["scene_id"] == 2)
        check("label 单值", rows[1]["label"] == 1.0)
        check("seq 多值", rows[2]["click_seq"] == [2, 3, 4])
        check("list_partitions 平铺", parser.list_partitions() == [])
        # union 经 parser 路径：直接读 record 层验证
        recs = list(iter_avro_records(p))
        check("union null 值", recs[1]["maybe"] is None)
        check("union string 值", recs[0]["maybe"] == "m0")


def test_avro_fields_mapping():
    # avro_fields 覆盖：字段改名 + kind 显式指定
    schema = make_schema(avro_fields={
        "user_id": {"field": "uid_alias", "kind": "bytes"},
        "price": {"field": "price", "kind": "float"},
    })
    renamed = dict(ROW_SCHEMA)
    renamed["fields"] = [dict(f, name="uid_alias") if f["name"] == "user_id"
                         else f for f in ROW_SCHEMA["fields"]]
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "r.avro")
        rows = make_rows(4)
        for r in rows:  # 行数据 key 跟着改名
            r["uid_alias"] = r.pop("user_id")
        write_avro(p, renamed, rows)
        parser = AvroParser(schema, p)
        rows = [dict(zip(parser.out_columns, r))
                for b in parser.iter_batches(batch_rows=16)
                for r in zip(*[b[c] for c in parser.out_columns])]
        check("字段改名映射", rows[0]["user_id"] == ["u0", "u1"])
        check("kind 显式指定", rows[0]["price"] == [10.5])


def test_missing_field_none():
    schema = make_schema()
    slim = {"type": "record", "name": "Slim",
            "fields": [{"name": "user_id",
                        "type": {"type": "array", "items": "string"}}]}
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "s.avro")
        write_avro(p, slim, [{"user_id": ["u1"]}])
        parser = AvroParser(schema, p)
        rows = [dict(zip(parser.out_columns, r))
                for b in parser.iter_batches()
                for r in zip(*[b[c] for c in parser.out_columns])]
        check("缺失字段为 None", rows[0]["item_id"] is None
              and rows[0]["label"] is None)


# ----------------------------------------------------------------------
# 4. 端到端：Avro -> dataset -> collate，与 parquet 路径逐列一致
# ----------------------------------------------------------------------

def _write_parquet_same_data(d: str, rows: list):
    import pyarrow as pa
    import pyarrow.parquet as pq
    table = pa.table({
        "user_id": pa.array([r["user_id"] for r in rows]),
        "item_id": pa.array([r["item_id"] for r in rows]),
        "price": pa.array([[r["price"]] for r in rows],
                          type=pa.list_(pa.float64())),
        "click_seq": pa.array([r["click_seq"] for r in rows]),
        "scene_id": pa.array([r["scene_id"] for r in rows]),
        "label": pa.array([r["label"] for r in rows], type=pa.float32()),
    })
    pq.write_table(table, os.path.join(d, "part-0.parquet"))


def test_e2e_and_parquet_consistency():
    from flatwhite_torch.io.parquet_parser import ParquetParser
    schema = make_schema()
    n = 16
    rows = make_rows(n)
    with tempfile.TemporaryDirectory() as d:
        av_d, pq_d = os.path.join(d, "av"), os.path.join(d, "pq")
        os.makedirs(av_d)
        os.makedirs(pq_d)
        write_avro(os.path.join(av_d, "a.avro"), ROW_SCHEMA, rows,
                   codec="deflate")
        _write_parquet_same_data(pq_d, rows)

        def run(parser):
            ds = BaseIterableDataset(parser, schema, batch_rows=8)
            return collate_batch(list(ds), schema)

        b_av = run(AvroParser(schema, av_d))
        b_pq = run(ParquetParser(schema, pq_d))
        check("batch key 一致", set(b_av.keys()) == set(b_pq.keys()))
        for k in b_av:
            a, b_ = b_av[k], b_pq[k]
            ok = (a.shape == b_.shape
                  and bool((a == b_).all())) if a.dtype != torch.float32 \
                else (a.shape == b_.shape
                      and bool(torch.allclose(a, b_, atol=1e-6)))
            check(f"batch 列一致: {k}", ok)
        check("AvroIterableDataset 别名", isinstance(
            AvroIterableDataset(AvroParser(schema, av_d), schema),
            BaseIterableDataset))


# ----------------------------------------------------------------------
# 5. 分片 + 多 worker + data_format
# ----------------------------------------------------------------------

def test_plan_and_multiworker():
    schema = make_schema()
    with tempfile.TemporaryDirectory() as d:
        for j in range(3):
            write_avro(os.path.join(d, f"p{j}.avro"), ROW_SCHEMA,
                       make_rows(6, start=j * 6))
        parser = AvroParser(schema, d)
        plan = parser.plan_row_groups(row_groups_per_task=2)
        check("files_per_task 分片", len(plan) == 2)
        total = sum(1 for b in parser.iter_plan(plan, batch_rows=100)
                    for _ in b[parser.out_columns[0]])
        check("iter_plan 行数", total == 18)

        from flatwhite_torch.train.dataloader import build_from_schema
        loader = build_from_schema(schema, d, batch_size=4, num_workers=2,
                                   data_format="avro")
        n = sum(b["label"].numel() for b in loader)
        check("多 worker DataLoader 行数", n == 18)

        bad = build_from_schema
        try:
            bad(schema, d, data_format="nope")
            check("非法 data_format 抛错", False)
        except ValueError:
            check("非法 data_format 抛错", True)


if __name__ == "__main__":
    test_codec_roundtrip()
    test_deflate_codec()
    test_multi_block()
    test_error_paths()
    test_parser_rows()
    test_avro_fields_mapping()
    test_missing_field_none()
    test_e2e_and_parquet_consistency()
    test_plan_and_multiworker()
    print("ALL AVRO TESTS PASSED")
