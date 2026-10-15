# -*- coding: utf-8 -*-
"""TFRecord 解析器测试（不依赖 tensorflow）。

自带最小 tf.train.Example 二进制写入器（与 io/tfrecord_parser.py 的
手写解析器对应），覆盖：
    1. Example 编解码 roundtrip（bytes/float/int 三种、变长、空值、缺失 key）
    2. CRC 校验：损坏文件 raise 抛错 / skip 跳过
    3. TFRecordParser 行格式：列名/值与写入一致
    4. 端到端：TFRecord -> dataset -> collate_batch，batch key 与 parquet 路径一致
    5. tfrecord_fields 字段映射（YAML/schema 级别）
    6. plan_row_groups 文件分片（files_per_task）+ 多 worker DataLoader
    7. DataLoader 预读取参数冒烟（prefetch_factor/persistent_workers/pin_memory）
"""

from __future__ import annotations

import os
import struct
import sys
import tempfile

sys.path.insert(0, ".")

import torch
from torch.utils.data import DataLoader
from functools import partial

from flatwhite_torch.data.dataset import (
    BaseIterableDataset,
    ParquetIterableDataset,
    TFRecordIterableDataset,
    collate_batch,
)
from flatwhite_torch.features.schema import (
    FeatureSchema,
    FeatureSpec,
    FeatureType,
    LabelSpec,
    ValueType,
)
from flatwhite_torch.io.tfrecord_parser import (
    TFRecordParser,
    iter_tfrecord,
    masked_crc32,
    parse_example,
)
from flatwhite_torch.train.dataloader import (
    build_from_schema,
    loader_kwargs,
    resolve_pin_memory,
)


# ----------------------------------------------------------------------
# 最小 tf.train.Example 写入器（纯 Python，与解析器对应）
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


def _len_field(num: int, payload: bytes) -> bytes:
    return _enc_varint((num << 3) | 2) + _enc_varint(len(payload)) + payload


def _enc_feature(kind: str, vals) -> bytes:
    if kind == "bytes":
        inner = b"".join(_len_field(1, v) for v in vals)
        return _len_field(1, inner)  # Feature.bytes_list = 1
    if kind == "float":
        packed = struct.pack("<%df" % len(vals), *vals) if vals else b""
        return _len_field(2, _len_field(1, packed))  # Feature.float_list = 2
    packed = b"".join(_enc_varint(int(v) & ((1 << 64) - 1)) for v in vals)
    return _len_field(3, _len_field(1, packed))  # Feature.int64_list = 3


def enc_example(mapping: dict) -> bytes:
    """mapping: key -> (kind, values)。"""
    entries = b""
    for k, (kind, vals) in mapping.items():
        entry = _len_field(1, k.encode("utf-8")) + _len_field(2, _enc_feature(kind, vals))
        entries += _len_field(1, entry)
    return _len_field(1, entries)  # Example.features = 1


def write_tfrecord(path: str, examples: list) -> None:
    with open(path, "wb") as fp:
        for mapping in examples:
            data = enc_example(mapping)
            fp.write(struct.pack("<Q", len(data)))
            fp.write(struct.pack("<I", masked_crc32(struct.pack("<Q", len(data)))))
            fp.write(data)
            fp.write(struct.pack("<I", masked_crc32(data)))


def check(name: str, cond: bool):
    print(f"[{'PASS' if cond else 'FAIL'}] {name}")
    if not cond:
        raise AssertionError(name)


# ----------------------------------------------------------------------
# 测试 schema 与样本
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
            FeatureSpec(name="ctr", feature_type=FeatureType.DENSE,
                        value_type=ValueType.FLOAT32),
            FeatureSpec(name="click_seq", feature_type=FeatureType.SEQ,
                        value_type=ValueType.INT64, max_len=4),
            FeatureSpec(name="scene_id", feature_type=FeatureType.IDENTITY,
                        value_type=ValueType.INT64, hash_bucket=100),
        ],
        label=LabelSpec(name="label", value_type=ValueType.FLOAT32),
        extra_labels=[LabelSpec(name="pay", value_type=ValueType.FLOAT32)],
        **kw,
    )


def make_examples(n: int, start: int = 0) -> list:
    out = []
    for i in range(start, start + n):
        out.append({
            "user_id": ("bytes", [f"u{i % 5}".encode(), f"u{(i + 1) % 5}".encode()]),
            "item_id": ("int", [100 + i, 200 + i]),
            "price": ("float", [10.5 + i]),
            "ctr": ("float", [0.01 * i]),
            "click_seq": ("int", [i, i + 1, i + 2][: (i % 3) + 1]),
            "scene_id": ("int", [i % 3]),
            "label": ("float", [float(i % 2)]),
            "pay": ("float", [float((i + 1) % 2)]),
        })
    return out


# ----------------------------------------------------------------------
# 1. 编解码 roundtrip
# ----------------------------------------------------------------------

def test_codec_roundtrip():
    data = enc_example({
        "a": ("bytes", [b"hello", "世界".encode("utf-8"), b""]),
        "b": ("float", [1.5, -2.25, 0.0]),
        "c": ("int", [0, -1, 2 ** 40, -(2 ** 40), 2 ** 62]),
        "d": ("bytes", []),
        "e": ("int", []),
    })
    ex = parse_example(data)
    check("bytes roundtrip", ex["a"] == ("bytes", [b"hello", "世界".encode("utf-8"), b""]))
    check("float roundtrip",
          ex["b"][0] == "float"
          and all(abs(x - y) < 1e-6 for x, y in zip(ex["b"][1], [1.5, -2.25, 0.0])))
    check("int roundtrip（含负数/大数）",
          ex["c"] == ("int", [0, -1, 2 ** 40, -(2 ** 40), 2 ** 62]))
    check("空 bytes_list", ex["d"] == ("bytes", []))
    check("空 int64_list", ex["e"] == ("int", []))
    check("缺失 key 不在结果中", "zzz" not in ex)


def test_iter_tfrecord():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.tfrecord")
        write_tfrecord(p, make_examples(7))
        recs = list(iter_tfrecord(p))
        check("record 条数", len(recs) == 7)
        ex = parse_example(recs[3])
        check("逐条解析 label", abs(ex["label"][1][0] - 1.0) < 1e-9)


# ----------------------------------------------------------------------
# 2. CRC 错误处理
# ----------------------------------------------------------------------

def test_crc_error():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.tfrecord")
        write_tfrecord(p, make_examples(5))
        with open(p, "rb") as fp:
            raw = bytearray(fp.read())
        # 破坏第 3 条 record 的数据区（跳过前两条完整 record）
        # 简单做法：找到第 3 条数据起始并翻转一个字节
        pos = 0
        for _ in range(2):
            (ln,) = struct.unpack("<Q", bytes(raw[pos:pos + 8]))
            pos += 8 + 4 + ln + 4
        (ln,) = struct.unpack("<Q", bytes(raw[pos:pos + 8]))
        raw[pos + 12 + 3] ^= 0xFF  # 数据区内翻转
        bad = os.path.join(d, "bad.tfrecord")
        with open(bad, "wb") as fp:
            fp.write(bytes(raw))

        try:
            list(iter_tfrecord(bad, on_crc_error="raise"))
            check("CRC raise 抛错", False)
        except ValueError:
            check("CRC raise 抛错", True)
        kept = list(iter_tfrecord(bad, on_crc_error="skip"))
        check("CRC skip 跳过坏条", len(kept) == 4)
        try:
            list(iter_tfrecord(bad, on_crc_error="nope"))
            check("非法 on_crc_error 抛错", False)
        except ValueError:
            check("非法 on_crc_error 抛错", True)


# ----------------------------------------------------------------------
# 3. Parser 行格式
# ----------------------------------------------------------------------

def test_parser_batches():
    schema = make_schema()
    with tempfile.TemporaryDirectory() as d:
        p1 = os.path.join(d, "p1.tfrecord")
        p2 = os.path.join(d, "p2.tfrecord")
        write_tfrecord(p1, make_examples(10, 0))
        write_tfrecord(p2, make_examples(10, 10))
        parser = TFRecordParser(schema, d)
        check("list_partitions 平铺目录", parser.list_partitions() == [])
        check("row_count", parser.row_count() == 20)
        batches = list(parser.iter_batches(batch_rows=6))
        # 按文件流式攒 batch：每文件 10 条 -> [6,4] x2
        check("batch 切分 [6,4]x2", [len(b["label"]) for b in batches] == [6, 4, 6, 4])
        b0 = batches[0]
        check("sparse bytes 解码为 str", b0["user_id"][0] == ["u0", "u1"])
        check("sparse int", b0["item_id"][0] == [100, 200])
        check("dense float", abs(b0["price"][0][0] - 10.5) < 1e-6)
        check("seq 变长", b0["click_seq"][2] == [2, 3, 4])
        check("identity 标量", b0["scene_id"][1] == 1 and isinstance(b0["scene_id"][1], int))
        check("label 标量", b0["label"][1] == 1.0)
        check("extra label", b0["pay"][0] == 1.0)
        # plan：files_per_task=2 时一个单元覆盖两个文件
        plan = parser.plan_row_groups(row_groups_per_task=2)
        check("plan 文件分片", len(plan) == 1)
        got = [len(b["label"]) for b in parser.iter_plan(plan, batch_rows=100)]
        check("iter_plan 全量（单元内按文件攒 batch）", got == [10, 10])
        plan1 = parser.plan_row_groups(row_groups_per_task=1)
        check("plan 单文件单元", len(plan1) == 2)


def test_field_map_override():
    # Example 内 key 与 schema 名不同时，用 tfrecord_fields 映射
    schema = make_schema(tfrecord_fields={"user_id": {"key": "uid", "kind": "bytes"}})
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "a.tfrecord")
        ex = make_examples(3)
        for e in ex:
            e["uid"] = e.pop("user_id")
        write_tfrecord(p, ex)
        parser = TFRecordParser(schema, d)
        b = next(parser.iter_batches(batch_rows=10))
        check("tfrecord_fields key 映射", b["user_id"][0] == ["u0", "u1"])


# ----------------------------------------------------------------------
# 4. 端到端：dataset + collate，与 parquet 路径格式一致
# ----------------------------------------------------------------------

def _write_parquet_same_data(d: str, n: int):
    import pyarrow as pa
    import pyarrow.parquet as pq
    ex = make_examples(n)
    table = pa.table({
        "user_id": pa.array([[v.decode() for v in vals] for vals in
                             (e["user_id"][1] for e in ex)]),
        "item_id": pa.array([e["item_id"][1] for e in ex]),
        "price": pa.array([e["price"][1] for e in ex],
                          type=pa.list_(pa.float32())),
        "ctr": pa.array([e["ctr"][1] for e in ex],
                        type=pa.list_(pa.float32())),
        "click_seq": pa.array([e["click_seq"][1] for e in ex]),
        "scene_id": pa.array([e["scene_id"][1][0] for e in ex]),
        "label": pa.array([e["label"][1][0] for e in ex], type=pa.float32()),
        "pay": pa.array([e["pay"][1][0] for e in ex], type=pa.float32()),
    })
    pq.write_table(table, os.path.join(d, "part-0.parquet"))


def test_e2e_and_parquet_consistency():
    from flatwhite_torch.io.parquet_parser import ParquetParser
    schema = make_schema()
    n = 16
    with tempfile.TemporaryDirectory() as d:
        tf_d, pq_d = os.path.join(d, "tf"), os.path.join(d, "pq")
        os.makedirs(tf_d)
        os.makedirs(pq_d)
        write_tfrecord(os.path.join(tf_d, "a.tfrecord"), make_examples(n))
        _write_parquet_same_data(pq_d, n)

        def run(parser):
            ds = BaseIterableDataset(parser, schema, batch_rows=8)
            rows = list(ds)
            return collate_batch(rows, schema)

        b_tf = run(TFRecordParser(schema, tf_d))
        b_pq = run(ParquetParser(schema, pq_d))
        check("batch key 一致", set(b_tf.keys()) == set(b_pq.keys()))
        for k in b_tf:
            a, b_ = b_tf[k], b_pq[k]
            check(f"batch 列一致: {k}",
                  a.shape == b_.shape
                  and bool((a == b_).all()) if a.dtype != torch.float32
                  else (a.shape == b_.shape
                        and bool(torch.allclose(a, b_, atol=1e-6))))
        # 别名可用
        check("ParquetIterableDataset 别名", isinstance(
            ParquetIterableDataset(ParquetParser(schema, pq_d), schema),
            BaseIterableDataset))
        check("TFRecordIterableDataset 别名", isinstance(
            TFRecordIterableDataset(TFRecordParser(schema, tf_d), schema),
            BaseIterableDataset))


# ----------------------------------------------------------------------
# 5. DataLoader 预读取参数
# ----------------------------------------------------------------------

def test_loader_kwargs():
    kw = loader_kwargs(4)
    check("默认 prefetch=2", kw["prefetch_factor"] == 2)
    check("默认 persistent_workers", kw["persistent_workers"] is True)
    check("无 CUDA 时 pin_memory=False",
          kw["pin_memory"] == torch.cuda.is_available())
    kw0 = loader_kwargs(0)
    check("num_workers=0 不设 prefetch",
          "prefetch_factor" not in kw0 and "persistent_workers" not in kw0)
    check("显式 pin_memory=True", loader_kwargs(2, pin_memory=True)["pin_memory"] is True)
    check("resolve_pin_memory None", resolve_pin_memory(None) == torch.cuda.is_available())


def test_dataloader_smoke():
    schema = make_schema()
    with tempfile.TemporaryDirectory() as d:
        write_tfrecord(os.path.join(d, "a.tfrecord"), make_examples(16))
        loader = build_from_schema(
            schema, d, batch_size=4, num_workers=2, data_format="tfrecord",
            prefetch_factor=3, persistent_workers=True, pin_memory=False)
        check("loader prefetch 生效", loader.prefetch_factor == 3)
        check("loader persistent_workers", loader.persistent_workers is True)
        batches = [b for _, b in zip(range(2), loader)]
        check("多 worker 产出 batch", len(batches) == 2
              and batches[0]["label"].shape == (4,))


def main():
    test_codec_roundtrip()
    test_iter_tfrecord()
    test_crc_error()
    test_parser_batches()
    test_field_map_override()
    test_e2e_and_parquet_consistency()
    test_loader_kwargs()
    test_dataloader_smoke()
    print("ALL PASSED")


if __name__ == "__main__":
    main()
