# -*- coding: utf-8 -*-
"""生成合成 parquet 测试数据。

生成 hive 分区目录结构：
    <out>/dt=2026-10-14/part-0000.parquet
    <out>/dt=2026-10-15/part-0000.parquet

列覆盖：sparse（int64 多值 / string 多值）、dense（float 列表）、
seq（变长 int64 / string）、identity（int64 标量）、label、is_train。
"""

from __future__ import annotations

import argparse
import os
import random

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq


def make_partition(n: int, seed: int) -> pd.DataFrame:
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        n_cate = rng.randint(1, 3)
        rows.append({
            "user_id": [rng.randint(1, 999999)],
            "item_id": [rng.randint(1, 499999), rng.randint(1, 499999)],
            "cate_id": [f"cate_{rng.randint(1, 9999)}" for _ in range(n_cate)],
            "is_train": rng.choice([1, 1, 1, 0]),  # 25% 为过滤样本
            "ctr_7d": [rng.random() * 0.2],
            "price": [rng.gauss(50, 30)],
            "click_seq": [rng.randint(1, 499999)
                          for _ in range(rng.randint(0, 30))],
            "pay_seq": [f"pay_{rng.randint(1, 99999)}"
                        for _ in range(rng.randint(0, 12))],
            "scene_id": rng.randint(1, 5),
            "label": float(rng.random() < 0.3),
        })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--rows-per-part", type=int, default=2000)
    args = ap.parse_args()

    schema = pa.schema([
        ("user_id", pa.list_(pa.int64())),
        ("item_id", pa.list_(pa.int64())),
        ("cate_id", pa.list_(pa.string())),
        ("is_train", pa.int64()),
        ("ctr_7d", pa.list_(pa.float64())),
        ("price", pa.list_(pa.float64())),
        ("click_seq", pa.list_(pa.int64())),
        ("pay_seq", pa.list_(pa.string())),
        ("scene_id", pa.int64()),
        ("label", pa.float64()),
    ])

    for day, seed in [("2026-10-14", 1), ("2026-10-15", 2)]:
        part_dir = os.path.join(args.out, f"dt={day}")
        os.makedirs(part_dir, exist_ok=True)
        df = make_partition(args.rows_per_part, seed)
        table = pa.Table.from_pandas(df, schema=schema, preserve_index=False)
        # 写成多个 row group，验证按 row group 分片读取
        pq.write_table(table, os.path.join(part_dir, "part-0000.parquet"),
                       row_group_size=500)
        print(f"wrote {part_dir}/part-0000.parquet rows={len(df)}")


if __name__ == "__main__":
    main()
