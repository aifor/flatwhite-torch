# -*- coding: utf-8 -*-
"""端到端验证：parquet -> Dataset -> batch -> 模型前向 -> loss -> 反向。

验证项：
    1. parquet 解析：分区裁剪、投列裁剪、谓词下推（is_train==1 过滤生效）
    2. Dataset 迭代：四类特征解析正确（shapes、pad/trunc、哈希 id 非负）
    3. DataLoader 多 worker（num_workers=2）能正常产出 batch
    4. WDL 前向：输出形状、概率范围、loss 可反向、无 NaN、梯度存在
    5. DSSM 前向：user/item 向量已归一化、in-batch softmax loss 可反向
    6. 变换单元测试：pad_or_trunc、dense transform、稳定哈希一致性

运行：
    cd /path/to/flatwhite-torch
    python tests/make_synthetic_data.py --out /tmp/fwtest
    python tests/test_pipeline.py --data-root /tmp/fwtest
"""

from __future__ import annotations

import argparse
import sys

import torch

sys.path.insert(0, ".")

from flatwhite_torch.data import transforms as T
from flatwhite_torch.data.dataset import ParquetIterableDataset, collate_batch
from flatwhite_torch.features.config import schema_from_yaml
from flatwhite_torch.io.parquet_parser import ParquetParser
from flatwhite_torch.losses import (
    binary_ce_with_logits,
    bound_bce,
    focal_loss,
    inbatch_softmax_loss,
)
from flatwhite_torch.models import DSSM, WideAndDeep
from flatwhite_torch.train.dataloader import build_from_schema
from torch.utils.data import DataLoader
from functools import partial

WDL_CFG = {
    "task": "binary",
    "embedding_dim": 8,
    "dnn_hidden_units": [64, 32],
    "dnn_activation": "relu",
    "region_number": 2,
    "linear_features": ["user_id", "item_id", "cate_id", "ctr_7d", "price"],
    "dnn_features": ["user_id", "item_id", "cate_id", "ctr_7d", "price"],
    "bias_features": ["scene_id"],
    "bias_hidden_units": [16, 8],
}

DSSM_CFG = {
    "embedding_dim": 16,
    "user_dnn_hidden_units": [32, 16],
    "item_dnn_hidden_units": [32, 16],
    "dnn_activation": "swish",
    "temperature": 0.05,
    "loss_type": "softmax",
    "user_features": ["user_id", "ctr_7d", "click_seq"],
    "item_features": ["item_id", "cate_id", "price"],
}


def check(name: str, cond: bool):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}")
    if not cond:
        raise AssertionError(name)


def test_transforms():
    check("pad_or_trunc 截断", T.pad_or_trunc([1, 2, 3, 4], 2) == [1, 2])
    check("pad_or_trunc 补齐", T.pad_or_trunc([1], 3) == [1, 0, 0])
    check("pad_or_trunc 空值", T.pad_or_trunc(None, 2) == [0, 0])
    h1 = T.stable_hash("cate_1")
    check("稳定哈希一致性", h1 == T.stable_hash("cate_1") and h1 >= 0)
    import numpy as np
    v = T.apply_dense_transform([0.0, 1.0], "log", {})
    check("dense log 变换",
          bool(np.allclose(v, np.log1p([0.0, 1.0]).astype(np.float32))))
    v = T.apply_dense_transform([50.0], "norm", {"mean": 50.0, "std": 30.0})
    check("dense norm 变换", bool(np.allclose(v, [0.0], atol=1e-6)))


def test_parser(schema, data_root):
    parser = ParquetParser(schema, data_root)
    parts = parser.list_partitions()
    check("分区列表", parts == ["dt=2026-10-14", "dt=2026-10-15"])

    # 分区裁剪：只读一个分区
    plan_one = parser.plan_row_groups(["dt=2026-10-14"])
    check("分区裁剪生效", len(plan_one) > 0 and all(
        "dt=2026-10-14" in p for p, _ in plan_one))

    # 谓词下推：is_train==1，约 75% 样本保留
    total = parser.row_count()
    check("谓词下推过滤", 0 < total < 4000, )
    print(f"      过滤后样本数={total}（原始 4000，期望约 3000）")

    n_rows, n_batches = 0, 0
    first_batch = None
    for raw in parser.iter_batches(batch_rows=512):
        n_batches += 1
        n_rows += len(raw["label"])
        if first_batch is None:
            first_batch = raw
            check("batch 含标签列", "label" in raw and "user_id" in raw)
            check("分区列补回", raw.get("dt", [None])[0] in
                  ("2026-10-14", "2026-10-15"))
            # batch 按 row group 对齐切分，首个 batch 行数 <= batch_rows
            check("首个 batch 行数合法",
                  0 < len(raw["label"]) <= 512)
    check("iter_batches 总行数 == 过滤后样本数", n_rows == total)
    check("iter_batches 产出多 batch", n_batches > 1)


def test_dataset_and_loader(schema, data_root):
    loader = build_from_schema(schema, data_root, batch_size=256,
                               num_workers=2)
    batch = next(iter(loader))
    check("batch keys", set(batch.keys()) >= {"label", "dense", "identity"})
    check("label 形状", tuple(batch["label"].shape) == (256,))
    check("sparse 形状",
          tuple(batch["sparse:user_id"].shape)[0] == 256
          and batch["sparse:user_id"].dtype == torch.long)
    check("sparse id 非负", bool((batch["sparse:item_id"] >= 0).all()))
    check("dense 形状", tuple(batch["dense"].shape) == (256, 2))
    check("seq 形状",
          tuple(batch["seq:click_seq"].shape) == (256, 20))
    check("seq mask 形状",
          tuple(batch["seq:click_seq:mask"].shape) == (256, 20))
    check("identity 形状", tuple(batch["identity"].shape) == (256, 2))
    check("无 NaN", not bool(torch.isnan(batch["dense"]).any()))
    return batch


def _backward_ok(model, loss):
    loss.backward()
    grads = [p.grad for p in model.parameters()
             if p.requires_grad and p.grad is not None]
    check("梯度存在", len(grads) > 0)
    check("梯度无 NaN", not any(bool(torch.isnan(g).any()) for g in grads))
    check("loss 有限", bool(torch.isfinite(loss).item()))
    print(f"      loss={loss.item():.4f}")


def test_wdl(schema, batch):
    model = WideAndDeep(schema, WDL_CFG)
    out = model(batch)
    check("WDL logit 形状", tuple(out["logit"].shape) == (256, 1))
    check("WDL prob 范围",
          bool(((out["prob"] >= 0) & (out["prob"] <= 1)).all()))
    check("WDL region_score 归一化",
          bool(torch.allclose(out["region_score"].sum(1),
                              torch.ones(256), atol=1e-5)))
    loss = binary_ce_with_logits(out["logit"], batch["label"])
    _backward_ok(model, loss)
    # 其他损失也能跑通
    for fn in (focal_loss, bound_bce):
        model.zero_grad()
        _backward_ok(model, fn(model(batch)["logit"], batch["label"]))


def test_dssm(schema, batch):
    model = DSSM(schema, DSSM_CFG)
    out = model(batch)
    check("DSSM user_vec 形状",
          tuple(out["user_vec"].shape) == (256, 16))
    n = torch.norm(out["user_vec"], dim=1)
    check("DSSM user_vec 已归一化", bool(torch.allclose(
        n, torch.ones(256), atol=1e-5)))
    loss = inbatch_softmax_loss(out["user_vec"], out["item_vec"])
    _backward_ok(model, loss)
    # encode_user / encode_item 可独立调用（推理导出用）
    check("encode_user 独立调用",
          tuple(model.encode_user(batch).shape) == (256, 16))
    check("encode_item 独立调用",
          tuple(model.encode_item(batch).shape) == (256, 16))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--schema", default="configs/example_schema.yaml")
    args = ap.parse_args()

    torch.manual_seed(42)
    schema = schema_from_yaml(args.schema)
    check("schema 加载",
          len(schema.sparse) == 3 and len(schema.dense) == 2
          and len(schema.seq) == 2 and len(schema.identity) == 2)

    test_transforms()
    test_parser(schema, args.data_root)
    batch = test_dataset_and_loader(schema, args.data_root)
    test_wdl(schema, batch)
    test_dssm(schema, batch)
    print("\n全部验证通过。")


if __name__ == "__main__":
    main()
