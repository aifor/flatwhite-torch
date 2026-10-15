# -*- coding: utf-8 -*-
"""第二批排序模型验证：autoint / fibinet / nfm / pnn / afm / difm。

验证项：
    1. registry 能按名字 build 出六个模型
    2. 新 layers 算子：BiInteractionPooling 公式、InteractingLayer 输出形状与
       attention 行归一化、SENETLayer 加权形状、BilinearInteraction 三种类型、
       Inner/OuterProduct 输出形状、AFMLayer attention 归一化与输出形状
    3. 六个模型前向：logit/prob 形状、prob∈[0,1]、无 NaN
    4. BCE loss 可反向、梯度存在且无 NaN
    5. 退化形态：autoint 只有 deep / pnn 只用 outer / afm 退化为 FM
    6. 真实 DataLoader batch 跑通六个模型

运行：
    cd /path/to/flatwhite-torch
    python tests/make_synthetic_data.py --out /tmp/fwtest
    python tests/test_rank_models_batch2.py --data-root /tmp/fwtest
"""

from __future__ import annotations

import argparse
import sys

import torch

sys.path.insert(0, ".")

from flatwhite_torch.features.config import schema_from_yaml
from flatwhite_torch.losses import binary_ce_with_logits
from flatwhite_torch.models.layers import (AFMLayer, BiInteractionPooling,
                                            BilinearInteraction,
                                            InnerProductLayer,
                                            InteractingLayer,
                                            OuterProductLayer, SENETLayer)
from flatwhite_torch.models.registry import MODELS
from flatwhite_torch.train.dataloader import build_from_schema

BASE_CFG = {
    "task": "binary",
    "embedding_dim": 8,
    "linear_features": ["user_id", "item_id", "cate_id", "ctr_7d", "price"],
    "dnn_features": ["user_id", "item_id", "cate_id", "ctr_7d", "price",
                     "click_seq"],
    "fm_features": ["user_id", "item_id", "cate_id", "click_seq"],
    "dnn_hidden_units": [32, 16],
    "dnn_activation": "relu",
}

MODELS6 = ("autoint", "fibinet", "nfm", "pnn", "afm", "difm")


def check(name: str, cond: bool):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}")
    if not cond:
        raise AssertionError(name)


def no_nan(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all())


def test_registry(schema):
    for name in MODELS6:
        check(f"registry 含 {name}", name in MODELS.list())
    m = MODELS.get("autoint")(schema, dict(BASE_CFG))
    check("registry build autoint", type(m).__name__ == "AutoInt")


def test_layers():
    # BiInteractionPooling 公式
    bi = BiInteractionPooling()
    x = torch.randn(4, 5, 8)
    out = bi(x)
    ref = 0.5 * (x.sum(1).pow(2) - (x * x).sum(1))
    check("BiInteraction 输出形状", out.shape == (4, 8))
    check("BiInteraction 公式正确", torch.allclose(out, ref, atol=1e-6))

    # InteractingLayer：输出形状 + attention 行归一化
    att = InteractingLayer(att_embedding_size=8, head_num=2, use_res=True)
    y = att(torch.randn(4, 5, 8))
    check("InteractingLayer 输出形状", y.shape == (4, 5, 16))
    check("InteractingLayer 无 NaN", no_nan(y))
    row_sum = att.att_scores.sum(dim=-1)
    check("attention 行和为 1",
          torch.allclose(row_sum, torch.ones_like(row_sum), atol=1e-5))

    # InteractingLayer 无残差 + scaling（DIFM 用法）
    att2 = InteractingLayer(att_embedding_size=4, head_num=4, use_res=False,
                            scaling=True)
    y2 = att2(torch.randn(3, 6, 8))
    check("InteractingLayer[no-res] 输出形状", y2.shape == (3, 6, 16))

    # SENETLayer
    se = SENETLayer(field_size=5, reduction_ratio=3)
    z = se(torch.randn(4, 5, 8))
    check("SENETLayer 输出形状", z.shape == (4, 5, 8))
    check("SENETLayer 无 NaN", no_nan(z))

    # BilinearInteraction 三种类型
    for bt in ("all", "each", "interaction"):
        bl = BilinearInteraction(bilinear_type=bt, field_size=5,
                                 embedding_dim=8)
        w = bl(torch.randn(4, 5, 8))
        check(f"Bilinear[{bt}] 输出形状", w.shape == (4, 10, 8))
        check(f"Bilinear[{bt}] 无 NaN", no_nan(w))

    # Inner / Outer product
    ip = InnerProductLayer()
    check("InnerProduct 输出形状", ip(torch.randn(4, 5, 8)).shape == (4, 10))
    for kt in ("mat", "vec", "num"):
        op = OuterProductLayer(kernel_type=kt, field_size=5, embedding_dim=8)
        o = op(torch.randn(4, 5, 8))
        check(f"OuterProduct[{kt}] 输出形状", o.shape == (4, 10))
        check(f"OuterProduct[{kt}] 无 NaN", no_nan(o))

    # AFMLayer：输出形状 + attention 归一化
    afm = AFMLayer(attention_factor=8)
    a = afm(torch.randn(4, 5, 8))
    check("AFMLayer 输出形状", a.shape == (4, 1))
    s = afm.att_scores.sum(dim=1)
    check("AFM attention 归一化",
          torch.allclose(s, torch.ones_like(s), atol=1e-5))
    check("AFMLayer 无 NaN", no_nan(a))


def _forward_ok(model, batch, name) -> float:
    model.train()
    out = model(batch)
    check(f"{name} logit 形状", out["logit"].shape == (256, 1))
    check(f"{name} prob 范围",
          bool(((out["prob"] >= 0) & (out["prob"] <= 1)).all()))
    check(f"{name} 无 NaN", no_nan(out["logit"]) and no_nan(out["prob"]))
    loss = binary_ce_with_logits(out["logit"], batch["label"])
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    check(f"{name} 梯度存在", len(grads) > 0)
    check(f"{name} 梯度无 NaN",
          all(bool(torch.isfinite(g).all()) for g in grads))
    check(f"{name} loss 有限", bool(torch.isfinite(loss)))
    model.zero_grad()
    return float(loss)


def test_models(schema, loader):
    batch = next(iter(loader))
    for name in MODELS6:
        model = MODELS.get(name)(schema, dict(BASE_CFG))
        loss = _forward_ok(model, batch, name)
        print(f"    {name} loss={loss:.4f}")

    # 退化形态
    deep_only = MODELS.get("autoint")(
        schema, dict(BASE_CFG, att_layer_num=0))
    _forward_ok(deep_only, batch, "autoint[deep-only]")
    outer_only = MODELS.get("pnn")(
        schema, dict(BASE_CFG, use_inner=False, use_outer=True,
                     kernel_type="vec"))
    _forward_ok(outer_only, batch, "pnn[outer-only]")
    fm_only = MODELS.get("afm")(schema, dict(BASE_CFG, use_attention=False))
    _forward_ok(fm_only, batch, "afm[fm-only]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-root", required=True)
    ap.add_argument("--schema", default="configs/example_schema.yaml")
    args = ap.parse_args()

    torch.manual_seed(42)
    schema = schema_from_yaml(args.schema)
    test_registry(schema)
    test_layers()

    loader = build_from_schema(schema, args.data_root, batch_size=256,
                               num_workers=2)
    test_models(schema, loader)
    print("ALL BATCH2 RANK MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
