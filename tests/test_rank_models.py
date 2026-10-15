# -*- coding: utf-8 -*-
"""第一批排序模型验证：registry + layers 算子 + deepfm/dcn/xdeepfm。

验证项：
    1. registry 能按名字 build 出 deepfm/dcn/xdeepfm
    2. layers 单元：FM 公式、CrossNet 输出形状、CIN 输出维度、Dice 前向
    3. 三个模型前向：logit/prob 形状、prob 范围、无 NaN
    4. BCE loss 可反向、梯度存在且无 NaN
    5. DCN 两种退化形态（only-cross / only-deep）能跑
    6. 真实 DataLoader batch 跑通三个模型

运行：
    cd /path/to/flatwhite-torch
    python tests/make_synthetic_data.py --out /tmp/fwtest
    python tests/test_rank_models.py --data-root /tmp/fwtest
"""

from __future__ import annotations

import argparse
import sys

import torch

sys.path.insert(0, ".")

from flatwhite_torch.features.config import schema_from_yaml
from flatwhite_torch.losses import binary_ce_with_logits
from flatwhite_torch.models.layers import CIN, FM, CrossNet, Dice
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


def check(name: str, cond: bool):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}")
    if not cond:
        raise AssertionError(name)


def no_nan(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all())


def test_registry(schema):
    for name in ("deepfm", "dcn", "xdeepfm"):
        check(f"registry 含 {name}", name in MODELS.list())
    m = MODELS.get("deepfm")(schema, dict(BASE_CFG))
    check("registry build deepfm", type(m).__name__ == "DeepFM")


def test_layers():
    # FM 公式：0.5 * sum((sum v)^2 - sum v^2)
    fm = FM()
    x = torch.randn(4, 5, 8)
    out = fm(x)
    ref = 0.5 * ((x.sum(1).pow(2) - (x * x).sum(1)).sum(1, keepdim=True))
    check("FM 输出形状", out.shape == (4, 1))
    check("FM 公式正确", torch.allclose(out, ref, atol=1e-6))

    # CrossNet 两种参数化
    for p in ("vector", "matrix"):
        cn = CrossNet(16, layer_num=2, parameterization=p)
        y = cn(torch.randn(4, 16))
        check(f"CrossNet[{p}] 输出形状", y.shape == (4, 16))
        check(f"CrossNet[{p}] 无 NaN", no_nan(y))

    # CIN 输出维度：split_half -> sum[:-1]//2 + last；否则 sum
    cin = CIN(field_size=6, layer_size=(8, 8), split_half=True)
    check("CIN 输出维度(split_half)",
          cin.output_dim == 8 // 2 + 8 and cin(torch.randn(4, 6, 8)).shape == (4, 12))
    cin2 = CIN(field_size=6, layer_size=(8, 8), split_half=False)
    check("CIN 输出维度(不 split)",
          cin2.output_dim == 16 and cin2(torch.randn(4, 6, 8)).shape == (4, 16))

    # Dice 前向
    d = Dice(16)
    d.train()
    y = d(torch.randn(4, 16))
    check("Dice 输出形状", y.shape == (4, 16) and no_nan(y))


def _forward_ok(model, batch, tag):
    model.train()
    out = model(batch)
    check(f"{tag} logit 形状", out["logit"].shape == (batch["label"].shape[0], 1))
    check(f"{tag} prob 形状", out["prob"].shape == (batch["label"].shape[0], 1))
    check(f"{tag} prob 范围", bool(((out["prob"] >= 0) & (out["prob"] <= 1)).all()))
    check(f"{tag} 无 NaN", no_nan(out["logit"]) and no_nan(out["prob"]))
    loss = binary_ce_with_logits(out["logit"], batch["label"])
    check(f"{tag} loss 有限", bool(torch.isfinite(loss)))
    model.zero_grad()
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    check(f"{tag} 梯度存在", len(grads) > 0)
    check(f"{tag} 梯度无 NaN", all(no_nan(g) for g in grads))
    return float(loss)


def test_models(schema, loader):
    batch = next(iter(loader))
    cfgs = {
        "deepfm": dict(BASE_CFG),
        "dcn": dict(BASE_CFG, cross_num=2, cross_parameterization="vector"),
        "xdeepfm": dict(BASE_CFG, cin_layer_size=[16, 16], cin_split_half=True),
    }
    for name, cfg in cfgs.items():
        model = MODELS.get(name)(schema, cfg)
        loss = _forward_ok(model, batch, name)
        print(f"    {name} loss={loss:.4f}")

    # DCN 退化形态
    only_cross = MODELS.get("dcn")(
        schema, dict(BASE_CFG, dnn_hidden_units=[], cross_num=2))
    _forward_ok(only_cross, batch, "dcn[only-cross]")
    only_deep = MODELS.get("dcn")(
        schema, dict(BASE_CFG, dnn_hidden_units=[16], cross_num=0))
    _forward_ok(only_deep, batch, "dcn[only-deep]")

    # xDeepFM 无 CIN 退化
    no_cin = MODELS.get("xdeepfm")(schema, dict(BASE_CFG, cin_layer_size=[]))
    _forward_ok(no_cin, batch, "xdeepfm[no-cin]")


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
    print("ALL RANK MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
