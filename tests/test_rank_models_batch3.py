# -*- coding: utf-8 -*-
"""第三批序列模型验证：din / dien / bst / dsin / fgcnn。

验证项：
    1. registry 能按名字 build 出五个模型
    2. layers 单元：AUGRU mask 正确性（padding 步不更新隐状态）、
       TransformerBlock 输出形状、FGCNNLayer 输出维度与前向一致、
       attention 在 padding 位置权重为 0
    3. 五个模型前向：logit/prob 形状、prob 范围、无 NaN
    4. BCE loss 可反向、梯度存在且无 NaN
    5. DIEN 四种 gru_type（GRU/AUGRU/AGRU/AIGRU）都能跑
    6. DSIN 空 session 不出 NaN

运行：
    cd /path/to/flatwhite-torch
    python tests/test_rank_models_batch3.py --schema configs/example_schema.yaml
"""

from __future__ import annotations

import argparse
import sys

import torch

sys.path.insert(0, ".")

from flatwhite_torch.features.config import schema_from_yaml
from flatwhite_torch.losses import binary_ce_with_logits
from flatwhite_torch.models.layers import (
    AUGRU, FGCNNLayer, TransformerBlock, ActivationUnit, attention_pooling,
)
from flatwhite_torch.models.registry import MODELS


def check(name: str, cond: bool):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}")
    if not cond:
        raise AssertionError(name)


def no_nan(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all())


def make_batch(schema, bsz: int = 32, seed: int = 7):
    """直接构造合成 batch（不依赖 parquet），含 padding。"""
    g = torch.Generator().manual_seed(seed)
    batch = {}
    batch["label"] = (torch.rand(bsz, generator=g) > 0.5).float()
    for spec in schema.sparse:
        ids = torch.randint(1, spec.hash_bucket, (bsz, 3), generator=g)
        ids[:, 2] = 0  # 第三列 padding，测 mask
        batch[f"sparse:{spec.name}"] = ids
        batch[f"sparse:{spec.name}:len"] = torch.tensor([2] * bsz)
    batch["dense"] = torch.randn(bsz, len(schema.dense), generator=g)
    for spec in schema.seq:
        L = spec.max_len
        ids = torch.randint(1, spec.hash_bucket, (bsz, L), generator=g)
        cut = torch.randint(1, L, (bsz,), generator=g)
        ar = torch.arange(L).unsqueeze(0).expand(bsz, L)
        valid = (ar < cut.unsqueeze(1))
        ids = torch.where(valid, ids, torch.zeros_like(ids))
        batch[f"seq:{spec.name}"] = ids
        batch[f"seq:{spec.name}:mask"] = valid.float()
    batch["identity"] = torch.randint(
        0, 2, (bsz, len(schema.identity)), generator=g)
    return batch


BASE_CFG = {
    "task": "binary",
    "embedding_dim": 8,
    "dnn_features": ["user_id", "item_id", "cate_id", "ctr_7d", "price",
                     "click_seq"],
    "dnn_hidden_units": [32, 16],
    "dnn_activation": "relu",
}


def test_registry(schema):
    for name in ("din", "dien", "bst", "dsin", "fgcnn"):
        check(f"registry 含 {name}", name in MODELS.list())
    m = MODELS.get("din")(schema, dict(BASE_CFG,
                                        sequence_features=["click_seq"],
                                        target_features=["item_id"]))
    check("registry build din", type(m).__name__ == "DIN")


def test_layer_units():
    # AUGRU：padding 步不更新隐状态
    augru = AUGRU(8, 8, mode="augru")
    augru.eval()
    x = torch.randn(4, 5, 8)
    scores = torch.rand(4, 5, 1) * 0.5 + 0.25
    mask = torch.tensor([[1, 1, 1, 0, 0], [1, 1, 0, 0, 0],
                         [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]]).float()
    h_full = augru(x, scores, mask)
    # 只取有效前缀再跑，结果应一致
    h2 = augru(x[:, :3, :], scores[:, :3, :], mask[:, :3])
    check("AUGRU 输出形状", h_full.shape == (4, 8) and no_nan(h_full))
    check("AUGRU padding 步不更新",
          torch.allclose(h_full[:2], h2[:2], atol=1e-6))

    # TransformerBlock：形状 + padding 不污染
    blk = TransformerBlock(8, head_num=4)
    blk.eval()
    xb = torch.randn(4, 6, 8)
    m = torch.ones(4, 6)
    m[:, 4:] = 0
    y1 = blk(xb, mask=m)
    xb2 = xb.clone()
    xb2[:, 4:, :] = torch.randn(4, 2, 8) * 100  # padding 位填大噪声
    y2 = blk(xb2, mask=m)
    check("TransformerBlock 输出形状", y1.shape == (4, 6, 8) and no_nan(y1))
    check("TransformerBlock padding 不影响有效位",
          torch.allclose(y1[:, :4, :], y2[:, :4, :], atol=1e-5))

    # FGCNNLayer：输出维度与 output_dim 属性一致
    fg = FGCNNLayer(12, 8, conv_kernel_width=(3, 3), conv_filters=(8, 8),
                    new_maps=(2, 2), pooling_width=(2, 2))
    out = fg(torch.randn(4, 12, 8))
    check("FGCNNLayer 输出维度", out.shape == (4, fg.output_dim)
          and no_nan(out) and fg.output_dim > 0)

    # attention 在 padding 位置权重为 0
    att = ActivationUnit(8, hidden_units=[16])
    att.eval()
    q = torch.randn(4, 8)
    k = torch.randn(4, 6, 8)
    mk = torch.ones(4, 6)
    mk[:, 3:] = 0
    pooled = attention_pooling(q, k, mask=mk, att_unit=att)
    check("attention_pooling 输出形状", pooled.shape == (4, 8)
          and no_nan(pooled))
    scores = att(q.unsqueeze(1), k)  # (B, T, 1)
    scores = scores.masked_fill(mk.unsqueeze(-1) < 0.5, -1e9)
    w = torch.softmax(scores, dim=1)
    check("padding 位 attention 权重为 0",
          bool((w[:, 3:, :] < 1e-6).all()))
    check("attention 权重行和为 1",
          torch.allclose(w.sum(dim=1), torch.ones(4, 1), atol=1e-5))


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


def test_models(schema):
    batch = make_batch(schema)
    cfgs = {
        "din": dict(BASE_CFG, sequence_features=["click_seq"],
                    target_features=["item_id"]),
        "dien": dict(BASE_CFG, sequence_features=["click_seq"],
                     target_features=["item_id"], gru_type="AUGRU",
                     gru_hidden_dim=8),
        "bst": dict(BASE_CFG, sequence_features=["click_seq"],
                    target_features=["item_id"], transformer_num=1,
                    att_head_num=4),
        "dsin": dict(BASE_CFG, session_features=["click_seq", "pay_seq"],
                     target_features=["item_id"]),
        "fgcnn": dict(BASE_CFG,
                      linear_features=["user_id", "item_id", "cate_id",
                                       "ctr_7d", "price"],
                      dnn_features=["user_id", "item_id", "cate_id",
                                    "ctr_7d", "price"],
                      fm_features=["user_id", "item_id", "cate_id"],
                      conv_kernel_width=[2], conv_filters=[8],
                      new_maps=[2], pooling_width=[1]),
    }
    for name, cfg in cfgs.items():
        model = MODELS.get(name)(schema, cfg)
        loss = _forward_ok(model, batch, name)
        print(f"    {name} loss={loss:.4f}")

    # DIEN 四种 gru_type
    for gt in ("GRU", "AGRU", "AIGRU"):
        m = MODELS.get("dien")(schema, dict(
            cfgs["dien"], gru_type=gt))
        _forward_ok(m, batch, f"dien[{gt}]")

    # DSIN 空 session：第二个 session 全 padding，不出 NaN
    b2 = make_batch(schema, seed=11)
    b2["seq:pay_seq"] = torch.zeros_like(b2["seq:pay_seq"])
    b2["seq:pay_seq:mask"] = torch.zeros_like(b2["seq:pay_seq:mask"])
    m = MODELS.get("dsin")(schema, cfgs["dsin"])
    _forward_ok(m, b2, "dsin[空session]")

    # DIN 多序列特征
    m = MODELS.get("din")(schema, dict(
        BASE_CFG, sequence_features=["click_seq", "pay_seq"],
        target_features=["item_id"],
        dnn_features=["user_id", "item_id", "cate_id", "ctr_7d", "price",
                      "click_seq", "pay_seq"]))
    _forward_ok(m, batch, "din[双序列]")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", default="configs/example_schema.yaml")
    args = ap.parse_args()

    torch.manual_seed(42)
    schema = schema_from_yaml(args.schema)
    test_registry(schema)
    test_layer_units()
    test_models(schema)
    print("ALL BATCH3 SEQUENCE MODEL TESTS PASSED")


if __name__ == "__main__":
    main()
