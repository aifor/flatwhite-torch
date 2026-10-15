# -*- coding: utf-8 -*-
"""DIEN auxiliary loss 验证。

验证项：
    1. use_aux_loss=True 时 forward 返回 out["aux_loss"]，值有限且 > 0
    2. bce_with_aux：主损失 + aux_loss_weight * aux_loss，可反向，
       aux_net 和 GRU 参数都有梯度且无 NaN
    3. use_aux_loss=False 时行为与旧版一致（无 aux_loss key，
       相同随机种子下 logit/prob 与开启前完全一致）
    4. aux_loss_weight=0 时 bce_with_aux 退化为普通 BCE
    5. 序列长度 T=1 的边界：aux_loss 为 0，不崩

运行：
    cd /path/to/flatwhite-torch
    python tests/test_dien_auxloss.py
"""

from __future__ import annotations

import sys

import torch

sys.path.insert(0, ".")

from flatwhite_torch.features.schema import (
    FeatureSchema, FeatureSpec, FeatureType, LabelSpec, ValueType,
)
import flatwhite_torch.models  # noqa: F401 触发模型注册
from flatwhite_torch.losses import (
    bce_with_aux, binary_ce_with_logits, dien_aux_loss,
)
from flatwhite_torch.models.registry import MODELS


def check(name: str, cond: bool):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}")
    if not cond:
        raise AssertionError(name)


def no_nan(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all())


def make_schema() -> FeatureSchema:
    """含负采样序列特征 neg_click_seq 的 schema。"""
    feats = [
        FeatureSpec(name="user_id", feature_type=FeatureType.SPARSE,
                    value_type=ValueType.INT64, hash_bucket=1000),
        FeatureSpec(name="item_id", feature_type=FeatureType.SPARSE,
                    value_type=ValueType.INT64, hash_bucket=1000),
        FeatureSpec(name="click_seq", feature_type=FeatureType.SEQ,
                    value_type=ValueType.INT64, hash_bucket=1000, max_len=8),
        FeatureSpec(name="neg_click_seq", feature_type=FeatureType.SEQ,
                    value_type=ValueType.INT64, hash_bucket=1000, max_len=8),
        FeatureSpec(name="price", feature_type=FeatureType.DENSE,
                    value_type=ValueType.FLOAT32),
    ]
    return FeatureSchema(features=feats, label=LabelSpec(name="label"))


def make_batch(bsz: int = 16, tlen: int = 8, seed: int = 3):
    """直接构造合成 batch，含 padding 和负采样序列。"""
    g = torch.Generator().manual_seed(seed)
    batch = {}
    batch["label"] = (torch.rand(bsz, generator=g) > 0.5).float()
    for name in ("user_id", "item_id"):
        ids = torch.randint(1, 1000, (bsz, 3), generator=g)
        batch[f"sparse:{name}"] = ids
        batch[f"sparse:{name}:len"] = torch.tensor([3] * bsz)
    batch["dense"] = torch.randn(bsz, 1, generator=g)
    for name in ("click_seq", "neg_click_seq"):
        ids = torch.randint(1, 1000, (bsz, tlen), generator=g)
        cut = torch.randint(1, tlen + 1, (bsz,), generator=g)
        ar = torch.arange(tlen).unsqueeze(0).expand(bsz, tlen)
        valid = ar < cut.unsqueeze(1)
        batch[f"seq:{name}"] = torch.where(valid, ids, torch.zeros_like(ids))
        batch[f"seq:{name}:mask"] = valid.float()
    return batch


BASE_CFG = {
    "task": "binary",
    "embedding_dim": 8,
    "sequence_features": ["click_seq"],
    "target_features": ["item_id"],
    "dnn_features": ["user_id", "item_id", "price", "click_seq"],
    "gru_type": "AUGRU",
    "gru_hidden_dim": 8,
    "att_hidden_units": [16, 8],
    "dnn_hidden_units": [32, 16],
    "dnn_activation": "relu",
}


def test_aux_loss_forward():
    schema = make_schema()
    m = MODELS.get("dien")(schema, dict(BASE_CFG, use_aux_loss=True))
    m.eval()
    batch = make_batch()
    out = m(batch)
    check("aux 开启时返回 aux_loss", "aux_loss" in out)
    aux = out["aux_loss"]
    check("aux_loss 标量", aux.dim() == 0)
    check("aux_loss 有限且 > 0", bool(torch.isfinite(aux)) and float(aux) > 0)
    check("主输出形状正常",
          out["logit"].shape == (16, 1) and out["prob"].shape == (16, 1))
    check("prob 范围", bool(((out["prob"] >= 0) & (out["prob"] <= 1)).all()))


def test_aux_loss_backward():
    schema = make_schema()
    m = MODELS.get("dien")(schema, dict(BASE_CFG, use_aux_loss=True))
    m.train()
    batch = make_batch()
    out = m(batch)
    loss = bce_with_aux(out["logit"], batch["label"],
                        aux_loss=out["aux_loss"], aux_loss_weight=1.0)
    check("bce_with_aux 有限", bool(torch.isfinite(loss)))
    m.zero_grad()
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    check("有梯度", len(grads) > 0)
    check("梯度无 NaN",
          all(bool(torch.isfinite(g).all()) for g in grads))
    aux_grads = [p.grad for p in m.aux_net.parameters()
                 if p.grad is not None]
    check("aux_net 参数有梯度", len(aux_grads) > 0 and
          any(bool((g != 0).any()) for g in aux_grads))
    gru_grads = [p.grad for n, p in m.named_parameters()
                 if "gru1" in n and p.grad is not None]
    check("兴趣抽取 GRU 有梯度", len(gru_grads) > 0 and
          any(bool((g != 0).any()) for g in gru_grads))


def test_aux_disabled_unchanged():
    """关闭时行为与旧版一致：无 aux_loss key，同种子下输出一致。"""
    schema = make_schema()
    batch = make_batch()
    torch.manual_seed(11)
    m_off = MODELS.get("dien")(schema, dict(BASE_CFG, use_aux_loss=False))
    torch.manual_seed(11)
    m_on = MODELS.get("dien")(schema, dict(BASE_CFG, use_aux_loss=True))
    m_off.eval()
    m_on.eval()
    out_off = m_off(batch)
    out_on = m_on(batch)
    check("关闭时无 aux_loss key", "aux_loss" not in out_off)
    # aux_net 是额外参数，不影响主干权重初始化顺序一致性：
    # 比较主干输出（logit）应完全一致
    check("关闭/开启主干 logit 一致",
          bool(torch.allclose(out_off["logit"], out_on["logit"])))


def test_aux_weight_zero_degenerate():
    schema = make_schema()
    m = MODELS.get("dien")(schema, dict(BASE_CFG, use_aux_loss=True))
    m.eval()
    batch = make_batch()
    out = m(batch)
    l0 = bce_with_aux(out["logit"], batch["label"],
                      aux_loss=out["aux_loss"], aux_loss_weight=0.0)
    l1 = binary_ce_with_logits(out["logit"], batch["label"])
    check("weight=0 退化为普通 BCE", bool(torch.allclose(l0, l1)))
    l2 = bce_with_aux(out["logit"], batch["label"])  # aux_loss=None
    check("aux_loss=None 退化为普通 BCE", bool(torch.allclose(l2, l1)))


def test_aux_short_seq():
    """T=1 边界：无 (t, t+1) 对，aux_loss 为 0，不崩。"""
    schema = make_schema()
    m = MODELS.get("dien")(schema, dict(BASE_CFG, use_aux_loss=True))
    m.eval()
    batch = make_batch(tlen=1)
    out = m(batch)
    check("T=1 时 aux_loss 为 0", float(out["aux_loss"]) == 0.0)
    check("T=1 主输出无 NaN", no_nan(out["logit"]))


def test_dien_aux_loss_fn():
    """dien_aux_loss 函数级：全对正样本 -> loss 小，全错 -> loss 大。"""
    b, t = 8, 6
    mask = torch.ones(b, t)
    good = dien_aux_loss(torch.full((b, t), 0.9),
                         torch.full((b, t), 0.1), mask)
    bad = dien_aux_loss(torch.full((b, t), 0.1),
                        torch.full((b, t), 0.9), mask)
    check("函数值有限", bool(torch.isfinite(good) and torch.isfinite(bad)))
    check("预测越准 loss 越小", float(good) < float(bad))
    zero_mask = torch.zeros(b, t)
    z = dien_aux_loss(torch.full((b, t), 0.9),
                      torch.full((b, t), 0.1), zero_mask)
    check("全 mask 掉时 loss 有限", bool(torch.isfinite(z)))


def test_missing_neg_feature_raises():
    """use_aux_loss=True 但 schema 缺 neg 特征时应明确报错。"""
    schema = make_schema()
    schema.features = [f for f in schema.features
                       if f.name != "neg_click_seq"]
    try:
        MODELS.get("dien")(schema, dict(BASE_CFG, use_aux_loss=True))
        check("缺 neg 特征应报错", False)
    except ValueError:
        check("缺 neg 特征应报错", True)


if __name__ == "__main__":
    test_aux_loss_forward()
    test_aux_loss_backward()
    test_aux_disabled_unchanged()
    test_aux_weight_zero_degenerate()
    test_aux_short_seq()
    test_dien_aux_loss_fn()
    test_missing_neg_feature_raises()
    print("ALL DIEN AUX LOSS TESTS PASSED")
