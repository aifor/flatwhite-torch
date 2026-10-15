# -*- coding: utf-8 -*-
"""第五批验证：多任务模型（sharedbottom/mmoe/ple/esmm）+ 召回 fm/ncf。

验证项：
    1. registry 能按名字 build 出 6 个模型
    2. 多任务前向：每个 tower 输出形状、prob∈[0,1]、无 NaN
    3. task_labels() 多标签映射正确（主标签走 batch["label"]，
       extra_labels 走 batch["label:<name>"]）
    4. MultiTaskLoss：加权求和与手工计算一致；权重生效；
       uncertainty 模式可跑可反向
    5. ESMM：pCTCVR == pCTR * pCVR（数值关系断言）；
       prob_tasks 形式的 loss 可反向
    6. 回归任务类型：输出无界、形状正确
    7. fm_recall：user 向量 L2 归一化；in-batch softmax 可反向
    8. ncf：前向/反向正常；encode_user/encode_item 可独立调用
    9. 数据链路：extra_labels 能从 parquet 读出并拼成 batch

运行：
    cd /path/to/flatwhite-torch
    python tests/test_multitask_models.py
"""

from __future__ import annotations

import os
import sys
import tempfile

import torch

sys.path.insert(0, ".")

from flatwhite_torch.data.dataset import ParquetIterableDataset, collate_batch
from flatwhite_torch.features.config import schema_from_dict
from flatwhite_torch.io.parquet_parser import ParquetParser
from flatwhite_torch.losses import MultiTaskLoss, inbatch_softmax_loss
from flatwhite_torch.losses.losses import binary_ce_with_logits
import flatwhite_torch.models  # noqa: F401 触发模型注册
from flatwhite_torch.models.registry import MODELS

PASSED = 0
FAILED = 0


def check(name: str, cond: bool):
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        print(f"  [FAIL] {name}")


def no_nan(t: torch.Tensor) -> bool:
    return bool(torch.isfinite(t).all())


def check_backward(tag: str, model):
    """反向断言（对齐仓库旧测试的宽松约定）。

    loss 作用在 logit 上时，PredictionLayer 的 bias 等输出头参数
    本来就没有梯度（deepfm 等旧模型同样），只断言：有梯度的参数
    非空、且全部有限。
    """
    grads = [p.grad for p in model.parameters() if p.grad is not None]
    check(f"{tag} 梯度存在", len(grads) > 0)
    check(f"{tag} 梯度无 NaN", all(no_nan(g) for g in grads))


def make_schema():
    return schema_from_dict({
        "label": {"name": "ctr_label", "value_type": "float32",
                  "task": "binary"},
        "extra_labels": [
            {"name": "cvr_label", "value_type": "float32",
             "task": "binary"},
            {"name": "ctcvr_label", "value_type": "float32",
             "task": "binary"},
        ],
        "features": [
            {"name": "user_id", "type": "sparse", "value_type": "int64",
             "hash_bucket": 1000},
            {"name": "item_id", "type": "sparse", "value_type": "int64",
             "hash_bucket": 2000},
            {"name": "cate_id", "type": "sparse", "value_type": "int64",
             "hash_bucket": 500},
            {"name": "ctr_7d", "type": "dense", "value_type": "float32"},
            {"name": "price", "type": "dense", "value_type": "float32"},
            {"name": "click_seq", "type": "seq", "value_type": "int64",
             "hash_bucket": 2000, "max_len": 20},
        ],
    })


MT_CFG = {
    "embedding_dim": 8,
    "task_names": ["ctr", "cvr"],
    "task_types": ["binary", "binary"],
    "task_label_names": ["ctr_label", "cvr_label"],
    "task_loss_weights": [1.0, 0.5],
    "dnn_features": ["user_id", "item_id", "cate_id", "ctr_7d", "price",
                     "click_seq"],
    "dnn_activation": "relu",
}


def make_batch(bsz=16, seed=7):
    g = torch.Generator().manual_seed(seed)
    batch = {}
    batch["sparse:user_id"] = torch.randint(1, 999, (bsz, 2), generator=g)
    batch["sparse:user_id:len"] = torch.full((bsz,), 2)
    batch["sparse:item_id"] = torch.randint(1, 1999, (bsz, 2), generator=g)
    batch["sparse:item_id:len"] = torch.full((bsz,), 2)
    batch["sparse:cate_id"] = torch.randint(1, 499, (bsz, 1), generator=g)
    batch["sparse:cate_id:len"] = torch.ones(bsz, dtype=torch.long)
    batch["dense"] = torch.randn(bsz, 2, generator=g)
    lengths = torch.randint(1, 20, (bsz,), generator=g)
    ids = torch.zeros(bsz, 20, dtype=torch.long)
    mask = torch.zeros(bsz, 20)
    for i, L in enumerate(lengths.tolist()):
        ids[i, :L] = torch.randint(1, 1999, (L,), generator=g)
        mask[i, :L] = 1.0
    batch["seq:click_seq"] = ids
    batch["seq:click_seq:mask"] = mask
    # 多标签：cvr 只在点击后可能发生（符合 ESMM 全空间假设）
    ctr = (torch.rand(bsz, generator=g) < 0.4).float()
    cvr = (ctr * (torch.rand(bsz, generator=g) < 0.3)).float()
    batch["label"] = ctr
    batch["label:cvr_label"] = cvr
    batch["label:ctcvr_label"] = ctr * cvr
    return batch


def test_registry():
    for name in ("sharedbottom", "mmoe", "ple", "esmm",
                 "fm_recall", "ncf"):
        check(f"registry 含 {name}", name in MODELS.list())
    schema = make_schema()
    m = MODELS.get("mmoe")(schema, dict(MT_CFG, num_experts=3))
    check("registry build mmoe", type(m).__name__ == "MMOE")


def _check_multitask(tag, model, batch, task_names):
    model.eval()
    with torch.no_grad():
        out = model(batch)
    for t in task_names:
        check(f"{tag} {t} prob 形状", out[t].shape == (batch["label"].shape[0], 1))
        check(f"{tag} {t} prob∈[0,1]",
              bool(((out[t] >= 0) & (out[t] <= 1)).all()))
        check(f"{tag} {t} 无 NaN", no_nan(out[t]))
        check(f"{tag} {t}_logit 存在", f"{t}_logit" in out)
    # task_labels 映射
    labels = model.task_labels(batch)
    check(f"{tag} task_labels keys", set(labels) == set(task_names))
    check(f"{tag} ctr label 对齐",
          bool(torch.equal(labels["ctr"], batch["label"])))
    return out


def test_sharedbottom():
    schema = make_schema()
    batch = make_batch()
    m = MODELS.get("sharedbottom")(
        schema, dict(MT_CFG, bottom_dnn_hidden_units=[32, 16],
                     tower_dnn_hidden_units=[16]))
    _check_multitask("sharedbottom", m, batch, ["ctr", "cvr"])
    m.train()
    out = m(batch)
    loss_fn = MultiTaskLoss(["ctr", "cvr"], ["binary", "binary"],
                            [1.0, 0.5])
    total, per = loss_fn(out, m.task_labels(batch))
    # 手工验算加权求和
    l0 = binary_ce_with_logits(out["ctr_logit"], batch["label"])
    l1 = binary_ce_with_logits(out["cvr_logit"], batch["label:cvr_label"])
    check("multitask 加权求和一致",
          bool(torch.allclose(total, l0 + 0.5 * l1, atol=1e-6)))
    total.backward()
    check_backward("sharedbottom", m)


def test_mmoe():
    schema = make_schema()
    batch = make_batch()
    m = MODELS.get("mmoe")(
        schema, dict(MT_CFG, num_experts=3,
                     expert_dnn_hidden_units=[32, 16],
                     tower_dnn_hidden_units=[16]))
    _check_multitask("mmoe", m, batch, ["ctr", "cvr"])
    m.train()
    out = m(batch)
    loss_fn = MultiTaskLoss(["ctr", "cvr"])
    total, per = loss_fn(out, m.task_labels(batch))
    check("mmoe loss 有限", bool(torch.isfinite(total)))
    total.backward()
    check_backward("mmoe", m)


def test_ple():
    schema = make_schema()
    batch = make_batch()
    m = MODELS.get("ple")(
        schema, dict(MT_CFG, num_levels=2, specific_expert_num=1,
                     shared_expert_num=1, expert_dnn_hidden_units=[32],
                     tower_dnn_hidden_units=[16]))
    _check_multitask("ple", m, batch, ["ctr", "cvr"])
    m.train()
    out = m(batch)
    loss_fn = MultiTaskLoss(["ctr", "cvr"], ["binary", "binary"],
                            use_uncertainty=True)
    check("uncertainty 有 log_vars 参数",
          hasattr(loss_fn, "log_vars") and loss_fn.log_vars.shape == (2,))
    total, per = loss_fn(out, m.task_labels(batch))
    check("ple uncertainty loss 有限", bool(torch.isfinite(total)))
    total.backward()
    check_backward("ple", m)


def test_esmm():
    schema = make_schema()
    batch = make_batch()
    cfg = dict(MT_CFG)
    cfg.update({"task_names": ["ctr", "ctcvr"],
                "task_types": ["binary", "binary"],
                "task_label_names": ["ctr_label", "ctcvr_label"],
                "task_loss_weights": [1.0, 1.0],
                "tower_dnn_hidden_units": [32, 16]})
    m = MODELS.get("esmm")(schema, cfg)
    m.eval()
    with torch.no_grad():
        out = m(batch)
    check("esmm pCTR 形状", out["ctr"].shape == (16, 1))
    check("esmm pCTCVR 形状", out["ctcvr"].shape == (16, 1))
    # 核心数值关系：pCTCVR == pCTR * pCVR
    check("esmm pCTCVR=pCTR*pCVR",
          bool(torch.allclose(out["ctcvr"],
                              out["ctr"] * out["cvr_prob"], atol=1e-6)))
    check("esmm 无 NaN", no_nan(out["ctcvr"]))
    # ESMM loss：ctcvr 走 prob 形式 BCE
    m.train()
    out = m(batch)
    labels = m.task_labels(batch)
    check("esmm ctcvr label 对齐",
          bool(torch.equal(labels["ctcvr"], batch["label:ctcvr_label"])))
    loss_fn = MultiTaskLoss(
        ["ctr", "ctcvr"], ["binary", "binary"],
        task_pred_keys={"ctr": "ctr_logit", "ctcvr": "ctcvr"},
        prob_tasks=["ctcvr"])
    total, per = loss_fn(out, labels)
    check("esmm loss 有限", bool(torch.isfinite(total)))
    total.backward()
    check_backward("esmm", m)


def test_regression_task():
    schema = make_schema()
    batch = make_batch()
    cfg = dict(MT_CFG)
    cfg.update({"task_types": ["binary", "regression"]})
    m = MODELS.get("sharedbottom")(
        schema, cfg | {"bottom_dnn_hidden_units": [32],
                       "tower_dnn_hidden_units": [16]})
    m.eval()
    with torch.no_grad():
        out = m(batch)
    check("regression 输出形状", out["cvr"].shape == (16, 1))
    check("regression 无 NaN", no_nan(out["cvr"]))
    m.train()
    out = m(batch)
    loss_fn = MultiTaskLoss(["ctr", "cvr"], ["binary", "regression"])
    total, per = loss_fn(out, m.task_labels(batch))
    check("混合任务 loss 有限", bool(torch.isfinite(total)))
    total.backward()
    check_backward("混合任务", m)


def test_fm_recall():
    schema = make_schema()
    batch = make_batch()
    cfg = {"embedding_dim": 8, "temperature": 0.05, "loss_type": "softmax",
           "user_features": ["user_id", "cate_id"], "item_feature": "item_id"}
    m = MODELS.get("fm_recall")(schema, cfg)
    m.eval()
    with torch.no_grad():
        out = m(batch)
    check("fm user_vec 形状", out["user_vec"].shape == (16, 8))
    norms = out["user_vec"].norm(dim=1)
    check("fm user_vec L2 归一化", bool(torch.allclose(
        norms, torch.ones_like(norms), atol=1e-5)))
    check("fm score 形状", out["score"].shape == (16, 1))
    m.train()
    out = m(batch)
    loss = inbatch_softmax_loss(out["user_vec"], out["item_vec"], 0.05)
    check("fm in-batch softmax 有限", bool(torch.isfinite(loss)))
    loss.backward()
    check_backward("fm", m)
    # logistic 形态
    m2 = MODELS.get("fm_recall")(schema, dict(cfg, loss_type="logistic"))
    with torch.no_grad():
        out2 = m2(batch)
    check("fm logistic prob 形状", out2["prob"].shape == (16, 1))


def test_ncf():
    schema = make_schema()
    batch = make_batch()
    cfg = {"user_features": ["user_id", "cate_id"], "item_feature": "item_id",
           "user_gmf_embedding_dim": 8, "user_mlp_embedding_dim": 8,
           "item_mlp_embedding_dim": 8, "dnn_hidden_units": [32, 16]}
    m = MODELS.get("ncf")(schema, cfg)
    m.eval()
    with torch.no_grad():
        out = m(batch)
    check("ncf logit 形状", out["logit"].shape == (16, 1))
    check("ncf prob∈[0,1]", bool(((out["prob"] >= 0)
                                  & (out["prob"] <= 1)).all()))
    check("ncf 无 NaN", no_nan(out["prob"]))
    uv = m.encode_user(batch)
    iv = m.encode_item(batch)
    check("ncf encode_user 形状", uv.shape == (16, 32))  # gmf16+mlp16
    check("ncf encode_item 形状", iv.shape == (16, 24))  # gmf16+mlp8
    m.train()
    out = m(batch)
    loss = binary_ce_with_logits(out["logit"], batch["label"])
    check("ncf BCE 有限", bool(torch.isfinite(loss)))
    loss.backward()
    check_backward("ncf", m)


def test_data_pipeline_multilabel():
    """extra_labels 端到端：parquet -> dataset -> collate_batch。"""
    import pyarrow as pa
    import pyarrow.parquet as pq

    schema = make_schema()
    tmpdir = tempfile.mkdtemp()
    n = 50
    tbl = pa.table({
        "user_id": [[i % 999 + 1] for i in range(n)],
        "item_id": [[i % 1999 + 1] for i in range(n)],
        "cate_id": [[i % 499 + 1] for i in range(n)],
        "ctr_7d": [[0.1] for _ in range(n)],
        "price": [[10.0] for _ in range(n)],
        "click_seq": [[1, 2, 3] for _ in range(n)],
        "ctr_label": [float(i % 2) for i in range(n)],
        "cvr_label": [float(i % 3 == 0) for i in range(n)],
        "ctcvr_label": [float(i % 6 == 0) for i in range(n)],
    })
    pq.write_table(tbl, os.path.join(tmpdir, "part-0.parquet"))
    parser = ParquetParser(schema, tmpdir)
    ds = ParquetIterableDataset(parser, schema)
    rows = list(ds)
    check("dataset 读出 50 行", len(rows) == 50)
    from functools import partial
    loader_batch = collate_batch(rows[:16], schema)
    check("batch 有主 label", "label" in loader_batch)
    check("batch 有 label:cvr_label", "label:cvr_label" in loader_batch)
    check("batch 有 label:ctcvr_label", "label:ctcvr_label" in loader_batch)
    check("cvr label 值正确",
          bool(torch.equal(loader_batch["label:cvr_label"],
                           torch.tensor([float(i % 3 == 0)
                                         for i in range(16)]))))


def main():
    print("== 第五批：多任务 + 召回 fm/ncf ==")
    test_registry()
    test_sharedbottom()
    test_mmoe()
    test_ple()
    test_esmm()
    test_regression_task()
    test_fm_recall()
    test_ncf()
    test_data_pipeline_multilabel()
    print(f"\n{PASSED} passed, {FAILED} failed")
    if FAILED:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
