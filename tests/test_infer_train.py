# -*- coding: utf-8 -*-
"""推理 + 训练框架测试：Predictor / Callback / Metric / TensorBoard。

运行：cd ~/workspace/flatwhite-torch && python -m pytest tests/test_infer_train.py -q
"""

from __future__ import annotations

import math
import os
import sys
import tempfile

import torch

sys.path.insert(0, ".")

from flatwhite_torch.data.dataset import collate_batch
from flatwhite_torch.features.schema import (FeatureSchema, FeatureSpec,
                                             FeatureType, LabelSpec,
                                             ValueType)
from flatwhite_torch.infer import Predictor
from flatwhite_torch.models import DSSM, WideAndDeep  # noqa: F401 触发注册
from flatwhite_torch.models.registry import build_model
from flatwhite_torch.train.callbacks import (CallbackList, CheckpointCallback,
                                             EarlyStopping,
                                             LRSchedulerCallback,
                                             LoggingCallback,
                                             TensorBoardCallback)
from flatwhite_torch.train.metrics import (METRICS, Accuracy, AUC, F1,
                                           LogLoss, MAE, MSE, MetricSet,
                                           Precision, Recall, build_metric,
                                           multitask_metric_sets)
from flatwhite_torch.train.train import train_one_epoch


def make_schema() -> FeatureSchema:
    return FeatureSchema(
        features=[
            FeatureSpec(name="user_id", feature_type=FeatureType.SPARSE,
                        value_type=ValueType.INT64, hash_bucket=1000),
            FeatureSpec(name="item_id", feature_type=FeatureType.SPARSE,
                        value_type=ValueType.INT64, hash_bucket=1000),
            FeatureSpec(name="price", feature_type=FeatureType.DENSE,
                        value_type=ValueType.FLOAT32),
        ],
        label=LabelSpec(name="label", task="binary"),
    )


WDL_CFG = {
    "task": "binary",
    "embedding_dim": 8,
    "dnn_hidden_units": [16],
    "region_number": 2,
    "linear_features": ["user_id", "item_id", "price"],
    "dnn_features": ["user_id", "item_id", "price"],
    "bias_features": [],
}

DSSM_CFG = {
    "embedding_dim": 8,
    "user_dnn_hidden_units": [16],
    "item_dnn_hidden_units": [16],
    "user_features": ["user_id"],
    "item_features": ["item_id"],
    "temperature": 0.05,
    "loss_type": "softmax",
}


def make_rows(n: int, seed: int = 0):
    import random
    rng = random.Random(seed)
    rows = []
    for _ in range(n):
        rows.append({
            "label": float(rng.randint(0, 1)),
            "user_id": [rng.randint(1, 999)],
            "item_id": [rng.randint(1, 999)],
            "price": rng.random() * 100,
        })
    return rows


def make_batches(schema, n_batches=4, batch_size=16, seed=0):
    rows = make_rows(n_batches * batch_size, seed)
    return [collate_batch(rows[i * batch_size:(i + 1) * batch_size], schema)
            for i in range(n_batches)]


# ---------------- Predictor ----------------

def test_predict_matches_forward():
    schema = make_schema()
    model = build_model("wdl", schema, WDL_CFG)
    p = Predictor.from_model(model, schema, device="cpu")
    batch = make_batches(schema, n_batches=1)[0]
    out1 = p.predict(batch)
    with torch.no_grad():
        out2 = {k: v.detach().cpu() for k, v in model(batch).items()
                if isinstance(v, torch.Tensor)}
    assert set(out1) == set(out2)
    for k in out1:
        assert torch.allclose(out1[k], out2[k]), k


def test_predict_ckpt_roundtrip_and_proba():
    schema = make_schema()
    model = build_model("wdl", schema, WDL_CFG)
    with tempfile.TemporaryDirectory() as d:
        ckpt = os.path.join(d, "m.pt")
        torch.save(model.state_dict(), ckpt)
        p = Predictor.from_checkpoint("wdl", ckpt, schema, WDL_CFG,
                                      device="cpu")
        batch = make_batches(schema, n_batches=1)[0]
        proba = p.predict_proba(batch)
        assert proba.shape == (16,)
        assert bool(((proba >= 0) & (proba <= 1)).all())


def test_batch_predict_streaming_equals_full():
    schema = make_schema()
    model = build_model("wdl", schema, WDL_CFG)
    p = Predictor.from_model(model, schema, device="cpu")
    batches = make_batches(schema, n_batches=4)
    streamed = torch.cat([o["prob"] for o in p.batch_predict(iter(batches))])
    assert streamed.shape == (64, 1)
    # 与逐 batch predict 拼接一致
    expect = torch.cat([p.predict(b)["prob"] for b in batches])
    assert torch.allclose(streamed, expect)


def test_export_vectors_dssm():
    schema = make_schema()
    model = build_model("dssm", schema, DSSM_CFG)
    p = Predictor.from_model(model, schema, device="cpu")
    batches = make_batches(schema, n_batches=3, batch_size=8)
    with tempfile.TemporaryDirectory() as d:
        paths = p.export_vectors(iter(batches), d, chunk_batches=2,
                                 fmt="npy")
        assert len(paths) == 4  # 3 batch / 每2 batch 一块 = 2 块 x2 文件
        import numpy as np
        uv = np.load(paths[0])
        iv = np.load(paths[1])
        assert uv.shape[1] == iv.shape[1] > 0  # 双塔向量维度一致
        total = sum(np.load(pp).shape[0] for pp in paths[::2])
        assert total == 24


# ---------------- Callback ----------------

def _fake_state(loss, epoch=0):
    m = torch.nn.Linear(2, 1)
    return {"epoch": epoch, "batch_idx": 0, "loss": loss, "model": m,
            "optimizer": torch.optim.SGD(m.parameters(), lr=0.1),
            "metrics": {}, "logs": {}, "stop_training": False}


def test_early_stopping_triggers():
    es = EarlyStopping(monitor="loss", patience=2, mode="min")
    losses = [1.0, 0.9, 0.9, 0.9, 0.9]  # 第 2 个 epoch 后不再下降
    stopped_at = None
    for i, l in enumerate(losses):
        s = _fake_state(l, epoch=i)
        es.on_epoch_end(s)
        if s["stop_training"]:
            stopped_at = i
            break
    assert stopped_at == 3, stopped_at  # patience=2：epoch1 最优，3 触发


def test_early_stopping_min_delta():
    es = EarlyStopping(patience=1, min_delta=0.1, mode="min")
    s = _fake_state(1.0, epoch=0)
    es.on_epoch_end(s)
    s2 = _fake_state(0.95, epoch=1)  # 降 0.05 < min_delta，不算改善
    es.on_epoch_end(s2)
    assert s2["stop_training"] is True


def test_checkpoint_callback_best_and_last():
    with tempfile.TemporaryDirectory() as d:
        cb = CheckpointCallback(d, monitor="loss", mode="min")
        for i, l in enumerate([0.5, 0.3, 0.4]):
            cb.on_epoch_end(_fake_state(l, epoch=i))
        assert os.path.exists(os.path.join(d, "last.pt"))
        assert os.path.exists(os.path.join(d, "best.pt"))
        assert abs(cb.best - 0.3) < 1e-9
        payload = torch.load(os.path.join(d, "best.pt"),
                             map_location="cpu", weights_only=True)
        assert payload["epoch"] == 1


def test_lr_scheduler_callback():
    m = torch.nn.Linear(2, 1)
    opt = torch.optim.SGD(m.parameters(), lr=0.1)
    sched = torch.optim.lr_scheduler.StepLR(opt, step_size=1, gamma=0.5)
    cb = LRSchedulerCallback(sched, step_on="epoch")
    state = {"epoch": 0, "optimizer": opt, "logs": {}}
    cb.on_train_begin(state)
    cb.on_epoch_end(state)
    assert abs(opt.param_groups[0]["lr"] - 0.05) < 1e-9
    assert abs(state["logs"]["lr"] - 0.05) < 1e-9


def test_callback_list_order():
    seen = []

    class A(LoggingCallback):
        def on_epoch_end(self, state):
            seen.append("A")

    class B(LoggingCallback):
        def on_epoch_end(self, state):
            seen.append("B")

    CallbackList([A(), B()]).on_epoch_end(_fake_state(0.1))
    assert seen == ["A", "B"]


# ---------------- Metric ----------------

def test_auc_hand_computed():
    # pos 分数 {0.35, 0.8}，neg 分数 {0.1, 0.4}：3/4 对 concordant = 0.75
    auc = AUC()
    auc.update(torch.tensor([0., 0., 1., 1.]),
               torch.tensor([0.1, 0.4, 0.35, 0.8]))
    assert abs(auc.compute() - 0.75) < 1e-9


def test_auc_streaming_consistent():
    a1, a2 = AUC(), AUC()
    y = torch.tensor([0., 1., 0., 1., 1., 0.])
    p = torch.tensor([0.2, 0.9, 0.3, 0.8, 0.4, 0.1])
    a1.update(y, p)
    a2.update(y[:3], p[:3])
    a2.update(y[3:], p[3:])
    assert abs(a1.compute() - a2.compute()) < 1e-12


def test_logloss_hand_computed():
    m = LogLoss()
    y = torch.tensor([1., 0., 1.])
    p = torch.tensor([0.9, 0.2, 0.8])
    m.update(y, p)
    expect = -(math.log(0.9) + math.log(0.8) + math.log(0.8)) / 3
    assert abs(m.compute() - expect) < 1e-6


def test_confusion_metrics():
    # y=[1,0,1,0], p=[0.9,0.6,0.3,0.1] thr=0.5 -> TP=1 FP=1 TN=1 FN=1
    y = torch.tensor([1., 0., 1., 0.])
    p = torch.tensor([0.9, 0.6, 0.3, 0.1])
    for cls, expect in [(Accuracy, 0.5), (Precision, 0.5), (Recall, 0.5),
                        (F1, 0.5)]:
        m = cls(threshold=0.5)
        m.update(y, p)
        assert abs(m.compute() - expect) < 1e-9, cls.__name__


def test_regression_metrics():
    y = torch.tensor([1., 2., 3.])
    p = torch.tensor([1.5, 1.5, 4.0])
    mse, mae = MSE(), MAE()
    mse.update(y, p)
    mae.update(y, p)
    assert abs(mse.compute() - (0.25 + 0.25 + 1.0) / 3) < 1e-9
    assert abs(mae.compute() - (0.5 + 0.5 + 1.0) / 3) < 1e-9


def test_metric_registry_and_multitask():
    assert isinstance(build_metric("auc"), AUC)
    assert isinstance(build_metric("log_loss"), LogLoss)
    assert isinstance(build_metric("acc"), Accuracy)
    assert "f1" in METRICS.list()
    sets = multitask_metric_sets(["ctr", "cvr"], ["auc"])
    y = torch.tensor([0., 1.])
    p = torch.tensor([0.2, 0.8])
    for s in sets.values():
        s.update(y, p)
    assert abs(sets["ctr"].compute()["auc"] - 1.0) < 1e-9
    assert abs(sets["cvr"].compute()["auc"] - 1.0) < 1e-9


# ---------------- train_one_epoch 接入 ----------------

def test_train_one_epoch_with_callbacks_and_metrics():
    schema = make_schema()
    model = build_model("wdl", schema, WDL_CFG)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    batches = make_batches(schema, n_batches=4)
    es = EarlyStopping(patience=100)  # 不触发，仅验证透传
    avg, state = train_one_epoch(
        model, iter(batches), opt, torch.device("cpu"), "binary_ce", {},
        epoch=0, callbacks=[es, LoggingCallback()],
        metrics={"auc": build_metric("auc")})
    assert isinstance(avg, float)
    assert "auc" in state["metrics"]
    assert 0.0 <= state["metrics"]["auc"] <= 1.0
    assert state["stop_training"] is False


# ---------------- TensorBoard ----------------

def test_tensorboard_callback_graceful():
    try:
        import tensorboard  # noqa
        has_tb = True
    except ImportError:
        has_tb = False
    with tempfile.TemporaryDirectory() as d:
        cb = TensorBoardCallback(os.path.join(d, "tb"),
                                 hparams={"model": "wdl"})
        s = _fake_state(0.5, epoch=0)
        s["metrics"] = {"auc": 0.7}
        cb.on_train_begin(s)
        cb.on_epoch_end(s)
        cb.on_train_end(s)
        if has_tb:
            events = [f for f in os.listdir(os.path.join(d, "tb"))
                      if "events" in f]
            assert events, "tensorboard 已安装，应写出 events 文件"
        else:
            assert cb.writer is None  # 降级：warn 跳过，不中断
