# -*- coding: utf-8 -*-
"""导出验证：TorchScript / ONNX。

验证项：
    1. deepfm 导出 TorchScript（trace），load 后与原模型输出一致
    2. dssm 的 encode_user / encode_item 分别导出 TorchScript，输出一致
    3. ONNX：deepfm 导出 + onnxruntime 推理对结果；
       onnx/onnxruntime 装不上时记 TODO 并跳过（不判失败），
       TorchScript 部分必须跑通

运行：
    cd /path/to/flatwhite-torch
    python tests/test_export.py [--schema configs/example_schema.yaml]
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile

import torch

sys.path.insert(0, ".")
sys.path.insert(0, "tests")

from flatwhite_torch.export import export_onnx, export_torchscript
from flatwhite_torch.features.config import schema_from_yaml
import flatwhite_torch.models  # noqa: F401 触发模型注册
from flatwhite_torch.models.registry import MODELS
from test_rank_models_batch3 import BASE_CFG, make_batch


def check(name: str, cond: bool):
    status = "PASS" if cond else "FAIL"
    print(f"[{status}] {name}")
    if not cond:
        raise AssertionError(name)


def close(a: torch.Tensor, b: torch.Tensor, tol: float = 1e-5) -> bool:
    return bool(torch.allclose(a, b, rtol=tol, atol=tol))


DEEPFM_CFG = dict(
    BASE_CFG,
    linear_features=["user_id", "item_id", "cate_id", "ctr_7d", "price"],
    fm_features=["user_id", "item_id", "cate_id", "click_seq"],
    dnn_hidden_units=[32, 16],
)


def test_torchscript_deepfm(schema, tmpdir: str):
    torch.manual_seed(5)
    m = MODELS.get("deepfm")(schema, DEEPFM_CFG)
    m.eval()
    batch = make_batch(schema, bsz=16, seed=5)
    with torch.no_grad():
        ref = m(batch)
    path = os.path.join(tmpdir, "deepfm.pt")
    export_torchscript(m, batch, path, method="trace")
    check("deepfm torchscript 文件生成", os.path.exists(path))
    sm = torch.jit.load(path)
    sm.eval()
    args = tuple(batch[k] for k in batch.keys())
    with torch.no_grad():
        out = sm(*args)
    check("deepfm torchscript 输出为 dict", isinstance(out, dict))
    check("deepfm torchscript logit 一致",
          close(out["logit"], ref["logit"]))
    check("deepfm torchscript prob 一致",
          close(out["prob"], ref["prob"]))


def test_torchscript_dssm_towers(schema, tmpdir: str):
    cfg = {
        "task": "binary",
        "embedding_dim": 8,
        "user_features": ["user_id", "click_seq"],
        "item_features": ["item_id", "cate_id"],
        "user_dnn_hidden_units": [32, 16],
        "item_dnn_hidden_units": [32, 16],
        "loss_type": "logistic",
    }
    torch.manual_seed(6)
    m = MODELS.get("dssm")(schema, cfg)
    m.eval()
    batch = make_batch(schema, bsz=16, seed=6)
    with torch.no_grad():
        ref_u = m.encode_user(batch)
        ref_i = m.encode_item(batch)
    for tower, ref in (("encode_user", ref_u), ("encode_item", ref_i)):
        path = os.path.join(tmpdir, f"dssm_{tower}.pt")
        export_torchscript(m, batch, path, method="trace",
                           forward_fn=tower)
        check(f"dssm {tower} torchscript 文件生成", os.path.exists(path))
        sm = torch.jit.load(path)
        sm.eval()
        args = tuple(batch[k] for k in batch.keys())
        with torch.no_grad():
            got = sm(*args)
        check(f"dssm {tower} torchscript 输出一致", close(got, ref))


def _ensure_onnx():
    """尽力保证 onnx/onnxruntime 可用；实在装不上返回 False（跳过）。"""
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        pass
    print("[INFO] 尝试 pip 安装 onnx / onnxruntime ...")
    try:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q",
             "onnx", "onnxruntime"],
            timeout=180, check=False,
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:  # noqa: BLE001 超时等都视为装不上
        print(f"[INFO] pip 安装异常: {e}")
    try:
        import onnx  # noqa: F401
        import onnxruntime  # noqa: F401
        return True
    except ImportError:
        return False


def test_onnx_deepfm(schema, tmpdir: str):
    if not _ensure_onnx():
        print("[SKIP] onnx/onnxruntime 不可用，记 TODO 后续补："
              "pip install onnx onnxruntime")
        return
    import numpy as np
    import onnxruntime as ort

    torch.manual_seed(5)
    m = MODELS.get("deepfm")(schema, DEEPFM_CFG)
    m.eval()
    batch = make_batch(schema, bsz=16, seed=5)
    with torch.no_grad():
        ref = m(batch)
    path = os.path.join(tmpdir, "deepfm.onnx")
    export_onnx(m, batch, path,
                dynamic_axes={"seq:click_seq": {1: "seq_len"}})
    check("deepfm onnx 文件生成", os.path.exists(path))
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])

    def to_feed(v: torch.Tensor):
        return (v.numpy() if v.dtype != torch.long
                else v.numpy().astype(np.int64))

    # 注意：trace 会剪掉模型没用到的输入（如 sparse:*:len、label），
    # 按 session 的实际输入名喂，名字与 batch key 一致
    feeds = {inp.name: to_feed(batch[inp.name])
             for inp in sess.get_inputs()}
    check("onnx 输入名与 batch key 对齐",
          set(feeds) == {i.name for i in sess.get_inputs()})
    got = sess.run(None, feeds)
    names = [o.name for o in sess.get_outputs()]
    out = dict(zip(names, got))
    check("onnx 输出含 logit/prob",
          "logit" in out and "prob" in out)
    check("onnx logit 与 torch 一致",
          bool(abs(out["logit"] - ref["logit"].numpy()).max() < 1e-4))
    check("onnx prob 与 torch 一致",
          bool(abs(out["prob"] - ref["prob"].numpy()).max() < 1e-4))
    # 变 batch 跑一遍（动态 batch 轴）
    batch2 = make_batch(schema, bsz=7, seed=9)
    feeds2 = {inp.name: to_feed(batch2[inp.name])
              for inp in sess.get_inputs()}
    got2 = sess.run(None, feeds2)
    check("onnx 动态 batch 推理正常", got2[0].shape[0] == 7)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schema", default="configs/example_schema.yaml")
    args = ap.parse_args()
    schema = schema_from_yaml(args.schema)
    with tempfile.TemporaryDirectory() as tmpdir:
        test_torchscript_deepfm(schema, tmpdir)
        test_torchscript_dssm_towers(schema, tmpdir)
        test_onnx_deepfm(schema, tmpdir)
    print("ALL EXPORT TESTS PASSED")


if __name__ == "__main__":
    main()
