# -*- coding: utf-8 -*-
"""Triton model repository 生成测试（纯 Python，本机可跑，无需 server）。"""
import os

import torch

from flatwhite_torch.export.triton import gen_model_repo, io_from_sample_batch


def _sample_batch():
    return {
        "sparse:user_id": torch.zeros(32, 4, dtype=torch.long),
        "sparse:item_id": torch.zeros(32, 4, dtype=torch.long),
        "dense": torch.zeros(32, 3),
    }


def test_io_from_sample_batch():
    inputs, outputs = io_from_sample_batch(_sample_batch(),
                                           out_names=["prob"])
    by_name = dict((n, (d, dims)) for n, d, dims in inputs)
    assert by_name["sparse:user_id"] == ("TYPE_INT64", [4])
    assert by_name["dense"] == ("TYPE_FP32", [3])
    assert outputs == [("prob", "TYPE_FP32", [1])]


def test_gen_model_repo_onnx(tmp_path):
    onnx_path = tmp_path / "wdl.onnx"
    onnx_path.write_bytes(b"fake-onnx")
    inputs, outputs = io_from_sample_batch(_sample_batch(),
                                           out_names=["prob"])
    model_dir = gen_model_repo(
        "wdl", str(tmp_path / "repo"), str(onnx_path),
        backend="onnxruntime", inputs=inputs, outputs=outputs,
        max_batch_size=1024, preferred_batch_size=[16, 64])
    cfg = open(os.path.join(model_dir, "config.pbtxt"),
               encoding="utf-8").read()
    assert 'name: "wdl"' in cfg
    assert 'backend: "onnxruntime"' in cfg
    assert "max_batch_size: 1024" in cfg
    assert "TYPE_INT64" in cfg and "TYPE_FP32" in cfg
    assert "dynamic_batching" in cfg
    assert "preferred_batch_size: [ 16, 64 ]" in cfg
    assert os.path.isfile(os.path.join(model_dir, "1", "model.onnx"))


def test_gen_model_repo_tensorrt_backend(tmp_path):
    plan_path = tmp_path / "wdl.plan"
    plan_path.write_bytes(b"fake-plan")
    model_dir = gen_model_repo(
        "wdl", str(tmp_path / "repo"), str(plan_path),
        backend="tensorrt", inputs=[], outputs=[],
        max_batch_size=256, dynamic_batching=False)
    cfg = open(os.path.join(model_dir, "config.pbtxt"),
               encoding="utf-8").read()
    assert 'backend: "tensorrt"' in cfg
    assert "dynamic_batching" not in cfg
    assert os.path.isfile(os.path.join(model_dir, "1", "model.plan"))


def test_gen_model_repo_bad_backend(tmp_path):
    import pytest
    with pytest.raises(ValueError, match="backend"):
        gen_model_repo("wdl", str(tmp_path), str(tmp_path),
                       backend="torchscript")
