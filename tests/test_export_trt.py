# -*- coding: utf-8 -*-
"""TensorRT 导出测试。

本机无 GPU / 无 tensorrt：与 GPU 相关的用例自动 skip；
错误路径（trt 不可用时抛清晰 RuntimeError）在本机可测。
"""
import pytest
import torch
import torch.nn as nn


class _TinyModel(nn.Module):
    def forward(self, batch):
        x = batch["dense"].float()
        logit = x.sum(dim=1, keepdim=True)
        return {"logit": logit, "prob": torch.sigmoid(logit)}


def _sample_batch(bs=8):
    return {
        "sparse:user_id": torch.zeros(bs, 4, dtype=torch.long),
        "dense": torch.randn(bs, 3),
        "label": torch.zeros(bs),
    }


def test_trt_unavailable_raises_clear_error():
    """本机 trt 不可用：export 应抛清晰 RuntimeError，而不是 obscure 报错。"""
    from flatwhite_torch.export import tensorrt as trt_mod
    if trt_mod.TRT_AVAILABLE and torch.cuda.is_available():
        pytest.skip("本机有 TRT+CUDA，错误路径用例不适用")
    with pytest.raises(RuntimeError, match="TensorRT"):
        trt_mod.export_to_tensorrt(_TinyModel(), _sample_batch(),
                                   "/tmp/should_not_exist.plan")


def test_load_engine_unavailable_raises():
    from flatwhite_torch.export import tensorrt as trt_mod
    if trt_mod.TRT_AVAILABLE and torch.cuda.is_available():
        pytest.skip("本机有 TRT+CUDA，错误路径用例不适用")
    with pytest.raises(RuntimeError):
        trt_mod.load_tensorrt_engine("/tmp/should_not_exist.plan")


@pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="需要 CUDA + TensorRT（本机 CPU，skip）")
def test_export_trt_numeric():
    """GPU 实测：fp16 engine 与 torch 输出对焊（容差 1e-3）。"""
    from flatwhite_torch.export import tensorrt as trt_mod
    if not trt_mod.TRT_AVAILABLE:
        pytest.skip("tensorrt 未安装")
    import numpy as np
    model = _TinyModel().eval()
    batch = _sample_batch(16)
    engine_path = "/tmp/test_tiny.plan"
    trt_mod.export_to_tensorrt(model, batch, engine_path, fp16=True,
                               min_batch=1, opt_batch=16, max_batch=32)
    eng = trt_mod.load_tensorrt_engine(engine_path)
    np_batch = {k: v.numpy() for k, v in batch.items() if k != "label"}
    out = eng.infer(np_batch)
    with torch.no_grad():
        ref = model({k: v for k, v in batch.items()})["prob"].numpy()
    np.testing.assert_allclose(out["prob"].ravel(), ref.ravel(), atol=1e-3)
