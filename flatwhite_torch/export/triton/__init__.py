# -*- coding: utf-8 -*-
"""Triton Inference Server 部署支持：model repository 生成。

标准布局（backend 二选一）：
    <repo>/models/<model_name>/
        config.pbtxt
        1/
            model.onnx   # backend=onnxruntime
            # 或 model.plan  # backend=tensorrt

用法：
    from flatwhite_torch.export.triton import gen_model_repo, io_from_sample_batch
    inputs, outputs = io_from_sample_batch(sample_batch, out_names=["prob"])
    gen_model_repo("wdl", "./model_repo", "./wdl.onnx",
                   backend="onnxruntime", inputs=inputs, outputs=outputs)
"""
from .gen_repo import gen_model_repo, io_from_sample_batch

__all__ = ["gen_model_repo", "io_from_sample_batch"]
