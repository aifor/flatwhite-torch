# -*- coding: utf-8 -*-
"""模型导出：TorchScript / ONNX / TensorRT / Triton。

flatwhite_torch 的模型输入都是 dict-batch（见 data/dataset.collate_batch），
而 torch.jit.trace / torch.onnx.export 要求位置参数输入，这里用
DictBatchWrapper 把 dict 打包成 tuple，导出后再无缝还原。

TensorRT / Triton 相关符号做懒导入：trt 只在 GPU 机器可用，
import 本包不能因为缺少 tensorrt 而失败。
"""

from .export import (
    DictBatchWrapper,
    export_onnx,
    export_torchscript,
)

__all__ = ["DictBatchWrapper", "export_onnx", "export_torchscript"]


def __getattr__(name: str):
    if name in ("export_to_tensorrt", "load_tensorrt_engine",
                "TensorRTEngine", "TRT_AVAILABLE"):
        from . import tensorrt as _trt
        return getattr(_trt, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
