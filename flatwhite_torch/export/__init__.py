# -*- coding: utf-8 -*-
"""模型导出：TorchScript / ONNX。

flatwhite_torch 的模型输入都是 dict-batch（见 data/dataset.collate_batch），
而 torch.jit.trace / torch.onnx.export 要求位置参数输入，这里用
DictBatchWrapper 把 dict 打包成 tuple，导出后再无缝还原。
"""

from .export import (
    DictBatchWrapper,
    export_onnx,
    export_torchscript,
)

__all__ = ["DictBatchWrapper", "export_onnx", "export_torchscript"]
