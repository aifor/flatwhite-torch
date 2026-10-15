# -*- coding: utf-8 -*-
"""生成 Triton model repository（config.pbtxt + 模型文件）。

只依赖标准库：本机 CPU 也能生成 repo，server 端再部署。
"""

from __future__ import annotations

import os
import shutil
from typing import Dict, List, Optional, Tuple

import torch

# torch dtype -> triton data_type 字符串
_TORCH_DTYPE_TO_TRITON = {
    torch.float32: "TYPE_FP32",
    torch.float16: "TYPE_FP16",
    torch.float64: "TYPE_FP64",
    torch.int64: "TYPE_INT64",
    torch.int32: "TYPE_INT32",
    torch.int16: "TYPE_INT16",
    torch.int8: "TYPE_INT8",
    torch.uint8: "TYPE_UINT8",
    torch.bool: "TYPE_BOOL",
}

# backend -> repo 内的模型文件名
_BACKEND_MODEL_FILE = {
    "onnxruntime": "model.onnx",
    "tensorrt": "model.plan",
}


def io_from_sample_batch(
    sample_batch: Dict[str, torch.Tensor],
    out_names: Optional[List[str]] = None,
) -> Tuple[List[Tuple[str, str, List[int]]], List[Tuple[str, str, List[int]]]]:
    """从导出时的 sample_batch 推导 Triton input/output 规格。

    Args:
        sample_batch: 导出用的示例输入 dict（key 即 Triton input 名）。
        out_names: 输出名列表，如 ["prob"] 或 ["logit", "prob"]；
            None 时默认 ["prob"]。

    Returns:
        (inputs, outputs)，每项为 (name, triton_dtype, dims[不含 batch])。
    """
    inputs = []
    for name, t in sample_batch.items():
        triton_dtype = _TORCH_DTYPE_TO_TRITON.get(t.dtype)
        if triton_dtype is None:
            raise ValueError(f"输入 {name!r} 的 dtype {t.dtype} 无 Triton 映射")
        inputs.append((name, triton_dtype, list(t.shape[1:])))
    outputs = [(n, "TYPE_FP32", [1]) for n in (out_names or ["prob"])]
    return inputs, outputs


def _io_block(kind: str,
              specs: List[Tuple[str, str, List[int]]]) -> List[str]:
    lines = [f"{kind} ["]
    for i, (name, dtype, dims) in enumerate(specs):
        dims_str = ", ".join(str(d) for d in dims)
        lines.append("  {")
        lines.append(f'    name: "{name}"')
        lines.append(f"    data_type: {dtype}")
        lines.append(f"    dims: [ {dims_str} ]")
        lines.append("  }" + ("," if i < len(specs) - 1 else ""))
    lines.append("]")
    return lines


def gen_model_repo(
    model_name: str,
    repo_dir: str,
    model_path: str,
    backend: str = "onnxruntime",
    inputs: Optional[List[Tuple[str, str, List[int]]]] = None,
    outputs: Optional[List[Tuple[str, str, List[int]]]] = None,
    max_batch_size: int = 1024,
    dynamic_batching: bool = True,
    preferred_batch_size: Optional[List[int]] = None,
    max_queue_delay_us: int = 100,
    version: int = 1,
) -> str:
    """生成 Triton model repository，返回模型目录路径。

    Args:
        model_name: Triton 侧模型名。
        repo_dir: repository 根目录（会建 models/<model_name>/...）。
        model_path: 已导出的模型文件（.onnx 或 .plan）。
        backend: "onnxruntime" 或 "tensorrt"。
        inputs/outputs: (name, triton_dtype, dims[不含 batch]) 列表；
            为空时 input/output 块留空（不推荐，server 会拒绝动态 shape 推断）。
        max_batch_size: Triton 侧最大 batch（>0 开 batching；0 表示模型自己处理 batch）。
        dynamic_batching: 是否开 dynamic batching（合并小请求）。
        preferred_batch_size: dynamic batching 偏好的 batch 大小，如 [16, 64]。
        version: 模型版本号目录。
    """
    if backend not in _BACKEND_MODEL_FILE:
        raise ValueError(
            f"backend 必须是 {list(_BACKEND_MODEL_FILE)}，实际: {backend!r}")
    if max_batch_size < 0:
        raise ValueError("max_batch_size 不能为负")
    model_dir = os.path.join(repo_dir, "models", model_name)
    version_dir = os.path.join(model_dir, str(version))
    os.makedirs(version_dir, exist_ok=True)
    dst = os.path.join(version_dir, _BACKEND_MODEL_FILE[backend])
    shutil.copyfile(model_path, dst)

    lines = [
        f'name: "{model_name}"',
        f'backend: "{backend}"',
        f"max_batch_size: {max_batch_size}",
    ]
    if inputs:
        lines += _io_block("input", inputs)
    if outputs:
        lines += _io_block("output", outputs)
    if dynamic_batching and max_batch_size > 0:
        lines.append("dynamic_batching {")
        if preferred_batch_size:
            pbs = ", ".join(str(b) for b in preferred_batch_size)
            lines.append(f"  preferred_batch_size: [ {pbs} ]")
        lines.append(f"  max_queue_delay_microseconds: {max_queue_delay_us}")
        lines.append("}")
    with open(os.path.join(model_dir, "config.pbtxt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    return model_dir
