# -*- coding: utf-8 -*-
"""ONNX -> TensorRT engine 导出与推理。

流程：torch 模型 --(复用 export.export_onnx)--> .onnx
      --(tensorrt OnnxParser)--> .plan/.engine --(TRTEngine)--> 推理。

依赖（`uv sync --extra trt`）：
    tensorrt、torch-tensorrt、onnx；另需 CUDA + NVIDIA 驱动。
    推理时的 GPU 显存拷贝用 pycuda（`pip install pycuda`，需本机有 CUDA toolkit）；
    没有 pycuda 时 load_tensorrt_engine 会抛清晰错误。

注意：
    - 本机 CPU 环境无法构建/运行 TRT engine：export_to_tensorrt 会直接抛错，
      单元测试在 trt 或 CUDA 不可用时自动 skip。
    - 动态 shape 走 optimization profile（min/opt/max 三档 batch 可配）。
"""

from __future__ import annotations

import os
import tempfile
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

try:
    import tensorrt as trt
    _TRT_IMPORT_ERROR: Optional[Exception] = None
except Exception as e:  # tensorrt 不支持当前平台 / 未安装
    trt = None
    _TRT_IMPORT_ERROR = e

from .export import export_onnx

TRT_AVAILABLE = trt is not None


def _require_trt() -> None:
    """trt 不可用时抛清晰错误（而不是 ImportError 堆栈）。"""
    if not TRT_AVAILABLE:
        raise RuntimeError(
            "TensorRT 不可用："
            f"import tensorrt 失败（{_TRT_IMPORT_ERROR!r}）。"
            "请在 CUDA 机器上执行 `uv sync --extra trt` 后重试。"
        )
    if not torch.cuda.is_available():
        raise RuntimeError(
            "TensorRT 构建需要 CUDA：当前 torch.cuda.is_available()=False。"
            "请在有 NVIDIA GPU 的机器上运行。"
        )


def export_to_tensorrt(
    model: nn.Module,
    sample_batch: Dict[str, torch.Tensor],
    engine_path: str,
    fp16: bool = True,
    max_workspace_gb: float = 4.0,
    # 动态 batch 三档（min/opt/max），None 时按 sample batch 大小推导
    min_batch: Optional[int] = None,
    opt_batch: Optional[int] = None,
    max_batch: Optional[int] = None,
    forward_fn: Optional[str] = None,
    opset_version: int = 17,
    keep_onnx: Optional[str] = None,
) -> str:
    """导出 TensorRT engine。

    Args:
        model: torch 模型（forward(batch_dict) -> dict/tensor）。
        sample_batch: 示例输入 dict（CPU tensor 即可，shape 决定各输入静态维）。
        engine_path: 输出 .plan 文件路径。
        fp16: 是否开 FP16（需要 GPU 支持）。
        min/opt/max_batch: optimization profile 的 batch 三档；
            默认 min=1, opt=sample batch, max=4*sample batch。
        forward_fn: 导出单塔时用，如 dssm 的 "encode_user"。
        keep_onnx: 中间 ONNX 的保留路径；None 则用临时文件并删除。

    Returns:
        engine_path。
    """
    _require_trt()
    sample_bs = next(iter(sample_batch.values())).shape[0]
    min_batch = min_batch or 1
    opt_batch = opt_batch or sample_bs
    max_batch = max_batch or sample_bs * 4
    assert 0 < min_batch <= opt_batch <= max_batch, \
        f"batch 三档非法: min={min_batch} opt={opt_batch} max={max_batch}"

    # 1) torch -> ONNX（batch 维动态）
    tmp_onnx = keep_onnx
    if tmp_onnx is None:
        fd, tmp_onnx = tempfile.mkstemp(suffix=".onnx")
        os.close(fd)
    export_onnx(model, sample_batch, tmp_onnx, forward_fn=forward_fn,
                opset_version=opset_version)

    # 2) ONNX -> TRT engine
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(
        1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
    parser = trt.OnnxParser(network, logger)
    with open(tmp_onnx, "rb") as f:
        if not parser.parse(f.read()):
            raise RuntimeError(
                "ONNX 解析失败:\n" +
                "\n".join(str(parser.get_error(i))
                          for i in range(parser.num_errors)))
    config = builder.create_builder_config()
    config.set_memory_pool_limit(
        trt.MemoryPoolType.WORKSPACE, int(max_workspace_gb * (1 << 30)))
    if fp16:
        if not builder.platform_has_fast_fp16:
            raise RuntimeError("当前 GPU 不支持 FP16，请用 fp16=False 重试。")
        config.set_flag(trt.Flag.FP16)

    # 动态 batch profile：只放开第 0 维，其余维按 sample 固定
    profile = builder.create_optimization_profile()
    for inp in network.inputs:
        shape = list(inp.shape)  # type: ignore[union-attr]
        assert shape[0] == -1, \
            f"输入 {inp.name} 第 0 维不是动态的（shape={shape}），检查 ONNX 导出"
        profile.set_shape(
            inp.name,
            (min_batch, *shape[1:]),
            (opt_batch, *shape[1:]),
            (max_batch, *shape[1:]),
        )
    config.add_optimization_profile(profile)

    engine_bytes = builder.build_serialized_network(network, config)
    if engine_bytes is None:
        raise RuntimeError("TensorRT engine 构建失败（返回 None），看上面日志。")
    os.makedirs(os.path.dirname(os.path.abspath(engine_path)), exist_ok=True)
    with open(engine_path, "wb") as f:
        f.write(engine_bytes)
    if keep_onnx is None:
        os.remove(tmp_onnx)
    return engine_path


class TensorRTEngine:
    """TensorRT engine 推理封装。

    用法：
        eng = TensorRTEngine.load("model.plan")
        out = eng.infer({"sparse:user_id": np_array, ...})  # numpy in -> numpy out
    """

    def __init__(self, engine_path: str):
        _require_trt()
        try:
            import pycuda.driver as cuda  # noqa: F401
            import pycuda.autoinit  # noqa: F401 触发 CUDA 上下文初始化
        except Exception as e:
            raise RuntimeError(
                "TensorRT 推理需要 pycuda（GPU 显存拷贝）:"
                f"import 失败（{e!r}）。"
                "请在有 CUDA toolkit 的机器上 `pip install pycuda` 后重试。"
            ) from e
        import pycuda.driver as cuda
        self._cuda = cuda
        self._stream = cuda.Stream()
        logger = trt.Logger(trt.Logger.WARNING)
        with open(engine_path, "rb") as f:
            engine_bytes = f.read()
        runtime = trt.Runtime(logger)
        self.engine = runtime.deserialize_cuda_engine(engine_bytes)
        self.context = self.engine.create_execution_context()
        self.input_names = [self.engine.get_tensor_name(i)
                            for i in range(self.engine.num_io_tensors)
                            if self.engine.get_tensor_mode(
                                self.engine.get_tensor_name(i))
                            == trt.TensorIOMode.INPUT]
        self.output_names = [self.engine.get_tensor_name(i)
                             for i in range(self.engine.num_io_tensors)
                             if self.engine.get_tensor_mode(
                                 self.engine.get_tensor_name(i))
                             == trt.TensorIOMode.OUTPUT]
        # 每个 tensor 一块 device buffer（按 max shape 分配）
        self._dev_bufs: Dict[str, object] = {}
        self._host_bufs: Dict[str, np.ndarray] = {}
        self._bindings: List[int] = []
        for i in range(self.engine.num_io_tensors):
            name = self.engine.get_tensor_name(i)
            shape = tuple(self.engine.get_tensor_shape(name))
            # 动态维（-1）按 profile 的 max 展开
            profile_max = self.engine.get_tensor_profile_shape(name, 0)[2]
            shape = tuple(p if s == -1 else s
                          for s, p in zip(shape, profile_max))
            dtype = trt.nptype(self.engine.get_tensor_dtype(name))
            host = np.empty(shape, dtype=dtype)
            dev = cuda.mem_alloc(host.nbytes)
            self._host_bufs[name] = host
            self._dev_bufs[name] = dev
            self._bindings.append(int(dev))

    @classmethod
    def load(cls, engine_path: str) -> "TensorRTEngine":
        return cls(engine_path)

    def infer(self, inputs: Dict[str, np.ndarray]) -> Dict[str, np.ndarray]:
        """一次前向。inputs: name -> numpy（batch 维可变，需在 profile 范围内）。"""
        cuda = self._cuda
        for name in self.input_names:
            if name not in inputs:
                raise KeyError(f"缺少输入 {name!r}，需要: {self.input_names}")
            arr = np.ascontiguousarray(inputs[name])
            # 动态 shape：按实际 batch 设置 binding shape
            self.context.set_input_shape(name, tuple(arr.shape))
            host = self._host_bufs[name]
            if arr.nbytes > host.nbytes:
                raise ValueError(
                    f"输入 {name} shape {arr.shape} 超出 profile max，"
                    "重建 engine 时调大 max_batch。")
            np.copyto(host.reshape(-1)[:arr.size], arr.reshape(-1))
            cuda.memcpy_htod(self._dev_bufs[name], host)
        self.context.execute_async_v3(
            bindings=self._bindings,
            stream_handle=self._stream.handle)
        self._stream.synchronize()
        out: Dict[str, np.ndarray] = {}
        for name in self.output_names:
            shape = tuple(self.context.get_tensor_shape(name))
            host = self._host_bufs[name]
            cuda.memcpy_dtoh(host, self._dev_bufs[name])
            out[name] = host.reshape(shape).copy()
        return out


def load_tensorrt_engine(engine_path: str) -> TensorRTEngine:
    """加载 TRT engine 并返回推理封装（等价 TensorRTEngine.load）。"""
    return TensorRTEngine.load(engine_path)
