# -*- coding: utf-8 -*-
"""Triton 推理客户端示例（HTTP）。

依赖：`uv sync --extra serve`（tritonclient），纯 Python，CPU 可装；
server 端地址换成实际部署的 tritonserver。

用法：
    python -m flatwhite_torch.export.triton.triton_client_example \
        --url localhost:8000 --model wdl \
        --schema configs/example_schema.yaml --batch-size 32
"""

from __future__ import annotations

import argparse

import numpy as np

from ...data.dataset import collate_batch
from ...features.config import schema_from_yaml
from ...io.parquet_parser import ParquetParser


def _numpy_dtype(triton_dtype: str):
    return {
        "TYPE_FP32": np.float32, "TYPE_FP16": np.float16,
        "TYPE_INT64": np.int64, "TYPE_INT32": np.int32,
        "TYPE_BOOL": bool,
    }[triton_dtype]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="localhost:8000")
    ap.add_argument("--model", default="wdl")
    ap.add_argument("--schema", required=True)
    ap.add_argument("--data-root", default="",
                    help="parquet 数据根目录；为空则用随机 batch")
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--protocol", default="http", choices=["http", "grpc"])
    args = ap.parse_args()

    try:
        if args.protocol == "http":
            from tritonclient.http import (InferenceServerClient,
                                           InferInput, InferRequestedOutput)
        else:
            from tritonclient.grpc import (InferenceServerClient,
                                           InferInput, InferRequestedOutput)
    except ImportError as e:
        raise RuntimeError(
            "缺少 tritonclient：请执行 `uv sync --extra serve` 后重试。"
        ) from e

    client = InferenceServerClient(url=args.url)
    if not client.is_server_live():
        raise RuntimeError(f"Triton server 不可用：{args.url}，先启动 server。")
    model_cfg = client.get_model_config(args.model)
    input_specs = [(i["name"], i["data_type"], i["dims"])
                   for i in model_cfg["input"]]
    output_names = [o["name"] for o in model_cfg["output"]]
    print(f"模型 {args.model} 输入: {input_specs} 输出: {output_names}")

    # 构造一个 batch 的 numpy 输入（演示：随机 id；生产走 dataset.collate_batch）
    schema = schema_from_yaml(args.schema)
    rng = np.random.RandomState(0)
    np_batch = {}
    for name, dtype, dims in input_specs:
        shape = (args.batch_size, *dims)
        np_batch[name] = (rng.randint(0, 100, size=shape)
                          .astype(_numpy_dtype(dtype))
                          if "INT" in dtype else
                          rng.rand(*shape).astype(_numpy_dtype(dtype)))

    infer_inputs = []
    for name, dtype, _ in input_specs:
        inp = InferInput(name, list(np_batch[name].shape), dtype)
        inp.set_data_from_numpy(np_batch[name])
        infer_inputs.append(inp)
    infer_outputs = [InferRequestedOutput(n) for n in output_names]

    resp = client.infer(args.model, inputs=infer_inputs,
                        outputs=infer_outputs)
    for n in output_names:
        out = resp.as_numpy(n)
        print(f"{n}: shape={out.shape} mean={out.mean():.4f}")


if __name__ == "__main__":
    main()
