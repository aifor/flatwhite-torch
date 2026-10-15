# -*- coding: utf-8 -*-
"""TorchScript / ONNX 导出工具。

设计：
    - DictBatchWrapper：把 (model, batch_dict) 包成 (*tensors) -> 输出，
      key 顺序固定，trace/export 时按 tuple 传参，内部还原成 dict。
    - forward_fn：导出双塔模型的单塔时用，如 dssm 的 "encode_user" /
      "encode_item"，推理/召回向量导出只需要单塔。
    - 动态轴：默认 batch 维动态；序列变长通过 dynamic_axes 传入，
      如 {"seq:click_seq": {1: "seq_len"}}。

注意：
    - 导出前模型会切到 eval() 模式（dropout/BN 固定）。
    - trace 对数据依赖的控制流不友好，DIEN 这类有 pack/pad 的
      序列模型建议用 torch.jit.script 或直接部署 torch 模型。
"""

from __future__ import annotations

import os
from typing import Dict, List, Optional

import torch
import torch.nn as nn


class DictBatchWrapper(nn.Module):
    """dict-batch 模型 -> tuple 输入的包装器。

    Args:
        model: 原模型（forward(batch_dict) 或 forward_fn(batch_dict)）
        key_order: batch dict 的 key 顺序，导出/推理时按此顺序传参
        forward_fn: 为 None 时调 model(batch)；否则调
            getattr(model, forward_fn)(batch)，用于导出单塔
    """

    def __init__(self, model: nn.Module, key_order: List[str],
                 forward_fn: Optional[str] = None):
        super().__init__()
        self.model = model
        self.key_order = list(key_order)
        self.forward_fn = forward_fn

    def forward(self, *tensors: torch.Tensor):
        batch = {k: t for k, t in zip(self.key_order, tensors)}
        if self.forward_fn:
            return getattr(self.model, self.forward_fn)(batch)
        return self.model(batch)


def _wrap(model: nn.Module, sample_batch: Dict[str, torch.Tensor],
          forward_fn: Optional[str] = None) -> DictBatchWrapper:
    keys = list(sample_batch.keys())
    return DictBatchWrapper(model, keys, forward_fn)


def _sample_args(sample_batch: Dict[str, torch.Tensor]):
    return tuple(sample_batch[k] for k in sample_batch.keys())


def export_torchscript(model: nn.Module, sample_batch: Dict[str, torch.Tensor],
                       path: str, method: str = "trace",
                       forward_fn: Optional[str] = None,
                       strict: bool = False) -> str:
    """导出 TorchScript（.pt）。

    Args:
        method: "trace"（默认，适合前向无数据依赖控制流的模型）或
            "script"（适合有控制流的模型，如序列模型）
    """
    if method not in ("trace", "script"):
        raise ValueError(f"method 必须是 trace/script，实际: {method}")
    model.eval()
    wrapper = _wrap(model, sample_batch, forward_fn)
    args = _sample_args(sample_batch)
    with torch.no_grad():
        if method == "trace":
            scripted = torch.jit.trace(wrapper, args, strict=strict)
        else:
            scripted = torch.jit.script(wrapper)
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    scripted.save(path)
    return path


def export_onnx(model: nn.Module, sample_batch: Dict[str, torch.Tensor],
                path: str, forward_fn: Optional[str] = None,
                input_names: Optional[List[str]] = None,
                output_names: Optional[List[str]] = None,
                dynamic_axes: Optional[Dict[str, Dict[int, str]]] = None,
                opset_version: int = 17) -> str:
    """导出 ONNX。

    Args:
        dynamic_axes: 额外动态轴，如 {"seq:click_seq": {1: "seq_len"}}；
            不传时所有输入的第 0 维（batch）动态。
    """
    model.eval()
    wrapper = _wrap(model, sample_batch, forward_fn)
    args = _sample_args(sample_batch)
    keys = list(sample_batch.keys())
    input_names = input_names or keys
    dyn: Dict[str, Dict[int, str]] = {k: {0: "batch"} for k in keys}
    if dynamic_axes:
        for k, v in dynamic_axes.items():
            dyn.setdefault(k, {0: "batch"}).update(v)
    with torch.no_grad():
        out = wrapper(*args)
    if output_names is None:
        if isinstance(out, dict):
            output_names = list(out.keys())
        elif isinstance(out, (tuple, list)):
            output_names = [f"output_{i}" for i in range(len(out))]
        else:
            output_names = ["output"]
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.onnx.export(
        wrapper, args, path,
        input_names=input_names, output_names=output_names,
        dynamic_axes={k: dyn[k] for k in input_names if k in dyn},
        opset_version=opset_version, dynamo=False,
    )
    return path
