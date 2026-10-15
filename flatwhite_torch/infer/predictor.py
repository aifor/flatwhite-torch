# -*- coding: utf-8 -*-
"""统一推理入口 Predictor。

设计：
    - forward 语义复用模型本身（返回 dict，至少含 logit；二分类另含 prob；
      召回模型另含 user_vec/item_vec）。
    - batch 构造复用 data/dataset.collate_batch，不另起一套。
    - batch_predict 是 generator，逐 batch 产出，不全量进内存。
"""

from __future__ import annotations

import os
from typing import Dict, Generator, Iterator, List, Optional, Union

import numpy as np
import torch
import torch.nn as nn

from ..features.config import schema_from_yaml
from ..features.schema import FeatureSchema
from ..models.registry import build_model


def _to_device(batch: Dict[str, torch.Tensor],
               device: torch.device) -> Dict[str, torch.Tensor]:
    return {k: (v.to(device) if isinstance(v, torch.Tensor) else v)
            for k, v in batch.items()}


def _to_cpu(out: Dict) -> Dict[str, torch.Tensor]:
    res = {}
    for k, v in out.items():
        if isinstance(v, torch.Tensor):
            res[k] = v.detach().cpu()
        else:
            res[k] = v
    return res


class Predictor:
    """模型推理封装。

    用法：
        p = Predictor.from_checkpoint("wdl", "ckpts/wdl_e2.pt",
                                      "configs/example_schema.yaml",
                                      {"task": "binary", ...})
        for out in p.batch_predict(loader):
            probs = out["prob"]  # (B, 1) CPU tensor
    """

    def __init__(self, model: nn.Module, schema: FeatureSchema,
                 device: Optional[Union[str, torch.device]] = None):
        self.schema = schema
        self.device = torch.device(
            device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.model = model.to(self.device).eval()

    @classmethod
    def from_checkpoint(cls, model_name: str, ckpt_path: str,
                        schema: Union[str, FeatureSchema],
                        config: Optional[Dict] = None,
                        device: Optional[Union[str, torch.device]] = None,
                        strict: bool = True) -> "Predictor":
        """从 ckpt 恢复模型。schema 可传 yaml 路径或 FeatureSchema 对象。"""
        sch = schema_from_yaml(schema) if isinstance(schema, str) else schema
        # 触发模型注册（与 train.py 一致）
        from .. import models as _models  # noqa: F401
        model = build_model(model_name, sch, config or {})
        state = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=strict)
        return cls(model, sch, device=device)

    @classmethod
    def from_model(cls, model: nn.Module, schema: FeatureSchema,
                   device: Optional[Union[str, torch.device]] = None
                   ) -> "Predictor":
        return cls(model, schema, device=device)

    @torch.no_grad()
    def predict(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """单 batch 推理，返回 CPU 上的输出 dict。"""
        self.model.eval()
        batch = _to_device(batch, self.device)
        out = self.model(batch)
        return _to_cpu(out)

    @torch.no_grad()
    def predict_proba(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """二分类快捷方法：返回 (B,) 的 prob。"""
        out = self.predict(batch)
        if "prob" not in out:
            raise KeyError("模型输出不含 prob（非二分类任务？）")
        return out["prob"].reshape(-1)

    def batch_predict(self, loader: Iterator[Dict[str, torch.Tensor]]
                      ) -> Generator[Dict[str, torch.Tensor], None, None]:
        """流式批量打分：逐 batch yield 输出 dict（CPU tensor），不全量进内存。"""
        for batch in loader:
            yield self.predict(batch)

    @torch.no_grad()
    def export_vectors(self, loader: Iterator[Dict[str, torch.Tensor]],
                       out_dir: str, prefix: str = "vec",
                       chunk_batches: int = 50,
                       fmt: str = "npy") -> List[str]:
        """召回模型批量导出向量：分块写文件，返回文件路径列表。

        要求模型实现 encode_user / encode_item（RecallModelBase 约定）。
        fmt: "npy"（每块 user_vec.npy/item_vec.npy）或 "parquet"。
        """
        if not (hasattr(self.model, "encode_user")
                and hasattr(self.model, "encode_item")):
            raise TypeError("export_vectors 仅支持实现 encode_user/encode_item "
                            "的召回模型")
        if fmt not in ("npy", "parquet"):
            raise ValueError(f"不支持的 fmt: {fmt}")
        os.makedirs(out_dir, exist_ok=True)
        paths: List[str] = []
        bufs = {"user_vec": [], "item_vec": []}
        chunk_id = 0

        def _flush():
            nonlocal chunk_id
            if not bufs["user_vec"]:
                return
            uv = torch.cat(bufs["user_vec"], dim=0).numpy()
            iv = torch.cat(bufs["item_vec"], dim=0).numpy()
            if fmt == "npy":
                pu = os.path.join(out_dir, f"{prefix}_user_{chunk_id:05d}.npy")
                pi = os.path.join(out_dir, f"{prefix}_item_{chunk_id:05d}.npy")
                np.save(pu, uv)
                np.save(pi, iv)
                paths.extend([pu, pi])
            else:
                import pyarrow as pa
                import pyarrow.parquet as pq
                p = os.path.join(out_dir, f"{prefix}_{chunk_id:05d}.parquet")
                tab = pa.table({
                    "user_vec": uv.tolist(),
                    "item_vec": iv.tolist(),
                })
                pq.write_table(tab, p)
                paths.append(p)
            bufs["user_vec"].clear()
            bufs["item_vec"].clear()
            chunk_id += 1

        self.model.eval()
        n_batches = 0
        for batch in loader:
            b = _to_device(batch, self.device)
            bufs["user_vec"].append(
                self.model.encode_user(b).detach().cpu())
            bufs["item_vec"].append(
                self.model.encode_item(b).detach().cpu())
            n_batches += 1
            if n_batches % chunk_batches == 0:
                _flush()
        _flush()
        return paths
