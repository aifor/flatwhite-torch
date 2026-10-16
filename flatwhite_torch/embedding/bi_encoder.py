# -*- coding: utf-8 -*-
"""双向 encoder 文本向量模型（EmbeddingGemma-2 类）。

设计说明（为什么放在 embedding/ 而非 models/recall/）：
    - models/recall/ 的模型约定是 `(schema, config)` 构造 + 在特征 id
      batch dict 上做 `encode_user/encode_item`（稀疏 id 查表范式）；
    - BiEncoderModel 是"向量生产者"：输入是原始文本 token，输出是
      L2 归一化向量，与特征 schema 无关；
    - 两者通过文末的 `as_dual_encoder()` 轻量 adapter 打通：
      暴露 `encode_user(texts)/encode_item(texts)`，可直接复用
      `losses.inbatch_softmax_loss` 与现有召回向量导出流程。

架构（对齐 EmbeddingGemma-2 的做法）：
    - HF transformers 基座（AutoModel），要求双向 attention
      （encoder-only；若误传 decoder-only 模型，`from_pretrained`
      会检查 `config.is_causal` 并告警）；
    - pooling：mean（默认）/ cls / last_token；
    - 可选 projection（Linear + 可选激活）；
    - 末端 L2 归一化（cosine 相似 = 内积）。

MatryoshkaHead：嵌套维度训练，一次训练多粒度向量，
推理时直接截断前 N 维（Kusupati et al., NeurIPS 2022）。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    from transformers import AutoModel, AutoTokenizer
    _HF_AVAILABLE = True
    _HF_ERR = ""
except Exception as e:  # pragma: no cover
    _HF_AVAILABLE = False
    _HF_ERR = str(e)


def require_hf() -> None:
    """transformers 缺失时抛清晰错误（安装指引）。"""
    if not _HF_AVAILABLE:
        raise RuntimeError(
            "BiEncoderModel 需要 transformers，请执行 `uv sync --extra gen` 安装。"
            f"原始错误：{_HF_ERR}"
        )


class BiEncoderModel(nn.Module):
    """双向 encoder 文本向量模型。

    Args:
        model: HF AutoModel 实例（from_hf_model 构造时传入），
            或 None（from_pretrained 时加载）。
        tokenizer: 与 model 配对的 tokenizer。
        pooling: "mean" / "cls" / "last_token"。
        projection_dim: 给出则加 Linear(hidden -> projection_dim)；
            None 则直接用 hidden 维度。
        normalize: 是否 L2 归一化（默认 True）。
    """

    def __init__(self, model, tokenizer, pooling: str = "mean",
                 projection_dim: Optional[int] = None,
                 normalize: bool = True):
        super().__init__()
        require_hf()
        if pooling not in ("mean", "cls", "last_token"):
            raise ValueError(f"不支持的 pooling: {pooling}")
        self.backbone = model
        self.tokenizer = tokenizer
        self.pooling = pooling
        self.normalize = bool(normalize)
        hidden = int(model.config.hidden_size)
        self.out_dim = int(projection_dim) if projection_dim else hidden
        self.projection = (nn.Linear(hidden, self.out_dim)
                           if projection_dim else nn.Identity())

    @classmethod
    def from_pretrained(cls, model_id: str, pooling: str = "mean",
                        projection_dim: Optional[int] = None,
                        normalize: bool = True,
                        trust_remote_code: bool = False,
                        **kwargs) -> "BiEncoderModel":
        """从 HF hub / 本地路径加载。"""
        require_hf()
        tok = AutoTokenizer.from_pretrained(model_id, **kwargs)
        mdl = AutoModel.from_pretrained(
            model_id, trust_remote_code=trust_remote_code, **kwargs)
        if bool(getattr(mdl.config, "is_causal", False)):
            import warnings
            warnings.warn(
                "该模型 config.is_causal=True（decoder-only），"
                "做 embedding 建议换 encoder-only 基座（如 EmbeddingGemma 类）。"
            )
        return cls(mdl, tok, pooling=pooling,
                   projection_dim=projection_dim, normalize=normalize)

    @classmethod
    def from_hf_model(cls, model, tokenizer, **kwargs) -> "BiEncoderModel":
        """用已有 HF 模型对象构造（测试 / 离线冒烟用）。"""
        return cls(model, tokenizer, **kwargs)

    def forward(self, input_ids: torch.Tensor,
                attention_mask: torch.Tensor) -> torch.Tensor:
        """(B, T) -> (B, out_dim)，L2 归一化（若开启）。"""
        hidden = self.backbone(
            input_ids=input_ids, attention_mask=attention_mask
        ).last_hidden_state  # (B, T, H)
        if self.pooling == "mean":
            mask = attention_mask.unsqueeze(-1).float()
            summed = (hidden * mask).sum(dim=1)
            counts = mask.sum(dim=1).clamp(min=1.0)
            pooled = summed / counts
        elif self.pooling == "cls":
            pooled = hidden[:, 0]
        else:  # last_token
            idx = attention_mask.sum(dim=1).long().sub(1).clamp(min=0)
            pooled = hidden[torch.arange(hidden.size(0),
                                         device=hidden.device), idx]
        out = self.projection(pooled)
        if self.normalize:
            out = F.normalize(out, p=2, dim=-1, eps=1e-12)
        return out

    @torch.no_grad()
    def encode(self, texts: List[str], batch_size: int = 32,
               max_length: int = 512, prefix: str = "",
               convert_to_numpy: bool = True,
               device: Optional[torch.device] = None
               ) -> Union["torch.Tensor", "object"]:
        """批量编码文本（task prefix 如 "query: " 可配）。

        Returns:
            (N, out_dim)，numpy array（默认）或 torch.Tensor。
        """
        dev = device or next(self.parameters()).device
        self.eval()
        outs = []
        for i in range(0, len(texts), batch_size):
            chunk = [prefix + t for t in texts[i:i + batch_size]]
            tok = self.tokenizer(
                chunk, padding=True, truncation=True,
                max_length=max_length, return_tensors="pt")
            ids = tok["input_ids"].to(dev)
            mask = tok["attention_mask"].to(dev)
            outs.append(self.forward(ids, mask).detach().cpu())
        embs = torch.cat(outs, dim=0)
        return embs.numpy() if convert_to_numpy else embs

    def as_dual_encoder(self) -> "DualEncoderAdapter":
        """转成 encode_user/encode_item 约定的 adapter。

        用途：复用 `losses.inbatch_softmax_loss` 与现有召回
        向量导出流程（见 infer/predictor 的 export_vectors 语义）。
        """
        return DualEncoderAdapter(self)


class DualEncoderAdapter:
    """BiEncoderModel -> RecallModelBase 编码约定的薄 adapter。

    encode_user(texts) / encode_item(texts) 均走同一 bi-encoder；
    query/item 的区分靠调用时的 task prefix（如 "query: "/"passage: "）。
    """

    def __init__(self, bi_encoder: BiEncoderModel,
                 query_prefix: str = "", item_prefix: str = ""):
        self.bi_encoder = bi_encoder
        self.query_prefix = query_prefix
        self.item_prefix = item_prefix

    def encode_user(self, texts: List[str], **kwargs) -> torch.Tensor:
        return self.bi_encoder.encode(
            texts, prefix=self.query_prefix,
            convert_to_numpy=False, **kwargs)

    def encode_item(self, texts: List[str], **kwargs) -> torch.Tensor:
        return self.bi_encoder.encode(
            texts, prefix=self.item_prefix,
            convert_to_numpy=False, **kwargs)


class MatryoshkaHead(nn.Module):
    """嵌套维度头：一次前向产出多粒度向量。

    Args:
        dims: 嵌套维度列表，如 [128, 256, 512, 768]（自动排序去重）。

    forward(emb) -> {dim: (B, dim)}，每个都是独立 L2 归一化的
    前缀截断。训练时对每个维度算 loss 再加权平均（见
    contrastive.matryoshka_loss）。
    """

    def __init__(self, dims: List[int]):
        super().__init__()
        dims = sorted(set(int(d) for d in dims))
        if not dims or dims[0] <= 0:
            raise ValueError(f"dims 非法: {dims}")
        self.dims = dims

    def forward(self, emb: torch.Tensor) -> Dict[int, torch.Tensor]:
        d_max = emb.size(-1)
        out = {}
        for d in self.dims:
            if d > d_max:
                raise ValueError(
                    f"Matryoshka dim {d} 超过向量维度 {d_max}")
            out[d] = F.normalize(emb[..., :d], p=2, dim=-1, eps=1e-12)
        return out

    @staticmethod
    def truncate(emb: torch.Tensor, dim: int) -> torch.Tensor:
        """推理时截断：取前 dim 维并重归一化。"""
        return F.normalize(emb[..., :dim], p=2, dim=-1, eps=1e-12)
