# -*- coding: utf-8 -*-
"""BST 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/sequence/bst.py 语义：
    1. 目标向量拼到行为序列最前面：[target, b1, b2, ...] (B, T+1, D)
    2. 若干层 Transformer 编码（位置编码 + 多头自注意力 + 前馈）
    3. 取目标位置的输出作为序列兴趣表示
    4. logit = DNN([其他特征..., seq_repr])

配置（config dict）：
    embedding_dim、sequence_features、target_features、dnn_features、
    transformer_num（默认 1）、att_head_num（默认 4，必须整除
    embedding_dim）、transformer_dropout、dnn_hidden_units、
    dnn_activation、dnn_dropout、dnn_use_bn、task。
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import DNN, PredictionLayer, TransformerBlock
from .base import RankModelBase


@MODELS.register("bst")
class BST(RankModelBase):
    """Behavior Sequence Transformer：Transformer 编码行为序列。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        self.seq_names: List[str] = list(
            config.get("sequence_features", ["click_seq"]))
        self.target_names: List[str] = list(
            config.get("target_features", ["item_id"]))
        self.transformer_num = int(config.get("transformer_num", 1))
        self.head_num = int(config.get("att_head_num", 4))
        cfg = dict(config)
        dnn_feats = list(cfg.get("dnn_features", []))
        for n in self.seq_names + self.target_names:
            if n not in dnn_feats:
                dnn_feats.append(n)
        cfg["dnn_features"] = dnn_feats
        super().__init__(schema, cfg)
        for n in self.seq_names:
            self._seq_spec(n)

        self.transformers = nn.ModuleList([
            TransformerBlock(
                self.embedding_dim, head_num=self.head_num,
                dropout=float(config.get("transformer_dropout", 0.0)),
                use_positional_encoding=True)
            for _ in range(self.transformer_num)
        ])
        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        dnn_in_dim = self._dnn_input_dim_excluding(tuple(self.seq_names)) + \
            self.embedding_dim * len(self.seq_names)
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            input_dim=dnn_in_dim,
        )
        self.dnn_out = nn.Linear(dnn_hidden[-1], 1, bias=False)
        self.pred = PredictionLayer(task=self.task, use_bias=False)

    def _seq_repr(self, batch: Dict[str, torch.Tensor],
                  name: str) -> torch.Tensor:
        """单个行为序列的 Transformer 表示：(B, D)。"""
        keys = self._seq_embeds(name, batch)       # (B, T, D)
        mask = self._seq_mask(name, batch)         # (B, T)
        query = torch.stack(
            [self._target_vec(n, batch) for n in self.target_names],
            dim=0).sum(dim=0).unsqueeze(1)         # (B, 1, D)
        x = torch.cat([query, keys], dim=1)        # (B, T+1, D)
        x_mask = torch.cat(
            [torch.ones(x.shape[0], 1, device=x.device), mask], dim=1)
        for blk in self.transformers:
            x = blk(x, mask=x_mask)
        return x[:, 0, :]                          # 目标位置输出

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        seq_reprs = [self._seq_repr(batch, n) for n in self.seq_names]
        dnn_in = torch.cat(
            [self._dnn_input_excluding(batch, tuple(self.seq_names))] +
            seq_reprs,
            dim=1)
        logit = self.dnn_out(self.dnn(dnn_in))
        return {"logit": logit, "prob": self.pred(logit)}
