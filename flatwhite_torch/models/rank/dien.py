# -*- coding: utf-8 -*-
"""DIEN 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/sequence/dien.py 语义：
    1. 兴趣抽取：GRU 跑行为序列 -> h1 (B, T, D)
    2. 兴趣演化（gru_type）：
       - "GRU"：第二层 GRU -> h2，再对目标做 attention 池化
       - "AUGRU"：attention 分数调制 update gate 的 AUGRU -> 末状态
       - "AGRU"：attention 分数直接替换 update gate 的 AGRU -> 末状态
       - "AIGRU"：输入先乘 attention 分数，再过 GRU -> 末状态
    3. logit = DNN([其他特征..., hist])

注意：原实现的 auxiliary loss 需要负采样序列（use_negsampling），
当前数据链路不提供负样本，暂不实现，记为 TODO。

配置（config dict）：
    embedding_dim、sequence_features、target_features、dnn_features、
    gru_type（默认 "AUGRU"）、gru_hidden_dim（默认等于 embedding_dim）、
    att_hidden_units、att_activation、dnn_hidden_units、dnn_activation、
    dnn_dropout、dnn_use_bn、task。
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import (DNN, AUGRU, ActivationUnit, PredictionLayer,
                      attention_pooling)
from .base import RankModelBase


@MODELS.register("dien")
class DIEN(RankModelBase):
    """Deep Interest Evolution Network：GRU 抽取 + 注意力演化。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        self.seq_names: List[str] = list(
            config.get("sequence_features", ["click_seq"]))
        self.target_names: List[str] = list(
            config.get("target_features", ["item_id"]))
        self.gru_type = str(config.get("gru_type", "AUGRU")).upper()
        if self.gru_type not in ("GRU", "AUGRU", "AGRU", "AIGRU"):
            raise ValueError(f"gru_type 必须是 GRU/AUGRU/AGRU/AIGRU，"
                             f"实际: {self.gru_type}")
        self.gru_hidden = int(
            config.get("gru_hidden_dim", config.get("embedding_dim", 8)))
        cfg = dict(config)
        dnn_feats = list(cfg.get("dnn_features", []))
        for n in self.seq_names + self.target_names:
            if n not in dnn_feats:
                dnn_feats.append(n)
        cfg["dnn_features"] = dnn_feats
        super().__init__(schema, cfg)
        for n in self.seq_names:
            self._seq_spec(n)

        d = self.embedding_dim
        self.gru1 = nn.GRU(d, self.gru_hidden, batch_first=True)
        if self.gru_type == "GRU":
            self.gru2 = nn.GRU(self.gru_hidden, self.gru_hidden,
                               batch_first=True)
        elif self.gru_type in ("AUGRU", "AGRU"):
            self.augru = AUGRU(self.gru_hidden, self.gru_hidden,
                               mode=self.gru_type.lower())
        else:  # AIGRU
            self.gru2 = nn.GRU(self.gru_hidden, self.gru_hidden,
                               batch_first=True)
        self.att_unit = ActivationUnit(
            self.gru_hidden,
            hidden_units=list(config.get("att_hidden_units", [64, 16])),
            activation=config.get("att_activation", "dice"),
        )
        # attention 的 query 维度要与 GRU 隐维度一致
        self.query_proj = (nn.Linear(self.embedding_dim, self.gru_hidden)
                           if self.embedding_dim != self.gru_hidden
                           else nn.Identity())
        hist_dim = self.gru_hidden
        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        dnn_in_dim = self._dnn_input_dim_excluding(tuple(self.seq_names)) + \
            hist_dim * len(self.seq_names)
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            input_dim=dnn_in_dim,
        )
        self.dnn_out = nn.Linear(dnn_hidden[-1], 1, bias=False)
        self.pred = PredictionLayer(task=self.task, use_bias=False)

    def _packed_gru(self, gru: nn.GRU, x: torch.Tensor,
                    lengths: torch.Tensor) -> torch.Tensor:
        """变长 GRU：pack -> 跑 -> pad 回 (B, T, H)。"""
        packed = pack_padded_sequence(x, lengths.cpu(),
                                      batch_first=True, enforce_sorted=False)
        out, _ = gru(packed)
        padded, _ = pad_packed_sequence(out, batch_first=True,
                                        total_length=x.shape[1])
        return padded

    def _evolve(self, h1: torch.Tensor, query: torch.Tensor,
                mask: torch.Tensor,
                lengths: torch.Tensor) -> torch.Tensor:
        """兴趣演化 -> (B, H) 的兴趣向量。"""
        if self.gru_type == "GRU":
            h2 = self._packed_gru(self.gru2, h1, lengths)
            return attention_pooling(query, h2, mask=mask,
                                     att_unit=self.att_unit)
        scores = self.att_unit(query.unsqueeze(1), h1)  # (B, T, 1)
        scores = scores.masked_fill(mask.unsqueeze(-1) < 0.5, -1e9)
        scores = torch.softmax(scores, dim=1)
        if self.gru_type in ("AUGRU", "AGRU"):
            return self.augru(h1, scores, mask)
        # AIGRU：输入加权后再过 GRU，取末状态
        h_in = h1 * scores
        h2 = self._packed_gru(self.gru2, h_in, lengths)
        last_idx = (lengths - 1).clamp(min=0)
        return h2[torch.arange(h2.shape[0]), last_idx]

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        query = torch.stack(
            [self._target_vec(n, batch) for n in self.target_names],
            dim=0).sum(dim=0)  # (B, D)
        hists = []
        for n in self.seq_names:
            keys = self._seq_embeds(n, batch)      # (B, T, D)
            mask = self._seq_mask(n, batch)        # (B, T)
            lengths = self._seq_lengths(n, batch)  # (B,)
            h1 = self._packed_gru(self.gru1, keys, lengths)
            q = self.query_proj(query)
            hists.append(self._evolve(h1, q, mask, lengths))
        dnn_in = torch.cat(
            [self._dnn_input_excluding(batch, tuple(self.seq_names))] + hists,
            dim=1)
        logit = self.dnn_out(self.dnn(dnn_in))
        return {"logit": logit, "prob": self.pred(logit)}
