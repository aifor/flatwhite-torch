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

辅助损失（auxiliary loss，对齐原实现 use_negsampling 语义）：
    开启 use_aux_loss 后，数据需提供与每个序列特征同名的负采样序列
    特征（命名约定：neg_<seq_name>，SEQ 类型，schema 中声明即可，
    数据链路自动解析，无需改代码）。训练时用 t 时刻兴趣隐状态
    预测 t+1 时刻正/负样本的匹配概率，监督兴趣抽取 GRU。
    forward 返回 out["aux_loss"]，配合损失 bce_with_aux 使用。

注意：原实现的 auxiliary loss 需要负采样序列（use_negsampling），
现已支持：use_aux_loss=True + schema 中声明 neg_<seq_name> 特征。

配置（config dict）：
    embedding_dim、sequence_features、target_features、dnn_features、
    gru_type（默认 "AUGRU"）、gru_hidden_dim（默认等于 embedding_dim）、
    att_hidden_units、att_activation、dnn_hidden_units、dnn_activation、
    dnn_dropout、dnn_use_bn、task、
    use_aux_loss（默认 False）、aux_loss_weight（默认 1.0）。
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from ...features.schema import FeatureSchema, FeatureType
from ...losses.losses import dien_aux_loss
from ...registry import MODELS
from ..layers import (DNN, AUGRU, ActivationUnit, AuxiliaryNet, PredictionLayer, attention_pooling)
from .base import RankModelBase
from ...embedding import build_embedding_table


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

        # ---- auxiliary loss：负采样序列特征 neg_<seq_name> ----
        # 放在 __init__ 末尾：aux 参数最后初始化，开关 aux 不影响
        # 主干参数的随机初始化顺序（同种子下主干权重一致）。
        self.use_aux_loss = bool(config.get("use_aux_loss", False))
        self.aux_loss_weight = float(config.get("aux_loss_weight", 1.0))
        self.neg_seq_names: List[str] = []
        if self.use_aux_loss:
            for n in self.seq_names:
                neg_name = f"neg_{n}"
                neg_spec = schema.get(neg_name)
                if neg_spec is None or \
                        neg_spec.feature_type != FeatureType.SEQ:
                    raise ValueError(
                        f"use_aux_loss=True 需要 SEQ 类型的负采样特征 "
                        f"{neg_name!r}（在 schema 中声明）")
                self.seq_emb[neg_name] = build_embedding_table(
                    neg_spec.hash_bucket, self.embedding_dim, config, name="dien")
                self.neg_seq_names.append(neg_name)
            self.aux_net = AuxiliaryNet(self.gru_hidden, self.embedding_dim)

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

    def _aux_loss(self, h1: torch.Tensor, keys: torch.Tensor,
                  neg_keys: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        """auxiliary loss：h_t 预测 t+1 时刻正/负样本。

        对齐原 auxiliary_loss(h_states=rnn[:, :-1], click=seq[:, 1:],
        noclick=neg_seq[:, 1:], mask=len-1) 语义。T<2 时无可监督的
        (t, t+1) 对，返回 0。
        """
        if h1.shape[1] < 2:
            return h1.new_zeros(())
        h_states = h1[:, :-1, :]    # (B, T-1, H)
        click = keys[:, 1:, :]      # (B, T-1, D) 正样本
        noclick = neg_keys[:, 1:, :]  # (B, T-1, D) 负采样
        m = mask[:, 1:]             # (B, T-1)
        click_prop = self.aux_net(h_states, click)
        noclick_prop = self.aux_net(h_states, noclick)
        return dien_aux_loss(click_prop, noclick_prop, m)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        query = torch.stack(
            [self._target_vec(n, batch) for n in self.target_names],
            dim=0).sum(dim=0)  # (B, D)
        hists = []
        aux_losses = []
        neg_names = self.neg_seq_names or [None] * len(self.seq_names)
        for n, neg_n in zip(self.seq_names, neg_names):
            keys = self._seq_embeds(n, batch)      # (B, T, D)
            mask = self._seq_mask(n, batch)        # (B, T)
            lengths = self._seq_lengths(n, batch)  # (B,)
            h1 = self._packed_gru(self.gru1, keys, lengths)
            q = self.query_proj(query)
            hists.append(self._evolve(h1, q, mask, lengths))
            if self.use_aux_loss:
                neg_keys = self.seq_emb[neg_n].emb(batch[f"seq:{neg_n}"])
                aux_losses.append(self._aux_loss(h1, keys, neg_keys, mask))
        dnn_in = torch.cat(
            [self._dnn_input_excluding(batch, tuple(self.seq_names))] + hists,
            dim=1)
        logit = self.dnn_out(self.dnn(dnn_in))
        out = {"logit": logit, "prob": self.pred(logit)}
        if self.use_aux_loss:
            out["aux_loss"] = torch.stack(aux_losses).mean() \
                if aux_losses else logit.new_zeros(())
        return out
