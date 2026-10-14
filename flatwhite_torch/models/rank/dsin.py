# -*- coding: utf-8 -*-
"""DSIN 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/sequence/dsin.py 语义：
    1. 会话内：每个 session 的行为序列过 Transformer 自注意力，
       再对目标做 attention 池化 -> 会话兴趣向量 (B, D)
    2. 会话间：会话兴趣序列过 BiGRU -> (B, S, 2D)
    3. 对目标再做一次 attention 池化 -> 最终兴趣向量 (B, 2D)
    4. logit = DNN([其他特征..., 最终兴趣向量])

输入约定：session_features 是按时间顺序排列的 SEQ 特征名列表，
每个特征是一段 session 内的行为序列（B, T_s），附带 mask。
空 session（全 padding）在会话间 mask 中被排除。

配置（config dict）：
    embedding_dim、session_features、target_features、dnn_features、
    att_head_num（session 内 Transformer 头数）、transformer_dropout、
    att_hidden_units、att_activation、dnn_hidden_units、dnn_activation、
    dnn_dropout、dnn_use_bn、task。
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import (DNN, ActivationUnit, PredictionLayer, TransformerBlock,
                      attention_pooling)
from .base import RankModelBase


@MODELS.register("dsin")
class DSIN(RankModelBase):
    """Deep Session Interest Network：会话内 attention + 会话间 BiGRU。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        self.session_names: List[str] = list(
            config.get("session_features", ["click_seq", "pay_seq"]))
        if len(self.session_names) < 1:
            raise ValueError("session_features 至少要给一个序列特征")
        self.target_names: List[str] = list(
            config.get("target_features", ["item_id"]))
        cfg = dict(config)
        dnn_feats = list(cfg.get("dnn_features", []))
        for n in self.session_names + self.target_names:
            if n not in dnn_feats:
                dnn_feats.append(n)
        cfg["dnn_features"] = dnn_feats
        super().__init__(schema, cfg)
        for n in self.session_names:
            self._seq_spec(n)

        d = self.embedding_dim
        self.sess_transformer = TransformerBlock(
            d, head_num=int(config.get("att_head_num", 4)),
            dropout=float(config.get("transformer_dropout", 0.0)),
            use_positional_encoding=True)
        # 会话内 attention（目标 -> session 内物品）
        self.sess_att = ActivationUnit(
            d,
            hidden_units=list(config.get("att_hidden_units", [64, 32])),
            activation=config.get("att_activation", "dice"),
        )
        # 会话间 BiGRU
        self.inter_gru = nn.GRU(d, d, batch_first=True, bidirectional=True)
        # 会话间 attention（目标 -> 各会话），输入维度 2D
        self.inter_att = ActivationUnit(
            2 * d,
            hidden_units=list(config.get("att_hidden_units", [64, 32])),
            activation=config.get("att_activation", "dice"),
        )
        self.query_proj = nn.Linear(d, 2 * d)

        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        dnn_in_dim = self._dnn_input_dim_excluding(
            tuple(self.session_names)) + 2 * d
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            input_dim=dnn_in_dim,
        )
        self.dnn_out = nn.Linear(dnn_hidden[-1], 1, bias=False)
        self.pred = PredictionLayer(task=self.task, use_bias=False)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        query = torch.stack(
            [self._target_vec(n, batch) for n in self.target_names],
            dim=0).sum(dim=0)  # (B, D)
        sess_vecs, sess_valid = [], []
        for n in self.session_names:
            emb = self._seq_embeds(n, batch)    # (B, Ts, D)
            mask = self._seq_mask(n, batch)     # (B, Ts)
            valid = (mask.sum(dim=1) > 0).float()  # (B,)
            # 空 session：Transformer 的全 True padding mask 会出 NaN，
            # 借位置 0 走一遍前向，之后再按 valid 置零
            safe_mask = mask.clone()
            safe_mask[valid < 0.5, 0] = 1.0
            h = self.sess_transformer(emb, mask=safe_mask)
            vec = attention_pooling(query, h, mask=mask,
                                    att_unit=self.sess_att)  # (B, D)
            vec = vec * valid.unsqueeze(-1)  # 空 session 置零
            sess_vecs.append(vec)
            sess_valid.append(valid)
        sess_seq = torch.stack(sess_vecs, dim=1)          # (B, S, D)
        sess_mask = torch.stack(sess_valid, dim=1)        # (B, S)
        inter_out, _ = self.inter_gru(sess_seq)           # (B, S, 2D)
        final = attention_pooling(self.query_proj(query), inter_out,
                                  mask=sess_mask,
                                  att_unit=self.inter_att)  # (B, 2D)
        dnn_in = torch.cat(
            [self._dnn_input_excluding(batch, tuple(self.session_names)),
             final],
            dim=1)
        logit = self.dnn_out(self.dnn(dnn_in))
        return {"logit": logit, "prob": self.pred(logit)}
