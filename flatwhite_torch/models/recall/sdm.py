# -*- coding: utf-8 -*-
"""SDM 序列深度匹配模型（torch 版）。

移植原 flatwhite tl/deepmatch/models/sdm.py 语义：
    长期兴趣：prefer 序列（长期行为）经 query attention 池化
        （query = 用户画像向量），concat 后 Dense 得到 prefer_output
    短期兴趣：short 序列（短期行为）-> Dense -> 多层 GRU（残差）->
        因果多头自注意力 -> UserAttention（query = 用户画像向量）
        得到 short_output
    门控融合：gate = sigmoid(Dense([prefer, short, user_emb]))，
        user_vec = gate * short + (1 - gate) * prefer，L2 归一化
    item 塔：单个 item id embedding，L2 归一化
    训练打分：user_vec · item_vec / temperature

注意：
    - 原实现不支持 dense 特征（显式 raise），这里同样只支持稀疏画像。
    - item 向量维度必须等于 units（门控输出维度），item embedding
      维度取 units 而非 embedding_dim，保证内积合法。

配置（config dict）：
    embedding_dim（序列/画像 embedding 维度）、units（模型维度，
    默认 64）、profile_features（画像稀疏特征名列表，默认用
    user_features）、prefer_seq_features（长期序列，默认
    ["prefer_item_id"]）、short_seq_features（短期序列，默认
    ["short_item_id"]）、item_feature（默认 "item_id"）、
    rnn_layers（默认 2）、rnn_num_res（默认 1）、num_head（默认 4）、
    dropout_rate（默认 0.0）、dnn_activation（默认 "swish"）、
    temperature、loss_type。
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import (DynamicMultiRNN, PredictionLayer,
                      QueryAttentionPooling, SelfMultiHeadAttention,
                      SparseEmbedding, UserAttention, get_activation,
                      l2_normalize)
from .base import RecallModelBase


@MODELS.register("sdm")
class SDM(RecallModelBase):
    """Sequential Deep Matching Model：长短期兴趣门控融合。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        # 基类只建画像/单序列 embedding；SDM 自管 prefer/short 序列
        cfg = dict(config)
        prefer = list(config.get("prefer_seq_features", ["prefer_item_id"]))
        short = list(config.get("short_seq_features", ["short_item_id"]))
        cfg["sequence_features"] = prefer + short
        super().__init__(schema, cfg)
        self.prefer_names = prefer
        self.short_names = short
        self.units = int(config.get("units", 64))
        d = self.embedding_dim
        u = self.units
        act = config.get("dnn_activation", "swish")
        dropout = float(config.get("dropout_rate", 0.0))

        # 用户画像：稀疏 embedding concat -> Dense(units)
        n_profile = len(self.user_feature_names)
        self.user_proj = nn.Sequential(
            nn.Linear(d * n_profile, u), get_activation(act)) \
            if n_profile else None

        # 长期：每个 prefer 序列做 query attention 池化
        self.prefer_attns = nn.ModuleDict(
            {n: QueryAttentionPooling(u, activation=act, dropout=dropout)
             for n in prefer})
        self.prefer_seq_proj = nn.ModuleDict(
            {n: nn.Sequential(nn.Linear(d, u), get_activation(act))
             for n in prefer})
        self.prefer_out = nn.Sequential(
            nn.Linear(u * len(prefer), u), get_activation(act))

        # 短期：short 序列 concat -> Dense -> RNN -> 自注意力 -> UserAttention
        self.short_in = nn.Sequential(
            nn.Linear(d * len(short), u), get_activation(act))
        self.rnn = DynamicMultiRNN(
            u, num_layers=int(config.get("rnn_layers", 2)),
            num_residual_layers=int(config.get("rnn_num_res", 1)),
            dropout=dropout)
        self.short_attn = SelfMultiHeadAttention(
            u, head_num=int(config.get("num_head", 4)), dropout=dropout)
        self.user_attn = UserAttention(u, activation=act, dropout=dropout)

        # 门控融合
        self.gate = nn.Sequential(nn.Linear(u * 3, u), nn.Sigmoid())

        # item 塔：独立 embedding，维度 = units
        item_spec = self._sparse_spec(self.item_feature_name)
        self.sdm_item_emb = SparseEmbedding(item_spec.hash_bucket, u)
        self.pred = PredictionLayer(task="binary", use_bias=False)

    def _profile_vec(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """用户画像向量：(B, units)。"""
        parts = [self._sparse_vec(n, batch)
                 for n in self.user_feature_names]
        x = torch.cat(parts, dim=1)
        return self.user_proj(x)

    def encode_user(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """SDM 用户向量：(B, units)，L2 归一化。"""
        user_emb = self._profile_vec(batch)                      # B,U

        # 长期兴趣
        prefer_pooled = []
        for n in self.prefer_names:
            seq_emb = self.prefer_seq_proj[n](
                self._seq_embeds(n, batch))                      # B,T,U
            pooled = self.prefer_attns[n](
                user_emb, seq_emb, self._seq_mask(n, batch))      # B,U
            prefer_pooled.append(pooled)
        prefer_out = self.prefer_out(torch.cat(prefer_pooled, dim=1))  # B,U

        # 短期兴趣
        short_cat = torch.cat([self._seq_embeds(n, batch)
                               for n in self.short_names], dim=-1)  # B,T,d*ns
        short_in = self.short_in(short_cat)                      # B,T,U
        short_lens = [self._seq_lengths(n, batch)
                      for n in self.short_names]
        short_len = torch.stack(short_lens, dim=0).max(dim=0).values
        short_mask = torch.stack([self._seq_mask(n, batch)
                                  for n in self.short_names],
                                 dim=0).max(dim=0).values        # B,T
        short_rnn = self.rnn(short_in, short_len)                # B,T,U
        short_sa = self.short_attn(short_rnn, short_mask)        # B,T,U
        short_out = self.user_attn(user_emb, short_sa,
                                   short_mask)                   # B,U

        # 门控融合
        gate = self.gate(torch.cat([prefer_out, short_out, user_emb],
                                   dim=1))                       # B,U
        fused = gate * short_out + (1.0 - gate) * prefer_out
        return l2_normalize(fused)

    def encode_item(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        ids = batch[f"sparse:{self.item_feature_name}"]
        lengths = batch.get(f"sparse:{self.item_feature_name}:len")
        return l2_normalize(self.sdm_item_emb(ids, lengths))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        user_vec = self.encode_user(batch)   # (B, U)
        item_vec = self.encode_item(batch)   # (B, U)
        score = (user_vec * item_vec).sum(dim=-1, keepdim=True) \
            / self.temperature
        out = {"user_vec": user_vec, "item_vec": item_vec,
               "score": score}
        if self.loss_type == "logistic":
            out["prob"] = self.pred(score)
        return out
