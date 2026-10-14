# -*- coding: utf-8 -*-
"""ComiRec 多兴趣召回模型（torch 版）。

移植原 flatwhite tl/deepmatch/models/comirec.py 语义，
支持两种兴趣抽取器（config["interest_extractor"]）：
    - "dr"：CapsuleLayer 动态路由（与 MIND 同算子）
    - "sa"：自注意力抽取——行为序列加正弦位置编码后，
      经 DNN(D -> 4D -> tanh -> K) 得到 (B, T, K) 的注意力矩阵，
      对序列做 masked softmax 加权和，得到 (B, K, D)

之后与 MIND 相同：用户其他特征拼到每个兴趣 -> DNN ->
LabelAwareAttention（目标 item 为 query）得到最终用户向量。

原实现要求 user_dnn_hidden_units[-1] == item_embedding_dim，
这里同样强制，保证 query/keys 维度一致。

导出约定同 MIND：encode_user_interests / encode_user /
encode_item。

配置（config dict）：
    embedding_dim、sequence_features（默认 ["hist_item_id"]）、
    user_features、item_feature（默认 "item_id"）、k_max（默认 4）、
    interest_extractor（"sa"|"dr"，默认 "sa"）、add_pos（默认 True）、
    p（默认 100）、user_dnn_hidden_units、dnn_activation、
    dnn_dropout、dnn_use_bn、temperature、loss_type。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import (CapsuleLayer, DNN, LabelAwareAttention, PredictionLayer,
                      SinusoidalPositionEncoding, get_activation,
                      l2_normalize)
from .base import RecallModelBase


@MODELS.register("comirec")
class ComiRec(RecallModelBase):
    """Controllable Multi-Interest Recommendation。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        if len(self.seq_feature_names) != 1:
            raise ValueError(
                "ComiRec 目前只支持 1 个行为序列特征，"
                f"实际: {self.seq_feature_names}")
        self.hist_name = self.seq_feature_names[0]
        self.k_max = int(config.get("k_max", 4))
        self.pow_p = float(config.get("p", 100.0))
        extractor = str(config.get("interest_extractor", "sa")).lower()
        if extractor not in ("sa", "dr"):
            raise ValueError(
                f"interest_extractor 只支持 sa/dr，实际: {extractor}")
        self.extractor = extractor
        d = self.embedding_dim
        max_len = self.schema.get(self.hist_name).max_len

        if extractor == "dr":
            self.capsule = CapsuleLayer(input_units=d, out_units=d,
                                        max_len=max_len, k_max=self.k_max)
        else:
            self.pos_enc = SinusoidalPositionEncoding(
                d, max_len=max_len) if bool(config.get("add_pos", True)) \
                else nn.Identity()
            # 原实现：DNN((item_embedding_dim*4, k_max), activation='tanh')
            self.sa_attn = nn.Sequential(
                nn.Linear(d, d * 4), get_activation("tanh"),
                nn.Linear(d * 4, self.k_max),
            )
        self.label_attn = LabelAwareAttention(k_max=self.k_max,
                                              pow_p=self.pow_p)

        other_dim = d * len(self.user_feature_names) + len(self.schema.dense)
        user_hidden = list(config.get("user_dnn_hidden_units", [64, 32]))
        if user_hidden and user_hidden[-1] != d:
            user_hidden = user_hidden + [d]
        self.user_dnn = DNN(
            user_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            output_activation="linear",
            input_dim=d + other_dim,
        )
        self.pred = PredictionLayer(task="binary", use_bias=False)

    def _extract_interests(self, batch: Dict[str, torch.Tensor]
                           ) -> torch.Tensor:
        """多兴趣抽取：(B, K, D)。"""
        hist_emb = self._seq_embeds(self.hist_name, batch)      # B,T,D
        mask = self._seq_mask(self.hist_name, batch)            # B,T
        if self.extractor == "dr":
            hist_len = self._seq_lengths(self.hist_name, batch)
            return self.capsule(hist_emb, hist_len)             # B,K,D
        # SA：位置编码 -> 注意力矩阵 -> masked softmax 加权和
        h = self.pos_enc(hist_emb)                              # B,T,D
        attn = self.sa_attn(h)                                  # B,T,K
        attn = attn.masked_fill(mask.unsqueeze(-1) < 0.5, -1e9)
        attn = torch.softmax(attn, dim=1)                       # B,T,K
        # (B,K,T) x (B,T,D) -> (B,K,D)
        return torch.matmul(attn.transpose(1, 2), h)

    def _interest_vecs(self, batch: Dict[str, torch.Tensor]
                       ) -> torch.Tensor:
        interests = self._extract_interests(batch)              # B,K,D
        other = self._user_profile_vec(batch)
        bsz = interests.shape[0]
        if other is not None:
            other_tile = other.unsqueeze(1).expand(bsz, self.k_max, -1)
            dnn_in = torch.cat([interests, other_tile], dim=-1)
        else:
            dnn_in = interests
        return self.user_dnn(dnn_in)                            # B,K,D

    def encode_user_interests(self, batch: Dict[str, torch.Tensor]
                              ) -> torch.Tensor:
        """多兴趣向量导出（离线建 ANN 索引用）：(B, K, D)。"""
        return self._interest_vecs(batch)

    def encode_user(self, batch: Dict[str, torch.Tensor],
                    target_batch: Dict[str, torch.Tensor] | None = None
                    ) -> torch.Tensor:
        """label-aware 用户向量：(B, D)；无 target 时退化为兴趣 mean。"""
        user_vecs = self._interest_vecs(batch)
        if target_batch is None:
            return user_vecs.mean(dim=1)
        query = super().encode_item(target_batch)
        return self.label_attn(user_vecs, query)

    def encode_item(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        return l2_normalize(super().encode_item(batch))

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        user_vec = self.encode_user(batch, target_batch=batch)  # (B, D)
        item_vec = self.encode_item(batch)                      # (B, D)
        score = (user_vec * item_vec).sum(dim=-1, keepdim=True) \
            / self.temperature
        out = {"user_vec": user_vec, "item_vec": item_vec,
               "score": score,
               "user_interests": self._interest_vecs(batch)}
        if self.loss_type == "logistic":
            out["prob"] = self.pred(score)
        return out
