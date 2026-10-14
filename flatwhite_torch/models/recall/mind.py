# -*- coding: utf-8 -*-
"""MIND 多兴趣召回模型（torch 版）。

移植原 flatwhite tl/deepmatch/models/mind.py 语义：
    1. 行为序列（item id 序列）embedding -> CapsuleLayer 动态路由，
       聚成 k_max 个兴趣胶囊 (B, K, D)。
    2. 用户其他特征（画像稀疏 + 连续）拼到每个兴趣上，进 DNN，
       得到 k_max 个兴趣向量 (B, K, D)。
    3. LabelAwareAttention：以目标 item 为 query，对 K 个兴趣做
       pow_p 锐化的 attention，得到最终用户向量 (B, D)。
    4. dynamic_k=True 时兴趣数按 log2(hist_len+1) 自适应，
       超出部分在路由和 attention 中 mask 掉。

导出约定：
    - encode_user_interests(batch)：(B, K, D)，离线建多向量 ANN 索索用
      （每个兴趣独立召回再合并，是 MIND 线上标准做法）。
    - encode_user(batch, target_batch)：label-aware 的单向量 (B, D)。
    - encode_item(batch)：(B, D)，L2 归一化。

配置（config dict）：
    embedding_dim、sequence_features（行为序列，默认 ["hist_item_id"]）、
    user_features（画像稀疏）、item_feature（默认 "item_id"）、
    k_max（默认 4）、dynamic_k（默认 True）、p（attention 锐化指数，
    默认 100 即硬选最相关兴趣）、user_dnn_hidden_units、
    dnn_activation、dnn_dropout、dnn_use_bn、temperature、loss_type。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import (CapsuleLayer, DNN, LabelAwareAttention, PredictionLayer,
                      adaptive_interest_num, l2_normalize,
                      mask_user_embedding)
from .base import RecallModelBase


@MODELS.register("mind")
class MIND(RecallModelBase):
    """Multi-Interest Network with Dynamic Routing。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        if len(self.seq_feature_names) != 1:
            raise ValueError(
                "MIND 目前只支持 1 个行为序列特征，"
                f"实际: {self.seq_feature_names}")
        self.hist_name = self.seq_feature_names[0]
        self.k_max = int(config.get("k_max", 4))
        self.dynamic_k = bool(config.get("dynamic_k", True))
        self.pow_p = float(config.get("p", 100.0))
        d = self.embedding_dim

        self.capsule = CapsuleLayer(input_units=d, out_units=d,
                                    max_len=self.schema.get(
                                        self.hist_name).max_len,
                                    k_max=self.k_max)
        self.label_attn = LabelAwareAttention(k_max=self.k_max,
                                              pow_p=self.pow_p)

        # DNN 输入：k_max 个兴趣胶囊 + 用户其他特征（拼接到每个兴趣上）
        other_dim = d * len(self.user_feature_names) + len(self.schema.dense)
        user_hidden = list(config.get("user_dnn_hidden_units", [64, 32]))
        if user_hidden and user_hidden[-1] != d:
            # 对齐原实现：DNN 最后一层维度强制等于兴趣向量维度，
            # 保证 LabelAwareAttention 的 query/keys 维度一致
            user_hidden = user_hidden + [d]
        self.user_dnn = DNN(
            user_hidden,
            activation=config.get("dnn_activation", "swish"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            output_activation="linear",
            input_dim=d + other_dim,
        )
        self.pred = PredictionLayer(task="binary", use_bias=False)

    def _k_user(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """各用户的有效兴趣数：(B,)。"""
        hist_len = self._seq_lengths(self.hist_name, batch)
        if self.dynamic_k:
            return adaptive_interest_num(hist_len, self.k_max)
        return torch.full_like(hist_len, self.k_max)

    def _interest_vecs(self, batch: Dict[str, torch.Tensor]
                       ) -> torch.Tensor:
        """k_max 个兴趣向量：(B, K, D)，已做 dynamic_k mask。"""
        hist_emb = self._seq_embeds(self.hist_name, batch)      # B,T,D
        hist_len = self._seq_lengths(self.hist_name, batch)
        k_user = self._k_user(batch)
        capsules = self.capsule(hist_emb, hist_len, k_user)      # B,K,D

        other = self._user_profile_vec(batch)                   # B,F 或 None
        bsz = hist_emb.shape[0]
        if other is not None:
            other_tile = other.unsqueeze(1).expand(bsz, self.k_max, -1)
            dnn_in = torch.cat([capsules, other_tile], dim=-1)
        else:
            dnn_in = capsules
        user_vecs = self.user_dnn(dnn_in)                       # B,K,D
        return mask_user_embedding(user_vecs, k_user)

    def encode_user_interests(self, batch: Dict[str, torch.Tensor]
                              ) -> torch.Tensor:
        """多兴趣向量导出（离线建 ANN 索引用）：(B, K, D)。"""
        return self._interest_vecs(batch)

    def _target_vec(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """目标 item 向量：(B, D)，与兴趣向量同维度。"""
        return super().encode_item(batch)

    def encode_user(self, batch: Dict[str, torch.Tensor],
                    target_batch: Dict[str, torch.Tensor] | None = None
                    ) -> torch.Tensor:
        """label-aware 用户向量：(B, D)。

        target_batch 为 None 时退化为 K 个兴趣的 mean pooling
        （ serving 兜底；线上标准做法是用 encode_user_interests
        做多路召回）。
        """
        user_vecs = self._interest_vecs(batch)
        if target_batch is None:
            k_user = self._k_user(batch).float().clamp(min=1.0)
            return user_vecs.sum(dim=1) / k_user.unsqueeze(-1)
        query = self._target_vec(target_batch)
        return self.label_attn(user_vecs, query, self._k_user(batch))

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
