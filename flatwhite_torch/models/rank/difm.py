# -*- coding: utf-8 -*-
"""DIFM 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/difm.py 语义（Dual Input-aware FM）：
    m_vec = Dense(F)(flatten(InteractingLayer(emb, scaling=True)))
    m_bit = Dense(F)(DNN(dnn 输入))
    factor = m_vec + m_bit                            # (B, F) 输入感知因子
    linear_logit = sum(linear_field_term_f * factor_f) # 线性侧按 field 加权
    fm_logit = FM(emb * factor.unsqueeze(-1))          # FM 侧按 field 加权
    final_logit = linear_logit + fm_logit

    注意：factor 的 field 维度与 fm_specs 对齐（默认 = dnn 非 dense 特征）。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema, FeatureType
from ..registry import MODELS
from ..layers import DNN, FM, InteractingLayer, PredictionLayer
from .base import RankModelBase


@MODELS.register("difm")
class DIFM(RankModelBase):
    """DIFM：双路输入感知因子同时加权 linear 与 FM。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        if not dnn_hidden:
            raise ValueError("DIFM 的 dnn_hidden_units 不能为空")
        field_size = len(self.fm_specs)
        if field_size < 1:
            raise ValueError("DIFM 需要至少 1 个 fm 特征")

        att_dim = int(config.get("att_embedding_size", 8))
        att_heads = int(config.get("att_head_num", 8))
        self.interact = InteractingLayer(
            att_dim, att_heads,
            use_res=bool(config.get("att_res", True)),
            scaling=True,
        )
        self.m_vec = nn.Linear(field_size * att_dim * att_heads,
                               field_size, bias=False)
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            input_dim=self._dnn_input_dim(),
        )
        self.m_bit = nn.Linear(dnn_hidden[-1], field_size, bias=False)
        self.fm = FM()
        # use_bias=True 对齐原 TF 实现 PredictionLayer(task) 的默认行为
        self.pred = PredictionLayer(task=self.task, use_bias=True)

    def _linear_part_weighted(self, batch: Dict[str, torch.Tensor],
                              factor: torch.Tensor) -> torch.Tensor:
        """线性侧按 field 加权：sparse/identity 特征在 fm_specs 中的，
        其 field logit 乘以对应 factor 列。"""
        terms = []
        for spec in self.linear_specs:
            if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
                ids = self._ids_for(spec, batch)
                w = self.linear_sparse_emb[spec.name](ids).squeeze(-1)
                term = ((w * (ids != 0).float()).sum(dim=1))  # (B,)
                if spec in self.fm_specs:
                    fidx = self.fm_specs.index(spec)
                    term = term * factor[:, fidx]
                terms.append(term.unsqueeze(1))
        dense_specs = [s for s in self.linear_specs
                       if s.feature_type == FeatureType.DENSE]
        if dense_specs and self.linear_dense_w is not None:
            idx = [self.schema.dense.index(s) for s in dense_specs]
            d = batch["dense"][:, idx]
            if self.miss_w_linear is not None:
                d = d * self.miss_w_linear  # 对齐 TF MissValueLayer
            terms.append(self.linear_dense_w(d))
        if not terms:
            bsz = batch["label"].shape[0]
            return torch.zeros(bsz, 1, device=batch["label"].device)
        return torch.stack(terms, dim=0).sum(dim=0)  # (B, 1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        stack = self._embed_stack(batch)                        # (B, F, D)
        att_out = self.interact(stack)                          # (B, F, D')
        m_vec = self.m_vec(att_out.flatten(start_dim=1))        # (B, F)
        m_bit = self.m_bit(self.dnn(self._dnn_input(batch)))    # (B, F)
        factor = m_vec + m_bit                                  # (B, F)

        linear_logit = self._linear_part_weighted(batch, factor)
        fm_logit = self.fm(stack * factor.unsqueeze(-1))
        logit = linear_logit + fm_logit
        return {"logit": logit, "prob": self.pred(logit)}
