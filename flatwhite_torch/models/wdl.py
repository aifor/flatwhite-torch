# -*- coding: utf-8 -*-
"""Wide & Deep 模型（torch 版）。

移植原 flatwhite modular/modelv2/custom/wdl_v2.py 的 WDLV2 语义：

    - Wide 部分：linear 特征（稀疏 id 查标量权重 + 连续特征线性加权）
      求和得到 linear_logit。
    - Region Gate：region_number 个 linear learner 对 linear 特征打分，
      softmax 后得到 region_score，作为 wide/deep 分支的加权系数
      （原 get_region_score）。
    - Deep 部分：稀疏特征 embedding 后 concat 连续特征，进 DNN，
      得到 dnn_logit。
    - 最终 logit = region_score[0] * linear_logit + region_score[1] * dnn_logit
      （原实现是 dot(region_score, [linear_score, dnn_score])，这里在 logit
      域做加权，训练更稳定；推理时再过 sigmoid）。
    - Bias Tower（可选）：bias 特征走一个小 DNN，logit 相加
      （原 BiasTower 的 is_logit=True 分支）。

特征划分（linear/dnn/bias 用哪些特征列）由 config 传入，
batch 的 key 格式见 data/dataset.collate_batch：
    sparse:<name>, dense, seq:<name>, identity。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn as nn

from ..features.schema import FeatureSchema, FeatureSpec, FeatureType
from .layers import DNN, PredictionLayer, SparseEmbedding
from ..embedding import build_embedding_table


class WideAndDeep(nn.Module):
    """Wide & Deep（region gate + 可选 bias tower）。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__()
        self.schema = schema
        self.cfg = config
        self.task = config.get("task", "binary")
        embedding_dim = int(config.get("embedding_dim", 8))
        region_number = int(config.get("region_number", 2))

        linear_names = set(config.get("linear_features", []))
        dnn_names = set(config.get("dnn_features", []))
        bias_names = set(config.get("bias_features", []))

        self.linear_specs = [f for f in schema.features if f.name in linear_names]
        self.dnn_specs = [f for f in schema.features if f.name in dnn_names]
        self.bias_specs = [f for f in schema.features if f.name in bias_names]

        # ---- wide 部分：每个 sparse 特征一个标量权重表 ----
        self.linear_sparse_emb = nn.ModuleDict()
        for spec in self.linear_specs:
            if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
                self.linear_sparse_emb[spec.name] = nn.Embedding(
                    spec.hash_bucket, 1, padding_idx=0)
        n_linear_dense = sum(1 for s in self.linear_specs
                             if s.feature_type == FeatureType.DENSE)
        self.linear_dense_w = (nn.Linear(n_linear_dense, 1, bias=True)
                               if n_linear_dense else None)
        # MissValue：对齐原 TF MissValueLayer（wide 路径 dense 特征 x·w2）
        self.miss_w_linear = (nn.Parameter(torch.ones(n_linear_dense))
                              if n_linear_dense else None)

        # ---- region gate ----
        self.region_number = region_number
        self.region_learners = nn.ModuleList(
            [nn.Linear(1, 1) for _ in range(region_number)])

        # ---- deep 部分 ----
        self.dnn_sparse_emb = nn.ModuleDict()
        self.dnn_seq_emb = nn.ModuleDict()
        for spec in self.dnn_specs:
            if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
                self.dnn_sparse_emb[spec.name] = build_embedding_table(
                    spec.hash_bucket, embedding_dim, config, name="wdl")
            elif spec.feature_type == FeatureType.SEQ:
                self.dnn_seq_emb[spec.name] = build_embedding_table(
                    spec.hash_bucket, embedding_dim, config, name="wdl")
        n_dnn_dense = sum(1 for s in self.dnn_specs
                          if s.feature_type == FeatureType.DENSE)
        n_dnn_emb = sum(1 for s in self.dnn_specs
                        if s.feature_type in (FeatureType.SPARSE,
                                              FeatureType.SEQ,
                                              FeatureType.IDENTITY))
        dnn_input_dim = embedding_dim * n_dnn_emb + n_dnn_dense
        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        self.dnn = DNN(
            dnn_hidden,
            activation=config.get("dnn_activation", "relu"),
            dropout=float(config.get("dnn_dropout", 0.0)),
            use_bn=bool(config.get("dnn_use_bn", False)),
            input_dim=dnn_input_dim,
        )
        self.dnn_out = nn.Linear(dnn_hidden[-1], 1, bias=False)

        # ---- bias tower（可选） ----
        if self.bias_specs:
            self.bias_sparse_emb = nn.ModuleDict()
            self.bias_seq_emb = nn.ModuleDict()
            for spec in self.bias_specs:
                if spec.feature_type in (FeatureType.SPARSE,
                                         FeatureType.IDENTITY):
                    self.bias_sparse_emb[spec.name] = build_embedding_table(
                        spec.hash_bucket, embedding_dim, config, name="wdl")
                elif spec.feature_type == FeatureType.SEQ:
                    self.bias_seq_emb[spec.name] = build_embedding_table(
                        spec.hash_bucket, embedding_dim, config, name="wdl")
            n_bias_dense = sum(1 for s in self.bias_specs
                               if s.feature_type == FeatureType.DENSE)
            n_bias_emb = sum(1 for s in self.bias_specs
                             if s.feature_type in (FeatureType.SPARSE,
                                                   FeatureType.SEQ,
                                                   FeatureType.IDENTITY))
            bias_hidden = list(config.get("bias_hidden_units", [32, 16, 8]))
            self.bias_dnn = DNN(
                bias_hidden,
                activation=config.get("dnn_activation", "relu"),
                input_dim=embedding_dim * n_bias_emb + n_bias_dense,
            )
            self.bias_out = nn.Linear(bias_hidden[-1], 1, bias=False)

        self.pred = PredictionLayer(task=self.task, use_bias=False)

    def _ids_for(self, spec: FeatureSpec,
                 batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """取某特征的 id tensor：sparse -> (B, Ls)；identity -> (B, 1)。"""
        if spec.feature_type == FeatureType.SPARSE:
            return batch[f"sparse:{spec.name}"]
        # IDENTITY：标量 id，取模保证落在 embedding 表范围内
        idx = self.schema.identity.index(spec)
        return (batch["identity"][:, idx] % spec.hash_bucket).unsqueeze(1)

    # ------------------------------------------------------------------
    def _linear_part(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        terms = []
        for spec in self.linear_specs:
            if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
                ids = self._ids_for(spec, batch)                       # (B, L)
                w = self.linear_sparse_emb[spec.name](ids).squeeze(-1)  # (B, L)
                mask = (ids != 0).float()
                terms.append((w * mask).sum(dim=1, keepdim=True))
        dense_specs = [s for s in self.linear_specs
                       if s.feature_type == FeatureType.DENSE]
        if dense_specs and self.linear_dense_w is not None:
            idx = [self.schema.dense.index(s) for s in dense_specs]
            dv = batch["dense"][:, idx]
            if self.miss_w_linear is not None:
                dv = dv * self.miss_w_linear  # 对齐 TF MissValueLayer
            terms.append(self.linear_dense_w(dv))
        if not terms:
            b = batch["label"].shape[0]
            return torch.zeros(b, 1)
        return torch.stack(terms, dim=0).sum(dim=0)  # (B, 1)

    def _region_score(self, linear_feat: torch.Tensor) -> torch.Tensor:
        scores = torch.cat([l(linear_feat) for l in self.region_learners],
                           dim=1)  # (B, R)
        return torch.softmax(scores, dim=1)

    def _tower_input(self, batch, specs: List[FeatureSpec],
                     emb_dict: nn.ModuleDict, seq_emb_dict: nn.ModuleDict,
                     dense_names: set) -> torch.Tensor:
        parts = []
        for spec in specs:
            if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
                ids = self._ids_for(spec, batch)
                lengths = batch[f"sparse:{spec.name}:len"] \
                    if spec.feature_type == FeatureType.SPARSE else None
                parts.append(emb_dict[spec.name](ids, lengths))
            elif spec.feature_type == FeatureType.SEQ:
                ids = batch[f"seq:{spec.name}"]
                parts.append(seq_emb_dict[spec.name](ids))
        if dense_names:
            idx = [self.schema.dense.index(self.schema.get(n))
                   for n in dense_names]
            parts.append(batch["dense"][:, idx])
        return torch.cat(parts, dim=1)

    # ------------------------------------------------------------------
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # wide
        linear_logit = self._linear_part(batch)
        region_score = self._region_score(linear_logit.detach())

        # deep
        dnn_dense_names = {s.name for s in self.dnn_specs
                           if s.feature_type == FeatureType.DENSE}
        dnn_in = self._tower_input(batch, self.dnn_specs,
                                   self.dnn_sparse_emb, self.dnn_seq_emb,
                                   dnn_dense_names)
        dnn_logit = self.dnn_out(self.dnn(dnn_in))

        # region gate 加权
        scores = torch.cat([linear_logit, dnn_logit], dim=1)  # (B, 2)
        if self.region_number != 2:
            raise ValueError("当前实现要求 region_number=2（wide/deep 两路）")
        final_logit = (region_score * scores).sum(dim=1, keepdim=True)

        # bias tower
        if self.bias_specs:
            bias_dense_names = {s.name for s in self.bias_specs
                                if s.feature_type == FeatureType.DENSE}
            bias_in = self._tower_input(batch, self.bias_specs,
                                        self.bias_sparse_emb,
                                        self.bias_seq_emb, bias_dense_names)
            final_logit = final_logit + self.bias_out(self.bias_dnn(bias_in))

        return {
            "logit": final_logit,                       # (B, 1)，训练用
            "prob": self.pred(final_logit),             # (B, 1)，推理用
            "region_score": region_score,
        }
