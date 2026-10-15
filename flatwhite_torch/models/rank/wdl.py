# -*- coding: utf-8 -*-
"""Wide & Deep 模型（torch 版）。

继承 RankModelBase：linear 部分（_linear_part）与取数逻辑复用基类；
deep tower 复用基类的 embedding 表（self.sparse_emb / self.seq_emb），
注意 deep 路径的连续特征按原实现不做 MissValue 缩放（与基类 _dnn_input
不同，此处用基类 _tower_input 的无 miss 形态，保持数学语义不变）。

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

from typing import Dict

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema, FeatureType
from ..layers import DNN, PredictionLayer
from ..registry import MODELS
from .base import RankModelBase


@MODELS.register("wdl")
class WideAndDeep(RankModelBase):
    """Wide & Deep（region gate + 可选 bias tower）。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)
        # RankModelBase 已建好 linear/dnn 特征划分与 embedding 表；
        # WDL deep 路径不用 MissValue（原语义），删掉无用的 miss_w_dnn。
        del self.miss_w_dnn
        embedding_dim = self.embedding_dim
        region_number = int(config.get("region_number", 2))

        bias_names = set(config.get("bias_features", []))
        self.bias_specs = [f for f in schema.features if f.name in bias_names]

        # ---- region gate ----
        self.region_number = region_number
        self.region_learners = nn.ModuleList(
            [nn.Linear(1, 1) for _ in range(region_number)])

        # ---- deep 部分（复用基类的 sparse_emb / seq_emb） ----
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
                    self.bias_sparse_emb[spec.name] = self._make_table(
                        spec, "wdl")
                elif spec.feature_type == FeatureType.SEQ:
                    self.bias_seq_emb[spec.name] = self._make_table(
                        spec, "wdl")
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

    def _region_score(self, linear_feat: torch.Tensor) -> torch.Tensor:
        scores = torch.cat([l(linear_feat) for l in self.region_learners],
                           dim=1)  # (B, R)
        return torch.softmax(scores, dim=1)

    # ------------------------------------------------------------------
    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        # wide（复用 RankModelBase._linear_part，数学语义不变）
        linear_logit = self._linear_part(batch)
        region_score = self._region_score(linear_logit.detach())

        # deep（_tower_input 无 miss 形态：连续特征不做 MissValue 缩放，
        # 与重构前 WDL 自有的 _tower_input 完全一致）
        dnn_dense_names = [s.name for s in self.dnn_specs
                           if s.feature_type == FeatureType.DENSE]
        dnn_in = self._tower_input(batch, self.dnn_specs,
                                   self.sparse_emb, self.seq_emb,
                                   dnn_dense_names)
        dnn_logit = self.dnn_out(self.dnn(dnn_in))

        # region gate 加权
        scores = torch.cat([linear_logit, dnn_logit], dim=1)  # (B, 2)
        if self.region_number != 2:
            raise ValueError("当前实现要求 region_number=2（wide/deep 两路）")
        final_logit = (region_score * scores).sum(dim=1, keepdim=True)

        # bias tower
        if self.bias_specs:
            bias_dense_names = [s.name for s in self.bias_specs
                                if s.feature_type == FeatureType.DENSE]
            bias_in = self._tower_input(batch, self.bias_specs,
                                        self.bias_sparse_emb,
                                        self.bias_seq_emb, bias_dense_names)
            final_logit = final_logit + self.bias_out(self.bias_dnn(bias_in))

        return {
            "logit": final_logit,                       # (B, 1)，训练用
            "prob": self.pred(final_logit),             # (B, 1)，推理用
            "region_score": region_score,
        }
