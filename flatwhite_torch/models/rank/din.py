# -*- coding: utf-8 -*-
"""DIN 排序模型（torch 版）。

移植原 flatwhite tl/deepcxr/models/sequence/din.py 语义：
    hist = AttentionSequencePooling(query=目标向量, keys=行为序列)
    logit = DNN([其他特征..., hist])

    - query：target_features 的 embedding（B, D）
    - keys：sequence_features 的逐位置 embedding（B, T, D），padding
      位置经 mask 排除（attention 权重为 0）
    - 行为序列本身不直接进 DNN（排除），只以 hist 形式参与

配置（config dict）：
    embedding_dim、sequence_features（行为序列特征名列表）、
    target_features（目标特征名列表）、dnn_features、linear_features（可省，
    DIN 原实现无 linear 部分，默认不启用）、att_hidden_units、
    att_activation、dnn_hidden_units、dnn_activation、dnn_dropout、
    dnn_use_bn、task。
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema
from ...registry import MODELS
from ..layers import DNN, ActivationUnit, PredictionLayer, attention_pooling
from .base import RankModelBase


@MODELS.register("din")
class DIN(RankModelBase):
    """Deep Interest Network：目标 attention 激活用户行为序列。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        self.seq_names: List[str] = list(
            config.get("sequence_features", ["click_seq"]))
        self.target_names: List[str] = list(
            config.get("target_features", ["item_id"]))
        cfg = dict(config)
        dnn_feats = list(cfg.get("dnn_features", []))
        for n in self.seq_names + self.target_names:
            if n not in dnn_feats:
                dnn_feats.append(n)
        cfg["dnn_features"] = dnn_feats
        super().__init__(schema, cfg)
        for n in self.seq_names:
            self._seq_spec(n)  # 校验存在且为 SEQ 类型

        dnn_hidden = list(config.get("dnn_hidden_units", [256, 128, 64]))
        self.att_unit = ActivationUnit(
            self.embedding_dim,
            hidden_units=list(config.get("att_hidden_units", [64, 32])),
            activation=config.get("att_activation", "dice"),
        )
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

    def _query_vec(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """目标向量：多个目标特征 embedding 求和（通常只有一个）。"""
        vecs = [self._target_vec(n, batch) for n in self.target_names]
        return torch.stack(vecs, dim=0).sum(dim=0)  # (B, D)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        query = self._query_vec(batch)  # (B, D)
        hists = [attention_pooling(query, self._seq_embeds(n, batch),
                                   mask=self._seq_mask(n, batch),
                                   att_unit=self.att_unit)
                 for n in self.seq_names]
        dnn_in = torch.cat(
            [self._dnn_input_excluding(batch, tuple(self.seq_names))] + hists,
            dim=1)
        logit = self.dnn_out(self.dnn(dnn_in))
        return {"logit": logit, "prob": self.pred(logit)}
