# -*- coding: utf-8 -*-
"""排序模型基类：linear 部分 / embedding 栈 / DNN 输入组装。

继承 models/base.py 的 ModelBase，取数与组装逻辑已收敛到基类；
本类只保留排序场景的特征划分（linear/dnn/fm 三组）与 embedding 表管理。

对齐原 flatwhite tl/deepcxr 模型的公共语义：
    - linear 部分：稀疏特征查标量权重（padding 0 不计入）+ 连续特征线性加权
    - embedding 栈：FM/CIN 用的 (B, F, D) 特征向量栈（sparse/seq/identity
      经 embedding mean pooling，dense 不参与显式交叉）
    - dnn 输入：各特征 embedding concat + 连续特征（经 MissValue 缩放）

batch 的 key 格式与 data/dataset.collate_batch 一致。
"""

from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn

from ...features.schema import FeatureSchema, FeatureSpec, FeatureType
from ..base import ModelBase


class RankModelBase(ModelBase):
    """排序模型基类，构造签名 (schema, config)，与 registry 约定一致。"""

    def __init__(self, schema: FeatureSchema, config: Dict):
        super().__init__(schema, config)

        linear_names = set(config.get("linear_features", []))
        dnn_names = set(config.get("dnn_features", []))
        fm_names = set(config.get("fm_features", [])) or dnn_names

        self.linear_specs = [f for f in schema.features if f.name in linear_names]
        self.dnn_specs = [f for f in schema.features if f.name in dnn_names]
        self.fm_specs = [f for f in schema.features
                         if f.name in fm_names
                         and f.feature_type != FeatureType.DENSE]

        # ---- linear 部分：每个 sparse/identity 特征一个标量权重表 ----
        self.linear_sparse_emb = nn.ModuleDict()
        for spec in self.linear_specs:
            if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
                self.linear_sparse_emb[spec.name] = nn.Embedding(
                    spec.hash_bucket, 1, padding_idx=0)
        n_linear_dense = sum(1 for s in self.linear_specs
                             if s.feature_type == FeatureType.DENSE)
        self.linear_dense_w = (nn.Linear(n_linear_dense, 1, bias=True)
                               if n_linear_dense else None)

        # ---- MissValue：对齐原 TF MissValueLayer ----
        # TF 侧 dense 特征先过 MissValueLayer（x·w2，w2 为逐特征可学习
        # 缩放，init 1.0）；linear 路径与 dnn 路径各有一个独立实例。
        # 缺失时输入 x≈0，输出≈0，保持原语义。
        self.miss_w_linear = (nn.Parameter(torch.ones(n_linear_dense))
                              if n_linear_dense else None)
        n_dnn_dense = sum(1 for s in self.dnn_specs
                          if s.feature_type == FeatureType.DENSE)
        self.miss_w_dnn = (nn.Parameter(torch.ones(n_dnn_dense))
                           if n_dnn_dense else None)

        # ---- embedding 部分：dnn + fm 共用一套 ----
        emb_names = {s.name for s in self.dnn_specs} | \
            {s.name for s in self.fm_specs}
        self.sparse_emb = nn.ModuleDict()
        self.seq_emb = nn.ModuleDict()
        for spec in schema.features:
            if spec.name not in emb_names:
                continue
            if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
                self.sparse_emb[spec.name] = self._make_table(spec, "rank")
            elif spec.feature_type == FeatureType.SEQ:
                self.seq_emb[spec.name] = self._make_table(spec, "rank")

    # ------------------------------------------------------------------
    # 以下方法是对 ModelBase 通用逻辑的排序场景特化（签名保持不变，
    # 子类 deepfm/dcn/... 的调用方式不受影响）。
    # ------------------------------------------------------------------
    def _linear_part(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """linear logit：稀疏标量权重求和 + 连续特征线性层。"""
        return super()._linear_part(
            batch, self.linear_specs, self.linear_sparse_emb,
            self.linear_dense_w, self.miss_w_linear)

    def _emb_vec(self, spec: FeatureSpec,
                 batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """单个特征的 (B, D) 向量：sparse/identity 查表 pooling，seq 同理。"""
        if spec.feature_type in (FeatureType.SPARSE, FeatureType.IDENTITY):
            return self._emb_pooled(self.sparse_emb[spec.name], spec, batch)
        return self._emb_pooled(self.seq_emb[spec.name], spec, batch)

    def _embed_stack(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """FM/CIN 用的特征栈：(B, F, D)。"""
        return torch.stack([self._emb_vec(s, batch)
                            for s in self.fm_specs], dim=1)

    def _dnn_input_dim(self) -> int:
        n_emb = sum(1 for s in self.dnn_specs
                    if s.feature_type in (FeatureType.SPARSE,
                                          FeatureType.SEQ,
                                          FeatureType.IDENTITY))
        n_dense = sum(1 for s in self.dnn_specs
                      if s.feature_type == FeatureType.DENSE)
        return self.embedding_dim * n_emb + n_dense

    def _dnn_input(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """DNN 输入：embedding concat + 连续特征。"""
        return self._dnn_input_excluding(batch, ())

    def _dnn_input_excluding(self, batch: Dict[str, torch.Tensor],
                             exclude: tuple) -> torch.Tensor:
        """DNN 输入（排除 exclude 中的特征名）。

        序列模型用：行为序列不直接进 DNN，而是经 attention/GRU/
        Transformer 提炼成兴趣向量后再拼进来。
        """
        specs = [s for s in self.dnn_specs
                 if s.feature_type in (FeatureType.SPARSE,
                                       FeatureType.SEQ,
                                       FeatureType.IDENTITY)
                 and s.name not in exclude]
        dense_names = [s.name for s in self.dnn_specs
                       if s.feature_type == FeatureType.DENSE]
        return self._tower_input(batch, specs, self.sparse_emb,
                                 self.seq_emb, dense_names,
                                 self.miss_w_dnn)

    def _dnn_input_dim_excluding(self, exclude: tuple = ()) -> int:
        """_dnn_input_excluding 对应的输入维度。"""
        n_emb = sum(1 for s in self.dnn_specs
                    if s.feature_type in (FeatureType.SPARSE,
                                          FeatureType.SEQ,
                                          FeatureType.IDENTITY)
                    and s.name not in exclude)
        n_dense = sum(1 for s in self.dnn_specs
                      if s.feature_type == FeatureType.DENSE)
        return self.embedding_dim * n_emb + n_dense

    # ---------------- 序列模型公共 helper ----------------
    def _seq_embeds(self, name: str,
                    batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """序列逐位置 embedding：(B, T, D)，padding 位置为 0 向量。"""
        spec = self._seq_spec(name)
        return self._seq_embeds_from_table(self.seq_emb[spec.name], name,
                                           batch)

    def _target_vec(self, name: str,
                    batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        """目标特征向量：(B, D)，DIN/DIEN/BST/DSIN 的 attention query。"""
        spec = self.schema.get(name)
        if spec is None:
            raise ValueError(f"目标特征 {name!r} 不存在")
        return self._emb_vec(spec, batch)
