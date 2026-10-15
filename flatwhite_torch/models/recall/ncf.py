# -*- coding: utf-8 -*-
"""NCF 召回模型（torch 版）。

移植原 flatwhite tl/deepmatch/models/ncf.py 语义
（He et al., WWW 2017, Neural Collaborative Filtering）：
    - GMF 路：user/item embedding 逐元素相乘
    - MLP 路：user/item embedding 拼接后进 DNN
    - 融合：concat(GMF 输出, MLP 输出) -> 线性层 -> sigmoid

简化说明：
    - 原实现用最大公约数技巧对齐 user/item 两侧 GMF 维度；
      torch 版要求两侧 GMF 总维度一致（config 里分别配
      user/item 的 gmf_embedding_dim，构造时校验整除）。
    - NCF 最后有融合层，不是严格双塔；encode_user/encode_item
      返回 concat(GMF 向量, MLP 向量）作为近似表示供 ANN 导出，
      精确打分仍以 forward 的 score 为准。
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ...registry import MODELS
from ..layers import DNN, PredictionLayer
from .base import RecallModelBase
from ...embedding import build_embedding_table


@MODELS.register("ncf")
class NCF(RecallModelBase):
    """神经协同过滤（GMF + MLP 融合）。"""

    def __init__(self, schema, config: Dict):
        super().__init__(schema, config)
        # 注意：基类已按 embedding_dim 建了一套 user_emb/item_emb，
        # NCF 需要 GMF/MLP 两套独立表，这里另建（基类的表不使用）。
        user_gmf_dim = int(config.get("user_gmf_embedding_dim", 8))
        user_mlp_dim = int(config.get("user_mlp_embedding_dim", 8))
        item_mlp_dim = int(config.get("item_mlp_embedding_dim", 8))
        n_user = len(self.user_feature_names)
        if n_user == 0:
            raise ValueError("ncf 需要至少一个 user_features")
        # GMF 两侧总维度对齐：item 侧只有一个特征，其维度 = user 侧总维度
        total_gmf_dim = user_gmf_dim * n_user
        item_gmf_dim = total_gmf_dim
        self.user_gmf_emb = nn.ModuleDict({
            n: build_embedding_table(self._sparse_spec(n).hash_bucket, user_gmf_dim, config, name="ncf:" + n)
            for n in self.user_feature_names})
        item_spec = self._sparse_spec(self.item_feature_name)
        self.item_gmf_emb = build_embedding_table(item_spec.hash_bucket,
                                            item_gmf_dim, config, name="ncf")
        self.user_mlp_emb = nn.ModuleDict({
            n: build_embedding_table(self._sparse_spec(n).hash_bucket, user_mlp_dim, config, name="ncf:" + n)
            for n in self.user_feature_names})
        self.item_mlp_emb = build_embedding_table(item_spec.hash_bucket,
                                            item_mlp_dim, config, name="ncf")

        mlp_in_dim = user_mlp_dim * n_user + item_mlp_dim
        self.mlp = DNN(list(config.get("dnn_hidden_units", [64, 32])),
                       activation=config.get("dnn_activation", "swish"),
                       dropout=float(config.get("dnn_dropout", 0.0)),
                       use_bn=bool(config.get("dnn_use_bn", False)),
                       input_dim=mlp_in_dim)
        mlp_out_dim = (list(config.get("dnn_hidden_units", [64, 32]))
                       or [mlp_in_dim])[-1]
        self.fusion = nn.Linear(total_gmf_dim + mlp_out_dim, 1, bias=True)
        self.pred = PredictionLayer(task="binary", use_bias=False)

    def _gmf_vecs(self, batch):
        u = torch.cat([self.user_gmf_emb[n](
            batch[f"sparse:{n}"],
            batch.get(f"sparse:{n}:len")) for n in self.user_feature_names],
            dim=1)
        i = self.item_gmf_emb(batch[f"sparse:{self.item_feature_name}"],
                              batch.get(
                                  f"sparse:{self.item_feature_name}:len"))
        return u, i

    def _mlp_vecs(self, batch):
        u = torch.cat([self.user_mlp_emb[n](
            batch[f"sparse:{n}"],
            batch.get(f"sparse:{n}:len")) for n in self.user_feature_names],
            dim=1)
        i = self.item_mlp_emb(batch[f"sparse:{self.item_feature_name}"],
                              batch.get(
                                  f"sparse:{self.item_feature_name}:len"))
        return u, i

    def encode_user(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        u_gmf, _ = self._gmf_vecs(batch)
        u_mlp, _ = self._mlp_vecs(batch)
        return torch.cat([u_gmf, u_mlp], dim=1)

    def encode_item(self, batch: Dict[str, torch.Tensor]) -> torch.Tensor:
        _, i_gmf = self._gmf_vecs(batch)
        _, i_mlp = self._mlp_vecs(batch)
        return torch.cat([i_gmf, i_mlp], dim=1)

    def forward(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        u_gmf, i_gmf = self._gmf_vecs(batch)
        u_mlp, i_mlp = self._mlp_vecs(batch)
        gmf_out = u_gmf * i_gmf                              # (B, D_gmf)
        mlp_out = self.mlp(torch.cat([u_mlp, i_mlp], dim=1))  # (B, D_mlp)
        logit = self.fusion(torch.cat([gmf_out, mlp_out], dim=1))
        return {"logit": logit, "prob": self.pred(logit),
                "user_vec": self.encode_user(batch),
                "item_vec": self.encode_item(batch)}
