# -*- coding: utf-8 -*-
"""序列建模组件。

    - ActivationUnit：DIN 的 attention 打分网络，
      输入 concat(query, key, query-key, query*key) -> MLP -> sigmoid
    - attention_pooling：对行为序列做加权池化，支持 padding mask
    - AUGRUCell / AUGRU：DIEN 的注意力更新门 GRU（attention 分数调制
      update gate；AGRU 模式用 attention 分数直接替换 update gate）
    - TransformerBlock：BST/DSIN 用的 Transformer 编码块
      （可学习位置编码 + 多头自注意力 + 前馈 + 残差）
    - FGCNNLayer：FGCNN 的卷积特征生成层（conv -> tanh -> pooling ->
      1x1 重组，逐层收集新特征）

注意：原 tl/deepcxr/contrib/rnn.py 是 TF 的 RNN 封装，torch 原生
nn.GRU/nn.LSTM/nn.Transformer 已覆盖，不搬。
"""

from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn

from .activation import get_activation


class ActivationUnit(nn.Module):
    """DIN attention 打分：a(e_j, v_a) = sigmoid(MLP([v_a, e_j, v_a-e_j, v_a*e_j]))。

    Args:
        embedding_dim: 序列向量维度 D
        hidden_units: 打分 MLP 的隐层
        activation: 隐层激活（默认 dice，对齐 DIN 原论文）
    """

    def __init__(self, embedding_dim: int,
                 hidden_units: List[int] = (64, 32),
                 activation: str = "dice", dropout: float = 0.0):
        super().__init__()
        layers = []
        in_dim = embedding_dim * 4
        for units in hidden_units:
            layers.append(nn.Linear(in_dim, units))
            act_dim = units if str(activation).lower() in ("dice", "pswish") \
                else None
            layers.append(get_activation(activation, input_dim=act_dim))
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = units
        layers.append(nn.Linear(in_dim, 1))
        self.mlp = nn.Sequential(*layers)

    def forward(self, query: torch.Tensor,
                keys: torch.Tensor) -> torch.Tensor:
        """query: (B, 1, D) 目标向量；keys: (B, T, D) 行为序列。

        返回 (B, T, 1) 的 attention 打分（sigmoid 后）。
        """
        q = query.expand_as(keys)                    # (B, T, D)
        x = torch.cat([q, keys, q - keys, q * keys], dim=-1)
        return torch.sigmoid(self.mlp(x))            # (B, T, 1)


def attention_pooling(query: torch.Tensor, keys: torch.Tensor,
                      mask: Optional[torch.Tensor] = None,
                      att_unit: Optional[ActivationUnit] = None
                      ) -> torch.Tensor:
    """对行为序列做目标 attention 加权池化。

    Args:
        query: (B, D) 目标 item 向量
        keys: (B, T, D) 行为序列向量
        mask: (B, T) 有效位置为 1 的 mask；None 表示全有效
        att_unit: 复用外部 ActivationUnit；None 则内部新建（需 embedding_dim）
    返回 (B, D) 的池化向量。
    """
    if att_unit is None:
        att_unit = ActivationUnit(keys.shape[-1])
    scores = att_unit(query.unsqueeze(1), keys)      # (B, T, 1)
    if mask is not None:
        scores = scores.masked_fill(mask.unsqueeze(-1) < 0.5, -1e9)
    weights = torch.softmax(scores, dim=1)          # (B, T, 1)
    return (weights * keys).sum(dim=1)              # (B, D)


class AUGRUCell(nn.Module):
    """DIEN 的注意力 GRU 单元。

    标准 GRU 门控，update gate 额外受 attention 分数调制：
        - "augru"：z' = att_score * z（DIEN 默认）
        - "agru"：z' = att_score（直接替换 update gate）

    Args:
        input_dim: 输入维度
        hidden_dim: 隐状态维度（默认等于 input_dim）
    """

    def __init__(self, input_dim: int, hidden_dim: Optional[int] = None):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dim = hidden_dim or input_dim
        h = self.hidden_dim
        self.linear_r = nn.Linear(input_dim + h, h)
        self.linear_z = nn.Linear(input_dim + h, h)
        self.linear_h = nn.Linear(input_dim + h, h)

    def forward(self, x: torch.Tensor, h_prev: torch.Tensor,
                att_score: Optional[torch.Tensor] = None,
                mode: str = "augru") -> torch.Tensor:
        """x: (B, D_in)；h_prev: (B, H)；att_score: (B, 1) 或 None。"""
        xh = torch.cat([x, h_prev], dim=-1)
        r = torch.sigmoid(self.linear_r(xh))
        z = torch.sigmoid(self.linear_z(xh))
        h_tilde = torch.tanh(
            self.linear_h(torch.cat([x, r * h_prev], dim=-1)))
        if att_score is not None:
            if mode == "augru":
                z = att_score * z
            elif mode == "agru":
                z = att_score.expand_as(z)
            else:
                raise ValueError(f"未知 mode: {mode}")
        return (1.0 - z) * h_prev + z * h_tilde


class AUGRU(nn.Module):
    """多步 AUGRU/AGRU：对行为序列做兴趣演化。

    输入序列 (B, T, D) + 每步 attention 分数 (B, T, 1)，
    返回末隐状态 (B, H)。padding 步不更新隐状态（mask 语义：
    mask (B, T)，1=有效，0=padding）。
    """

    def __init__(self, input_dim: int, hidden_dim: Optional[int] = None,
                 mode: str = "augru"):
        super().__init__()
        if mode not in ("augru", "agru"):
            raise ValueError(f"mode 必须是 augru/agru，实际: {mode}")
        self.mode = mode
        self.cell = AUGRUCell(input_dim, hidden_dim)
        self.hidden_dim = self.cell.hidden_dim

    def forward(self, inputs: torch.Tensor,
                att_scores: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        bsz, tlen, _ = inputs.shape
        h = torch.zeros(bsz, self.hidden_dim, device=inputs.device,
                        dtype=inputs.dtype)
        for t in range(tlen):
            h_new = self.cell(inputs[:, t, :], h, att_scores[:, t, :],
                              mode=self.mode)
            if mask is not None:
                m = mask[:, t:t + 1]
                h = m * h_new + (1.0 - m) * h
            else:
                h = h_new
        return h  # (B, H)


class TransformerBlock(nn.Module):
    """Transformer 编码块（BST/DSIN 用）。

    可学习位置编码 + 多头自注意力 + 前馈网络 + 残差 + LayerNorm，
    对齐原 tl/deepcxr/layers/sequence.py Transformer 的默认配置
    （use_positional_encoding=True, use_res=True,
    use_feed_forward=True, use_layer_norm=True）。

    Args:
        embedding_dim: 模型维度 D（必须能被 head_num 整除）
        head_num: 注意力头数
        dropout: dropout 比例
        use_positional_encoding: 是否加可学习位置编码
        max_len: 位置编码最大长度
    """

    def __init__(self, embedding_dim: int, head_num: int = 4,
                 dropout: float = 0.0, use_positional_encoding: bool = True,
                 max_len: int = 512):
        super().__init__()
        if embedding_dim % head_num != 0:
            raise ValueError(
                f"embedding_dim({embedding_dim}) 必须能被 "
                f"head_num({head_num}) 整除")
        self.pos_emb = (nn.Embedding(max_len, embedding_dim)
                        if use_positional_encoding else None)
        self.max_len = max_len
        self.layer = nn.TransformerEncoderLayer(
            d_model=embedding_dim, nhead=head_num,
            dim_feedforward=embedding_dim * 4, dropout=dropout,
            batch_first=True)

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, T, D)；mask: (B, T)，1=有效。返回 (B, T, D)。"""
        if self.pos_emb is not None:
            tlen = x.shape[1]
            if tlen > self.max_len:
                raise ValueError(f"序列长度 {tlen} 超过位置编码上限 {self.max_len}")
            pos = torch.arange(tlen, device=x.device)
            x = x + self.pos_emb(pos).unsqueeze(0)
        pad_mask = (mask < 0.5) if mask is not None else None  # True=忽略
        return self.layer(x, src_key_padding_mask=pad_mask)


class FGCNNLayer(nn.Module):
    """FGCNN 的卷积特征生成层。

    移植原 tl/deepcxr/layers/interaction.py FGCNNLayer 语义：
    embedding 矩阵 (B, F, D) 视为单通道"图片"，逐层做
    Conv2d(tanh) -> MaxPool2d -> 1x1 卷积重组；
    每层 pooling 后的特征图展平收集，最后 concat 成新特征向量。

    Args:
        field_num: 特征域数 F
        embedding_dim: embedding 维度 D
        conv_kernel_width / conv_filters / new_maps / pooling_width:
            每层的卷积核宽、卷积核数、重组输出通道数、池化宽，
            四个 list 等长。
    """

    def __init__(self, field_num: int, embedding_dim: int,
                 conv_kernel_width=(7, 7, 7, 7),
                 conv_filters=(14, 16, 18, 20),
                 new_maps=(3, 3, 3, 3),
                 pooling_width=(2, 2, 2, 2)):
        super().__init__()
        cfgs = [list(conv_kernel_width), list(conv_filters),
                list(new_maps), list(pooling_width)]
        if not (len(cfgs[0]) == len(cfgs[1]) == len(cfgs[2]) == len(cfgs[3])):
            raise ValueError("conv_kernel_width/conv_filters/new_maps/"
                             "pooling_width 必须等长")
        if field_num <= 0 or embedding_dim <= 0:
            raise ValueError("field_num 和 embedding_dim 必须为正数")
        self.field_num = field_num
        self.embedding_dim = embedding_dim
        self.convs = nn.ModuleList()
        self.pools = nn.ModuleList()
        self.recombs = nn.ModuleList()
        in_ch = 1
        cur_h = field_num
        for kw, f, nm, pw in zip(*cfgs):
            if kw > cur_h:
                raise ValueError(
                    f"卷积核宽 {kw} 超过当前特征域高度 {cur_h}，"
                    f"请调小 conv_kernel_width 或增加特征域数")
            cur_h = (cur_h - kw + 1) // pw
            if cur_h < 1:
                raise ValueError(
                    f"第 {len(self.convs)+1} 层池化后高度为 0，"
                    f"请调小 pooling_width/conv_kernel_width 或减少层数")
            self.convs.append(nn.Conv2d(in_ch, f, kernel_size=(kw, 1)))
            self.pools.append(nn.MaxPool2d(kernel_size=(pw, 1)))
            self.recombs.append(nn.Conv2d(f, nm, kernel_size=(1, 1)))
            in_ch = nm

    @property
    def output_dim(self) -> int:
        """新特征向量的维度（与前向输出一致，供模型组装 DNN 用）。"""
        total, in_ch, cur_h = 0, 1, self.field_num
        for conv, pool, recomb in zip(self.convs, self.pools, self.recombs):
            f = conv.out_channels
            cur_h = (cur_h - conv.kernel_size[0] + 1) // pool.kernel_size[0]
            total += f * cur_h * self.embedding_dim
            in_ch = recomb.out_channels
        return total

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, F, D)。返回 (B, N) 新特征向量。"""
        if x.dim() != 3:
            raise ValueError(
                f"FGCNNLayer 需要 3D 输入 (B, F, D)，实际: {tuple(x.shape)}")
        x = x.unsqueeze(1)  # (B, 1, F, D)
        feats = []
        for conv, pool, recomb in zip(self.convs, self.pools, self.recombs):
            x = torch.tanh(conv(x))
            x = pool(x)
            feats.append(x.flatten(start_dim=1))
            x = recomb(x)  # 1x1 重组，供下一层用
        return torch.cat(feats, dim=1)
