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
    - CapsuleLayer / LabelAwareAttention / adaptive_interest_num /
      mask_user_embedding：MIND/ComiRec 的多兴趣胶囊与动态路由
      （移植原 tl/deepmatch/layers/core.py 语义）
    - SinusoidalPositionEncoding：ComiRec-S A 的正弦位置编码
    - SelfMultiHeadAttention / QueryAttentionPooling / UserAttention /
      DynamicMultiRNN：SDM 的序列建模组件

注意：原 tl/deepcxr/contrib/rnn.py 是 TF 的 RNN 封装，torch 原生
nn.GRU/nn.LSTM/nn.Transformer 已覆盖，不搬。
"""

from __future__ import annotations

import math
from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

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


# ---------------------------------------------------------------------------
# MIND / ComiRec：多兴趣胶囊与动态路由
# ---------------------------------------------------------------------------

def squash(inputs: torch.Tensor, eps: float = 1e-9) -> torch.Tensor:
    """胶囊 squash 非线性：s = ||x||^2 / (1 + ||x||^2) * x / ||x||。

    移植原 tl/deepmatch/layers/core.py squash。
    """
    norm_sq = (inputs ** 2).sum(dim=-1, keepdim=True)
    scale = norm_sq / (1.0 + norm_sq) / torch.sqrt(norm_sq + eps)
    return scale * inputs


class CapsuleLayer(nn.Module):
    """动态路由胶囊层（MIND/ComiRec-DR 的多兴趣抽取）。

    移植原 tl/deepmatch/layers/core.py CapsuleLayer 语义：
        行为序列 embedding (B, T, E_in) 经双线性映射 S(E_in, E_out)，
        用 3 轮动态路由聚成 k_max 个兴趣胶囊 (B, k_max, E_out)。

    Args:
        input_units: 行为 embedding 维度 E_in
        out_units: 兴趣胶囊维度 E_out
        max_len: 行为序列最大长度 T
        k_max: 最大兴趣数
        iteration_times: 路由迭代轮数（默认 3）
        init_std: 路由 logit 初始化标准差
    """

    def __init__(self, input_units: int, out_units: int, max_len: int,
                 k_max: int, iteration_times: int = 3, init_std: float = 1.0):
        super().__init__()
        self.input_units = input_units
        self.out_units = out_units
        self.max_len = max_len
        self.k_max = k_max
        self.iteration_times = iteration_times
        self.init_std = init_std
        self.bilinear = nn.Linear(input_units, out_units, bias=False)
        nn.init.trunc_normal_(self.bilinear.weight, std=init_std)

    def forward(self, behavior_embedding: torch.Tensor,
                seq_len: torch.Tensor,
                k_user: Optional[torch.Tensor] = None) -> torch.Tensor:
        """behavior_embedding: (B, T, E_in)；seq_len: (B,) 有效长度；
        k_user: (B,) 动态兴趣数（dynamic_k 时传入）。

        返回 (B, k_max, E_out) 的兴趣胶囊。
        """
        bsz, tlen, _ = behavior_embedding.shape
        device = behavior_embedding.device
        # (B, T, E_out) -> (B, T, 1, E_out)
        mapped = self.bilinear(behavior_embedding).unsqueeze(2)
        mapped_ng = mapped.detach()

        # 序列 mask：(B, T, 1, 1)，padding 位置为 0
        seq_mask = (torch.arange(tlen, device=device).unsqueeze(0)
                    < seq_len.unsqueeze(1)).float().view(bsz, tlen, 1, 1)

        routing_logits = torch.empty(bsz, tlen, self.k_max, 1,
                                     device=device).normal_(
                                         std=self.init_std).detach()
        if k_user is not None:
            interest_mask = (torch.arange(self.k_max, device=device)
                             .unsqueeze(0) < k_user.unsqueeze(1)
                             ).float().view(bsz, 1, self.k_max, 1)
            routing_logits = torch.where(interest_mask > 0.5,
                                         routing_logits,
                                         torch.full_like(routing_logits,
                                                         -2 ** 31))

        interest_capsules = None
        for i in range(self.iteration_times):
            weight = torch.softmax(routing_logits, dim=2) * seq_mask  # B,T,K,1
            use_mapped = mapped if i == self.iteration_times - 1 \
                else mapped_ng
            # Z = sum_T weight * mapped -> (B, 1, K, E)
            z = (weight * use_mapped).sum(dim=1, keepdim=True)
            interest_capsules = squash(z)
            if i < self.iteration_times - 1:
                delta = (interest_capsules * use_mapped).sum(
                    dim=-1, keepdim=True)  # (B, T, K, 1)
                routing_logits = routing_logits + delta
        return interest_capsules.view(bsz, self.k_max, self.out_units)


class LabelAwareAttention(nn.Module):
    """目标感知的多兴趣聚合（MIND/ComiRec）。

    移植原 tl/deepmatch/layers/core.py LabelAwareAttention：
        w_j = (v_j · e_target)^p，经 softmax（或 p>=100 时硬选）
        得到最终用户向量 sum_j w_j * v_j。

    Args:
        k_max: 兴趣数
        pow_p: 注意力锐化指数（原实现默认 100 即硬选最相关兴趣）
    """

    def __init__(self, k_max: int, pow_p: float = 100.0):
        super().__init__()
        self.k_max = k_max
        self.pow_p = float(pow_p)

    def forward(self, keys: torch.Tensor, query: torch.Tensor,
                k_user: Optional[torch.Tensor] = None) -> torch.Tensor:
        """keys: (B, K, D) 兴趣向量；query: (B, D) 目标 item 向量；
        k_user: (B,) 有效兴趣数（dynamic_k 时传入）。

        返回 (B, D) 的聚合用户向量。
        """
        weight = (keys * query.unsqueeze(1)).sum(dim=-1, keepdim=True)  # B,K,1
        weight = torch.pow(weight, self.pow_p)
        if k_user is not None:
            kmask = (torch.arange(self.k_max, device=keys.device).unsqueeze(0)
                     < k_user.unsqueeze(1)).float().unsqueeze(-1)  # B,K,1
            weight = torch.where(kmask > 0.5, weight,
                                 torch.full_like(weight, -2 ** 32 + 1))
        if self.pow_p >= 100:
            idx = weight.squeeze(-1).argmax(dim=1)  # (B,)
            bidx = torch.arange(keys.shape[0], device=keys.device)
            return keys[bidx, idx]
        weight = torch.softmax(weight, dim=1)
        return (keys * weight).sum(dim=1)


def adaptive_interest_num(hist_len: torch.Tensor, k_max: int) -> torch.Tensor:
    """动态兴趣数：clip(log2(hist_len + 1), 1, k_max)。

    移植原 tl/deepmatch/models/mind.py adaptive_interest_num。
    """
    k = torch.log1p(hist_len.float()) / math.log(2.0)
    return k.clamp(1.0, float(k_max)).long()


def mask_user_embedding(user_vecs: torch.Tensor,
                        k_user: torch.Tensor) -> torch.Tensor:
    """把超过各用户有效兴趣数的胶囊置零（dynamic_k 场景）。

    移植原 tl/deepmatch/layers/core.py MaskUserEmbedding（原实现仅在
    非训练时 mask；torch 版统一 mask，与 LabelAwareAttention 的 k_user
    掩码语义一致）。
    """
    k_max = user_vecs.shape[1]
    mask = (torch.arange(k_max, device=user_vecs.device).unsqueeze(0)
            < k_user.unsqueeze(1)).float().unsqueeze(-1)
    return user_vecs * mask


class SinusoidalPositionEncoding(nn.Module):
    """正弦位置编码（ComiRec-SA 的 add_pos）。

    原 tl/deepcxr/layers PositionEncoding 为可学习/正弦两种；
    这里用无需参数的正弦版本，加到行为序列 embedding 上。
    """

    def __init__(self, embedding_dim: int, max_len: int = 512):
        super().__init__()
        pe = torch.zeros(max_len, embedding_dim)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, embedding_dim, 2).float()
                        * -(math.log(10000.0) / embedding_dim))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div[:pe[:, 1::2].shape[1]])
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D)。返回 x + 位置编码。"""
        tlen = x.shape[1]
        if tlen > self.pe.shape[0]:
            raise ValueError(f"序列长度 {tlen} 超过位置编码上限")
        return x + self.pe[:tlen].unsqueeze(0)


# ---------------------------------------------------------------------------
# SDM：序列建模组件
# ---------------------------------------------------------------------------

class QueryAttentionPooling(nn.Module):
    """query 引导的序列 attention 池化（SDM 的 AttentionSequencePoolingLayer）。

    score = MLP([q, k, q-k, q*k]) -> masked softmax -> 加权和。
    与 DIN 的 attention_pooling 区别：这里用可学习的打分 MLP 输出
    logits 再做 softmax（DIN 用 sigmoid 打分直接加权）。
    """

    def __init__(self, embedding_dim: int,
                 hidden_units: List[int] = (64, 32),
                 activation: str = "tanh", dropout: float = 0.0):
        super().__init__()
        layers, in_dim = [], embedding_dim * 4
        for u in hidden_units:
            layers.append(nn.Linear(in_dim, u))
            layers.append(get_activation(activation))
            if dropout and dropout > 0:
                layers.append(nn.Dropout(dropout))
            in_dim = u
        layers.append(nn.Linear(in_dim, 1))
        self.scorer = nn.Sequential(*layers)

    def forward(self, query: torch.Tensor, keys: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """query: (B, D)；keys: (B, T, D)；mask: (B, T)，1=有效。

        返回 (B, D)。
        """
        q = query.unsqueeze(1).expand_as(keys)
        scores = self.scorer(torch.cat([q, keys, q - keys, q * keys],
                                       dim=-1))  # (B, T, 1)
        if mask is not None:
            scores = scores.masked_fill(mask.unsqueeze(-1) < 0.5, -1e9)
        weights = torch.softmax(scores, dim=1)
        return (weights * keys).sum(dim=1)


class UserAttention(nn.Module):
    """SDM 的 UserAttention：用户向量引导的序列聚合 + 残差。

    out = Dense_act(query + att_out)，对齐原实现 use_res=True 语义。
    """

    def __init__(self, units: int, activation: str = "swish",
                 dropout: float = 0.0):
        super().__init__()
        self.pooling = QueryAttentionPooling(units, activation=activation,
                                             dropout=dropout)
        self.dense = nn.Linear(units, units)
        self.act = get_activation(activation)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, query: torch.Tensor, keys: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """query: (B, D)；keys: (B, T, D)。返回 (B, D)。"""
        att = self.dropout(self.pooling(query, keys, mask))
        return self.act(self.dense(query + att))


class SelfMultiHeadAttention(nn.Module):
    """因果多头自注意力 + 残差 + LayerNorm（SDM 短期序列建模）。

    移植原 tl/deepmatch/layers/interaction.py SelfMultiHeadAttention
    （future_binding=True：位置 t 只能看到 <=t；use_layer_norm=True）。
    """

    def __init__(self, units: int, head_num: int = 4, dropout: float = 0.0):
        super().__init__()
        if units % head_num != 0:
            raise ValueError(f"units({units}) 必须能被 head_num({head_num}) 整除")
        self.mha = nn.MultiheadAttention(units, head_num, dropout=dropout,
                                         batch_first=True)
        self.norm = nn.LayerNorm(units)
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor,
                mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x: (B, T, D)；mask: (B, T)，1=有效。返回 (B, T, D)。"""
        tlen = x.shape[1]
        causal = torch.triu(torch.ones(tlen, tlen, dtype=torch.bool,
                                       device=x.device), diagonal=1)
        key_pad = (mask < 0.5) if mask is not None else None
        att, _ = self.mha(x, x, x, attn_mask=causal,
                          key_padding_mask=key_pad, need_weights=False)
        return self.norm(x + self.dropout(att))


class DynamicMultiRNN(nn.Module):
    """多层 GRU + 残差（SDM 的 DynamicMultiRNN）。

    逐层 pack_padded 处理变长序列；后 num_residual_layers 层做残差连接；
    层间 dropout。返回最后一层的全序列输出 (B, T, units)。
    """

    def __init__(self, num_units: int, num_layers: int = 2,
                 num_residual_layers: int = 1, dropout: float = 0.0):
        super().__init__()
        self.num_units = num_units
        self.num_layers = num_layers
        self.num_residual_layers = num_residual_layers
        self.grus = nn.ModuleList(
            [nn.GRU(num_units, num_units, batch_first=True)
             for _ in range(num_layers)])
        self.dropouts = nn.ModuleList(
            [nn.Dropout(dropout) if dropout > 0 else nn.Identity()
             for _ in range(num_layers)])

    def forward(self, x: torch.Tensor, seq_len: torch.Tensor) -> torch.Tensor:
        """x: (B, T, D_in)（D_in 应等于 num_units，SDM 侧先经 Dense 对齐）；
        seq_len: (B,) 有效长度。返回 (B, T, num_units)。"""
        lengths = seq_len.clamp(min=1).cpu()
        for i, (gru, do) in enumerate(zip(self.grus, self.dropouts)):
            packed = nn.utils.rnn.pack_padded_sequence(
                x, lengths, batch_first=True, enforce_sorted=False)
            out, _ = gru(packed)
            out, _ = nn.utils.rnn.pad_packed_sequence(out, batch_first=True,
                                                      total_length=x.shape[1])
            out = do(out)
            if i >= self.num_layers - self.num_residual_layers:
                out = out + x  # 残差
            x = out
        return x


class AuxiliaryNet(nn.Module):
    """DIEN 的辅助兴趣抽取监督网络。

    移植原 tl/deepcxr/models/sequence/dien.py auxiliary_loss 的打分网络语义：
        click_input  = concat(h_t, e_{t+1}^{pos})  -> MLP[100, 50, 1](sigmoid)
        noclick_input = concat(h_t, e_{t+1}^{neg}) -> 同一网络
    其中 h_t 是兴趣抽取 GRU 在 t 时刻的隐状态，e_{t+1} 是 t+1 时刻
    正样本（点击）/负样本（负采样）item 的 embedding。
    """

    def __init__(self, hidden_dim: int, embedding_dim: int,
                 hidden_units=(100, 50)):
        super().__init__()
        from .core import DNN
        self.net = DNN(list(hidden_units) + [1], activation="sigmoid",
                       output_activation="sigmoid",
                       input_dim=hidden_dim + embedding_dim)

    def forward(self, h_states: torch.Tensor,
                item_emb: torch.Tensor) -> torch.Tensor:
        """h_states: (B, T, H)；item_emb: (B, T, D)；返回 (B, T) 匹配概率。"""
        return self.net(torch.cat([h_states, item_emb], dim=-1)).squeeze(-1)
