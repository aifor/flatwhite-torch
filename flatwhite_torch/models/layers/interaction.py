# -*- coding: utf-8 -*-
"""特征交互算子。

移植原 flatwhite tl/deepcxr/layers/interaction.py 的核心语义，
去掉 TF 图模式写法，全部用显式维度（DDP 安全，不用 Lazy）：
    - FM：二阶因子分解机交叉项，输入 (B, F, D) -> 标量 logit (B, 1)
    - CrossNet：DCN 的交叉网络，支持 vector / matrix 两种参数化；
      原 TF 用 expand_dims + tensordot/einsum 实现，这里保留 3D 中间形态
      以便与原实现逐行对照
    - CIN：xDeepFM 的压缩交互网络，支持 split_half；
      原 TF 用 conv1d 实现，这里用 nn.Conv1d(kernel_size=1) 等价实现
"""

from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn

from .activation import get_activation


class FM(nn.Module):
    """二阶 FM 交叉项：0.5 * sum((sum_i v_i)^2 - sum_i v_i^2)。

    输入 (B, F, D)，输出 (B, 1)。不含 linear 项和 bias，
    与原实现一致。
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"FM 需要 3D 输入 (B, F, D)，实际: {tuple(x.shape)}")
        square_of_sum = x.sum(dim=1).pow(2)          # (B, D)
        sum_of_square = (x * x).sum(dim=1)           # (B, D)
        cross = 0.5 * (square_of_sum - sum_of_square)
        return cross.sum(dim=1, keepdim=True)        # (B, 1)


class CrossNet(nn.Module):
    """DCN 交叉网络。

    原 TF 实现（vector 参数化）：
        x_l = x_0 * (x_l @ w) + b + x_l
    matrix 参数化：
        x_l = x_0 * (W @ x_l + b) + x_l
    权重用 Xavier 正态初始化（对齐原 glorot_normal）。
    """

    def __init__(self, input_dim: int, layer_num: int = 2,
                 parameterization: str = "vector"):
        super().__init__()
        if parameterization not in ("vector", "matrix"):
            raise ValueError("parameterization 只能是 'vector' 或 'matrix'")
        self.layer_num = layer_num
        self.parameterization = parameterization
        if parameterization == "vector":
            shapes = [(input_dim, 1)] * layer_num
        else:
            shapes = [(input_dim, input_dim)] * layer_num
        self.kernels = nn.ParameterList(
            [nn.Parameter(torch.empty(*s)) for s in shapes])
        for k in self.kernels:
            nn.init.xavier_normal_(k)
        self.bias = nn.ParameterList(
            [nn.Parameter(torch.zeros(input_dim)) for _ in range(layer_num)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 2:
            raise ValueError(
                f"CrossNet 需要 2D 输入 (B, D)，实际: {tuple(x.shape)}")
        x_0 = x.unsqueeze(-1)                        # (B, D, 1)
        x_l = x_0
        for i in range(self.layer_num):
            if self.parameterization == "vector":
                # (B, D, 1) @ (D, 1) -> (B, D, 1)，再按列广播乘 x_0
                xl_w = torch.einsum("bdi,do->bio", x_l, self.kernels[i])
                x_l = x_0 * xl_w + self.bias[i].unsqueeze(-1) + x_l
            else:
                # (D, D) @ (B, D, 1) -> (B, D, 1)
                xl_w = torch.einsum("ij,bjk->bik", self.kernels[i], x_l)
                x_l = x_0 * (xl_w + self.bias[i].unsqueeze(-1)) + x_l
        return x_l.squeeze(-1)                       # (B, D)


class CIN(nn.Module):
    """xDeepFM 的压缩交互网络（Compressed Interaction Network）。

    移植原实现逻辑：每层做 x_0 与上一层隐状态的外积，
    经 1x1 卷积（原 tf.nn.conv1d）+ 激活；split_half=True 时每层
    一半 feature map 直连输出、一半进入下一层。

    输出维度：split_half 时为 sum(layer_size[:-1]) // 2 + layer_size[-1]，
    否则为 sum(layer_size)。见 output_dim 属性。
    """

    def __init__(self, field_size: int, layer_size: Tuple[int, ...] = (128, 128),
                 activation: str = "relu", split_half: bool = True):
        super().__init__()
        layer_size = list(layer_size)
        if len(layer_size) == 0:
            raise ValueError("layer_size 不能为空")
        self.layer_size = layer_size
        self.split_half = split_half

        self.field_nums = [field_size]
        self.convs = nn.ModuleList()
        for i, size in enumerate(layer_size):
            in_channels = self.field_nums[-1] * self.field_nums[0]
            conv = nn.Conv1d(in_channels, size, kernel_size=1)
            nn.init.xavier_uniform_(conv.weight)      # 对齐原 glorot_uniform
            nn.init.zeros_(conv.bias)
            self.convs.append(conv)
            if split_half:
                if i != len(layer_size) - 1 and size % 2 != 0:
                    raise ValueError(
                        "split_half=True 时除最后一层外 layer_size 必须为偶数")
                self.field_nums.append(size // 2)
            else:
                self.field_nums.append(size)
        self.activations = nn.ModuleList(
            [get_activation(activation) for _ in layer_size])

    @property
    def output_dim(self) -> int:
        if self.split_half:
            return sum(self.layer_size[:-1]) // 2 + self.layer_size[-1]
        return sum(self.layer_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, D)
        if x.dim() != 3:
            raise ValueError(f"CIN 需要 3D 输入 (B, F, D)，实际: {tuple(x.shape)}")
        x_0 = x
        hidden = x
        direct_list = []
        n_layers = len(self.layer_size)
        for i, (conv, act) in enumerate(zip(self.convs, self.activations)):
            # 外积：(B, F0, D) x (B, Fl, D) -> (B, F0*Fl, D)，做 1x1 卷积
            z = torch.einsum("bfd,bkd->bfkd", x_0, hidden)
            bsz, f0, fl, dim = z.shape
            z = z.reshape(bsz, f0 * fl, dim)      # (B, F0*Fl, D)
            out = act(conv(z))                   # (B, size, D)
            if self.split_half and i != n_layers - 1:
                half = out.shape[1] // 2
                hidden, direct = out[:, :half, :], out[:, half:, :]
            else:
                hidden, direct = out, out
            direct_list.append(direct)
        result = torch.cat(direct_list, dim=1)       # (B, F_total, D)
        return result.sum(dim=-1)                    # (B, F_total)


# ======================================================================
# 第二批模型用到的交互算子（移植原 tl/deepcxr/layers/interaction.py）
# ======================================================================


class BiInteractionPooling(nn.Module):
    """NFM 的 Bi-Interaction 池化：0.5 * ((sum_i v_i)^2 - sum_i v_i^2)。

    原实现输出 (B, 1, D)；torch 版直接 squeeze 为 (B, D)，
    语义一致。
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(
                f"BiInteractionPooling 需要 3D 输入 (B, F, D)，实际: {tuple(x.shape)}")
        square_of_sum = x.sum(dim=1).pow(2)     # (B, D)
        sum_of_square = (x * x).sum(dim=1)      # (B, D)
        return 0.5 * (square_of_sum - sum_of_square)   # (B, D)


class InteractingLayer(nn.Module):
    """AutoInt/DIFM 的多头自注意力交互层。

    移植原实现：Q/K/V 三个投影（truncated normal 初始化），
    head 切分 -> QK^T (+可选 scaling) -> softmax -> 加权 V，
    concat heads -> 可选残差投影 -> ReLU。

    输出 (B, F, att_embedding_size * head_num)。
    """

    def __init__(self, att_embedding_size: int = 8, head_num: int = 2,
                 use_res: bool = True, scaling: bool = False):
        super().__init__()
        if head_num <= 0:
            raise ValueError("head_num 必须 > 0")
        self.att_embedding_size = att_embedding_size
        self.head_num = head_num
        self.use_res = use_res
        self.scaling = scaling
        self._built = False

    def _build(self, embedding_size: int):
        out_dim = self.att_embedding_size * self.head_num
        # 对齐原 TruncatedNormal 初始化
        self.W_query = nn.Parameter(
            torch.empty(embedding_size, out_dim))
        self.W_key = nn.Parameter(
            torch.empty(embedding_size, out_dim))
        self.W_value = nn.Parameter(
            torch.empty(embedding_size, out_dim))
        for p in (self.W_query, self.W_key, self.W_value):
            nn.init.trunc_normal_(p, std=0.02)
        if self.use_res:
            self.W_res = nn.Parameter(
                torch.empty(embedding_size, out_dim))
            nn.init.trunc_normal_(self.W_res, std=0.02)
        self._built = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, D)
        if x.dim() != 3:
            raise ValueError(
                f"InteractingLayer 需要 3D 输入 (B, F, D)，实际: {tuple(x.shape)}")
        if not self._built:
            self._build(x.shape[-1])
        bsz, fnum, _ = x.shape
        d = self.att_embedding_size
        h = self.head_num
        q = (x @ self.W_query).view(bsz, fnum, h, d).transpose(1, 2)  # (B,h,F,d)
        k = (x @ self.W_key).view(bsz, fnum, h, d).transpose(1, 2)
        v = (x @ self.W_value).view(bsz, fnum, h, d).transpose(1, 2)
        scores = q @ k.transpose(-1, -2)          # (B, h, F, F)
        if self.scaling:
            scores = scores / (d ** 0.5)
        self.att_scores = torch.softmax(scores, dim=-1)  # 存一份供测试断言
        out = self.att_scores @ v                 # (B, h, F, d)
        out = out.transpose(1, 2).reshape(bsz, fnum, h * d)
        if self.use_res:
            out = out + x @ self.W_res
        return torch.relu(out)


class SENETLayer(nn.Module):
    """FiBiNET 的 SENet 特征重要性加权。

    移植原实现：按 field 对 embedding 做 mean pooling 得 (B, F)，
    两层全连接（relu + relu，reduction_ratio 降维）得权重 (B, F)，
    逐 field 加权回 embedding。
    """

    def __init__(self, field_size: int, reduction_ratio: int = 3):
        super().__init__()
        if field_size < 2:
            raise ValueError("SENETLayer 需要至少 2 个 field")
        self.field_size = field_size
        reduction_size = max(1, field_size // reduction_ratio)
        # 原 TF SENETLayer 只有 W_1/W_2 两个权重矩阵、无 bias，
        # 此处 bias=False 与原实现对齐。
        self.fc1 = nn.Linear(field_size, reduction_size, bias=False)
        self.fc2 = nn.Linear(reduction_size, field_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, D)
        if x.dim() != 3 or x.shape[1] != self.field_size:
            raise ValueError(
                f"SENETLayer 需要 (B, {self.field_size}, D)，实际: {tuple(x.shape)}")
        z = x.mean(dim=-1)                        # (B, F)
        a = torch.relu(self.fc2(torch.relu(self.fc1(z))))  # (B, F)
        return x * a.unsqueeze(-1)                # (B, F, D)


class BilinearInteraction(nn.Module):
    """FiBiNET 的双线性交互层。

    三种类型（与原实现一致）：
        - 'all'：所有 field 共用一个 W (D, D)
        - 'each'：前 F-1 个 field 各一个 W（第 i 个 field 的 W_i
          用于 pair (i, j), j > i）
        - 'interaction'：每个 pair 一个独立 W
    输入 (B, F, D)，输出 (B, P, D)，P = F*(F-1)/2。
    """

    def __init__(self, bilinear_type: str = "interaction", field_size: int = 0,
                 embedding_dim: int = 0):
        super().__init__()
        if bilinear_type not in ("all", "each", "interaction"):
            raise ValueError("bilinear_type 必须是 all/each/interaction")
        self.bilinear_type = bilinear_type
        self.field_size = field_size
        n_pairs = field_size * (field_size - 1) // 2
        if bilinear_type == "all":
            self.W = nn.Parameter(torch.empty(embedding_dim, embedding_dim))
            nn.init.xavier_normal_(self.W)      # 对齐原 glorot_normal
        elif bilinear_type == "each":
            self.W_list = nn.ParameterList(
                [nn.Parameter(torch.empty(embedding_dim, embedding_dim))
                 for _ in range(field_size - 1)])
            for p in self.W_list:
                nn.init.xavier_normal_(p)
        else:
            self.W_list = nn.ParameterList(
                [nn.Parameter(torch.empty(embedding_dim, embedding_dim))
                 for _ in range(n_pairs)])
            for p in self.W_list:
                nn.init.xavier_normal_(p)
        self._pair_idx = [(i, j) for i in range(field_size)
                          for j in range(i + 1, field_size)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, D)
        outs = []
        if self.bilinear_type == "all":
            v = x @ self.W                       # (B, F, D)
            for i, j in self._pair_idx:
                outs.append(v[:, i, :] * x[:, j, :])
        elif self.bilinear_type == "each":
            for k, (i, j) in enumerate(self._pair_idx):
                outs.append((x[:, i, :] @ self.W_list[i]) * x[:, j, :])
        else:
            for k, (i, j) in enumerate(self._pair_idx):
                outs.append((x[:, i, :] @ self.W_list[k]) * x[:, j, :])
        return torch.stack(outs, dim=1)          # (B, P, D)


class InnerProductLayer(nn.Module):
    """PNN 的内积层：pairwise 内积（原 reduce_sum=True 语义）。

    输入 (B, F, D)，输出 (B, P)，P = F*(F-1)/2。
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(
                f"InnerProductLayer 需要 3D 输入 (B, F, D)，实际: {tuple(x.shape)}")
        fnum = x.shape[1]
        outs = [(x[:, i, :] * x[:, j, :]).sum(dim=1, keepdim=True)
                for i in range(fnum) for j in range(i + 1, fnum)]
        return torch.cat(outs, dim=1)            # (B, P)


class OuterProductLayer(nn.Module):
    """PNN 的外积层。

    三种 kernel 类型（与原实现一致）：
        - 'mat'：每对一个 (D, D) 矩阵，p_i^T W_{ij} q_j
        - 'vec'：每对一个 (D,) 向量，加权逐元素积再求和
        - 'num'：每对一个标量，加权内积
    输入 (B, F, D)，输出 (B, P)。
    """

    def __init__(self, kernel_type: str = "mat", field_size: int = 0,
                 embedding_dim: int = 0):
        super().__init__()
        if kernel_type not in ("mat", "vec", "num"):
            raise ValueError("kernel_type 必须是 mat/vec/num")
        self.kernel_type = kernel_type
        n_pairs = field_size * (field_size - 1) // 2
        if kernel_type == "mat":
            shape = (n_pairs, embedding_dim, embedding_dim)
        elif kernel_type == "vec":
            shape = (n_pairs, embedding_dim)
        else:
            shape = (n_pairs, 1)
        self.kernel = nn.Parameter(torch.empty(*shape))
        nn.init.xavier_uniform_(self.kernel)   # 对齐原 glorot_uniform
        self._pair_idx = [(i, j) for i in range(field_size)
                          for j in range(i + 1, field_size)]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, D)
        outs = []
        for k, (i, j) in enumerate(self._pair_idx):
            p, q = x[:, i, :], x[:, j, :]      # (B, D)
            if self.kernel_type == "mat":
                outs.append((p @ self.kernel[k] * q).sum(dim=1,
                                                         keepdim=True))
            elif self.kernel_type == "vec":
                outs.append((p * q * self.kernel[k]).sum(dim=1,
                                                        keepdim=True))
            else:
                outs.append(((p * q).sum(dim=1, keepdim=True)
                             * self.kernel[k]))
        return torch.cat(outs, dim=1)            # (B, P)


class AFMLayer(nn.Module):
    """AFM 的注意力 FM 层。

    移植原实现：pairwise 逐元素积 (B, P, D) -> attention 网络
    (Linear(D,att)->relu->Linear(att,1)) -> softmax 归一化得分 ->
    加权求和 -> dropout -> 投影到标量。

    输入 (B, F, D)，输出 (B, 1)。不含 linear 项（模型侧另加）。
    """

    def __init__(self, attention_factor: int = 8, dropout: float = 0.0):
        super().__init__()
        self.attention_factor = attention_factor
        self._built = False
        self.dropout_rate = dropout

    def _build(self, embedding_dim: int):
        self.attention_W = nn.Linear(embedding_dim, self.attention_factor)
        self.projection_h = nn.Linear(self.attention_factor, 1, bias=False)
        self.projection_p = nn.Linear(embedding_dim, 1, bias=False)
        self.dropout = nn.Dropout(self.dropout_rate)
        self._built = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, F, D)
        if x.dim() != 3:
            raise ValueError(
                f"AFMLayer 需要 3D 输入 (B, F, D)，实际: {tuple(x.shape)}")
        if not self._built:
            self._build(x.shape[-1])
        fnum = x.shape[1]
        pairs = [x[:, i, :] * x[:, j, :]
                 for i in range(fnum) for j in range(i + 1, fnum)]
        bi = torch.stack(pairs, dim=1)                    # (B, P, D)
        att_temp = torch.relu(self.attention_W(bi))       # (B, P, att)
        self.att_scores = torch.softmax(
            self.projection_h(att_temp), dim=1)            # (B, P, 1)
        att_out = (self.att_scores * bi).sum(dim=1)       # (B, D)
        att_out = self.dropout(att_out)
        return self.projection_p(att_out)                 # (B, 1)
