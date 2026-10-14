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
