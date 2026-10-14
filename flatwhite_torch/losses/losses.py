# -*- coding: utf-8 -*-
"""损失函数（torch 版）。

移植原 flatwhite modular/loss/v2/loss_util.py 的常用损失语义：
    - binary_ce_with_logits：二分类 logloss（CTR 主损失）
    - focal_loss：Focal Loss（难易样本不均衡）
    - bound_bce：带上下界截断的 BCE（原 BoundBCE，防过拟合极端值）
    - mse_loss / huber_loss：回归任务
    - inbatch_softmax_loss：DSSM batch 内 softmax（InfoNCE）
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def binary_ce_with_logits(logit: torch.Tensor,
                          label: torch.Tensor) -> torch.Tensor:
    """二分类交叉熵（输入为 logit）。"""
    return F.binary_cross_entropy_with_logits(
        logit.view(-1), label.view(-1).float())


def focal_loss(logit: torch.Tensor, label: torch.Tensor,
               gamma: float = 2.0, alpha: float = 0.25,
               eps: float = 1e-7) -> torch.Tensor:
    """Focal Loss（对齐原 flatwhite focal_loss_p 语义）。"""
    prob = torch.sigmoid(logit.view(-1)).clamp(eps, 1 - eps)
    label = label.view(-1).float()
    ce = -(label * torch.log(prob) + (1 - label) * torch.log(1 - prob))
    p_t = label * prob + (1 - label) * (1 - prob)
    alpha_t = label * alpha + (1 - label) * (1 - alpha)
    return (alpha_t * (1 - p_t).pow(gamma) * ce).mean()


def bound_bce(logit: torch.Tensor, label: torch.Tensor,
              pos_bound: float = 0.97, neg_bound: float = 0.03,
              eps: float = 1e-7) -> torch.Tensor:
    """带截断的 BCE（对齐原 BoundBCE）：预测概率钳制在 [neg_bound, pos_bound]。

    防止模型对极端样本输出 0/1 导致梯度爆炸，常用于 uplift/因果场景。
    """
    prob = torch.sigmoid(logit.view(-1)).clamp(neg_bound, pos_bound)
    prob = prob.clamp(eps, 1 - eps)
    label = label.view(-1).float()
    return -(label * torch.log(prob)
             + (1 - label) * torch.log(1 - prob)).mean()


def mse_loss(pred: torch.Tensor, label: torch.Tensor) -> torch.Tensor:
    """回归 MSE。"""
    return F.mse_loss(pred.view(-1), label.view(-1).float())


def huber_loss(pred: torch.Tensor, label: torch.Tensor,
               delta: float = 1.0) -> torch.Tensor:
    """Huber 回归损失。"""
    return F.huber_loss(pred.view(-1), label.view(-1).float(), delta=delta)


def inbatch_softmax_loss(user_vec: torch.Tensor, item_vec: torch.Tensor,
                         temperature: float = 0.05) -> torch.Tensor:
    """batch 内 softmax 损失（InfoNCE）。

    对齐原 DSSM loss_type="softmax" 的 InBatchSoftmaxLayer 语义：
    同 batch 内每个 user 的正样本是同行的 item，其余 item 为负样本。
    要求 user_vec / item_vec 已做 L2 归一化。
    """
    logits = (user_vec @ item_vec.t()) / temperature  # (B, B)
    labels = torch.arange(logits.shape[0], device=logits.device)
    return F.cross_entropy(logits, labels)
