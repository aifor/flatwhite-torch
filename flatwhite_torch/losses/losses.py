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
import torch.nn as nn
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


class MultiTaskLoss(nn.Module):
    """多任务加权损失。

    对齐原 flatwhite 多任务训练的 loss 求和语义，另支持
    Kendall et al. 的 uncertainty weighting（use_uncertainty=True，
    每个任务学一个 log 方差，自动平衡任务权重）。

    Args:
        task_names: 任务名列表。
        task_types: 每个任务 "binary" / "regression"（默认全 binary）。
        task_weights: 每个任务的权重（默认全 1.0）；use_uncertainty=True
            时忽略，改由可学习的 log_vars 决定。
        task_pred_keys: 任务名 -> outputs dict 中的 key（默认 f"{task}_logit"）。
        prob_tasks: 损失直接作用在概率上的任务（如 ESMM 的 ctcvr，
            其输出是两个 sigmoid 的乘积而非 logit，用 BCE 而非 with_logits）。
        use_uncertainty: 是否启用 uncertainty weighting。

    forward(outputs, labels) -> (total_loss, {task: loss})，
    其中 labels 为 {task_name: (B,) tensor}。
    """

    def __init__(self, task_names, task_types=None, task_weights=None,
                 task_pred_keys=None, prob_tasks=(), use_uncertainty=False):
        super().__init__()
        self.task_names = list(task_names)
        n = len(self.task_names)
        self.task_types = list(task_types) if task_types \
            else ["binary"] * n
        if len(self.task_types) != n:
            raise ValueError("task_types 长度必须与 task_names 一致")
        self.task_weights = [float(w) for w in task_weights] \
            if task_weights else [1.0] * n
        if len(self.task_weights) != n:
            raise ValueError("task_weights 长度必须与 task_names 一致")
        self.task_pred_keys = dict(task_pred_keys) if task_pred_keys \
            else {t: f"{t}_logit" for t in self.task_names}
        self.prob_tasks = set(prob_tasks)
        self.use_uncertainty = use_uncertainty
        if use_uncertainty:
            # 每个任务一个可学习的 log 方差
            self.log_vars = nn.Parameter(torch.zeros(n))

    def _task_loss(self, task: str, pred: torch.Tensor,
                   label: torch.Tensor) -> torch.Tensor:
        ttype = self.task_types[self.task_names.index(task)]
        label = label.view(-1).float()
        if ttype == "binary":
            if task in self.prob_tasks:
                p = pred.view(-1).clamp(1e-7, 1 - 1e-7)
                return F.binary_cross_entropy(p, label)
            return F.binary_cross_entropy_with_logits(pred.view(-1), label)
        return F.mse_loss(pred.view(-1), label)

    def forward(self, outputs: dict, labels: dict):
        per_task = {}
        for task in self.task_names:
            key = self.task_pred_keys.get(task, f"{task}_logit")
            if key not in outputs:
                raise KeyError(f"outputs 缺少任务 {task!r} 的 key {key!r}")
            if task not in labels:
                raise KeyError(f"labels 缺少任务 {task!r}")
            per_task[task] = self._task_loss(task, outputs[key],
                                             labels[task])
        if self.use_uncertainty:
            total = 0.0
            for i, task in enumerate(self.task_names):
                # L = sum(exp(-s_i) * L_i + s_i)，s_i 为 log 方差
                total = total + (torch.exp(-self.log_vars[i])
                                 * per_task[task] + self.log_vars[i])
        else:
            total = sum(w * per_task[t] for w, t in
                        zip(self.task_weights, self.task_names))
        return total, per_task


def dien_aux_loss(click_prop: torch.Tensor, noclick_prop: torch.Tensor,
                  mask: torch.Tensor, eps: float = 1e-7) -> torch.Tensor:
    """DIEN auxiliary loss（torch 版）。

    对齐原 tl/deepcxr/models/sequence/dien.py auxiliary_loss 语义：
    用 t 时刻的兴趣隐状态 h_t 预测 t+1 时刻正样本（点击）/负样本
    （负采样）的匹配概率，监督兴趣抽取 GRU 学到有效的兴趣表示。

    Args:
        click_prop: (B, T) 正样本匹配概率；noclick_prop: (B, T) 负样本匹配概率
        mask: (B, T) float，有效位置为 1

    与原实现的一点差异：原实现对 (B*T) 全量取均值（含 mask 掉的 0），
    这里按有效位置数归一化，数值差一个常数倍数，不影响优化方向。
    """
    click = -torch.log(click_prop.clamp(eps, 1 - eps)) * mask
    noclick = -torch.log((1 - noclick_prop).clamp(eps, 1 - eps)) * mask
    denom = mask.sum().clamp(min=1.0)
    return (click + noclick).sum() / denom


def bce_with_aux(logit: torch.Tensor, label: torch.Tensor,
                 aux_loss: torch.Tensor | None = None,
                 aux_loss_weight: float = 1.0) -> torch.Tensor:
    """BCE 主损失 + DIEN auxiliary loss（可开关）。

    模型 forward 在 out["aux_loss"] 里给出 auxiliary loss（启用时），
    train 循环把它透传进来；aux_loss_weight=0 或 aux_loss=None 时
    退化为普通 binary_ce_with_logits。
    """
    loss = binary_ce_with_logits(logit, label)
    if aux_loss is not None and float(aux_loss_weight) > 0:
        loss = loss + float(aux_loss_weight) * aux_loss
    return loss
