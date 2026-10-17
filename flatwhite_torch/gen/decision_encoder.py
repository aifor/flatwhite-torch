# -*- coding: utf-8 -*-
"""laya 风格的非自回归决策模型：双向 encoder + [MASK] 打分头。

架构（对标 convaiinnovations/laya 的公开思想，代码自己实现）：
    输入：state 文本 + 选项文本拼成一条序列，末尾放 [MASK]；
    双向 encoder（HF AutoModel，如 ModernBERT）一次前向；
    取 [MASK] 位置的 hidden → 线性头 → 该选项的分数。
    全部选项拼成一个 batch，单次前向完成所有打分（天然 batch 化），
    与 DecisionModel（causal LM 逐个选项打分）形成互补。

问答契约与 decision.DecisionModel.decide 完全一致：
    choice / noul / score，返回选中项 + 概率分布。

训练（RLCD 思想，docstring 写清公式）：
    laya 用"对严格真值评分规则（strictly proper scoring rules）的强化学习"
    训练决策头。严格真值评分规则 S(p, y) 的定义性质是：当且仅当
    报告分布 p 等于真实分布时期望得分最大——直接优化它天然 incentivize
    概率校准。本模块实现：
      - rlcd_loss(rule="log")：S = log p_y（对数规则），choice 下等价于 CE，
        但按 RLCD 的"规则"视角组织，支持 rule="brier"（Brier 分数）；
      - TemperatureScaler：温度缩放后处理（laya 微调流程含 calibrate
        temperatures）；
      - expected_calibration_error：ECE 指标。

loss 补齐（两种模型通用）：
    - noul_loss：BCE（P(yes) 二分类）
    - score_loss：MSE(期望等级, 真值) + 可选 KL(等级分布 || 真值 one-hot)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------- 严格真值评分规则（RLCD 核心） ----------------

def rlcd_loss(scores: torch.Tensor, target_idx: torch.Tensor,
              rule: str = "log") -> torch.Tensor:
    """RLCD 决策 loss：直接优化严格真值评分规则。

    scores: (B, n_opt) 各选项分数；target_idx: (B,) 正确选项下标。
    - rule="log"：S(p,y) = log p_y，对数规则（严格真值）；
      choice 下数学等价于交叉熵，此处按 RLCD 的"评分规则"视角实现。
    - rule="brier"：S = -mean((softmax(scores) - onehot(y))^2)，Brier 分数
      也是严格真值规则，对误校准更温和。

    laya 的卖点"概率校准"正来自这里：优化严格真值规则时，
    模型只有报告真实信念才能拿满分，虚报置信度会被扣分。
    """
    if rule == "log":
        return F.cross_entropy(scores, target_idx)
    elif rule == "brier":
        probs = F.softmax(scores, dim=-1)
        onehot = F.one_hot(target_idx, num_classes=scores.shape[-1]).float()
        return ((probs - onehot) ** 2).mean()
    raise ValueError(f"不支持的 scoring rule: {rule!r}，用 'log'/'brier'")


def noul_loss(p_yes: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """noul 训练 loss：P(yes) 的二元交叉熵。

    p_yes: (B,) 模型输出的 P(yes)；target: (B,) float（0/1）。
    """
    return F.binary_cross_entropy(p_yes.clamp(1e-6, 1 - 1e-6),
                                  target.float())


def score_loss(expected: torch.Tensor, target: torch.Tensor,
               probs: Optional[torch.Tensor] = None,
               levels: Optional[torch.Tensor] = None,
               kl_weight: float = 0.0) -> torch.Tensor:
    """score 训练 loss：MSE(期望等级, 真值) + 可选 KL 分布项。

    expected: (B,) 期望等级；target: (B,) 真值等级（float）；
    probs: (B, L) 等级分布（给定时才计 KL）；levels: (L,) 等级取值。
    KL 项把分布往真值 one-hot 拉，kl_weight=0 时退化为纯 MSE。
    """
    loss = F.mse_loss(expected, target.float())
    if kl_weight > 0 and probs is not None and levels is not None:
        tgt_idx = torch.bucketize(target.float(), levels.float()) \
            .clamp(max=len(levels) - 1)
        onehot = F.one_hot(tgt_idx, num_classes=len(levels)).float()
        kl = (onehot * (onehot.clamp_min(1e-9).log()
                        - probs.clamp_min(1e-9).log())).sum(-1).mean()
        loss = loss + kl_weight * kl
    return loss


# ---------------- 校准 ----------------

class TemperatureScaler(nn.Module):
    """温度缩放后处理（laya 微调流程的 calibrate temperatures）。

    学一个标量 temperature T>0：logits' = logits / T。
    在验证集上优化 NLL（严格真值），通常能显著降低 ECE。
    """

    def __init__(self, init_temp: float = 1.0):
        super().__init__()
        self.log_temp = nn.Parameter(torch.tensor(float(init_temp)).log())

    @property
    def temperature(self) -> float:
        return float(self.log_temp.exp().item())

    def forward(self, logits: torch.Tensor) -> torch.Tensor:
        return logits / self.log_temp.exp()

    def fit(self, logits: torch.Tensor, labels: torch.Tensor,
            steps: int = 200, lr: float = 0.05) -> float:
        """在验证集 logits 上拟合温度，返回拟合后的 temperature。"""
        opt = torch.optim.LBFGS([self.log_temp], lr=lr, max_iter=steps)

        def _closure():
            opt.zero_grad()
            loss = F.cross_entropy(self.forward(logits), labels)
            loss.backward()
            return loss

        opt.step(_closure)
        return self.temperature


def expected_calibration_error(probs: torch.Tensor, labels: torch.Tensor,
                               n_bins: int = 15) -> float:
    """ECE：把样本按置信度分桶，|桶准确率 - 桶平均置信度| 的样本加权和。

    probs: (N, C) 预测分布；labels: (N,) 真值下标。
    """
    conf, pred = probs.max(dim=-1)
    correct = (pred == labels).float()
    ece = 0.0
    edges = torch.linspace(0, 1, n_bins + 1, device=probs.device)
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        in_bin = (conf > lo) & (conf <= hi) if i > 0 else (conf <= hi)
        n_in = in_bin.sum().item()
        if n_in > 0:
            acc = correct[in_bin].mean().item()
            avg_conf = conf[in_bin].mean().item()
            ece += (n_in / len(labels)) * abs(acc - avg_conf)
    return ece


# ---------------- Encoder 决策模型 ----------------

class EncoderDecisionModel(nn.Module):
    """双向 encoder + [MASK] 打分头（laya 风格），单次前向做决策。

    用法：
        enc = AutoModel.from_pretrained("answerdotai/ModernBERT-base")
        tok = AutoTokenizer.from_pretrained("answerdotai/ModernBERT-base")
        m = EncoderDecisionModel(enc, tok)
        out = m.decide("用户说...", {"dept": {"type": "choice", "options": [...]}})

    输入格式："{state} {sep} {option_text} {mask}"，mask 位置 hidden → 打分。
    所有选项拼成一个 batch，一次 encoder 前向完成（天然 batch 化）。
    """

    def __init__(self, encoder, tokenizer, max_len: int = 512):
        super().__init__()
        self.encoder = encoder
        self.tokenizer = tokenizer
        self.max_len = max_len
        hidden = encoder.config.hidden_size
        self.head = nn.Linear(hidden, 1)  # mask 位 → 选项分数
        mt = getattr(tokenizer, "mask_token", None) or "[MASK]"
        self._mask_text = mt
        self._sep_text = getattr(tokenizer, "sep_token", None) or ""

    def _input_text(self, state: str, option_text: str) -> str:
        sep = f" {self._sep_text} " if self._sep_text else " "
        return f"{state}{sep}{option_text} {self._mask_text}"

    def _scores_batched(self, state: str,
                        options: List[Dict]) -> torch.Tensor:
        """全部选项一次前向打分（n_opt,)，可导（训练用）。"""
        texts = [self._input_text(state, o["text"]) for o in options]
        enc = self.tokenizer(texts, padding=True, truncation=True,
                             max_length=self.max_len, return_tensors="pt")
        dev = next(self.parameters()).device
        enc = {k: v.to(dev) for k, v in enc.items()}
        hidden = self.encoder(**enc).last_hidden_state  # (B, T, H)
        mask_id = self.tokenizer.mask_token_id
        is_mask = (enc["input_ids"] == mask_id)
        # mask 若被截断，退化为最后一个有效位置
        has_mask = is_mask.any(dim=1)
        pos = is_mask.float().argmax(dim=1)
        fallback = enc["attention_mask"].sum(dim=1) - 1
        pos = torch.where(has_mask, pos, fallback)
        h = hidden[torch.arange(len(texts), device=dev), pos]  # (B, H)
        return self.head(h).squeeze(-1)  # (n_opt,)

    @torch.no_grad()
    def decide(self, state: str,
               questions: Dict[str, Dict]) -> Dict[str, Dict]:
        """单步决策（与 DecisionModel.decide 同一问答契约，state 为文本）。"""
        self.eval()
        from .decision import (QTYPE_CHOICE, QTYPE_NOUL, QTYPE_SCORE)
        answers: Dict[str, Dict] = {}
        for name, q in questions.items():
            qt = q["type"]
            if qt == QTYPE_CHOICE:
                scores = self._scores_batched(state, q["options"])
                probs = F.softmax(scores, dim=0)
                best = int(torch.argmax(probs).item())
                answers[name] = {
                    "type": "choice",
                    "choice": q["options"][best]["id"],
                    "confidence": float(probs[best].item()),
                    "probabilities": {
                        o["id"]: float(p.item())
                        for o, p in zip(q["options"], probs)},
                }
            elif qt == QTYPE_NOUL:
                opts = [{"id": "yes", "text": q.get("yes_text", "是")},
                        {"id": "no", "text": q.get("no_text", "否")}]
                scores = self._scores_batched(state, opts)
                probs = F.softmax(scores, dim=0)
                p_yes = float(probs[0].item())
                answers[name] = {"type": "noul", "p_yes": p_yes,
                                 "p_no": 1.0 - p_yes}
            elif qt == QTYPE_SCORE:
                levels = q["levels"]
                opts = [{"id": str(lv), "text": t}
                        for lv, t in zip(levels, q["level_texts"])]
                scores = self._scores_batched(state, opts)
                probs = F.softmax(scores, dim=0)
                lv_t = torch.tensor(levels, dtype=probs.dtype)
                expected = float((probs * lv_t).sum().item())
                answers[name] = {
                    "type": "score", "expected": expected,
                    "probabilities": {str(lv): float(p.item())
                                      for lv, p in zip(levels, probs)},
                }
            else:
                raise ValueError(f"不支持的问题类型: {qt}")
        return answers

    def choice_loss(self, state: str, options: List[Dict],
                    answer_id: str, rule: str = "log") -> torch.Tensor:
        """choice 训练 loss（RLCD 视角，默认对数规则）。"""
        scores = self._scores_batched(state, options)
        target = next(i for i, o in enumerate(options)
                      if o["id"] == answer_id)
        return rlcd_loss(scores.unsqueeze(0),
                         torch.tensor([target], device=scores.device),
                         rule=rule)

    def trainable_params(self) -> Tuple[int, int]:
        total = sum(p.numel() for p in self.parameters())
        tr = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return tr, total
