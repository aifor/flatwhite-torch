# -*- coding: utf-8 -*-
"""System-1 决策专用特殊 token。

token 集合（与 RQ-VAE 的 <sid_*> 互不冲突）：
    [DECIDE]  决策序列起始标记
    [CHOICE]  choice 型问题的选项前缀
    [SCORE]   score 型问题的等级前缀
    [OPT]     多选项之间的分隔符
    [DMASK]   决策位 mask（EncoderDecisionModel 的打分位置；
              若 tokenizer 已有 [MASK]，优先复用 tokenizer.mask_token）

用法：
    ids = add_decision_tokens(tokenizer, hf_model)
"""

from __future__ import annotations

from typing import Dict, Optional

DECIDE_TOKEN = "[DECIDE]"
CHOICE_TOKEN = "[CHOICE]"
SCORE_TOKEN = "[SCORE]"
OPTION_SEP_TOKEN = "[OPT]"
DECISION_MASK_TOKEN = "[DMASK]"

ALL_DECISION_TOKENS = [
    DECIDE_TOKEN, CHOICE_TOKEN, SCORE_TOKEN,
    OPTION_SEP_TOKEN, DECISION_MASK_TOKEN,
]


def _token_id(tokenizer, tok: str) -> int:
    """取 token id：优先 convert_tokens_to_ids，兼容 SimpleTokenizer。"""
    c = getattr(tokenizer, "convert_tokens_to_ids", None)
    if c is not None:
        tid = c(tok)
        if tid is not None and tid >= 0:
            return tid
    d = getattr(tokenizer, "_tok2id", None)  # SimpleTokenizer 内部映射
    if d is not None and tok in d:
        return d[tok]
    raise ValueError(f"token {tok!r} 不在词表中")


def add_decision_tokens(tokenizer, model=None) -> Dict[str, int]:
    """把决策专用 token 加入词表，返回 {token: id}。

    - 已存在的 token 跳过（id 保持原值）；
    - model 给出时自动 resize_token_embeddings；新增行的向量初始化
      说明：直接复用 HF 默认行为（正态小值初始化），如需语义初始化
      （如用选项文本 embedding 均值），调用方自行覆盖新增行。
    - 新增 token 的 id 保证连续（一次性 add_special_tokens）。
    """
    before = len(tokenizer)
    n_added = tokenizer.add_special_tokens(
        {"additional_special_tokens": ALL_DECISION_TOKENS})
    ids = {}
    for tok in ALL_DECISION_TOKENS:
        tid = _token_id(tokenizer, tok)
        assert tid >= 0, f"token {tok} 加入词表失败"
        ids[tok] = tid
    if model is not None and n_added > 0:
        if hasattr(model, "resize_token_embeddings"):
            model.resize_token_embeddings(len(tokenizer))
        elif hasattr(model, "_hf_base"):  # SLMRecModel 兼容
            model._hf_base.resize_token_embeddings(len(tokenizer))
    # 连续性断言：新增部分必须是从 before 开始的连续段
    new_ids = sorted(t for t in ids.values() if t >= before)
    assert new_ids == list(range(before, before + len(new_ids))), \
        f"新增 token id 不连续: {new_ids}"
    return ids


def decision_mask_token_id(tokenizer) -> int:
    """决策位 mask 的 id：优先复用 tokenizer 自带的 [MASK]。"""
    mt = getattr(tokenizer, "mask_token", None)
    if mt:
        try:
            return _token_id(tokenizer, mt)
        except ValueError:
            pass
    return _token_id(tokenizer, DECISION_MASK_TOKEN)
