# -*- coding: utf-8 -*-
"""Trie 约束解码：保证生成式召回的输出必为库内合法 item。

用法：
    trie = build_trie([ (12, 45, 7), (12, 45, 9), ... ])   # 全部合法 item 的 SID
    results = constrained_beam_search(step_fn, trie, beam_size=20, max_len=3, bos_id=1, device="cpu")
    # results: [(token_ids, logprob), ...]，token_ids 全为合法 SID

step_fn(prefix_batch: LongTensor (B, t)) -> log_probs (B, V)：模型单步前向。
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import torch


class TrieNode:
    __slots__ = ("children", "is_end", "item_idx")

    def __init__(self):
        self.children: Dict[int, "TrieNode"] = {}
        self.is_end: bool = False
        self.item_idx: Optional[int] = None  # 该 SID 对应的 item 序号（is_end 时）


def build_trie(sid_list: List[Tuple[int, ...]]) -> TrieNode:
    """全部合法 item 的 SID 建前缀树。sid_list[i] 是第 i 个 item 的 token tuple。"""
    root = TrieNode()
    for i, sid in enumerate(sid_list):
        node = root
        for tok in sid:
            node = node.children.setdefault(tok, TrieNode())
        node.is_end = True
        node.item_idx = i
    return root


def _walk(trie: TrieNode, prefix: List[int]) -> Optional[TrieNode]:
    node = trie
    for tok in prefix:
        node = node.children.get(tok)
        if node is None:
            return None
    return node


def allowed_tokens(trie: TrieNode, prefix: List[int]) -> Optional[List[int]]:
    """`prefix_allowed_tokens_fn` 语义：prefix 合法时返回下一步允许的 token，
    prefix 本身非法时返回 None。"""
    node = _walk(trie, prefix)
    if node is None:
        return None
    return list(node.children.keys())


def sid_to_item(trie: TrieNode, sid: List[int]) -> Optional[int]:
    node = _walk(trie, sid)
    if node is not None and node.is_end:
        return node.item_idx
    return None


def constrained_beam_search(
    step_fn: Callable[[torch.Tensor], torch.Tensor],
    trie: TrieNode,
    beam_size: int,
    max_len: int,
    bos_id: int,
    eos_id: Optional[int] = None,
    device: str = "cpu",
    length_penalty: float = 0.0,
) -> List[Tuple[List[int], float]]:
    """带 Trie 约束的 beam search。

    每步只允许延续合法前缀的 token；非法延续直接 -inf，保证输出必为合法 SID。
    返回 [(token_ids, score), ...] 按 score 降序，token_ids 不含 BOS。
    """
    # beams: (tokens, score, alive)
    beams: List[Tuple[List[int], float, bool]] = [([], 0.0, True)]

    for _ in range(max_len):
        # 展开所有 alive beam
        cands: List[Tuple[List[int], float]] = []
        alive_prefixes = [b[0] for b in beams if b[2]]
        if not alive_prefixes:
            break
        batch = []
        for prefix in alive_prefixes:
            batch.append([bos_id] + prefix)
        # pad 到等长
        ml = max(len(p) for p in batch)
        inp = torch.tensor(
            [p + [bos_id] * (ml - len(p)) for p in batch],
            dtype=torch.long, device=device)
        with torch.no_grad():
            logp = step_fn(inp)  # (B, V)
        for bi, prefix in enumerate(alive_prefixes):
            base_score = next(b[1] for b in beams if b[0] == prefix and b[2])
            allowed = allowed_tokens(trie, prefix)
            if not allowed:
                continue
            lp = logp[bi]
            for tok in allowed:
                cands.append((prefix + [tok], base_score + float(lp[tok])))
            # EOS 允许时：已落到合法 item 即可提前结束
            if eos_id is not None:
                node = _walk(trie, prefix)
                if node is not None and node.is_end:
                    cands.append((prefix, base_score + float(lp[eos_id])))
        if not cands:
            break
        # length penalty（可选）
        def _key(c):
            s = c[1]
            if length_penalty:
                s = s / (len(c[0]) ** length_penalty)
            return s
        cands.sort(key=_key, reverse=True)
        beams = [(t, s, len(t) < max_len) for t, s in cands[:beam_size]]

    out = [(toks, score) for toks, score, _ in beams]
    out.sort(key=lambda x: x[1], reverse=True)
    return out


def beam_to_items(trie: TrieNode,
                  beams: List[Tuple[List[int], float]],
                  top_n: int = 10) -> List[Tuple[int, float]]:
    """beam 结果映射回 item：只保留能完整走到 Trie 终点的（合法 item）。"""
    res = []
    for toks, score in beams:
        item = sid_to_item(trie, toks)
        if item is not None:
            res.append((item, score))
        if len(res) >= top_n:
            break
    return res
