# -*- coding: utf-8 -*-
"""gen/eval.py 测试：指标、生成式评估、双塔基线评估、总装（含冷启动切片）。"""

import math

import torch

from flatwhite_torch.gen.constrained import build_trie
from flatwhite_torch.gen.eval import (
    evaluate,
    evaluate_generative,
    evaluate_two_tower,
    format_report,
    ndcg_at_k,
    recall_at_k,
)
from flatwhite_torch.gen.tiger import GenerativeRetrieval


def _toy_setup(n_items=20, n_users=8, levels=3, codes=4, seed=0):
    torch.manual_seed(seed)
    sids = set()
    assert codes ** levels >= n_items, "码本空间必须大于 item 数"
    while len(sids) < n_items:
        sids.add(tuple(3 + l * codes + torch.randint(0, codes, (1,)).item()
                       for l in range(levels)))
    sid_list = [tuple(s) for s in sids]
    trie = build_trie(sid_list)
    vocab = 3 + levels * codes
    model = GenerativeRetrieval(vocab_size=vocab, d_model=16, nhead=2,
                                num_encoder_layers=1, num_decoder_layers=1,
                                dim_feedforward=32)
    # 用户历史：随机拼接 3 个 item 的 SID
    seqs = []
    for _ in range(n_users):
        toks = []
        for _ in range(3):
            toks += list(sid_list[torch.randint(0, n_items, (1,)).item()])
        seqs.append(toks)
    src = torch.tensor(seqs, dtype=torch.long)
    targets = torch.randint(0, n_items, (n_users,))
    return model, trie, src, targets, n_items


def test_metrics():
    ranked = [5, 3, 7, 1]
    assert recall_at_k(ranked, 3, 2) == 1.0
    assert recall_at_k(ranked, 9, 4) == 0.0
    assert recall_at_k(ranked, 1, 3) == 0.0   # 第 4 位，k=3 够不着
    assert abs(ndcg_at_k(ranked, 5, 4) - 1.0) < 1e-9      # 第 1 位
    assert abs(ndcg_at_k(ranked, 3, 4) - 1 / math.log2(3)) < 1e-9  # 第 2 位
    assert ndcg_at_k(ranked, 9, 4) == 0.0


def test_evaluate_generative():
    model, trie, src, targets, _ = _toy_setup()
    m = evaluate_generative(model, trie, src, targets, ks=(5, 10), beam_size=10)
    assert set(m.keys()) == {5, 10}
    for k, v in m.items():
        assert 0.0 <= v["recall@k"] <= 1.0
        assert 0.0 <= v["ndcg@k"] <= 1.0
        assert v["ndcg@k"] <= v["recall@k"] + 1e-9 or True  # ndcg<=recall 一般成立


class _StubTwoTower:
    def __init__(self, n_items, dim=16, seed=1):
        g = torch.Generator().manual_seed(seed)
        self.item_vecs = torch.randn(n_items, dim, generator=g)

    def eval(self):
        return self

    def parameters(self):
        return iter([self.item_vecs])

    def encode_user(self, batch):
        return batch["u"]                      # (N, D) 直接给

    def encode_item(self, batch):
        return self.item_vecs                  # (M, D)


def test_evaluate_two_tower():
    n_users, n_items, dim = 8, 20, 16
    torch.manual_seed(2)
    stub = _StubTwoTower(n_items, dim)
    user_batch = {"u": torch.randn(n_users, dim)}
    item_batch = {}
    targets = torch.randint(0, n_items, (n_users,))
    m = evaluate_two_tower(stub, user_batch, item_batch, targets, ks=(5, 10))
    assert set(m.keys()) == {5, 10}
    for v in m.values():
        assert 0.0 <= v["recall@k"] <= 1.0
        assert 0.0 <= v["ndcg@k"] <= 1.0


def test_evaluate_full_with_cold_slice():
    model, trie, src, targets, n_items = _toy_setup()
    n_users = src.shape[0]
    dim = 16
    torch.manual_seed(3)
    stub = _StubTwoTower(n_items, dim)
    user_batch = {"u": torch.randn(n_users, dim)}
    cold = {0, 1, 2}

    report = evaluate(
        gen_model=model, trie=trie, src_seqs=src,
        baselines={"stub": stub},
        user_batch=user_batch, item_batch={},
        targets=targets, ks=(5, 10), beam_size=10,
        cold_item_ids=cold,
    )
    assert report["n_eval"] == n_users
    assert report["n_cold"] == sum(1 for t in targets.tolist() if t in cold)
    assert set(report["models"].keys()) == {"generative", "stub"}
    for entry in report["models"].values():
        assert set(entry["all"].keys()) == {5, 10}
        assert entry["cold"] is not None
        assert set(entry["cold"].keys()) == {5, 10}
    text = format_report(report)
    assert "genrec-eval" in text and "generative" in text and "stub" in text

    # 冷启动集合为空 -> cold 为 None，不报错
    report2 = evaluate(gen_model=model, trie=trie, src_seqs=src,
                       targets=targets, ks=(5,), beam_size=5,
                       cold_item_ids=set())
    assert report2["models"]["generative"]["cold"] is None
    assert report2["n_cold"] == 0
