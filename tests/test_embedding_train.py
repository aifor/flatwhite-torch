# -*- coding: utf-8 -*-
"""embedding 训练链路测试：BiEncoder / InfoNCE / Matryoshka / Miner / 评估。

全部离线：tiny 随机 BERT（不下载权重）+ FakeEncoder（词袋向量，
保证 hard negative 排序确定性）。
"""

import math

import pytest
import torch
import torch.nn.functional as F

from flatwhite_torch.embedding.bi_encoder import (
    BiEncoderModel, DualEncoderAdapter, MatryoshkaHead, require_hf)
from flatwhite_torch.embedding.contrastive import (
    ContrastiveTrainer, HardNegativeMiner, InfoNCELoss, eval_retrieval,
    matryoshka_loss)

require_hf()
from transformers import BertConfig, BertModel


def _tiny_bert():
    cfg = BertConfig(hidden_size=32, num_hidden_layers=2,
                     num_attention_heads=4, intermediate_size=64,
                     vocab_size=64, max_position_embeddings=64)
    return BertModel(cfg)


class _BatchTok:
    """测试用 batch tokenizer：词级 id，按最长 padding。"""

    def __init__(self):
        self._t2i = {"[PAD]": 0}
        self.pad_token_id = 0

    def _id(self, w):
        return self._t2i.setdefault(w, len(self._t2i))

    def __call__(self, texts, padding=True, truncation=True,
                 max_length=32, return_tensors="pt"):
        seqs = [[self._id(w) for w in t.split()][:max_length]
                for t in texts]
        mx = max(len(s) for s in seqs)
        ids = [s + [0] * (mx - len(s)) for s in seqs]
        mask = [[1] * len(s) + [0] * (mx - len(s)) for s in seqs]
        return {"input_ids": torch.tensor(ids),
                "attention_mask": torch.tensor(mask)}


def _make_enc(pooling="mean", proj=None):
    return BiEncoderModel.from_hf_model(
        _tiny_bert(), _BatchTok(), pooling=pooling,
        projection_dim=proj)


def test_pooling_shapes_and_norm():
    for pooling in ("mean", "cls", "last_token"):
        m = _make_enc(pooling)
        out = m.encode(["hello world", "foo bar baz"], convert_to_numpy=False)
        assert out.shape == (2, 32)
        assert torch.isfinite(out).all()
        # L2 归一化
        assert torch.allclose(out.norm(dim=-1),
                              torch.ones(2), atol=1e-5)


def test_mean_pooling_correctness():
    # 用恒等 backbone 验证 mean pooling 数学正确性
    class IdBackbone(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = type("C", (), {"hidden_size": 4})()

        def forward(self, input_ids, attention_mask):
            b, t = input_ids.shape
            h = torch.zeros(b, t, 4)
            h[:, :, 0] = input_ids.float()
            ns = type("NS", (), {"last_hidden_state": h})()
            return ns
    m = BiEncoderModel.from_hf_model(
        IdBackbone(), _BatchTok(), pooling="mean", normalize=False)
    m.backbone  # 占位
    ids = torch.tensor([[1, 2, 0], [3, 0, 0]])
    mask = torch.tensor([[1, 1, 0], [1, 0, 0]])
    out = m(ids, mask)
    assert out[0, 0].item() == pytest.approx(1.5)  # (1+2)/2
    assert out[1, 0].item() == pytest.approx(3.0)


def test_infonce_hand_computed():
    # 构造：q==p 为 one-hot 前 4 维，batch 内互为负例（正交）
    torch.manual_seed(0)
    B, D, tau = 4, 8, 0.5
    raw = torch.zeros(B, D)
    raw[torch.arange(B), torch.arange(B)] = 1.0
    base = F.normalize(raw, dim=-1).detach().requires_grad_()
    q = base
    p = F.normalize(base, dim=-1)
    loss = InfoNCELoss(temperature=tau)(q, p)
    # 手算：logit_pos=1/τ, (B-1) 个 logit_neg=0
    expect = math.log(1 + (B - 1) * math.exp(-1.0 / tau))
    assert loss.item() == pytest.approx(expect, rel=1e-5)
    loss.backward()  # 梯度流通


def test_infonce_temperature_effect():
    # 负例略胜正例（sim 0.9 vs 0.89）：τ 越小越 sharp，loss 越大
    q = F.normalize(torch.tensor([[1.0, 0.0]]), dim=-1)
    p = F.normalize(torch.tensor([[0.89, math.sqrt(1 - 0.89 ** 2)]]), dim=-1)
    neg = F.normalize(torch.tensor([[[0.9, math.sqrt(1 - 0.9 ** 2)]]]),
                      dim=-1)
    l_small = InfoNCELoss(temperature=0.01)(q, p, neg).item()
    l_big = InfoNCELoss(temperature=1.0)(q, p, neg).item()
    assert l_small > l_big > 0


def test_infonce_explicit_negatives_shape():
    torch.manual_seed(1)
    q = F.normalize(torch.randn(4, 16), dim=-1)
    p = F.normalize(torch.randn(4, 16), dim=-1)
    n = F.normalize(torch.randn(4, 3, 16), dim=-1)
    loss = InfoNCELoss(temperature=0.05)(q, p, n)
    assert torch.isfinite(loss) and loss.item() > 0


def test_matryoshka_shapes_and_grad():
    m = _make_enc(proj=None)
    head = MatryoshkaHead([8, 16, 32])
    emb = m.encode(["a b", "c d e"], convert_to_numpy=False)
    # 让 emb 需要梯度：走 forward 而非 no_grad 的 encode
    ids = torch.tensor([[1, 2], [3, 4]])
    mask = torch.ones(2, 2, dtype=torch.long)
    out = m(ids, mask)
    d = head(out)
    assert set(d.keys()) == {8, 16, 32}
    for dim, t in d.items():
        assert t.shape == (2, dim)
        assert torch.allclose(t.norm(dim=-1), torch.ones(2), atol=1e-5)
    # matryoshka loss 梯度回流到 backbone
    qd = {k: v for k, v in d.items()}
    loss = matryoshka_loss(InfoNCELoss(0.05), qd, qd)
    m.zero_grad()
    loss.backward()
    grads = [p.grad for p in m.parameters() if p.grad is not None]
    assert len(grads) > 0


def test_matryoshka_truncate():
    e = F.normalize(torch.randn(2, 64), dim=-1)
    t = MatryoshkaHead.truncate(e, 16)
    assert t.shape == (2, 16)
    assert torch.allclose(t, F.normalize(e[:, :16], dim=-1), atol=1e-6)


class _FakeEncoder:
    """词袋向量 encoder：词重叠度决定相似度（miner 测试确定性）。"""

    def __init__(self):
        self.vocab = {}

    def _vec(self, text):
        import numpy as np
        v = np.zeros(16)
        for w in text.split():
            i = self.vocab.setdefault(w, len(self.vocab) % 16)
            v[i] += 1
        n = np.linalg.norm(v)
        return v / max(n, 1e-12)

    def encode(self, texts, batch_size=32, convert_to_numpy=True,
               device=None):
        import numpy as np
        arr = np.stack([self._vec(t) for t in texts]).astype("float32")
        if convert_to_numpy:
            return arr
        return torch.from_numpy(arr)


def test_hard_negative_miner():
    enc = _FakeEncoder()
    miner = HardNegativeMiner(enc)
    queries = ["a b c"]
    corpus = ["a b c d",      # 0: positive
              "a b x",        # 1: hard negative（共享 2 词）
              "z z z"]        # 2: easy negative
    negs = miner.mine(queries, corpus, positive_idx=[0],
                      top_k=2, num_neg=1, seed=0)
    assert negs[0] == [1], f"应挖出难负例下标 1，got {negs}"
    # 难负例的 loss 大于随机 easy 负例
    import numpy as np
    q = torch.from_numpy(enc.encode(queries, convert_to_numpy=True))
    p = torch.from_numpy(enc.encode(["a b c d"], convert_to_numpy=True))
    n_hard = torch.from_numpy(
        enc.encode(["a b x"], convert_to_numpy=True)).unsqueeze(0)
    n_easy = torch.from_numpy(
        enc.encode(["z z z"], convert_to_numpy=True)).unsqueeze(0)
    fn = InfoNCELoss(temperature=0.05)
    assert fn(q, p, n_hard).item() > fn(q, p, n_easy).item()


def test_eval_retrieval_hand_computed():
    # sims: q0 -> [0.9, 0.5, 0.8]; gt=[0, 2]
    q = torch.tensor([[1.0, 0.0, 0.0]])
    items = torch.tensor([[0.9, 0.0, 0.0],
                          [0.5, 0.0, 0.0],
                          [0.8, 0.0, 0.0]])
    m = eval_retrieval(q, items, [[0, 2]], ks=(1, 2))
    assert m["recall@1"] == pytest.approx(0.5)   # top1 命中 1/2
    assert m["recall@2"] == pytest.approx(1.0)   # top2 全中
    assert m["ndcg@2"] == pytest.approx(1.0)    # 排序即理想排序
    # ndcg@1: DCG=1/log2(2)=1, IDCG=1 -> 1.0
    assert m["ndcg@1"] == pytest.approx(1.0)


def test_contrastive_trainer_smoke():
    torch.manual_seed(2)
    m = _make_enc()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    trainer = ContrastiveTrainer(
        m, InfoNCELoss(temperature=0.05), opt, grad_accum_steps=2)

    def gen():
        # 向量必须经模型前向产生，梯度才能回流
        for _ in range(4):
            ids = torch.randint(1, 64, (8, 6))
            mask = torch.ones(8, 6, dtype=torch.long)
            q = m(ids, mask)
            p = m(ids, mask)
            yield {"query_emb": q, "pos_emb": p}
    metrics = trainer.fit(gen(), epochs=1)
    assert math.isfinite(metrics["loss"]) and metrics["loss"] > 0


def test_dual_encoder_adapter():
    m = _make_enc()
    ad = m.as_dual_encoder()
    assert isinstance(ad, DualEncoderAdapter)
    u = ad.encode_user(["hello world"])
    i = ad.encode_item(["hello world"])
    assert u.shape == (1, 32) and i.shape == (1, 32)
    # 同一文本、无 prefix 时 user/item 向量一致
    assert torch.allclose(u, i, atol=1e-6)
