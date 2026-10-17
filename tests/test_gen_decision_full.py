# -*- coding: utf-8 -*-
"""System-1 全面补齐测试：encoder 决策模型 / RLCD / 校准 / 数据 / token / serving / batch 化。

全部离线（tiny 随机模型 + fake tokenizer），transformers 缺失时整文件 skip。
"""

import pytest

torch = pytest.importorskip("torch")

_HF = False
try:
    import transformers  # noqa: F401
    import peft  # noqa: F401
    _HF = True
except Exception:
    pass

pytestmark = pytest.mark.skipif(not _HF, reason="需要 transformers+peft")


# ---------------- tiny fixture ----------------

class FakeBertTokenizer:
    """最小 HF 风格 tokenizer（word 级），供 EncoderDecisionModel 测试。"""

    def __init__(self, words):
        self.vocab = {"[PAD]": 0, "[UNK]": 1, "[CLS]": 2,
                      "[SEP]": 3, "[MASK]": 4}
        for w in words:
            if w not in self.vocab:
                self.vocab[w] = len(self.vocab)
        self.mask_token = "[MASK]"
        self.mask_token_id = 4
        self.pad_token = "[PAD]"
        self.pad_token_id = 0
        self.sep_token = "[SEP]"

    def _ids(self, text):
        return [self.vocab.get(w, 1) for w in text.split()]

    def __call__(self, texts, padding=True, truncation=True,
                 max_length=64, return_tensors="pt"):
        if isinstance(texts, str):
            texts = [texts]
        seqs = [self._ids(t)[:max_length] for t in texts]
        ml = max(len(s) for s in seqs)
        ids = [s + [0] * (ml - len(s)) for s in seqs]
        mask = [[1] * len(s) + [0] * (ml - len(s)) for s in seqs]
        return {"input_ids": torch.tensor(ids, dtype=torch.long),
                "attention_mask": torch.tensor(mask, dtype=torch.long)}

    def convert_tokens_to_ids(self, t):
        return self.vocab.get(t, -1)


def _tiny_encoder():
    from transformers import BertConfig, BertModel
    from flatwhite_torch.gen.decision_encoder import EncoderDecisionModel
    words = ["用户", "说", "退款", "账单", "技术", "故障", "是", "否",
             "低", "中", "高", "billing", "technical"]
    tok = FakeBertTokenizer(words)
    cfg = BertConfig(vocab_size=len(tok.vocab), hidden_size=32,
                     num_hidden_layers=2, num_attention_heads=2,
                     intermediate_size=64, max_position_embeddings=64)
    enc = BertModel(cfg)
    return EncoderDecisionModel(enc, tok, max_len=64), tok


def _tiny_causal():
    from transformers import LlamaConfig, LlamaForCausalLM
    from flatwhite_torch.gen.slm import SLMRecModel, SimpleTokenizer
    from flatwhite_torch.gen.decision import DecisionModel
    words = ["用户", "历史", "ABC", "DEF", "GHI"]
    tok = SimpleTokenizer(words)
    for t in ["用户 历史", "ABC", "DEF", "GHI"]:
        tok(t)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32,
                      num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, intermediate_size=64,
                      max_position_embeddings=64,
                      bos_token_id=1, eos_token_id=1, pad_token_id=0)
    base = LlamaForCausalLM(cfg)
    slm = SLMRecModel.from_hf_model(base, tok, lora_rank=2)
    return DecisionModel(slm), tok


# ---------------- 1. EncoderDecisionModel ----------------

def test_encoder_decide_three_types():
    m, tok = _tiny_encoder()
    state = "用户 说 退款"
    opts = [{"id": "a", "text": "billing"}, {"id": "b", "text": "technical"}]
    q = {
        "dept": {"type": "choice", "options": opts},
        "urg": {"type": "score", "levels": [0, 1, 2],
                "level_texts": ["低", "中", "高"]},
        "churn": {"type": "noul", "yes_text": "是", "no_text": "否"},
    }
    ans = m.decide(state, q)
    assert ans["dept"]["choice"] in ("a", "b")
    assert abs(sum(ans["dept"]["probabilities"].values()) - 1.0) < 1e-5
    assert 0.0 <= ans["urg"]["expected"] <= 2.0
    assert 0.0 <= ans["churn"]["p_yes"] <= 1.0
    assert abs(ans["churn"]["p_yes"] + ans["churn"]["p_no"] - 1.0) < 1e-5


def test_encoder_choice_loss_and_grad():
    m, tok = _tiny_encoder()
    opts = [{"id": "a", "text": "billing"}, {"id": "b", "text": "technical"}]
    loss = m.choice_loss("用户 说 退款", opts, "a")
    assert loss.item() > 0 and torch.isfinite(loss).item()
    loss.backward()
    assert m.head.weight.grad is not None
    # RLCD log 规则 == CE
    from flatwhite_torch.gen.decision_encoder import rlcd_loss
    scores = m._scores_batched("用户 说 退款", opts).unsqueeze(0)
    import torch.nn.functional as F
    ce = F.cross_entropy(scores, torch.tensor([0]))
    assert abs(rlcd_loss(scores, torch.tensor([0]), rule="log").item()
               - ce.item()) < 1e-6


def test_rlcd_brier_and_invalid_rule():
    from flatwhite_torch.gen.decision_encoder import rlcd_loss
    scores = torch.tensor([[2.0, 0.5, -1.0]])
    tgt = torch.tensor([0])
    b = rlcd_loss(scores, tgt, rule="brier")
    import torch.nn.functional as F
    probs = F.softmax(scores, dim=-1)
    expect = ((probs - torch.tensor([[1., 0., 0.]])) ** 2).mean()
    assert abs(b.item() - expect.item()) < 1e-6
    with pytest.raises(ValueError):
        rlcd_loss(scores, tgt, rule="nope")


# ---------------- 2. 校准 ----------------

def test_temperature_scaler_reduces_ece():
    from flatwhite_torch.gen.decision_encoder import (
        TemperatureScaler, expected_calibration_error)
    torch.manual_seed(0)
    n, c = 1000, 3
    labels = torch.randint(0, c, (n,))
    # 构造过自信数据：模型以 ~0.82 置信度预测，但只有 60% 正确
    pred = labels.clone()
    wrong = torch.rand(n) > 0.6
    pred[wrong] = (labels[wrong] + 1 + torch.randint(0, c - 1, (n,))[wrong]) % c
    logits = torch.zeros(n, c)
    logits[torch.arange(n), pred] = 2.2  # softmax 置信度 ≈ 0.82
    import torch.nn.functional as F
    ece_before = expected_calibration_error(F.softmax(logits, -1), labels)
    scaler = TemperatureScaler()
    t = scaler.fit(logits, labels, steps=50)
    assert t > 1.0  # 过度自信 → 温度 > 1 压平
    ece_after = expected_calibration_error(
        F.softmax(scaler(logits), -1), labels)
    assert ece_after < ece_before


def test_ece_perfect_is_zero():
    from flatwhite_torch.gen.decision_encoder import expected_calibration_error
    probs = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    labels = torch.tensor([0, 1, 0])
    assert expected_calibration_error(probs, labels) < 1e-6


# ---------------- 3. noul / score loss ----------------

def test_noul_and_score_loss():
    from flatwhite_torch.gen.decision_encoder import noul_loss, score_loss
    p = torch.tensor([0.7, 0.2], requires_grad=True)
    l = noul_loss(p, torch.tensor([1.0, 0.0]))
    import torch.nn.functional as F
    assert abs(l.item() - F.binary_cross_entropy(
        p.detach(), torch.tensor([1.0, 0.0])).item()) < 1e-6
    l.backward()
    assert p.grad is not None

    exp = torch.tensor([1.5, 0.5], requires_grad=True)
    tgt = torch.tensor([2.0, 0.0])
    ls = score_loss(exp, tgt)
    assert abs(ls.item() - F.mse_loss(exp.detach(), tgt).item()) < 1e-6
    # KL 项：分布往真值拉
    probs = torch.tensor([[0.2, 0.3, 0.5], [0.5, 0.3, 0.2]],
                         requires_grad=True)
    levels = torch.tensor([0, 1, 2])
    lk = score_loss(exp.detach(), tgt, probs=probs, levels=levels,
                    kl_weight=1.0)
    assert torch.isfinite(lk).item()
    lk.backward()
    assert probs.grad is not None


# ---------------- 4. 数据：校验 + 转换器 ----------------

def test_validate_sample_errors():
    from flatwhite_torch.gen.decision_data import validate_sample
    with pytest.raises(ValueError):
        validate_sample({"questions": []})  # 缺 state
    with pytest.raises(ValueError):
        validate_sample({"state": "x", "questions": [
            {"name": "q", "type": "nope", "options": []}]})  # 非法类型
    with pytest.raises(ValueError):
        validate_sample({"state": "x", "questions": [
            {"name": "q", "type": "choice",
             "options": [{"id": "a", "text": "A"}]}],
            "answers": {"q": "zzz"}})  # 答案不在 options
    ok = {"state": "s", "questions": [
        {"name": "q", "type": "choice",
         "options": [{"id": "a", "text": "A"}, {"id": "b", "text": "B"}]}],
        "answers": {"q": "a"}}
    assert validate_sample(ok)["state"] == "s"


def test_converters_roundtrip():
    from flatwhite_torch.gen.decision_data import (
        from_semantic_router, from_laya, from_unsloth)
    sr = {"state": "被多收了", "questions": {
        "dept": {"type": "choice",
                 "criteria": {"billing": "账单", "technical": "技术"}}},
        "answers": {"dept": "billing"}}
    s = from_semantic_router(sr)
    assert s["questions"][0]["options"][0]["id"] == "billing"
    assert s["answers"] == {"dept": "billing"}

    laya = {"state": "My payment failed",
            "questions": {
                "dept": {"type": "choice", "instructions": "Which dept?",
                         "criteria": {"billing": "invoices",
                                      "technical": "bugs"}}},
            "answers": {"dept": {"choice": "billing"}}}
    s = from_laya(laya)
    assert s["answers"] == {"dept": "billing"}

    un = {"state": "用户历史", "action": "推荐A",
          "options": [{"id": "a", "text": "推荐A"},
                      {"id": "b", "text": "推荐B"}],
          "answer": "a"}
    s = from_unsloth(un)
    assert s["answers"] == {"q": "a"}
    # 无 options 退化
    s2 = from_unsloth({"state": "s", "action": "do X"})
    assert s2["questions"][0]["options"] == [{"id": "action", "text": "do X"}]


def test_unified_dataset_compat_and_parser_rows():
    from flatwhite_torch.gen.decision_data import UnifiedDecisionDataset
    legacy = [{"state": "s", "options": [{"id": "a", "text": "A"},
                                        {"id": "b", "text": "B"}],
               "answer": "a"}]
    ds = UnifiedDecisionDataset(legacy)  # 旧格式自动升级
    assert ds[0]["questions"][0]["type"] == "choice"
    import json
    rows = [{"state": "s",
             "questions": json.dumps([{"name": "q", "type": "choice",
                                      "options": [{"id": "a", "text": "A"},
                                                {"id": "b", "text": "B"}]}]),
             "answers": json.dumps({"q": "a"})}]
    ds2 = UnifiedDecisionDataset.from_parser_rows(rows)
    assert ds2[0]["answers"] == {"q": "a"}


# ---------------- 5. mask 工具 ----------------

def test_mask_decision_labels():
    from flatwhite_torch.gen.decision_data import (
        mask_decision_labels, mask_position_targets)
    ids = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
    lab = mask_decision_labels(ids, 2)
    assert (lab[:, :2] == -100).all().item()
    assert torch.equal(lab[:, 2:], ids[:, 2:])
    lab2 = mask_decision_labels(ids, torch.tensor([1, 3]))
    assert (lab2[0, :1] == -100).all().item()
    assert (lab2[1, :3] == -100).all().item()
    assert lab2[0, 1].item() == 2
    # mask 位置 target
    t = mask_position_targets(5, 2, 10, 7)
    assert t.tolist() == [-100, -100, 7, -100, -100]


# ---------------- 6. 特殊 token ----------------

def test_special_tokens():
    from flatwhite_torch.gen.slm import SimpleTokenizer
    from flatwhite_torch.gen.special_tokens import (
        add_decision_tokens, decision_mask_token_id, ALL_DECISION_TOKENS)
    tok = SimpleTokenizer(["hello"])
    before = len(tok)
    ids = add_decision_tokens(tok, None)
    assert sorted(ids.values()) == list(range(before, before + 5))
    assert len(ids) == len(ALL_DECISION_TOKENS)
    assert decision_mask_token_id(tok) == ids["[DMASK]"]
    # 幂等：再调一次不重复加
    ids2 = add_decision_tokens(tok, None)
    assert ids2 == ids and len(tok) == before + 5


# ---------------- 7. DecisionHead ----------------

def test_decision_head():
    from flatwhite_torch.gen.decision import (
        DecisionHead, score_options_with_head)
    torch.manual_seed(1)
    head = DecisionHead(hidden_size=16, pooling="last")
    hs = torch.randn(3, 10, 16)
    mask = torch.ones(3, 10, dtype=torch.long)
    mask[0, 8:] = 0
    s = head(hs, mask)
    assert s.shape == (3,)
    s.sum().backward()
    assert head.scorer.weight.grad is not None
    # mean pooling
    head2 = DecisionHead(hidden_size=16, pooling="mean")
    assert head2(hs, mask).shape == (3,)
    with pytest.raises(AssertionError):
        DecisionHead(hidden_size=16, pooling="nope")


def test_score_options_with_head_batched():
    from transformers import LlamaConfig, LlamaForCausalLM
    from flatwhite_torch.gen.slm import SimpleTokenizer
    from flatwhite_torch.gen.decision import DecisionHead, score_options_with_head
    tok = SimpleTokenizer(["用户", "ABC", "DEF"])
    for t in ["用户", "ABC", "DEF"]:
        tok(t)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32,
                      num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, intermediate_size=64,
                      max_position_embeddings=64,
                      bos_token_id=1, eos_token_id=1, pad_token_id=0)
    base = LlamaForCausalLM(cfg)
    head = DecisionHead(hidden_size=32)
    sids = torch.tensor([tok("用户")["input_ids"]])
    opts = [torch.tensor(tok("ABC")["input_ids"]),
            torch.tensor(tok("DEF")["input_ids"])]
    scores = score_options_with_head(base, head, sids, opts, pad_id=0)
    assert scores.shape == (2,)
    scores.sum().backward()  # 梯度回流到 head
    assert head.scorer.weight.grad is not None


# ---------------- 8. batch 化 decide 与逐个一致 ----------------

def test_batched_option_scores_match_single():
    m, tok = _tiny_causal()
    m.eval()
    sids = torch.tensor([tok("用户 历史")["input_ids"]])
    opts = [{"id": "a", "text": "ABC"}, {"id": "b", "text": "DEF"},
            {"id": "c", "text": "GHI"}]
    with torch.no_grad():
        batched = m._option_scores(sids, opts)
        single = torch.stack([
            m.option_logprob(sids, m._encode(o["text"])).reshape(())
            for o in opts])
    assert torch.allclose(batched, single, atol=1e-5), \
        f"{batched} vs {single}"


def test_decide_problem_batched_matches():
    """问题级 batch 化：多问题一次前向，与逐问题打分结果完全一致。"""
    from transformers import LlamaConfig, LlamaForCausalLM
    from flatwhite_torch.gen.slm import SLMRecModel, SimpleTokenizer
    from flatwhite_torch.gen.decision import DecisionModel
    words = ["用户", "历史", "ABC", "DEF", "GHI", "是", "否", "低", "中", "高"]
    tok = SimpleTokenizer(words)
    for w in ["用户 历史", "ABC", "DEF", "GHI", "是", "否", "低", "中", "高"]:
        tok(w)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=32,
                      num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, intermediate_size=64,
                      max_position_embeddings=64,
                      bos_token_id=1, eos_token_id=1, pad_token_id=0)
    base = LlamaForCausalLM(cfg)
    slm = SLMRecModel.from_hf_model(base, tok, lora_rank=2)
    m = DecisionModel(slm)
    sids = torch.tensor([tok("用户 历史")["input_ids"]])
    qs = {
        "q1": {"type": "choice",
               "options": [{"id": "a", "text": "ABC"},
                           {"id": "b", "text": "DEF"}]},
        "q2": {"type": "noul", "yes_text": "是", "no_text": "否"},
        "q3": {"type": "score", "levels": [0, 1, 2],
               "level_texts": ["低", "中", "高"]},
    }
    got = m.decide(sids, qs)
    # 手工逐问题打分（旧逻辑）对照
    with torch.no_grad():
        s1 = m._option_scores(sids, qs["q1"]["options"])
        p1 = torch.softmax(s1, dim=0)
        s2 = m._option_scores(
            sids, [{"id": "yes", "text": "是"}, {"id": "no", "text": "否"}])
        p2 = float(torch.sigmoid(s2[0] - s2[1]).item())
        s3 = m._option_scores(
            sids, [{"id": str(lv), "text": t}
                   for lv, t in zip([0, 1, 2], ["低", "中", "高"])])
        p3 = torch.softmax(s3, dim=0)
        exp3 = float((p3 * torch.tensor([0., 1., 2.])).sum().item())
    assert got["q1"]["choice"] == qs["q1"]["options"][int(torch.argmax(p1))]["id"]
    assert abs(got["q1"]["confidence"] - float(p1.max().item())) < 1e-6
    assert abs(got["q2"]["p_yes"] - p2) < 1e-6
    assert abs(got["q3"]["expected"] - exp3) < 1e-6
    assert abs(sum(got["q1"]["probabilities"].values()) - 1.0) < 1e-6
    # 空问题集
    assert m.decide(sids, {}) == {}


# ---------------- 9. serving ----------------

def test_systemone_endpoint():
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")  # TestClient 依赖
    from fastapi.testclient import TestClient
    from flatwhite_torch.gen.serve_systemone import create_app
    m, tok = _tiny_causal()
    app = create_app(m, model_name="test-one")
    client = TestClient(app)
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"
    r = client.post("/v1/systemone", json={
        "state": "用户 历史",
        "model": "test-one",
        "questions": {"route": {"type": "choice", "options": [
            {"id": "a", "text": "ABC"}, {"id": "b", "text": "DEF"}]}}})
    assert r.status_code == 200
    body = r.json()
    assert body["model"] == "test-one"
    assert body["answers"]["route"]["choice"] in ("a", "b")
    # 非法问题类型 → 422
    r = client.post("/v1/systemone", json={
        "state": "x", "questions": {"q": {"type": "nope"}}})
    assert r.status_code == 422
    # 公开 /v1/systemone 形状：choice 用 criteria 字典
    r = client.post("/v1/systemone", json={
        "state": "用户 历史",
        "model": "test-one",
        "questions": {"route": {
            "type": "choice",
            "instructions": "Which team should handle this request?",
            "criteria": {"a": "ABC", "b": "DEF"}}}})
    assert r.status_code == 200
    assert r.json()["answers"]["route"]["choice"] in ("a", "b")


def test_systemone_endpoint_encoder():
    fastapi = pytest.importorskip("fastapi")
    pytest.importorskip("httpx")
    from fastapi.testclient import TestClient
    from flatwhite_torch.gen.serve_systemone import create_app
    m, tok = _tiny_encoder()
    app = create_app(m)
    client = TestClient(app)
    r = client.post("/v1/systemone", json={
        "state": "用户 说 退款",
        "questions": {"dept": {"type": "choice", "options": [
            {"id": "a", "text": "billing"},
            {"id": "b", "text": "technical"}]}}})
    assert r.status_code == 200
    assert r.json()["answers"]["dept"]["choice"] in ("a", "b")


# ---------------- 10. model_io ----------------

def test_describe_license():
    from flatwhite_torch.gen.model_io import describe_license
    assert describe_license(
        "convaiinnovations/laya")["license"] == "Apache-2.0"
    assert "LFM" in describe_license("LiquidAI/d1-3B")["license"]
    assert describe_license("unknown/model")["license"].startswith("未知")


def test_trust_remote_code_warns():
    import warnings
    from flatwhite_torch.gen import model_io
    # 用 monkeypatch 避免真实下载：只验证警告逻辑走到
    called = {}

    def fake_from_pretrained(cls, model_id, **kw):
        called.update(kw)
        raise RuntimeError("stop-here")

    import transformers
    orig = transformers.AutoTokenizer.from_pretrained
    transformers.AutoTokenizer.from_pretrained = classmethod(
        lambda c, *a, **k: fake_from_pretrained(c, *a, **k))
    try:
        with pytest.warns(UserWarning, match="trust_remote_code"):
            with pytest.raises(RuntimeError, match="stop-here"):
                model_io.load_hf_model_for_decision(
                    "some/model", trust_remote_code=True)
    finally:
        transformers.AutoTokenizer.from_pretrained = orig
    assert called.get("trust_remote_code") is True
