# -*- coding: utf-8 -*-
"""System-1 决策模型测试：tiny Llama + SimpleTokenizer，全离线。"""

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


def _tiny_decision():
    from transformers import LlamaConfig, LlamaForCausalLM
    from flatwhite_torch.gen.slm import SLMRecModel, SimpleTokenizer
    from flatwhite_torch.gen.decision import DecisionModel
    words = ["用户", "历史", "商品", "点击", "购买", "是", "否",
             "选项", "ABC", "DEF", "GHI", "低", "中", "高"]
    tok = SimpleTokenizer(words)
    for t in ["用户 历史 商品", "点击", "购买", "是", "否",
              "选项：ABC", "选项：DEF", "选项：GHI", "低", "中", "高"]:
        tok(t)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64,
                      num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, intermediate_size=128,
                      max_position_embeddings=128,
                      bos_token_id=1, eos_token_id=1, pad_token_id=0)
    base = LlamaForCausalLM(cfg)
    slm = SLMRecModel.from_hf_model(base, tok, lora_rank=2)
    return DecisionModel(slm), tok


def _opts():
    return [{"id": "a", "text": "ABC"}, {"id": "b", "text": "DEF"},
            {"id": "c", "text": "GHI"}]


def test_decide_choice():
    m, tok = _tiny_decision()
    sids = torch.tensor([tok("用户 历史 商品")["input_ids"]])
    ans = m.decide(sids, {"route": {"type": "choice",
                                    "options": _opts()}})["route"]
    assert ans["choice"] in ("a", "b", "c")
    probs = ans["probabilities"]
    assert abs(sum(probs.values()) - 1.0) < 1e-5
    assert 0.0 <= ans["confidence"] <= 1.0


def test_decide_noul():
    m, tok = _tiny_decision()
    sids = torch.tensor([tok("用户 点击")["input_ids"]])
    ans = m.decide(sids, {"click": {"type": "noul", "yes_text": "是",
                                    "no_text": "否"}})["click"]
    assert 0.0 <= ans["p_yes"] <= 1.0
    assert abs(ans["p_yes"] + ans["p_no"] - 1.0) < 1e-5


def test_decide_score():
    m, tok = _tiny_decision()
    sids = torch.tensor([tok("用户 购买")["input_ids"]])
    ans = m.decide(sids, {"risk": {"type": "score", "levels": [0, 1, 2],
                                   "level_texts": ["低", "中", "高"]}})["risk"]
    assert 0.0 <= ans["expected"] <= 2.0
    assert abs(sum(ans["probabilities"].values()) - 1.0) < 1e-5


def test_decision_loss_decreases():
    from flatwhite_torch.gen.decision import DecisionDataset, train_decision_peft
    m, tok = _tiny_decision()
    items = [{"state": "用户 历史", "options": _opts(), "answer": "a"}
             for _ in range(4)]
    ds = DecisionDataset(items)
    sids = torch.tensor([tok("用户 历史")["input_ids"]])
    l0 = m.decision_loss(sids, _opts(), "a").item()
    train_decision_peft(m, ds, epochs=3, lr=1e-3)
    l1 = m.decision_loss(sids, _opts(), "a").item()
    assert l1 < l0, f"loss 未下降: {l0} -> {l1}"


def test_dpo_decision_margin():
    import copy
    from flatwhite_torch.gen.decision import dpo_decision_loss
    m, tok = _tiny_decision()
    ref = copy.deepcopy(m)
    for p in ref.parameters():
        p.requires_grad_(False)
    sids = torch.tensor([tok("用户 历史")["input_ids"]])
    opts = _opts()
    opt = torch.optim.Adam([p for p in m.parameters() if p.requires_grad],
                           lr=1e-3)
    _, s0 = dpo_decision_loss(m, ref, sids, opts, "a", "b")
    for _ in range(5):
        loss, _ = dpo_decision_loss(m, ref, sids, opts, "a", "b")
        opt.zero_grad()
        loss.backward()
        opt.step()
    _, s1 = dpo_decision_loss(m, ref, sids, opts, "a", "b")
    assert float(s1["margin"]) > float(s0["margin"]), "DPO margin 未增大"
    assert float(s1["reward_acc"]) >= 0.0


def test_unsloth_missing_error():
    import sys
    from flatwhite_torch.gen.decision import require_unsloth
    if "unsloth" in sys.modules:
        pytest.skip("本机装了 unsloth，跳过缺失路径")
    with pytest.raises(RuntimeError, match="unsloth"):
        require_unsloth()


def test_eval_decision():
    from flatwhite_torch.gen.decision import DecisionDataset, eval_decision
    m, tok = _tiny_decision()
    items = [{"state": "用户 历史", "options": _opts(), "answer": "a"}
             for _ in range(3)]
    r = eval_decision(m, DecisionDataset(items))
    assert r["n"] == 3
    assert 0.0 <= r["accuracy"] <= 1.0
    assert r["coverage"] == 1.0


def test_registry():
    from flatwhite_torch.gen import GEN_MODELS
    assert "decision" in GEN_MODELS.list()
