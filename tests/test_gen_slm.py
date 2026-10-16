# -*- coding: utf-8 -*-
"""P2 SLM LoRA 测试：全离线（随机 tiny GPT2 + SimpleTokenizer，不碰 hub）。"""
import sys

import pytest
import torch
from torch.utils.data import DataLoader
from functools import partial

from flatwhite_torch.gen.slm import (
    SLMRecModel, SLMRecDataset, SLMRecTrainer, collate_slm, build_prompt,
    SimpleTokenizer, require_hf, GENERATE_TEMPLATE,
    _HF_AVAILABLE,
)
from flatwhite_torch.gen import GEN_MODELS


def _tiny_setup(lora_rank=4, sid_n=0, corpus=None):
    # 用 tiny Llama（nn.Linear 的 q/k/v/o/gate/up/down_proj），不用 GPT2
    #（GPT2 的注意力/MLP 是 Conv1D，find_all_linear_names 找不到目标）
    from transformers import LlamaConfig, LlamaForCausalLM
    words = [f"商品{i}" for i in range(16)] + list("用户历史推荐下一个商品：；会点击吗？")
    tok = SimpleTokenizer(words)
    # 先把测试语料全部分词，固定词表后再建模（SimpleTokenizer 词表动态增长）
    for text in corpus or []:
        tok(text)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64,
                      num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, intermediate_size=128,
                      max_position_embeddings=128,
                      bos_token_id=1, eos_token_id=1, pad_token_id=0)
    base = LlamaForCausalLM(cfg)
    model = SLMRecModel.from_hf_model(base, tok, lora_rank=lora_rank)
    if sid_n:
        model.add_sid_tokens(sid_n)
    return model, tok


_TEST_CORPUS = [
    "用户历史 商品1 商品2", "商品3",
    "用户历史 商品1", "商品2 商品3",
    "用户历史 商品1", "商品2", "商品3", "商品4",
] + [build_prompt([f"商品{i}", f"商品{i+1}"]) for i in range(8)] \
  + [f"商品{i+2}" for i in range(8)]


def test_hf_available():
    assert _HF_AVAILABLE


def test_lora_param_ratio():
    model, _ = _tiny_setup(lora_rank=2)
    tr, total = model.trainable_params()
    assert tr > 0 and tr / total < 0.05, f"{tr}/{total}"


def test_forward_loss_finite():
    model, tok = _tiny_setup(corpus=_TEST_CORPUS)
    model.eval()
    batch = collate_slm([("用户历史 商品1 商品2", "商品3")], tok)
    with torch.no_grad():
        out = model(**batch)
    assert torch.isfinite(out["loss"]).all()


def test_masked_loss_only_target():
    """只 mask target 的 loss == 手算 target 位置 CE。"""
    model, tok = _tiny_setup(corpus=_TEST_CORPUS)
    model.eval()
    prompt, target = "用户历史 商品1", "商品2 商品3"
    batch = collate_slm([(prompt, target)], tok)
    labels = batch["labels"][0]
    assert (labels == -100).any()  # prompt 部分被 mask
    assert (labels != -100).any()  # target 部分保留
    with torch.no_grad():
        loss_masked = model(**batch)["loss"]
        logits = model(**{k: v for k, v in batch.items()
                          if k != "labels"})["logits"]
    # 手算：只在 labels != -100 的位置算 CE。
    # logits[0, j-1] 预测 input_ids[0, j]，故用 logp=log_softmax(logits[:, :-1])
    # 配 targets=input_ids[:, 1:]，mask=valid[:, 1:]
    valid = labels != -100
    lp = torch.log_softmax(logits[0, :-1], dim=-1)   # (T-1, V)
    tgt = batch["input_ids"][0, 1:]                    # (T-1,)
    m = valid[1:]                                     # (T-1,)
    manual = torch.nn.functional.nll_loss(lp[m], tgt[m], reduction="mean")
    assert abs(loss_masked.item() - manual.item()) < 1e-4, \
        f"{loss_masked.item()} vs {manual.item()}"


def test_score_candidates_shape():
    model, tok = _tiny_setup(corpus=_TEST_CORPUS)
    prompt_ids = torch.tensor([tok("用户历史 商品1")["input_ids"]])
    cands = [torch.tensor(tok(f"商品{i}")["input_ids"]) for i in (2, 3, 4)]
    scores = model.score_candidates(prompt_ids, cands)
    assert scores.shape == (3,)
    assert torch.isfinite(scores).all()


def test_add_sid_tokens():
    model, tok = _tiny_setup(sid_n=32)
    assert len(tok) == model.sid_offset + 32
    assert model.sid_token_id(0) == model.sid_offset
    assert model.sid_token_id(31) == model.sid_offset + 31
    assert model.sid_embeddings.shape[0] == 32
    assert model.sid_embeddings.requires_grad
    # 基座词表 embedding 仍冻结
    wte = model._hf_base.get_input_embeddings().weight
    assert not wte.requires_grad


def test_sid_embedding_used_in_forward():
    """SID token 的前向 embedding 确实走了 sid_embeddings（hook 生效）。"""
    model, tok = _tiny_setup(sid_n=8)
    model.eval()
    sid_id = model.sid_token_id(3)
    ids = torch.tensor([[sid_id]])
    emb_mod = model._hf_base.get_input_embeddings()
    with torch.no_grad():
        out = emb_mod(ids)
    assert torch.allclose(out[0, 0], model.sid_embeddings[3].float(), atol=1e-5)


def test_trainer_one_epoch():
    model, tok = _tiny_setup(corpus=_TEST_CORPUS)
    prompts = [build_prompt([f"商品{i}", f"商品{i+1}"]) for i in range(8)]
    targets = [f"商品{i+2}" for i in range(8)]
    ds = SLMRecDataset(prompts, targets, tokenizer=tok)
    loader = DataLoader(ds, batch_size=4, shuffle=True,
                        collate_fn=partial(collate_slm, tokenizer=tok))
    trainer = SLMRecTrainer(model, lr=1e-3)
    state = trainer.train(loader, epochs=1)
    assert "loss" in state and state["loss"] > 0


def test_dataset_from_rows():
    rows = [{"prompt": "用户历史 商品1", "target": "商品2"} for _ in range(3)]
    ds = SLMRecDataset.from_rows(rows)
    assert len(ds) == 3 and ds[0] == ("用户历史 商品1", "商品2")


def test_require_hf_error_path(monkeypatch):
    import flatwhite_torch.gen.slm as slm_mod
    monkeypatch.setattr(slm_mod, "_HF_AVAILABLE", False)
    with pytest.raises(RuntimeError, match="uv sync --extra gen"):
        slm_mod.require_hf()


def test_registry():
    assert "slm_rec" in GEN_MODELS.list()
    assert GEN_MODELS.get("slm_rec") is SLMRecModel
