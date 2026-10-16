# -*- coding: utf-8 -*-
"""gen/ P1 DPO 测试：loss 公式对齐、margin 提升、ref 冻结/同步、数据集。"""

import copy

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from flatwhite_torch.gen import GEN_MODELS, GenerativeRetrieval
from flatwhite_torch.gen.dpo import (
    DPOPreferenceDataset, DPOTrainer, collate_dpo)


def _pairs(n=64, seed=0):
    import random
    rnd = random.Random(seed)
    pairs = []
    for _ in range(n):
        prompt = [rnd.randint(3, 63) for _ in range(rnd.randint(3, 10))]
        pairs.append({"prompt": prompt, "chosen": [10, 11, 12],
                      "rejected": [rnd.randint(3, 63) for _ in range(3)]})
    return pairs


def _trainer(seed=0, **kw):
    torch.manual_seed(seed)
    policy = GenerativeRetrieval(vocab_size=64, d_model=32, nhead=4,
                                 num_encoder_layers=1, num_decoder_layers=1,
                                 dim_feedforward=64, dropout=0.0)
    ds = DPOPreferenceDataset(_pairs(), max_src_len=32)
    loader = DataLoader(ds, batch_size=16, shuffle=True, collate_fn=collate_dpo)
    kw.setdefault("beta", 0.5)
    kw.setdefault("lr", 5e-4)
    return DPOTrainer(policy, device="cpu", **kw), loader


def _margin(trainer, loader):
    trainer.policy.eval()
    ms = []
    with torch.no_grad():
        for b in loader:
            src, ch, rj = b["src"], b["chosen"], b["rejected"]
            ms.append((trainer.policy.sequence_logprob(src, ch)
                       - trainer.policy.sequence_logprob(src, rj)).mean().item())
    return sum(ms) / len(ms)


def test_dpo_loss_matches_formula():
    trainer, loader = _trainer()
    b = next(iter(loader))
    src, ch, rj = b["src"], b["chosen"], b["rejected"]
    loss, _ = trainer.dpo_loss(src, ch, rj)
    # 手算 DPO 公式
    with torch.no_grad():
        pi_c = trainer.policy.sequence_logprob(src, ch)
        pi_r = trainer.policy.sequence_logprob(src, rj)
        ref_c = trainer.ref_model.sequence_logprob(src, ch)
        ref_r = trainer.ref_model.sequence_logprob(src, rj)
    expect = -F.logsigmoid(trainer.beta * ((pi_c - ref_c) - (pi_r - ref_r))).mean()
    assert abs(loss.item() - expect.item()) < 1e-5, \
        f"{loss.item()} vs {expect.item()}"


def test_dpo_margin_increases():
    trainer, loader = _trainer()
    before = _margin(trainer, loader)
    trainer.train(loader, epochs=4)
    after = _margin(trainer, loader)
    assert after > before + 0.5, f"margin {before:.3f} -> {after:.3f}"


def test_ref_frozen_and_sync():
    trainer, loader = _trainer(sync_ref_steps=0)
    ref_before = copy.deepcopy(trainer.ref_model.state_dict())
    trainer.train(loader, epochs=2)
    for k in ref_before:
        assert torch.equal(ref_before[k], trainer.ref_model.state_dict()[k]), \
            f"ref 参数 {k} 在训练中被改动"
    # sync 后 ref == policy
    trainer.sync_ref()
    for k in ref_before:
        assert torch.equal(trainer.policy.state_dict()[k],
                           trainer.ref_model.state_dict()[k])
    # sync_ref_steps 自动同步
    t2, l2 = _trainer(sync_ref_steps=2)
    t2.train(l2, epochs=1)
    for k in t2.policy.state_dict():
        assert torch.equal(t2.policy.state_dict()[k],
                           t2.ref_model.state_dict()[k])


def test_dataset_from_rows_and_fields():
    rows = [{"h": [3, 4, 5], "c": [10, 11], "r": [20, 21]},
            {"h": [6], "c": [10, 11], "r": []},          # 空 rejected 被丢弃
            {"h": [[3, 4], [5, 6]], "c": [10], "r": [7]}]  # 嵌套展平
    ds = DPOPreferenceDataset.from_rows(
        rows, fields={"prompt": "h", "chosen": "c", "rejected": "r"})
    assert len(ds) == 2
    b = collate_dpo([ds[0], ds[1]])
    assert b["src"].shape[0] == 2 and b["chosen"].shape[0] == 2
    assert b["src"][0, 0].item() == 1  # BOS
    assert b["src"][1, 1:].tolist() == [3, 4, 5, 6]  # 嵌套已展平


def test_dataset_from_parser():
    from flatwhite_torch.io.tfrecord_parser import TFRecordParser  # noqa 仅检查导入链
    import tempfile, os

    # 用列式 batch 伪造一个 parser（不依赖真实文件格式）
    class FakeParser:
        def iter_batches(self, batch_rows=4096):
            yield {"hist": [[3, 4], [5]],
                   "click": [[10, 11], [10, 12]],
                   "noclick": [[20], [21]]}

    ds = DPOPreferenceDataset.from_parser(
        FakeParser(), fields={"prompt": "hist", "chosen": "click",
                              "rejected": "noclick"})
    assert len(ds) == 2
    assert ds[0][1] == [10, 11] and ds[0][2] == [20]


def test_gen_models_registry_has_dpo():
    assert "dpo_trainer" in GEN_MODELS.list()
