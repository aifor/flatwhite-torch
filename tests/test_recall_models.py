# -*- coding: utf-8 -*-
"""第四批召回模型验证：youtubednn / mind / comirec / sdm。

覆盖：
    - registry 按名 build 四个模型
    - 胶囊/squash/label-aware attention 等算子单元断言
    - 前向形状、L2 归一化、prob 范围、无 NaN
    - in-batch softmax 可反向、梯度存在无 NaN
    - encode_user / encode_item / encode_user_interests 独立调用
    - dynamic_k mask、padding 位 mask 正确性
"""

import sys

import torch

sys.path.insert(0, "/home/hatch/workspace/flatwhite-torch")

from flatwhite_torch.features.config import schema_from_dict
from flatwhite_torch.losses import inbatch_softmax_loss
from flatwhite_torch.models.layers.sequence import (
    CapsuleLayer, LabelAwareAttention, adaptive_interest_num, squash)
from flatwhite_torch.models.registry import MODELS, build_model

PASSED, FAILED = 0, 0


def check(name, cond):
    global PASSED, FAILED
    if cond:
        PASSED += 1
    else:
        FAILED += 1
        print(f"  [FAIL] {name}")


def make_schema():
    return schema_from_dict({
        "label": {"name": "label", "value_type": "float32",
                  "task": "binary"},
        "features": [
            {"name": "user_id", "type": "sparse", "value_type": "int64",
             "hash_bucket": 1000},
            {"name": "item_id", "type": "sparse", "value_type": "int64",
             "hash_bucket": 2000},
            {"name": "hist_item_id", "type": "seq", "value_type": "int64",
             "hash_bucket": 2000, "max_len": 20},
            {"name": "prefer_item_id", "type": "seq", "value_type": "int64",
             "hash_bucket": 2000, "max_len": 20},
            {"name": "short_item_id", "type": "seq", "value_type": "int64",
             "hash_bucket": 2000, "max_len": 10},
            {"name": "ctr_7d", "type": "dense", "value_type": "float32"},
        ],
    })


def make_batch(bsz=8, g=None):
    g = g or torch.Generator().manual_seed(42)
    schema = make_schema()
    batch = {}
    # 画像稀疏：每人 2 个 id
    batch["sparse:user_id"] = torch.randint(
        1, 999, (bsz, 2), generator=g)
    batch["sparse:user_id:len"] = torch.full((bsz,), 2)
    # 目标 item
    batch["sparse:item_id"] = torch.randint(
        1, 1999, (bsz, 1), generator=g)
    batch["sparse:item_id:len"] = torch.ones(bsz, dtype=torch.long)
    # 行为序列：随机有效长度，padding 补 0
    for name, tlen in [("hist_item_id", 20), ("prefer_item_id", 20),
                       ("short_item_id", 10)]:
        lengths = torch.randint(1, tlen, (bsz,), generator=g)
        ids = torch.zeros(bsz, tlen, dtype=torch.long)
        mask = torch.zeros(bsz, tlen)
        for i, L in enumerate(lengths.tolist()):
            ids[i, :L] = torch.randint(
                1, 1999, (L,), generator=g)
            mask[i, :L] = 1.0
        batch[f"seq:{name}"] = ids
        batch[f"seq:{name}:mask"] = mask
    batch["dense"] = torch.randn(bsz, 1, generator=g)
    return schema, batch


def test_operators():
    print("== 算子单元 ==")
    torch.manual_seed(0)
    # squash 输出模长 < 1
    x = torch.randn(4, 3, 8)
    s = squash(x)
    check("squash 形状", s.shape == x.shape)
    check("squash 模长<1",
          bool((s.norm(dim=-1) < 1.0).all()))
    # 胶囊层
    cap = CapsuleLayer(input_units=8, out_units=8, max_len=20, k_max=4)
    beh = torch.randn(6, 20, 8)
    seq_len = torch.tensor([20, 15, 10, 5, 3, 1])
    out = cap(beh, seq_len)
    check("capsule 输出形状", out.shape == (6, 4, 8))
    check("capsule 无 NaN", bool(torch.isfinite(out).all()))
    # dynamic_k：k_user 掩码
    k_user = torch.tensor([4, 2, 1, 3, 2, 1])
    out2 = cap(beh, seq_len, k_user)
    check("capsule k_user 无 NaN", bool(torch.isfinite(out2).all()))
    # adaptive_interest_num
    k = adaptive_interest_num(torch.tensor([0, 15, 1000]), k_max=4)
    check("adaptive_interest_num", k.tolist() == [1, 4, 4])
    # label-aware attention：p>=100 硬选
    attn = LabelAwareAttention(k_max=4, pow_p=100.0)
    keys = torch.randn(5, 4, 8)
    query = torch.randn(5, 8)
    agg = attn(keys, query)
    check("label-attn 硬选形状", agg.shape == (5, 8))
    # 硬选结果应等于某一个 keys
    match = ((agg.unsqueeze(1) - keys).abs().sum(-1) < 1e-5).any(dim=1)
    check("label-attn 硬选来自 keys", bool(match.all()))
    # p=1 软 attention：手动验权重归一化
    attn2 = LabelAwareAttention(k_max=4, pow_p=1.0)
    agg2 = attn2(keys, query)
    check("label-attn 软选形状", agg2.shape == (5, 8))
    w = torch.softmax((keys * query.unsqueeze(1)).sum(-1, keepdim=True),
                      dim=1)
    check("label-attn 权重行和为1",
          bool(torch.allclose(w.sum(dim=1),
                              torch.ones(5, 1), atol=1e-5)))
    check("label-attn 软选一致",
          bool(torch.allclose(agg2, (keys * w).sum(dim=1), atol=1e-5)))
    # k_user mask：超出部分权重为 0 贡献
    agg3 = attn2(keys, query, k_user=torch.tensor([1, 2, 3, 4, 1]))
    check("label-attn k_user mask 无 NaN",
          bool(torch.isfinite(agg3).all()))


def _check_two_tower(tag, model, batch, check_l2_user=True):
    model.train()
    out = model(batch)
    bsz = batch["sparse:item_id"].shape[0]
    check(f"{tag} user_vec 形状",
          out["user_vec"].shape[0] == bsz)
    check(f"{tag} item_vec 形状",
          out["item_vec"].shape == out["user_vec"].shape)
    if check_l2_user:
        # MIND/ComiRec 的 label-aware 用户向量原实现就不做 L2 归一化
        #（scale 由 sampled softmax 层处理），这里跳过该断言
        check(f"{tag} user_vec L2 归一化",
              bool(torch.allclose(out["user_vec"].norm(dim=-1),
                                  torch.ones(bsz), atol=1e-4)))
    check(f"{tag} item_vec L2 归一化",
          bool(torch.allclose(out["item_vec"].norm(dim=-1),
                              torch.ones(bsz), atol=1e-4)))
    check(f"{tag} score 形状", out["score"].shape == (bsz, 1))
    check(f"{tag} 无 NaN",
          bool(torch.isfinite(out["user_vec"]).all()
               and torch.isfinite(out["item_vec"]).all()
               and torch.isfinite(out["score"]).all()))
    # in-batch softmax 可反向
    loss = inbatch_softmax_loss(out["user_vec"], out["item_vec"])
    check(f"{tag} loss 有限", bool(torch.isfinite(loss)))
    model.zero_grad()
    loss.backward()
    grads = [p.grad for p in model.parameters()
             if p.grad is not None]
    check(f"{tag} 梯度存在", len(grads) > 0)
    check(f"{tag} 梯度无 NaN",
          all(bool(torch.isfinite(g).all()) for g in grads))
    # 双塔独立导出
    model.eval()
    with torch.no_grad():
        uv = model.encode_user(batch)
        iv = model.encode_item(batch)
    check(f"{tag} encode_user 独立调用",
          uv.shape == out["user_vec"].shape
          and bool(torch.isfinite(uv).all()))
    check(f"{tag} encode_item 独立调用",
          iv.shape == out["item_vec"].shape
          and bool(torch.isfinite(iv).all()))


def test_youtubednn():
    print("== youtubednn ==")
    schema, batch = make_batch()
    m = build_model("youtubednn", schema, {
        "embedding_dim": 16,
        "user_features": ["user_id"],
        "sequence_features": ["hist_item_id"],
        "item_feature": "item_id",
        "user_dnn_hidden_units": [32, 16],
    })
    _check_two_tower("youtubednn", m, batch)


def test_mind():
    print("== mind ==")
    schema, batch = make_batch()
    m = build_model("mind", schema, {
        "embedding_dim": 16,
        "user_features": ["user_id"],
        "sequence_features": ["hist_item_id"],
        "item_feature": "item_id",
        "k_max": 4, "dynamic_k": True, "p": 100.0,
        "user_dnn_hidden_units": [32],
    })
    _check_two_tower("mind", m, batch, check_l2_user=False)
    m.eval()
    with torch.no_grad():
        interests = m.encode_user_interests(batch)
    check("mind interests 形状",
          interests.shape == (batch["sparse:item_id"].shape[0], 4, 16))
    check("mind interests 无 NaN", bool(torch.isfinite(interests).all()))
    # dynamic_k：k_user=1 的用户，后 3 个兴趣应被 mask 为 0
    k_user = m._k_user(batch)
    bsz = batch["sparse:item_id"].shape[0]
    for i in range(bsz):
        ku = int(k_user[i])
        if ku < 4:
            tail = interests[i, ku:]
            check(f"mind 用户{i} 多余兴趣置零",
                  bool((tail.abs() < 1e-6).all()))
            break


def test_comirec():
    print("== comirec ==")
    schema, batch = make_batch()
    for ext in ("sa", "dr"):
        m = build_model("comirec", schema, {
            "embedding_dim": 16,
            "user_features": ["user_id"],
            "sequence_features": ["hist_item_id"],
            "item_feature": "item_id",
            "k_max": 4, "interest_extractor": ext, "p": 100.0,
            "user_dnn_hidden_units": [32],
        })
        _check_two_tower(f"comirec-{ext}", m, batch, check_l2_user=False)
        m.eval()
        with torch.no_grad():
            interests = m.encode_user_interests(batch)
        check(f"comirec-{ext} interests 形状",
              interests.shape == (batch["sparse:item_id"].shape[0], 4, 16))


def test_sdm():
    print("== sdm ==")
    schema, batch = make_batch()
    m = build_model("sdm", schema, {
        "embedding_dim": 16, "units": 32,
        "user_features": ["user_id"],
        "prefer_seq_features": ["prefer_item_id"],
        "short_seq_features": ["short_item_id"],
        "item_feature": "item_id",
        "rnn_layers": 2, "rnn_num_res": 1, "num_head": 4,
    })
    _check_two_tower("sdm", m, batch)


def main():
    print("第四批召回模型验证")
    check("registry 含 4 个召回模型",
          all(n in MODELS.list()
              for n in ("youtubednn", "mind", "comirec", "sdm")))
    test_operators()
    test_youtubednn()
    test_mind()
    test_comirec()
    test_sdm()
    print(f"\n通过 {PASSED} 项，失败 {FAILED} 项")
    sys.exit(1 if FAILED else 0)


if __name__ == "__main__":
    main()
