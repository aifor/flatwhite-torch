# -*- coding: utf-8 -*-
"""gen/ 生成式推荐 P0 测试：RQ-VAE、Trie 约束、生成式召回冒烟。"""

import torch

from flatwhite_torch.gen import (
    GEN_MODELS,
    RQVAE,
    HierarchicalKMeans,
    GenerativeRetrieval,
    build_trie,
    find_all_linear_names,
)
from flatwhite_torch.gen.constrained import (
    allowed_tokens, beam_to_items, constrained_beam_search, sid_to_item)
from flatwhite_torch.gen.train_gen import (
    GenSFTDataset, collate_gen, train_sft)


def _clustered_embs(n=240, d=16, n_clusters=4, seed=0):
    g = torch.Generator().manual_seed(seed)
    centers = torch.randn(n_clusters, d, generator=g) * 3.0
    labels = torch.randint(0, n_clusters, (n,), generator=g)
    return centers[labels] + torch.randn(n, d, generator=g) * 0.3, labels


def test_rqvae_recon_improves():
    torch.manual_seed(0)
    x, _ = _clustered_embs()
    rq = RQVAE(input_dim=16, latent_dim=8, num_levels=2, codebook_size=16,
               hidden_dims=[32], ema_decay=0.95)
    with torch.no_grad():
        before = ((rq.decode(rq.encode(x)) - x) ** 2).mean().item()
    rq.fit(x, epochs=25, batch_size=64)
    with torch.no_grad():
        after = ((rq.decode(rq.encode(x)) - x) ** 2).mean().item()
    assert after < before, f"{after} !< {before}"
    assert after < 0.5 * x.var().item()


def test_rqvae_error_decreases_with_levels():
    torch.manual_seed(1)
    x, _ = _clustered_embs()
    rq = RQVAE(input_dim=16, latent_dim=8, num_levels=3, codebook_size=16,
               hidden_dims=[32], ema_decay=0.95)
    rq.fit(x, epochs=25, batch_size=64)
    with torch.no_grad():
        codes = rq.encode(x)
        e1 = ((rq.decode(codes, n_levels=1) - x) ** 2).mean().item()
        e3 = ((rq.decode(codes, n_levels=3) - x) ** 2).mean().item()
    assert e3 < e1, f"L3({e3}) !< L1({e1})"


def test_rqvae_prefix_sharing():
    torch.manual_seed(2)
    x, labels = _clustered_embs(n_clusters=4)
    rq = RQVAE(input_dim=16, latent_dim=8, num_levels=2, codebook_size=16,
               hidden_dims=[32], ema_decay=0.95)
    rq.fit(x, epochs=25, batch_size=64)
    with torch.no_grad():
        codes = rq.encode(x)
    # 同簇共享 level-0 code 的比例
    same = 0
    total = 0
    for c in range(4):
        idx = (labels == c).nonzero().squeeze(1)
        c0 = codes[idx, 0]
        top = c0.mode().values.item()
        same += (c0 == top).sum().item()
        total += len(idx)
    assert same / total > 0.7, f"prefix sharing {same/total:.2f}"


def test_hier_kmeans_prefix_sharing():
    torch.manual_seed(3)
    x, labels = _clustered_embs(n_clusters=4)
    hk = HierarchicalKMeans(num_levels=2, branching=4, iters=20).fit(x)
    codes = hk.encode(x)
    same = sum((codes[labels == c, 0].mode().values.item()
                == codes[labels == c, 0]).sum().item() for c in range(4))
    assert same / len(x) > 0.7


def test_trie_allowed_and_lookup():
    sids = [(3, 10, 5), (3, 10, 7), (4, 2, 9)]
    trie = build_trie(sids)
    assert set(allowed_tokens(trie, [])) == {3, 4}
    assert set(allowed_tokens(trie, [3])) == {10}
    assert allowed_tokens(trie, [99]) is None
    assert sid_to_item(trie, [3, 10, 7]) == 1
    assert sid_to_item(trie, [3, 10, 8]) is None


def _random_step_fn(vocab, seed=0):
    g = torch.Generator().manual_seed(seed)

    def fn(prefix_batch):
        b = prefix_batch.shape[0]
        return torch.randn(b, vocab, generator=g).log_softmax(-1)
    return fn


def test_constrained_beam_always_valid():
    torch.manual_seed(4)
    L, K = 3, 8
    sids = set()
    while len(sids) < 60:
        sids.add(tuple(3 + l * K + torch.randint(0, K, (1,)).item()
                       for l in range(L)))
    sids = list(sids)
    trie = build_trie(sids)
    vocab = 3 + L * K
    valid = set(sids)
    for trial in range(100):
        beams = constrained_beam_search(
            _random_step_fn(vocab, seed=trial), trie, beam_size=8,
            max_len=L, bos_id=1)
        items = beam_to_items(trie, beams, top_n=8)
        assert items, "beam 为空"
        for toks, _ in beams[:4]:
            assert tuple(toks) in valid, f"非法 SID: {toks}"


def test_genretrieval_forward_and_generate():
    torch.manual_seed(5)
    L, K, V = 3, 8, 3 + 3 * 8
    sids = [tuple(3 + l * K + torch.randint(0, K, (1,)).item()
                  for l in range(L)) for _ in range(30)]
    trie = build_trie(sids)
    model = GenerativeRetrieval(vocab_size=V, d_model=32, nhead=4,
                                num_encoder_layers=1, num_decoder_layers=1,
                                dim_feedforward=64)
    src = torch.randint(3, V, (4, 12))
    tgt = torch.randint(3, V, (4, L))
    loss = model.compute_loss(src, tgt)
    assert loss.isfinite().item()
    out = model.generate(src, trie, beam_size=5, max_len=L)
    assert out, "generate 为空"
    assert all(0 <= i < 30 for i, _ in out)


def test_train_sft_smoke():
    torch.manual_seed(6)
    L, K, V = 2, 8, 3 + 2 * 8
    seqs = [[list(3 + l * K + torch.randint(0, K, (1,)).item()
             for l in range(L)) for _ in range(6)] for _ in range(8)]
    # seqs: 8 个用户 x 6 个 item x L token
    ds = GenSFTDataset(seqs, max_src_len=32)
    assert len(ds) > 0
    from torch.utils.data import DataLoader
    loader = DataLoader(ds, batch_size=4, collate_fn=collate_gen)
    model = GenerativeRetrieval(vocab_size=V, d_model=32, nhead=4,
                                num_encoder_layers=1, num_decoder_layers=1,
                                dim_feedforward=64)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    state = train_sft(model, loader, opt, epochs=1, device="cpu")
    assert state["loss"] > 0 and torch.isfinite(
        torch.tensor(state["loss"]))


def test_lora_utils():
    m = GenerativeRetrieval(vocab_size=32, d_model=32, nhead=4,
                            num_encoder_layers=1, num_decoder_layers=1,
                            dim_feedforward=64)
    names = find_all_linear_names(m)
    assert "out_proj" in names and "linear1" in names
    assert "lm_head" not in names and "tok_emb" not in names
    lora, total = __import__(
        "flatwhite_torch.gen.lora_utils", fromlist=["x"]).count_lora_params(
        m, rank=8, target_modules=names)
    assert 0 < lora < total


def test_gen_registry():
    assert "tiger" in GEN_MODELS
    assert "rqvae" in GEN_MODELS
    assert "hier_kmeans" in GEN_MODELS
    assert GEN_MODELS.get("tiger") is GenerativeRetrieval


def test_build_sft_rows_from_features():
    from flatwhite_torch.gen.train_gen import (
        build_sft_rows_from_features, build_sft_rows_from_rqvae,
        GenSFTDataset)
    user_item_seqs = [[10, 20, 30], [40, 50], [60]]
    item_sids = {10: [3, 4, 5], 20: [3, 4, 9], 30: [7, 8, 9],
                 40: [3, 4, 5]}  # 50、60 无 SID
    seqs, stats = build_sft_rows_from_features(user_item_seqs, item_sids)
    assert seqs[0] == [[3, 4, 5], [3, 4, 9], [7, 8, 9]]
    assert stats["skipped_items"] == 2  # 50、60
    assert stats["dropped_users"] == 2  # [40]、[] 映射后过短
    assert stats["num_users"] == 1
    ds = GenSFTDataset(seqs)
    assert len(ds) == 2  # 3 个 item → 2 个 (src, tgt) 样本
    src, tgt = ds[0]
    assert tgt == [3, 4, 9] and src[0] == 1  # BOS 开头


def test_build_sft_rows_from_rqvae():
    from flatwhite_torch.gen.train_gen import build_sft_rows_from_rqvae
    torch.manual_seed(0)
    rq = RQVAE(input_dim=8, latent_dim=4, num_levels=2, codebook_size=8)
    item_ids = [101, 102, 103]
    embs = torch.randn(3, 8)
    user_item_seqs = [[101, 102, 103]]
    seqs, stats = build_sft_rows_from_rqvae(
        user_item_seqs, item_ids, embs, rq)
    assert stats["num_users"] == 1 and stats["skipped_items"] == 0
    assert len(seqs[0]) == 3
    for sid in seqs[0]:
        assert len(sid) == 2
        assert all(3 <= t < 3 + 2 * 8 for t in sid)  # token 编号约定
