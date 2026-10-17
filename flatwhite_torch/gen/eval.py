# -*- coding: utf-8 -*-
"""生成式召回离线评估脚手架：同一离线集上对比生成式 vs 双塔基线。

评估协议（leave-one-out）：每条样本 = 用户历史 + 1 个目标 item，
生成式与基线在同一批样本、同一候选集上打分，指标 Recall@K / NDCG@K，
另附冷启动切片（目标 item 在冷启动集合内）。

用法：
    from flatwhite_torch.gen.eval import evaluate, format_report

    report = evaluate(
        gen_model=tiger, trie=trie, src_seqs=hist_sids,   # 生成式
        baselines={"dssm": dssm, "youtubednn": ytdnn},     # 双塔基线
        user_batch=user_batch, item_batch=item_batch,
        targets=target_item_idx, ks=(10, 50),
        cold_item_ids={3, 7, 11},
    )
    print(format_report(report))

约定：
- 生成式：src_seqs LongTensor (N, S)，用户历史 SID token 序列
  （词表约定：0=PAD, 1=BOS, 2=EOS, SID token 从 3 开始）；
  targets LongTensor (N,)，目标 item 在 trie/item 表中的序号。
- 双塔基线：任何带 `encode_user(batch) -> (N, D)` /
  `encode_item(batch) -> (M, D)` 的对象（DSSM / YouTubeDNN 均满足）；
  user_batch 覆盖 N 个用户，item_batch 覆盖全部 M 个候选 item，
  得分 = user_vec @ item_vec.T，取 top-K。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Set, Tuple

import torch


# ---------------------------------------------------------------- 指标
def recall_at_k(ranked: Sequence[int], target: int, k: int) -> float:
    """单相关 item 的 Recall@K：命中为 1，否则 0。"""
    return 1.0 if target in ranked[:k] else 0.0


def ndcg_at_k(ranked: Sequence[int], target: int, k: int) -> float:
    """单相关 item 的 NDCG@K（此时 IDCG恒为 1，NDCG = DCG）。"""
    try:
        pos = list(ranked[:k]).index(target)
    except ValueError:
        return 0.0
    return 1.0 / math.log2(pos + 2)


def _mean(xs: List[float]) -> float:
    return sum(xs) / len(xs) if xs else 0.0


def _device_of(model) -> torch.device:
    try:
        return next(model.parameters()).device
    except StopIteration:
        return torch.device("cpu")


# ---------------------------------------------------------------- 生成式评估
@torch.no_grad()
def evaluate_generative(model, trie, src_seqs: torch.Tensor,
                        targets: torch.Tensor,
                        ks: Sequence[int] = (10, 50),
                        beam_size: int = 50,
                        device: Optional[str] = None) -> Dict[int, Dict[str, float]]:
    """生成式召回评估：约束 beam search 生成 top-K，再算指标。

    model.generate(src, trie, beam_size) -> [(item_idx, score), ...]。
    """
    model.eval()
    ks = sorted(set(int(k) for k in ks))
    max_k = max(ks)
    beam_size = max(int(beam_size), max_k)
    dev = torch.device(device) if device else _device_of(model)
    src_seqs = src_seqs.to(dev)
    targets = targets.to(dev)

    per_k: Dict[int, Dict[str, List[float]]] = {
        k: {"recall": [], "ndcg": []} for k in ks
    }
    for i in range(src_seqs.shape[0]):
        ranked = [idx for idx, _ in
                  model.generate(src_seqs[i:i + 1], trie, beam_size=beam_size)]
        t = int(targets[i])
        for k in ks:
            per_k[k]["recall"].append(recall_at_k(ranked, t, k))
            per_k[k]["ndcg"].append(ndcg_at_k(ranked, t, k))
    return {k: {"recall@k": _mean(v["recall"]), "ndcg@k": _mean(v["ndcg"])}
            for k, v in per_k.items()}


# ---------------------------------------------------------------- 双塔基线评估
@torch.no_grad()
def evaluate_two_tower(model, user_batch: Dict[str, torch.Tensor],
                       item_batch: Dict[str, torch.Tensor],
                       targets: torch.Tensor,
                       ks: Sequence[int] = (10, 50),
                       device: Optional[str] = None) -> Dict[int, Dict[str, float]]:
    """双塔召回评估：user_vec @ item_vec.T 全量打分取 top-K。"""
    model.eval()
    ks = sorted(set(int(k) for k in ks))
    max_k = max(ks)
    dev = torch.device(device) if device else _device_of(model)
    user_batch = {k: v.to(dev) for k, v in user_batch.items()}
    item_batch = {k: v.to(dev) for k, v in item_batch.items()}
    targets = targets.to(dev)

    user_vec = model.encode_user(user_batch)    # (N, D)
    item_vec = model.encode_item(item_batch)    # (M, D)
    n_items = item_vec.shape[0]
    take = min(max_k, n_items)
    topk_idx = (user_vec @ item_vec.t()).topk(take, dim=1).indices  # (N, take)

    per_k: Dict[int, Dict[str, List[float]]] = {
        k: {"recall": [], "ndcg": []} for k in ks
    }
    for i in range(user_vec.shape[0]):
        ranked = topk_idx[i].tolist()
        t = int(targets[i])
        for k in ks:
            kk = min(k, take)
            per_k[k]["recall"].append(recall_at_k(ranked, t, kk))
            per_k[k]["ndcg"].append(ndcg_at_k(ranked, t, kk))
    return {k: {"recall@k": _mean(v["recall"]), "ndcg@k": _mean(v["ndcg"])}
            for k, v in per_k.items()}


# ---------------------------------------------------------------- 总装：全量 + 冷启动切片
def _slice(metrics_fn, mask: List[bool], *args, **kwargs):
    """对 targets 做 mask 切片后重跑指标函数。kwargs 里的 Tensor 按 mask 过滤。"""
    if not any(mask):
        return None
    idx = torch.tensor([i for i, m in enumerate(mask) if m])
    kw = dict(kwargs)
    for name in ("src_seqs", "targets"):
        if name in kw and torch.is_tensor(kw[name]):
            kw[name] = kw[name][idx]
    if "user_batch" in kw:
        kw["user_batch"] = {k: v[idx] for k, v in kw["user_batch"].items()}
    return metrics_fn(*args, **kw)


def evaluate(gen_model=None, trie=None, src_seqs: Optional[torch.Tensor] = None,
             baselines: Optional[Dict] = None,
             user_batch: Optional[Dict[str, torch.Tensor]] = None,
             item_batch: Optional[Dict[str, torch.Tensor]] = None,
             targets: Optional[torch.Tensor] = None,
             ks: Sequence[int] = (10, 50), beam_size: int = 50,
             cold_item_ids: Optional[Set[int]] = None,
             device: Optional[str] = None) -> Dict:
    """一站式对比评估，返回 report dict。

    report = {"ks": [...], "n_eval": N, "n_cold": C,
              "models": {"generative": {"all": {...}, "cold": {...} | None},
                         "dssm": {...}, ...}}
    """
    assert targets is not None, "targets 必填"
    ks = sorted(set(int(k) for k in ks))
    n = int(targets.shape[0])
    cold_mask = ([int(t) in (cold_item_ids or set()) for t in targets.tolist()])

    models: Dict[str, Dict] = {}
    if gen_model is not None:
        assert trie is not None and src_seqs is not None
        all_m = evaluate_generative(gen_model, trie, src_seqs, targets,
                                    ks=ks, beam_size=beam_size, device=device)
        cold_m = _slice(evaluate_generative, cold_mask, gen_model, trie,
                        src_seqs=src_seqs, targets=targets,
                        ks=ks, beam_size=beam_size, device=device)
        models["generative"] = {"all": all_m, "cold": cold_m}
    for name, m in (baselines or {}).items():
        assert user_batch is not None and item_batch is not None
        all_m = evaluate_two_tower(m, user_batch, item_batch, targets,
                                   ks=ks, device=device)
        cold_m = _slice(evaluate_two_tower, cold_mask, m,
                        user_batch=user_batch, item_batch=item_batch,
                        targets=targets, ks=ks, device=device)
        models[name] = {"all": all_m, "cold": cold_m}

    return {"ks": ks, "n_eval": n, "n_cold": sum(cold_mask), "models": models}


def format_report(report: Dict) -> str:
    """report -> 人可读的多行文本。"""
    lines = [f"[genrec-eval] n={report['n_eval']} cold={report['n_cold']}"]
    header = f"{'model':<12}{'slice':<6}" + "".join(
        f"{f'R@{k}':>10}{f'N@{k}':>10}" for k in report["ks"])
    lines.append(header)
    for name, entry in report["models"].items():
        for s in ("all", "cold"):
            m = entry[s]
            if m is None:
                continue
            row = f"{name:<12}{s:<6}" + "".join(
                f"{m[k]['recall@k']:>10.4f}{m[k]['ndcg@k']:>10.4f}"
                for k in report["ks"])
            lines.append(row)
    return "\n".join(lines)


__all__ = ["recall_at_k", "ndcg_at_k", "evaluate_generative",
           "evaluate_two_tower", "evaluate", "format_report"]
