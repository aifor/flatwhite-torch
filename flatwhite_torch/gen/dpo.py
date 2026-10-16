# -*- coding: utf-8 -*-
"""P1 DPO 偏好对齐：生成式召回的偏好微调。

自研实现，不强依赖 trl（CPU 可测；GPU 上也可用 trl.DPOTrainer，
见 docs/runbook_gen_train.md §2）。

偏好对语义（推荐场景）：
    prompt   = 用户历史 SID token 序列
    chosen   = 点击 item 的 SID token 序列（曝光且点击）
    rejected = 曝光未点击 item 的 SID token 序列（同一次曝光里的负样本）

DPO loss（Rafailov et al. 2023）：
    L = -log_sigmoid(beta * ((logp_pi(c) - logp_ref(c))
                                - (logp_pi(r) - logp_ref(r))))

reference model：SFT 模型的冻结深拷贝；`sync_ref_steps>0` 时定期
把 policy 参数同步给 ref（对 model-fs-chat SyncRefModelCallback 的落实；
默认 0 = 标准 DPO，ref 永不更新）。
"""

from __future__ import annotations

import argparse
import copy
import os
from typing import Dict, Iterator, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from ..train.callbacks import CallbackList, LoggingCallback
from .tiger import GenerativeRetrieval


def _flatten_one(seq) -> List[int]:
    """字段值可能是 token 列表，也可能是 item SID 列表（list of list），展平一层。"""
    if seq and isinstance(seq[0], (list, tuple)):
        return [t for it in seq for t in it]
    return list(seq)


class DPOPreferenceDataset(Dataset):
    """偏好对数据集。pairs: [{"prompt": [...], "chosen": [...], "rejected": [...]}, ...]。

    prompt 不含 BOS（collate 时自动加）；chosen / rejected 为单个 item 的
    SID token 序列。空 chosen/rejected 的 pair 会被丢弃。
    """

    def __init__(self, pairs: List[Dict[str, List[int]]],
                 bos_id: int = 1, pad_id: int = 0,
                 max_src_len: int = 512):
        self.bos_id = bos_id
        self.pad_id = pad_id
        self.max_src_len = max_src_len
        self.samples: List[Tuple[List[int], List[int], List[int]]] = []
        for p in pairs:
            prompt = _flatten_one(p["prompt"])[-max_src_len:]
            chosen = _flatten_one(p["chosen"])
            rejected = _flatten_one(p["rejected"])
            if not chosen or not rejected:
                continue
            self.samples.append(([bos_id] + prompt, chosen, rejected))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]

    @classmethod
    def from_rows(cls, rows: List[Dict], fields: Optional[Dict[str, str]] = None,
                  **kw) -> "DPOPreferenceDataset":
        """从行式 dict 列表构造。fields: {"prompt": 列名, "chosen": 列名, "rejected": 列名}。"""
        fields = fields or {"prompt": "prompt", "chosen": "chosen",
                            "rejected": "rejected"}
        pairs = [{"prompt": r[fields["prompt"]],
                  "chosen": r[fields["chosen"]],
                  "rejected": r[fields["rejected"]]} for r in rows]
        return cls(pairs, **kw)

    @classmethod
    def from_parser(cls, parser, fields: Dict[str, str],
                    batch_rows: int = 4096,
                    **kw) -> "DPOPreferenceDataset":
        """从 io parser（parquet/TFRecord/Avro）读偏好对。

        parser.iter_batches 产出列式 Dict[str, list]，此处转成行式再组 pair。
        字段值应为 SID token 序列（list[int]）或 item SID 列表（list[list[int]]）。
        """
        pairs: List[Dict[str, List[int]]] = []
        for cols in parser.iter_batches(batch_rows):
            n = len(next(iter(cols.values())))
            for i in range(n):
                pairs.append({
                    "prompt": cols[fields["prompt"]][i],
                    "chosen": cols[fields["chosen"]][i],
                    "rejected": cols[fields["rejected"]][i],
                })
        return cls(pairs, **kw)


def collate_dpo(batch: List[Tuple[List[int], List[int], List[int]]],
                pad_id: int = 0) -> Dict[str, torch.Tensor]:
    """(src, chosen, rejected) 分别 pad。"""
    srcs, chs, rjs = zip(*batch)

    def _pad(seqs):
        m = max(len(s) for s in seqs)
        return torch.tensor([s + [pad_id] * (m - len(s)) for s in seqs],
                            dtype=torch.long)

    return {"src": _pad(srcs), "chosen": _pad(chs), "rejected": _pad(rjs)}


class DPOTrainer:
    """生成式召回的 DPO 训练器（自研，不依赖 trl）。"""

    def __init__(self, policy: GenerativeRetrieval,
                 ref_model: Optional[GenerativeRetrieval] = None,
                 beta: float = 0.1,
                 optimizer: Optional[torch.optim.Optimizer] = None,
                 lr: float = 1e-4,
                 device: str = "cpu",
                 callbacks: Optional[CallbackList] = None,
                 sync_ref_steps: int = 0,
                 grad_clip: float = 1.0):
        self.policy = policy
        if ref_model is None:
            ref_model = copy.deepcopy(policy)
        self.ref_model = ref_model
        self.ref_model.eval()
        for p in self.ref_model.parameters():
            p.requires_grad_(False)
        self.beta = beta
        self.optimizer = optimizer or torch.optim.Adam(policy.parameters(),
                                                       lr=lr)
        self.device = device
        self.callbacks = callbacks or CallbackList([LoggingCallback()])
        self.sync_ref_steps = sync_ref_steps
        self.grad_clip = grad_clip
        self.global_step = 0

    def sync_ref(self) -> None:
        """把 policy 参数同步给 reference model（SyncRefModelCallback 语义）。"""
        self.ref_model.load_state_dict(self.policy.state_dict())

    def dpo_loss(self, src: torch.Tensor, chosen: torch.Tensor,
                 rejected: torch.Tensor) -> Tuple[torch.Tensor, Dict]:
        """返回 (loss, stats)。stats 含 reward_acc / margin 等诊断量。"""
        pi_c = self.policy.sequence_logprob(src, chosen)
        pi_r = self.policy.sequence_logprob(src, rejected)
        with torch.no_grad():
            self.ref_model.eval()
            ref_c = self.ref_model.sequence_logprob(src, chosen)
            ref_r = self.ref_model.sequence_logprob(src, rejected)
        logits = self.beta * ((pi_c - ref_c) - (pi_r - ref_r))
        loss = -F.logsigmoid(logits).mean()
        stats = {
            "reward_acc": (logits > 0).float().mean().item(),
            "margin": (pi_c - pi_r).mean().item(),          # policy 的偏好间隔
            "ref_margin": (ref_c - ref_r).mean().item(),
            "logit_mean": logits.mean().item(),
        }
        return loss, stats

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict:
        self.policy.train()
        src = batch["src"].to(self.device)
        chosen = batch["chosen"].to(self.device)
        rejected = batch["rejected"].to(self.device)
        loss, stats = self.dpo_loss(src, chosen, rejected)
        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(self.policy.parameters(),
                                            self.grad_clip)
        self.optimizer.step()
        self.global_step += 1
        if self.sync_ref_steps and self.global_step % self.sync_ref_steps == 0:
            self.sync_ref()
        stats["loss"] = loss.item()
        return stats

    def train(self, loader: DataLoader, epochs: int = 3) -> Dict:
        """训练主循环，Callback 状态与 train_sft 对齐。"""
        state: Dict = {"model": self.policy, "optimizer": self.optimizer,
                       "metrics": {}}
        self.callbacks.on_train_begin(state)
        for epoch in range(epochs):
            state["epoch"] = epoch
            self.callbacks.on_epoch_begin(state)
            tot = {"loss": 0.0, "reward_acc": 0.0, "margin": 0.0}
            nb = 0
            for batch in loader:
                stats = self.train_step(batch)
                for k in tot:
                    tot[k] += stats[k]
                nb += 1
                state["batch_loss"] = stats["loss"]
                self.callbacks.on_batch_end(state)
                if state.get("stop_training"):
                    break
            state["loss"] = tot["loss"] / max(nb, 1)
            state["metrics"] = {k: tot[k] / max(nb, 1)
                                for k in ("reward_acc", "margin")}
            self.callbacks.on_epoch_end(state)
            if state.get("stop_training"):
                break
        self.callbacks.on_train_end(state)
        return state


def _synthetic_pairs(n: int = 200, sid_len: int = 3, vocab: int = 64,
                     seed: int = 0) -> List[Dict[str, List[int]]]:
    """冒烟用合成偏好对：chosen 固定模式，rejected 随机。"""
    import random
    rnd = random.Random(seed)
    pairs = []
    for _ in range(n):
        prompt = [rnd.randint(3, vocab - 1)
                  for _ in range(rnd.randint(3, 12))]
        chosen = [10, 11, 12][:sid_len]
        rejected = [rnd.randint(3, vocab - 1) for _ in range(sid_len)]
        pairs.append({"prompt": prompt, "chosen": chosen,
                      "rejected": rejected})
    return pairs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocab-size", type=int, default=64)
    ap.add_argument("--sid-len", type=int, default=3)
    ap.add_argument("--pairs", type=int, default=200,
                    help="合成偏好对数量（冒烟；真实数据走 from_parser）")
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--sync-ref-steps", type=int, default=0)
    ap.add_argument("--save-dir", default="./checkpoints_gen_dpo")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    policy = GenerativeRetrieval(vocab_size=args.vocab_size,
                                 d_model=64).to(device)
    ds = DPOPreferenceDataset(_synthetic_pairs(args.pairs, args.sid_len,
                                               args.vocab_size))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate_dpo)
    trainer = DPOTrainer(policy, beta=args.beta, lr=args.lr, device=device,
                         sync_ref_steps=args.sync_ref_steps)
    state = trainer.train(loader, epochs=args.epochs)
    os.makedirs(args.save_dir, exist_ok=True)
    policy.save(os.path.join(args.save_dir, "gen_dpo.pt"),
                config={"vocab_size": args.vocab_size,
                        "beta": args.beta})
    m = state["metrics"]
    print(f"done loss={state['loss']:.4f} "
          f"reward_acc={m['reward_acc']:.3f} margin={m['margin']:.3f}")


if __name__ == "__main__":
    main()
