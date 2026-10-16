# -*- coding: utf-8 -*-
"""P0 生成式召回 SFT 训练入口。

数据：用户历史 SID token 序列。样本 (src, tgt)：
    src = [BOS] + 历史 item 的 SID 依次展开（截断到 max_src_len）
    tgt = 下一个 item 的 L 个 SID token
loss = GenerativeRetrieval.compute_loss 的 CE。

训练循环复用 train/callbacks.py 的 Callback 机制
（Logging / Checkpoint / EarlyStopping / TensorBoard 均可直接挂）。
deepspeed/accelerate 走 docs/runbook_gen_train.md（GPU）。
"""

from __future__ import annotations

import argparse
import os
from typing import Dict, List, Optional, Tuple

import torch
from torch.utils.data import DataLoader, Dataset

from ..train.callbacks import CallbackList, LoggingCallback
from .tiger import GenerativeRetrieval


class GenSFTDataset(Dataset):
    """用户序列 -> (src, tgt)。seqs: List[List[List[int]]]，
    每个用户是 item 序列，每个 item 是 L 个 token 的 SID。"""

    def __init__(self, seqs: List[List[List[int]]],
                 bos_id: int = 1, pad_id: int = 0,
                 max_src_len: int = 512):
        self.bos_id = bos_id
        self.pad_id = pad_id
        self.max_src_len = max_src_len
        self.samples: List[Tuple[List[int], List[int]]] = []
        for items in seqs:
            if len(items) < 2:
                continue
            for i in range(1, len(items)):
                hist = [t for it in items[:i] for t in it]
                src = [bos_id] + hist[-max_src_len:]
                self.samples.append((src, list(items[i])))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        return self.samples[i]


def collate_gen(batch: List[Tuple[List[int], List[int]]],
                pad_id: int = 0) -> Dict[str, torch.Tensor]:
    srcs, tgts = zip(*batch)
    ms = max(len(s) for s in srcs)
    mt = max(len(t) for t in tgts)
    src = torch.tensor([s + [pad_id] * (ms - len(s)) for s in srcs],
                       dtype=torch.long)
    tgt = torch.tensor([t + [pad_id] * (mt - len(t)) for t in tgts],
                       dtype=torch.long)
    return {"src": src, "tgt": tgt}


def train_sft(model: GenerativeRetrieval, loader: DataLoader,
              optimizer: torch.optim.Optimizer,
              epochs: int = 3, device: str = "cpu",
              callbacks: Optional[CallbackList] = None,
              grad_clip: float = 1.0) -> Dict:
    """SFT 训练主循环，Callback 状态与 train/train.py 对齐。"""
    callbacks = callbacks or CallbackList([LoggingCallback()])
    state: Dict = {"model": model, "optimizer": optimizer, "metrics": {}}
    callbacks.on_train_begin(state)
    for epoch in range(epochs):
        model.train()
        total, nb = 0.0, 0
        state["epoch"] = epoch
        callbacks.on_epoch_begin(state)
        for batch in loader:
            src = batch["src"].to(device)
            tgt = batch["tgt"].to(device)
            loss = model.compute_loss(src, tgt)
            optimizer.zero_grad()
            loss.backward()
            if grad_clip:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total += loss.item()
            nb += 1
            state["batch_loss"] = loss.item()
            callbacks.on_batch_end(state)
            if state.get("stop_training"):
                break
        state["loss"] = total / max(nb, 1)
        callbacks.on_epoch_end(state)
        if state.get("stop_training"):
            break
    callbacks.on_train_end(state)
    return state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True,
                    help="SID 序列 pt 文件：{'seqs': List[List[List[int]]], "
                         "'vocab_size': int, 'sid_len': int}")
    ap.add_argument("--vocab-size", type=int, default=0)
    ap.add_argument("--sid-len", type=int, default=3)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-src-len", type=int, default=512)
    ap.add_argument("--save-dir", default="./checkpoints_gen")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    payload = torch.load(args.data, map_location="cpu", weights_only=False)
    vocab_size = args.vocab_size or payload["vocab_size"]
    model = GenerativeRetrieval(vocab_size=vocab_size, d_model=args.d_model,
                                num_encoder_layers=args.layers,
                                num_decoder_layers=args.layers).to(device)
    ds = GenSFTDataset(payload["seqs"], max_src_len=args.max_src_len)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=collate_gen)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    cbs = CallbackList([LoggingCallback()])
    # 训练时存 ckpt 的例子：cbs.callbacks.append(CheckpointCallback(args.save_dir))
    state = train_sft(model, loader, opt, epochs=args.epochs,
                      device=device, callbacks=cbs)
    os.makedirs(args.save_dir, exist_ok=True)
    model.save(os.path.join(args.save_dir, "gen_sft.pt"),
               config={"vocab_size": vocab_size,
                       "d_model": args.d_model,
                       "num_encoder_layers": args.layers,
                       "num_decoder_layers": args.layers,
                       "sid_len": args.sid_len})
    print(f"done loss={state['loss']:.4f}")


if __name__ == "__main__":
    main()
