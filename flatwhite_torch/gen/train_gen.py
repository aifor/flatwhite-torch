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


def build_sft_rows_from_features(
    user_item_seqs: List[List[int]],
    item_sids: Dict[int, List[int]],
    min_seq_len: int = 2,
) -> Tuple[List[List[List[int]]], Dict[str, int]]:
    """行为日志 + item SID 映射 → GenSFTDataset 的 seqs。

    输入：
        user_item_seqs: 每个用户的历史 item id 序列（时间升序）；
        item_sids: item_id → SID token 序列（L 个 token；通常由
            RQVAE.encode(item_embs) 再经 RQVAE.token_ids() 得到，
            token_id = 3 + level*K + code，0=PAD/1=BOS/2=EOS，
            见 docs/design_generative_rec.md §5）。
    输出：
        (seqs, stats)：seqs 与 GenSFTDataset 的输入格式一致
        （List[List[List[int]]]，用户→item→SID token）；
        stats 含 num_users / skipped_items（无 SID 而跳过的 item 数）
        / dropped_users（映射后过短丢弃的用户数）。
    逻辑（从 docs/runbook_gen_train.md §1.3 搬进代码）：
        每个用户的 item 序列逐个映射为 SID；缺失 SID 的 item 跳过；
        映射后长度 < min_seq_len 的用户丢弃。
    """
    seqs: List[List[List[int]]] = []
    skipped_items = 0
    dropped_users = 0
    for items in user_item_seqs:
        mapped: List[List[int]] = []
        for it in items:
            sid = item_sids.get(it)
            if sid is None:
                skipped_items += 1
                continue
            mapped.append(list(sid))
        if len(mapped) < min_seq_len:
            dropped_users += 1
            continue
        seqs.append(mapped)
    stats = {"num_users": len(seqs), "skipped_items": skipped_items,
             "dropped_users": dropped_users}
    return seqs, stats


def build_sft_rows_from_rqvae(
    user_item_seqs: List[List[int]],
    item_ids: List[int],
    item_embs: torch.Tensor,
    rqvae,
    min_seq_len: int = 2,
) -> Tuple[List[List[List[int]]], Dict[str, int]]:
    """端到端：item 内容 embedding → RQVAE 编码 → SFT seqs。

    item_ids[i] 对应 item_embs[i]；内部调 rqvae.encode +
    rqvae.token_ids() 得到 SID token，再调
    build_sft_rows_from_features 组装。
    """
    from .semantic_id import RQVAE  # 延迟导入，避免循环
    codes = rqvae.encode(item_embs)          # (N, L) codeword 下标
    tids = rqvae.token_ids(codes).tolist()   # (N, L) 全局 token_id
    item_sids = {iid: list(map(int, row))
                 for iid, row in zip(item_ids, tids)}
    return build_sft_rows_from_features(user_item_seqs, item_sids,
                                        min_seq_len=min_seq_len)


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
