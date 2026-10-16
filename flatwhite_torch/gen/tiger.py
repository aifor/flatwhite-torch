# -*- coding: utf-8 -*-
"""TIGER-like 生成式召回：encoder-decoder Transformer，自研小实现。

输入用户历史 semantic ID token 序列，自回归生成下一个 item 的 SID。
不依赖 transformers，保证 CPU 可跑；P2 切 SLM 时再走 transformers。

词表约定见 docs/design_generative_rec.md §5：
    0=PAD, 1=BOS, 2=EOS, SID token 从 3 开始（3 + level*K + code）。
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .constrained import (TrieNode, beam_to_items, constrained_beam_search)


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, d_model: int, max_len: int = 2048):
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        pos = torch.arange(max_len).unsqueeze(1).float()
        div = torch.exp(torch.arange(0, d_model, 2).float()
                        * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(pos * div)
        pe[:, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe.unsqueeze(0))  # (1, max_len, D)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.pe[:, :x.shape[1]]


class GenerativeRetrieval(nn.Module):
    """生成式召回：seq2seq 生成下一个 item 的 semantic ID。"""

    def __init__(self, vocab_size: int, d_model: int = 128, nhead: int = 4,
                 num_encoder_layers: int = 2, num_decoder_layers: int = 2,
                 dim_feedforward: int = 256, dropout: float = 0.1,
                 pad_id: int = 0, bos_id: int = 1, eos_id: int = 2,
                 max_len: int = 2048):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.pad_id = pad_id
        self.bos_id = bos_id
        self.eos_id = eos_id

        self.tok_emb = nn.Embedding(vocab_size, d_model, padding_idx=pad_id)
        self.pos = SinusoidalPositionalEncoding(d_model, max_len)
        self.dropout = nn.Dropout(dropout)

        enc_layer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_encoder_layers)
        dec_layer = nn.TransformerDecoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True)
        self.decoder = nn.TransformerDecoder(dec_layer, num_decoder_layers)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        """src: (B, S) -> memory (B, S, D)。"""
        x = self.dropout(self.pos(self.tok_emb(src)))
        pad_mask = src == self.pad_id
        return self.encoder(x, src_key_padding_mask=pad_mask)

    def _causal_mask(self, t: int, device) -> torch.Tensor:
        return nn.Transformer.generate_square_subsequent_mask(t).to(device)

    def decode_logits(self, memory: torch.Tensor, src: torch.Tensor,
                      tgt: torch.Tensor) -> torch.Tensor:
        """tgt: (B, T) -> logits (B, T, V)。"""
        x = self.dropout(self.pos(self.tok_emb(tgt)))
        tgt_mask = self._causal_mask(tgt.shape[1], tgt.device)
        tgt_pad = tgt == self.pad_id
        src_pad = src == self.pad_id
        h = self.decoder(x, memory, tgt_mask=tgt_mask,
                         tgt_key_padding_mask=tgt_pad,
                         memory_key_padding_mask=src_pad)
        return self.lm_head(h)

    def forward(self, src: torch.Tensor,
                tgt_input: torch.Tensor) -> torch.Tensor:
        """训练前向：logits (B, T, V)。tgt_input = [BOS] + target[:-1]。"""
        memory = self.encode(src)
        return self.decode_logits(memory, src, tgt_input)

    def compute_loss(self, src: torch.Tensor,
                     tgt: torch.Tensor) -> torch.Tensor:
        """SFT loss：teacher forcing + CE（忽略 PAD）。tgt: (B, T) 目标 token。"""
        bos = torch.full((tgt.shape[0], 1), self.bos_id,
                         dtype=torch.long, device=tgt.device)
        tgt_input = torch.cat([bos, tgt[:, :-1]], dim=1)
        logits = self.forward(src, tgt_input)                    # (B, T, V)
        return F.cross_entropy(logits.reshape(-1, self.vocab_size),
                               tgt.reshape(-1), ignore_index=self.pad_id)

    @torch.no_grad()
    def generate(self, src: torch.Tensor, trie: TrieNode, beam_size: int = 20,
                 max_len: int = 3,
                 device: Optional[str] = None) -> List[Tuple[int, float]]:
        """约束生成：返回 [(item_idx, score), ...]，必为库内合法 item。"""
        self.eval()
        device = device or str(src.device)
        src = src.to(device)
        memory = self.encode(src[:1])  # 单样本生成；batch 版调用方循环
        src_pad = src[:1] == self.pad_id

        def step_fn(prefix_batch: torch.Tensor) -> torch.Tensor:
            # prefix_batch: (B, t)，含 BOS；只取最后一步的 logits
            x = self.dropout(self.pos(self.tok_emb(prefix_batch)))
            t = prefix_batch.shape[1]
            tgt_mask = self._causal_mask(t, prefix_batch.device)
            tgt_pad = prefix_batch == self.pad_id
            mem = memory.expand(prefix_batch.shape[0], -1, -1)
            mem_pad = src_pad.expand(prefix_batch.shape[0], -1)
            h = self.decoder(x, mem, tgt_mask=tgt_mask,
                             tgt_key_padding_mask=tgt_pad,
                             memory_key_padding_mask=mem_pad)
            return self.lm_head(h[:, -1]).log_softmax(dim=-1)

        beams = constrained_beam_search(
            step_fn, trie, beam_size=beam_size, max_len=max_len,
            bos_id=self.bos_id, device=device)
        return beam_to_items(trie, beams, top_n=beam_size)

    def sequence_logprob(self, src: torch.Tensor,
                         tgt: torch.Tensor) -> torch.Tensor:
        """teacher-forcing 下 tgt 序列的 log prob 求和（忽略 PAD），返回 (B,)。

        DPO 需要分别计算 policy / reference 在 chosen / rejected 上的
        序列级 log prob，抽成独立方法供 gen/dpo.py 复用。
        """
        bos = torch.full((tgt.shape[0], 1), self.bos_id,
                         dtype=torch.long, device=tgt.device)
        tgt_input = torch.cat([bos, tgt[:, :-1]], dim=1)
        logits = self.forward(src, tgt_input)                    # (B, T, V)
        logp = F.log_softmax(logits, dim=-1)
        tok_logp = logp.gather(-1, tgt.clamp(min=0).unsqueeze(-1)).squeeze(-1)
        mask = (tgt != self.pad_id).float()
        return (tok_logp * mask).sum(dim=1)                      # (B,)

    def save(self, path: str, config: Optional[Dict] = None) -> None:
        torch.save({"state_dict": self.state_dict(),
                    "config": config or {}}, path)

    @classmethod
    def load(cls, path: str, config: Dict,
             map_location="cpu") -> "GenerativeRetrieval":
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(config["vocab_size"], **{k: v for k, v in config.items()
                                         if k != "vocab_size"})
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m
