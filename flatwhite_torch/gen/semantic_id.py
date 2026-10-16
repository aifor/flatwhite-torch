# -*- coding: utf-8 -*-
"""Semantic ID 构建：RQ-VAE 残差量化 + HierarchicalKMeans 备选。

把 item 的内容 embedding 逐级残差量化为 codeword tuple (c1, ..., cL)，
相似 item 共享前缀 token。token_id 编号约定见 docs/design_generative_rec.md §5：
    token_id = 3 + level * K + code   (0=PAD, 1=BOS, 2=EOS)

CPU 可跑，零新增依赖。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def _mlp(dims: List[int]) -> nn.Sequential:
    layers = []
    for i in range(len(dims) - 1):
        layers.append(nn.Linear(dims[i], dims[i + 1]))
        if i < len(dims) - 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


class RQVAE(nn.Module):
    """残差量化 VAE（简化版：MLP encoder/decoder + EMA 码本更新）。

    用法：
        rq = RQVAE(input_dim=64, latent_dim=32, num_levels=3, codebook_size=256)
        rq.fit(item_embs, epochs=20)          # 训练码本
        codes = rq.encode(item_embs)          # (N, L) long
        rec = rq.decode(codes)                # (N, input_dim)
    """

    def __init__(self, input_dim: int, latent_dim: int = 32,
                 num_levels: int = 3, codebook_size: int = 256,
                 hidden_dims: Optional[List[int]] = None,
                 beta: float = 0.25, ema_decay: float = 0.99,
                 eps: float = 1e-5):
        super().__init__()
        hidden_dims = hidden_dims or [128]
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.num_levels = num_levels
        self.codebook_size = codebook_size
        self.beta = beta
        self.ema_decay = ema_decay
        self.eps = eps

        self.encoder = _mlp([input_dim] + hidden_dims + [latent_dim])
        self.decoder = _mlp([latent_dim] + hidden_dims + [input_dim])

        # 码本与 EMA 统计量（buffer，不进优化器）
        self.register_buffer(
            "codebook",
            torch.randn(num_levels, codebook_size, latent_dim) * 0.1)
        self.register_buffer(
            "ema_cluster_size",
            torch.zeros(num_levels, codebook_size))
        self.register_buffer(
            "ema_embed_avg",
            torch.zeros(num_levels, codebook_size, latent_dim))

    @torch.no_grad()
    def _quantize(self, z: torch.Tensor
                  ) -> Tuple[torch.Tensor, torch.Tensor, List[torch.Tensor]]:
        """逐级残差量化。返回 (quant, codes, residuals)，quant=(B,D)，codes=(B,L)。"""
        residual = z
        quant = torch.zeros_like(z)
        codes, residuals = [], []
        for l in range(self.num_levels):
            cb = self.codebook[l]                              # (K, D)
            dist = (residual.pow(2).sum(1, keepdim=True)
                    - 2 * residual @ cb.t()
                    + cb.pow(2).sum(1))                        # (B, K)
            idx = dist.argmin(dim=1)                           # (B,)
            q = cb[idx]                                        # (B, D)
            codes.append(idx)
            residuals.append(residual)
            quant = quant + q
            residual = residual - q
        return quant, torch.stack(codes, dim=1), residuals

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        quant, codes, _ = self._quantize(z)
        # straight-through：前向用量化值，反向走 encoder
        quant_st = z + (quant - z).detach()
        x_hat = self.decoder(quant_st)
        loss_recon = F.mse_loss(x_hat, x)
        loss_commit = F.mse_loss(z, quant.detach())
        return loss_recon + self.beta * loss_commit, codes

    @torch.no_grad()
    def _ema_update(self, residuals: List[torch.Tensor],
                    codes: torch.Tensor) -> None:
        for l in range(self.num_levels):
            idx = codes[:, l]                                  # (B,)
            one_hot = F.one_hot(idx, self.codebook_size).float()  # (B, K)
            n = one_hot.sum(0)                                 # (K,)
            embed_sum = one_hot.t() @ residuals[l]             # (K, D)
            d = self.ema_decay
            self.ema_cluster_size[l].mul_(d).add_(n, alpha=1 - d)
            self.ema_embed_avg[l].mul_(d).add_(embed_sum, alpha=1 - d)
            # Laplace 平滑，避免除零
            n_smooth = self.ema_cluster_size[l] + self.eps
            self.codebook[l].copy_(
                self.ema_embed_avg[l] / n_smooth.unsqueeze(1))

    def fit(self, embs: torch.Tensor, epochs: int = 20,
            batch_size: int = 1024, lr: float = 1e-3,
            verbose: bool = False) -> List[float]:
        """训练码本。embs: (N, input_dim)。返回每 epoch 平均 loss。"""
        self.train()
        opt = torch.optim.Adam(
            list(self.encoder.parameters()) + list(self.decoder.parameters()),
            lr=lr)
        n = embs.shape[0]
        history = []
        for ep in range(epochs):
            perm = torch.randperm(n)
            total, nb = 0.0, 0
            for i in range(0, n, batch_size):
                x = embs[perm[i:i + batch_size]]
                loss, _ = self.forward(x)
                opt.zero_grad()
                loss.backward()
                opt.step()
                with torch.no_grad():
                    z = self.encoder(x)
                    _, codes, residuals = self._quantize(z)
                    self._ema_update(residuals, codes)
                total += loss.item()
                nb += 1
            history.append(total / max(nb, 1))
            if verbose:
                print(f"[RQVAE] epoch={ep} loss={history[-1]:.4f}")
        return history

    @torch.no_grad()
    def encode(self, embs: torch.Tensor) -> torch.Tensor:
        """(N, input_dim) -> (N, L) long，codeword 下标。"""
        self.eval()
        z = self.encoder(embs)
        _, codes, _ = self._quantize(z)
        return codes

    @torch.no_grad()
    def decode(self, codes: torch.Tensor,
               n_levels: Optional[int] = None) -> torch.Tensor:
        """(N, L) -> (N, input_dim)。n_levels 可只用前若干级（看重构误差随层数下降）。"""
        self.eval()
        n_levels = n_levels or self.num_levels
        quant = torch.zeros(codes.shape[0], self.latent_dim)
        for l in range(n_levels):
            quant = quant + self.codebook[l][codes[:, l]]
        return self.decoder(quant)

    def token_ids(self, codes: torch.Tensor, base: int = 3) -> torch.Tensor:
        """codeword 下标 -> 全局 token_id：token_id = base + level*K + code。"""
        levels = torch.arange(self.num_levels).unsqueeze(0) * self.codebook_size
        return base + levels + codes

    def save(self, path: str) -> None:
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "input_dim": self.input_dim,
                "latent_dim": self.latent_dim,
                "num_levels": self.num_levels,
                "codebook_size": self.codebook_size,
            },
        }, path)

    @classmethod
    def load(cls, path: str, map_location="cpu") -> "RQVAE":
        ckpt = torch.load(path, map_location=map_location, weights_only=False)
        m = cls(**ckpt["config"])
        m.load_state_dict(ckpt["state_dict"])
        m.eval()
        return m


def _kmeans_torch(x: torch.Tensor, k: int, iters: int = 20,
                  seed: int = 0) -> Tuple[torch.Tensor, torch.Tensor]:
    """极简 Lloyd k-means。返回 (labels (N,), centroids (k, D))。"""
    g = torch.Generator().manual_seed(seed)
    n = x.shape[0]
    idx = torch.randperm(n, generator=g)[:k]
    centroids = x[idx].clone()
    labels = torch.zeros(n, dtype=torch.long)
    for _ in range(iters):
        dist = (x.pow(2).sum(1, keepdim=True)
                - 2 * x @ centroids.t()
                + centroids.pow(2).sum(1))
        labels = dist.argmin(dim=1)
        for j in range(k):
            m = labels == j
            if m.any():
                centroids[j] = x[m].mean(dim=0)
    return labels, centroids


class HierarchicalKMeans:
    """层级 k-means 备选：RQ-VAE 训练不稳定时用。

    每层在父簇内做 k-means，code tuple (c1..cL) 天然带层级前缀。
    """

    def __init__(self, num_levels: int = 3, branching: int = 16,
                 iters: int = 20, seed: int = 0):
        self.num_levels = num_levels
        self.branching = branching
        self.iters = iters
        self.seed = seed
        # centroids[(level, parent_tuple)] -> (B, D)
        self.centroids: Dict[Tuple[int, Tuple[int, ...]], torch.Tensor] = {}

    def fit(self, x: torch.Tensor) -> "HierarchicalKMeans":
        n = x.shape[0]
        # 待划分的 (样本下标, 父路径)
        groups = [(torch.arange(n), ())]
        for l in range(self.num_levels):
            new_groups = []
            for idx, parent in groups:
                if len(idx) == 0:
                    continue
                k = min(self.branching, len(idx))
                labels, cent = _kmeans_torch(
                    x[idx], k, iters=self.iters, seed=self.seed + l)
                self.centroids[(l, parent)] = cent
                for j in range(k):
                    sub = idx[labels == j]
                    new_groups.append((sub, parent + (j,)))
            groups = new_groups
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """(N, D) -> (N, L) long。"""
        n = x.shape[0]
        codes = torch.zeros(n, self.num_levels, dtype=torch.long)
        parent = [() for _ in range(n)]
        for l in range(self.num_levels):
            # 按父路径分组查表
            order: Dict[Tuple[int, ...], List[int]] = {}
            for i, p in enumerate(parent):
                order.setdefault(p, []).append(i)
            for p, ii in order.items():
                cent = self.centroids.get((l, p))
                if cent is None:  # 训练时没见过的父路径，回退到 (l, ()) 
                    cent = self.centroids.get((l, ()), None)
                    if cent is None:
                        continue
                sub = x[ii]
                dist = (sub.pow(2).sum(1, keepdim=True)
                        - 2 * sub @ cent.t()
                        + cent.pow(2).sum(1))
                c = dist.argmin(dim=1)
                codes[ii, l] = c
                for i, cc in zip(ii, c.tolist()):
                    parent[i] = parent[i] + (cc,)
        return codes

    def token_ids(self, codes: torch.Tensor, base: int = 3) -> torch.Tensor:
        levels = torch.arange(self.num_levels).unsqueeze(0) * self.branching
        return base + levels + codes
