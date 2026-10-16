# -*- coding: utf-8 -*-
"""生成式推荐（与 models/ 的打分-排序范式并列）。

    P0: TIGER-like 生成式召回（RQ-VAE semantic ID + encoder-decoder 生成 + Trie 约束解码）
    P1: DPO 偏好对齐（runbook，见 docs/runbook_gen_train.md）
    P2: SLM LoRA 微调（设计预留）

设计见 docs/design_generative_rec.md。
"""

from .registry import GEN_MODELS
from .semantic_id import RQVAE, HierarchicalKMeans
from .tiger import GenerativeRetrieval
from .constrained import build_trie, constrained_beam_search
from .lora_utils import find_all_linear_names

from .tiger import GenerativeRetrieval as _GR
from .semantic_id import RQVAE as _RQ

GEN_MODELS.add("tiger", _GR)
GEN_MODELS.add("rqvae", _RQ)
GEN_MODELS.add("hier_kmeans", HierarchicalKMeans)

__all__ = [
    "GEN_MODELS",
    "RQVAE", "HierarchicalKMeans",
    "GenerativeRetrieval",
    "build_trie", "constrained_beam_search",
    "find_all_linear_names",
]
