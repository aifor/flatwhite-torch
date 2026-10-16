# -*- coding: utf-8 -*-
"""生成式推荐（与 models/ 的打分-排序范式并列）。

    P0: TIGER-like 生成式召回（RQ-VAE semantic ID + encoder-decoder 生成 + Trie 约束解码）
    P1: DPO 偏好对齐（dpo.py：DPOPreferenceDataset + DPOTrainer，自研实现）
    P2: SLM LoRA 微调（slm.py：SLMRecModel + SLMRecTrainer，需 [gen] extra）

设计见 docs/design_generative_rec.md。
"""

from .registry import GEN_MODELS
from .semantic_id import RQVAE, HierarchicalKMeans
from .tiger import GenerativeRetrieval
from .constrained import build_trie, constrained_beam_search
from .dpo import DPOPreferenceDataset, DPOTrainer, collate_dpo
from .lora_utils import find_all_linear_names
from .slm import (SLMRecModel, SLMRecDataset, SLMRecTrainer, collate_slm,
                  build_prompt, SimpleTokenizer, require_hf,
                  GENERATE_TEMPLATE, RERANK_TEMPLATE)

from .tiger import GenerativeRetrieval as _GR
from .semantic_id import RQVAE as _RQ

GEN_MODELS.add("tiger", _GR)
GEN_MODELS.add("rqvae", _RQ)
GEN_MODELS.add("hier_kmeans", HierarchicalKMeans)
GEN_MODELS.add("dpo_trainer", DPOTrainer)
GEN_MODELS.add("slm_rec", SLMRecModel)

__all__ = [
    "GEN_MODELS",
    "RQVAE", "HierarchicalKMeans",
    "GenerativeRetrieval",
    "DPOPreferenceDataset", "DPOTrainer", "collate_dpo",
    "build_trie", "constrained_beam_search",
    "find_all_linear_names",
    "SLMRecModel", "SLMRecDataset", "SLMRecTrainer", "collate_slm",
    "build_prompt", "SimpleTokenizer", "require_hf",
    "GENERATE_TEMPLATE", "RERANK_TEMPLATE",
]
