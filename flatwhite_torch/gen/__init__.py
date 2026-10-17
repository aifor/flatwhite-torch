# -*- coding: utf-8 -*-
"""生成式推荐（与 models/ 的打分-排序范式并列）。

    P0: TIGER-like 生成式召回（RQ-VAE semantic ID + encoder-decoder 生成 + Trie 约束解码）
    P1: DPO 偏好对齐（dpo.py：DPOPreferenceDataset + DPOTrainer，自研实现）
    P2: SLM LoRA 微调（slm.py：SLMRecModel + SLMRecTrainer，需 [gen] extra）
    System-1: 单步决策模型（decision.py：DecisionModel，choice/noul/score 三原语，
              DecisionHead 真决策头，batch 化打分）
    System-1 encoder：双向 encoder + [MASK] 打分头（decision_encoder.py：laya 风格，
              RLCD loss、温度校准、ECE）
    决策数据：统一 schema + 三家格式转换 + 训练 mask（decision_data.py）
    特殊 token：决策专用 token（special_tokens.py）
    模型加载：trust_remote_code / LFM 文本分支（model_io.py）
    Serving：/v1/systemone（serve_systemone.py，需 [serve] extra）

设计见 docs/design_generative_rec.md，决策模型调研见 docs/research_system_one.md。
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
from .decision import (DecisionModel, DecisionHead, DecisionDataset,
                       build_decision_prompt, score_options_with_head,
                       dpo_decision_loss, train_decision_peft,
                       train_decision_unsloth, eval_decision,
                       require_unsloth, QTYPE_CHOICE, QTYPE_NOUL, QTYPE_SCORE)
from .decision_encoder import (EncoderDecisionModel, rlcd_loss, noul_loss,
                               score_loss, TemperatureScaler,
                               expected_calibration_error)
from .decision_data import (validate_sample, from_legacy, to_legacy,
                            from_semantic_router, from_laya, from_unsloth,
                            mask_decision_labels, mask_position_targets,
                            UnifiedDecisionDataset)
from .special_tokens import (add_decision_tokens, decision_mask_token_id,
                             DECIDE_TOKEN, CHOICE_TOKEN, SCORE_TOKEN,
                             OPTION_SEP_TOKEN, DECISION_MASK_TOKEN)
from .model_io import (load_hf_model_for_decision, load_lfm_text,
                       describe_license)
from .serve_systemone import create_app as create_systemone_app
from .eval import (recall_at_k, ndcg_at_k, evaluate_generative,
                   evaluate_two_tower, evaluate, format_report)

from .tiger import GenerativeRetrieval as _GR
from .semantic_id import RQVAE as _RQ

GEN_MODELS.add("tiger", _GR)
GEN_MODELS.add("rqvae", _RQ)
GEN_MODELS.add("hier_kmeans", HierarchicalKMeans)
GEN_MODELS.add("dpo_trainer", DPOTrainer)
GEN_MODELS.add("slm_rec", SLMRecModel)
GEN_MODELS.add("decision", DecisionModel)
GEN_MODELS.add("decision_encoder", EncoderDecisionModel)
GEN_MODELS.add("decision_head", DecisionHead)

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
    "DecisionModel", "DecisionHead", "DecisionDataset",
    "build_decision_prompt", "score_options_with_head",
    "dpo_decision_loss", "train_decision_peft", "train_decision_unsloth",
    "eval_decision", "require_unsloth",
    "QTYPE_CHOICE", "QTYPE_NOUL", "QTYPE_SCORE",
    "EncoderDecisionModel", "rlcd_loss", "noul_loss", "score_loss",
    "TemperatureScaler", "expected_calibration_error",
    "validate_sample", "from_legacy", "to_legacy",
    "from_semantic_router", "from_laya", "from_unsloth",
    "mask_decision_labels", "mask_position_targets",
    "UnifiedDecisionDataset",
    "add_decision_tokens", "decision_mask_token_id",
    "DECIDE_TOKEN", "CHOICE_TOKEN", "SCORE_TOKEN",
    "OPTION_SEP_TOKEN", "DECISION_MASK_TOKEN",
    "load_hf_model_for_decision", "load_lfm_text", "describe_license",
    "create_systemone_app",
    "recall_at_k", "ndcg_at_k", "evaluate_generative",
    "evaluate_two_tower", "evaluate", "format_report",
]
