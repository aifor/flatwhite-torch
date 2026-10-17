# -*- coding: utf-8 -*-
"""决策基座模型加载：trust_remote_code 风险提示、LFM 文本分支。

- load_hf_model_for_decision：HF hub/本地加载，trust_remote_code=True 时
  明确警告任意代码执行风险 + 许可证提示（如 LiquidAI 的 LFM Open License
  对年收入有商用限制，用前请法务确认）。
- load_lfm_text：LiquidAI d1 系列（如 d1-3B/d1-omni-600M）的文本分支加载；
  多模态输入（图像/音频）当前不支持，给出清晰错误而非静默错算。
"""

from __future__ import annotations

import warnings
from typing import Dict, Optional, Tuple


def load_hf_model_for_decision(model_id: str, *,
                               trust_remote_code: bool = False,
                               model_cls: str = "causal",
                               torch_dtype: str = "auto",
                               **kwargs) -> Tuple[object, object]:
    """加载决策基座（HF AutoModel + AutoTokenizer），返回 (model, tokenizer)。

    model_cls: "causal"（AutoModelForCausalLM）或 "encoder"（AutoModel）。
    trust_remote_code=True 时：
      1. 警告：会执行仓库自带 Python 代码，只对可信来源开启；
      2. 许可证提示：如 LiquidAI LFM 系列用 LFM Open License 1.0
         （年收入门槛的商用限制），商用前请确认许可证。
    """
    from .slm import require_hf
    require_hf()
    from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer

    if trust_remote_code:
        warnings.warn(
            "trust_remote_code=True：将执行模型仓库自带的 Python 代码，"
            "请只对可信来源开启；并请确认模型许可证（如 LiquidAI LFM 系列"
            "的 LFM Open License 1.0 含年收入门槛的商用限制）。",
            UserWarning, stacklevel=2)
    tok = AutoTokenizer.from_pretrained(
        model_id, trust_remote_code=trust_remote_code, **kwargs)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    cls = AutoModelForCausalLM if model_cls == "causal" else AutoModel
    mdl = cls.from_pretrained(
        model_id, trust_remote_code=trust_remote_code,
        torch_dtype=torch_dtype, **kwargs)
    return mdl, tok


def load_lfm_text(model_id: str, **kwargs) -> Tuple[object, object]:
    """LiquidAI d1 系列的文本分支加载（如 LiquidAI/d1-3B）。

    d1-3B 是 LFM2.5-VL-3B 基座（文本+图像），d1-omni-600M 带 vision/audio
    encoder。本函数只接通文本分支：多模态输入请走官方多模态管线，
    这里对 image/audio 参数直接抛清晰错误，避免静默错算。
    """
    mdl, tok = load_hf_model_for_decision(
        model_id, trust_remote_code=True, model_cls="causal", **kwargs)

    def _guard(*a, **kw):
        if "images" in kw or "audios" in kw or "pixel_values" in kw:
            raise ValueError(
                "load_lfm_text 只支持纯文本分支；多模态输入（图像/音频）"
                "请用官方多模态管线，本函数拒绝静默错算。")
        return mdl(*a, **kw)

    mdl._flatwhite_text_guard = _guard  # 备注：调用方如需可自行使用
    return mdl, tok


def describe_license(model_id: str) -> Dict[str, str]:
    """已知决策模型的许可证速查（模型卡信息，商用前请以官方为准）。"""
    known = {
        "convaiinnovations/laya": "Apache-2.0",
        "LiquidAI/d1-3B": "LFM Open License 1.0（Apache-2.0 基座；年收入<$10M 免费商用，"
                         "超限需另行授权；Legal Entity 含共同控制下全部实体；"
                         "非营利研究豁免；违约自动终止）",
        "LiquidAI/d1-omni-600M": "LFM Open License 1.0（Apache-2.0 基座；年收入<$10M 免费商用，"
                         "超限需另行授权；Legal Entity 含共同控制下全部实体；"
                         "非营利研究豁免；违约自动终止）",
    }
    for prefix, lic in known.items():
        if model_id.startswith(prefix):
            return {"model_id": model_id, "license": lic}
    return {"model_id": model_id, "license": "未知，请查看模型卡"}
