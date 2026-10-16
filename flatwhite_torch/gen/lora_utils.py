# -*- coding: utf-8 -*-
"""LoRA 工具（P2 预留）：对借鉴清单 #3（model-fs-chat training_utils.find_all_linear_names）的
等价实现，不跨仓库抄文件。

P0 不用；P2 用 peft 做 SLM 微调时，`find_all_linear_names` 的返回值直接喂给
`peft.LoraConfig(target_modules=...)`。
"""

from __future__ import annotations

from typing import List, Tuple

import torch.nn as nn


def find_all_linear_names(model: nn.Module,
                          exclude: Tuple[str, ...] = ("lm_head",)
                          ) -> List[str]:
    """找出模型里所有 nn.Linear 的叶子模块名（peft 风格）。

    返回如 ["q_proj", "k_proj", "v_proj", "o_proj", ...]，可直接作为
    peft.LoraConfig(target_modules=...) 使用。exclude 里的子串命中的模块跳过。
    """
    names = set()
    for name, module in model.named_modules():
        if any(ex in name for ex in exclude):
            continue
        if isinstance(module, nn.Linear):
            names.add(name.split(".")[-1])
    return sorted(names)


def count_lora_params(model: nn.Module, rank: int = 8,
                      target_modules: List[str] = None) -> Tuple[int, int]:
    """估算 LoRA 参数量：(lora_params, total_params)。"""
    total = sum(p.numel() for p in model.parameters())
    lora = 0
    for name, module in model.named_modules():
        if (isinstance(module, nn.Linear)
                and (target_modules is None
                     or name.split(".")[-1] in target_modules)):
            in_f, out_f = module.in_features, module.out_features
            lora += rank * (in_f + out_f)
    return lora, total
