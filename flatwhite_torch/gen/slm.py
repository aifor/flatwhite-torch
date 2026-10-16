# -*- coding: utf-8 -*-
"""P2：SLM LoRA 微调（重排 / 生成）。

定位：用小参数量因果 LM（如 Qwen2-0.5B 级）做两件事——
    1. 生成式：prompt=用户历史（文本或 SID 序列转写）→ 自回归生成目标 item 描述 / SID；
    2. 重排式：`score_candidates` 用 token 级 logprob 给候选打分
       （TALLRec / STAR 式两阶段中的重排用法）。

依赖：transformers + peft（`pyproject [gen]` extra，`uv sync --extra gen`）。
本模块 import 时不强依赖：缺失时 `require_hf()` 抛清晰错误，P0/P1 零影响。
基座冻结、只训练 LoRA 参数；SID 序列可作为特殊 token 扩展进词表
（与 RQ-VAE 的 codebook 对齐，新增 embedding 可训练）。

训练循环复用 `train/callbacks.py` 的 Callback 机制；
deepspeed / accelerate 走 docs/runbook_gen_train.md（GPU）。
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

try:
    from transformers import (AutoModelForCausalLM, AutoTokenizer,
                              PreTrainedModel, PreTrainedTokenizer)
    from peft import LoraConfig, TaskType, get_peft_model
    _HF_AVAILABLE = True
    _HF_ERR: Optional[Exception] = None
except Exception as e:  # pragma: no cover - 缺依赖分支
    _HF_AVAILABLE = False
    _HF_ERR = e
    AutoModelForCausalLM = AutoTokenizer = None
    PreTrainedModel = PreTrainedTokenizer = None
    LoraConfig = TaskType = get_peft_model = None


def require_hf() -> None:
    """transformers/peft 缺失时抛清晰错误（安装指引）。"""
    if not _HF_AVAILABLE:
        raise RuntimeError(
            "P2 SLM 需要 transformers + peft，请执行 `uv sync --extra gen` 安装。"
            f"原始错误：{_HF_ERR}"
        )


# ---------------- prompt 模板 ----------------

GENERATE_TEMPLATE = "用户历史：{history}\n推荐下一个商品："
RERANK_TEMPLATE = "用户历史：{history}\n候选商品：{candidate}\n该用户会点击这个商品吗？"


class SLMRecModel(nn.Module):
    """HF 因果 LM + LoRA 的推荐封装。

    用法：
        m = SLMRecModel.from_pretrained("Qwen/Qwen2-0.5B", lora_rank=8)
        m.add_sid_tokens(sid_vocab_size=4096)   # 可选：SID 进词表
        loss = m.forward(ids, mask, labels)["loss"]
        scores = m.score_candidates(prompt_ids, [cand_ids_1, cand_ids_2])
    """

    def __init__(self, hf_model, tokenizer,
                 lora_rank: int = 8, lora_alpha: int = 16,
                 lora_dropout: float = 0.05,
                 target_modules: Optional[List[str]] = None):
        super().__init__()
        require_hf()
        from .lora_utils import find_all_linear_names
        self.tokenizer = tokenizer
        self.lora_rank = lora_rank
        self._hf_base = hf_model  # peft 包裹前的原始 HF 模型（词表扩展用）
        base = hf_model
        # 基座冻结：只训练 LoRA
        for p in base.parameters():
            p.requires_grad = False
        target_modules = target_modules or find_all_linear_names(base)
        peft_cfg = LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=lora_rank, lora_alpha=lora_alpha, lora_dropout=lora_dropout,
            target_modules=target_modules,
        )
        self.model = get_peft_model(base, peft_cfg)
        self.sid_offset: Optional[int] = None  # add_sid_tokens 后设置
        self.sid_embeddings: Optional[nn.Parameter] = None
        self._sid_hook = None

    @classmethod
    def from_pretrained(cls, model_id: str, lora_rank: int = 8,
                        lora_alpha: int = 16, lora_dropout: float = 0.05,
                        target_modules: Optional[List[str]] = None,
                        trust_remote_code: bool = True,
                        torch_dtype: str = "auto",
                        **kwargs) -> "SLMRecModel":
        """从 HF hub / 本地路径加载基座 + tokenizer。"""
        require_hf()
        tok = AutoTokenizer.from_pretrained(
            model_id, trust_remote_code=trust_remote_code, **kwargs)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(
            model_id, trust_remote_code=trust_remote_code,
            torch_dtype=torch_dtype, **kwargs)
        return cls(mdl, tok, lora_rank=lora_rank, lora_alpha=lora_alpha,
                   lora_dropout=lora_dropout, target_modules=target_modules)

    @classmethod
    def from_hf_model(cls, hf_model, tokenizer,
                      **kwargs) -> "SLMRecModel":
        """直接用已有的 HF 模型对象构造（测试 / 自定义加载用，不走 hub）。"""
        return cls(hf_model, tokenizer, **kwargs)

    # ---------------- SID 词表扩展 ----------------
    def add_sid_tokens(self, sid_vocab_size: int,
                       prefix: str = "<sid_") -> int:
        """把 RQ-VAE 的 codebook 作为特殊 token 加入词表。

        返回新增 token 数。实现：tokenizer 加特殊 token + 基座 resize；
        新增行的向量用独立的 `sid_embeddings` Parameter 存放（可训练），
        通过 input embedding 的 forward hook 替换对应位置——基座原词表
        embedding 保持冻结，避免全量词表参与训练。
        token 形如 <sid_0> ... <sid_{n-1}>，id 从原词表末尾连续分配。
        """
        require_hf()
        assert self._sid_hook is None, "add_sid_tokens 只能调用一次"
        new_tokens = [f"{prefix}{i}>" for i in range(sid_vocab_size)]
        n_added = self.tokenizer.add_special_tokens(
            {"additional_special_tokens": new_tokens})
        self._hf_base.resize_token_embeddings(len(self.tokenizer))
        self.sid_offset = len(self.tokenizer) - n_added
        dim = self._hf_base.get_input_embeddings().weight.shape[1]
        self.sid_embeddings = nn.Parameter(
            torch.randn(n_added, dim) * 0.02)  # 可训练
        offset = self.sid_offset
        sid_emb = self.sid_embeddings

        def _hook(module, args, output):
            ids = args[0]
            mask = ids >= offset
            if mask.any():
                output = output.clone()
                rows = (ids[mask] - offset).clamp(max=n_added - 1)
                output[mask] = sid_emb[rows].to(output.dtype)
            return output

        self._sid_hook = self._hf_base.get_input_embeddings(
            ).register_forward_hook(_hook)
        return n_added

    def sid_token_id(self, code: int) -> int:
        """第 code 个 SID token 的 id（须先调 add_sid_tokens）。"""
        assert self.sid_offset is not None, "先调用 add_sid_tokens"
        return self.sid_offset + code

    # ---------------- 前向 / 生成 / 打分 ----------------
    def _base(self):
        # get_peft_model 后的实际模型（兼容直接传裸 HF 模型做测试）
        return self.model

    def forward(self, input_ids: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None,
                labels: Optional[torch.Tensor] = None) -> Dict[str, torch.Tensor]:
        """labels 中 -100 的位置不计 loss（prompt 部分 mask 掉，只学 target）。"""
        out = self._base()(input_ids=input_ids,
                           attention_mask=attention_mask, labels=labels)
        return {"loss": out.loss, "logits": out.logits}

    @torch.no_grad()
    def generate(self, prompt_ids: torch.Tensor,
                 max_new_tokens: int = 32, **gen_kwargs) -> torch.Tensor:
        """自回归生成（推理用）。"""
        return self._base().generate(prompt_ids, max_new_tokens=max_new_tokens,
                                     pad_token_id=self.tokenizer.pad_token_id,
                                     **gen_kwargs)

    @torch.no_grad()
    def sequence_logprob(self, input_ids: torch.Tensor,
                         target_len: int) -> torch.Tensor:
        """input_ids 后 target_len 个 token 的 logprob 之和（B,）。

        做法：teacher forcing 前向，取最后 target_len 个位置的
        log_softmax(target_id) 求和。用于重排打分。
        """
        logits = self._base()(input_ids=input_ids).logits  # (B, T, V)
        logp = torch.log_softmax(logits[:, :-1, :], dim=-1)  # (B, T-1, V)
        tgt = input_ids[:, -target_len:]                     # (B, L)
        # logit 位置 t 预测 token t+1：tgt[j] 对应 logp[:, T-1-L+j, :]
        t = input_ids.shape[1]
        pos = logp[:, t - target_len - 1: t - 1, :]
        return pos.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(dim=1)

    @torch.no_grad()
    def score_candidates(self, prompt_ids: torch.Tensor,
                         candidate_ids: List[torch.Tensor]) -> torch.Tensor:
        """重排打分：每个候选拼在 prompt 后，用其 token logprob 之和打分。

        prompt_ids: (1, P)；candidate_ids: 每个 (Lc,)；返回 (n_cand,) 分数。
        """
        scores = []
        for cand in candidate_ids:
            full = torch.cat([prompt_ids,
                              cand.unsqueeze(0).to(prompt_ids.device)], dim=1)
            scores.append(self.sequence_logprob(full, cand.shape[0]))
        return torch.cat(scores, dim=0)

    def trainable_params(self) -> Tuple[int, int]:
        """(可训练参数, 总参数)。"""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return trainable, total


# ---------------- 数据 ----------------

class SLMRecDataset(Dataset):
    """prompt/target 文本对。prompts/targets: 文本 list，或已分词的 id list。"""

    def __init__(self, prompts: List[str], targets: List[str],
                 tokenizer=None, max_len: int = 512):
        assert len(prompts) == len(targets)
        self.tokenizer = tokenizer
        self.max_len = max_len
        self.prompts = prompts
        self.targets = targets

    @classmethod
    def from_rows(cls, rows: List[Dict], tokenizer=None,
                  prompt_field: str = "prompt", target_field: str = "target",
                  max_len: int = 512) -> "SLMRecDataset":
        """从 io parser 行格式组装（字段名可配）。"""
        return cls([r[prompt_field] for r in rows],
                   [r[target_field] for r in rows],
                   tokenizer=tokenizer, max_len=max_len)

    def __len__(self):
        return len(self.prompts)

    def __getitem__(self, i):
        return self.prompts[i], self.targets[i]


def collate_slm(batch: List[Tuple[str, str]], tokenizer,
                max_len: int = 512) -> Dict[str, torch.Tensor]:
    """拼 batch：input_ids=[prompt+target]，labels 里 prompt 部分置 -100。

    只计算 target 部分的 loss。
    """
    require_hf()
    pad_id = tokenizer.pad_token_id
    in_ids, labels, masks = [], [], []
    for prompt, target in batch:
        p = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        t = tokenizer(target, add_special_tokens=False)["input_ids"]
        full = (p + t)[-max_len:]
        plen = min(len(p), max_len)
        # labels：prompt 部分 -100（不计 loss），target 部分保留
        lab = [-100] * min(plen, len(full)) + full[min(plen, len(full)):]
        lab = lab[-max_len:]
        in_ids.append(full)
        labels.append(lab)
        masks.append([1] * len(full))
    ml = max(len(x) for x in in_ids)
    def _pad(xs, v):
        return torch.tensor([x + [v] * (ml - len(x)) for x in xs],
                            dtype=torch.long)
    return {"input_ids": _pad(in_ids, pad_id),
            "attention_mask": _pad(masks, 0),
            "labels": _pad(labels, -100)}


# ---------------- 训练 ----------------

class SLMRecTrainer:
    """SFT 训练器：只优化 requires_grad 参数（LoRA + 可选 SID embedding）。

    训练循环复用 train/callbacks.py 的 Callback 机制。
    deepspeed / accelerate 走 docs/runbook_gen_train.md。
    """

    def __init__(self, model: SLMRecModel,
                 optimizer: Optional[torch.optim.Optimizer] = None,
                 lr: float = 2e-4, device: str = "cpu",
                 grad_clip: float = 1.0):
        self.model = model
        self.device = device
        self.grad_clip = grad_clip
        if optimizer is None:
            params = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW(params, lr=lr)
        self.optimizer = optimizer

    def train_step(self, batch: Dict[str, torch.Tensor]) -> float:
        self.model.train()
        batch = {k: v.to(self.device) for k, v in batch.items()}
        out = self.model(**batch)
        loss = out["loss"]
        self.optimizer.zero_grad()
        loss.backward()
        if self.grad_clip:
            torch.nn.utils.clip_grad_norm_(
                [p for p in self.model.parameters() if p.requires_grad],
                self.grad_clip)
        self.optimizer.step()
        return loss.item()

    def train(self, loader: DataLoader, epochs: int = 3,
              callbacks=None) -> Dict:
        from ..train.callbacks import CallbackList, LoggingCallback
        callbacks = callbacks or CallbackList([LoggingCallback()])
        state: Dict = {"model": self.model, "optimizer": self.optimizer,
                       "metrics": {}}
        callbacks.on_train_begin(state)
        for epoch in range(epochs):
            total, nb = 0.0, 0
            state["epoch"] = epoch
            callbacks.on_epoch_begin(state)
            for batch in loader:
                loss = self.train_step(batch)
                total += loss
                nb += 1
                state["batch_loss"] = loss
                callbacks.on_batch_end(state)
                if state.get("stop_training"):
                    break
            state["loss"] = total / max(nb, 1)
            callbacks.on_epoch_end(state)
            if state.get("stop_training"):
                break
        callbacks.on_train_end(state)
        return state


class SimpleTokenizer:
    """离线词级小 tokenizer（测试 / 无 hub 环境冒烟用）。

    接口对齐本模块用法：__call__ 返回 {"input_ids"}、pad_token_id、
    add_special_tokens、__len__、decode。
    """

    def __init__(self, extra_words: Optional[List[str]] = None):
        self.pad_token = "<pad>"
        self.eos_token = "<eos>"
        self._tok2id = {self.pad_token: 0, self.eos_token: 1}
        self._id2tok = {0: self.pad_token, 1: self.eos_token}
        for w in extra_words or []:
            self._add(w)

    def _add(self, w: str) -> int:
        if w not in self._tok2id:
            i = len(self._tok2id)
            self._tok2id[w] = i
            self._id2tok[i] = w
        return self._tok2id[w]

    def __call__(self, text: str, add_special_tokens: bool = False):
        ids = [self._add(w) for w in text.split()]
        return {"input_ids": ids}

    def add_special_tokens(self, d: Dict) -> int:
        n = 0
        for w in d.get("additional_special_tokens", []):
            if w not in self._tok2id:
                self._add(w)
                n += 1
        return n

    def decode(self, ids: List[int]) -> str:
        return " ".join(self._id2tok.get(i, "<unk>") for i in ids)

    @property
    def pad_token_id(self) -> int:
        return self._tok2id[self.pad_token]

    def __len__(self) -> int:
        return len(self._tok2id)


def build_prompt(history: List[str],
                 template: str = GENERATE_TEMPLATE) -> str:
    """用户历史（文本或 SID 转写）→ prompt。"""
    return template.format(history="；".join(history))


def main():
    """合成数据冒烟 CLI（全离线：随机 tiny 模型 + SimpleTokenizer，不碰 hub）。"""
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=4)
    args = ap.parse_args()
    require_hf()
    from transformers import LlamaConfig, LlamaForCausalLM
    words = [f"商品{i}" for i in range(12)] + list("用户历史推荐下一个商品：；")
    tok = SimpleTokenizer(words)
    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=64,
                      num_hidden_layers=2, num_attention_heads=2,
                      num_key_value_heads=2, intermediate_size=128,
                      max_position_embeddings=128,
                      bos_token_id=1, eos_token_id=1, pad_token_id=0)
    base = LlamaForCausalLM(cfg)
    model = SLMRecModel.from_hf_model(base, tok, lora_rank=4)
    tr, total = model.trainable_params()
    print(f"trainable={tr} total={total} ratio={tr/total:.4f}")
    prompts = [build_prompt([f"商品{i}", f"商品{i+1}"]) for i in range(8)]
    targets = [f"商品{i+2}" for i in range(8)]
    ds = SLMRecDataset(prompts, targets, tokenizer=tok)
    from functools import partial
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=True,
                        collate_fn=partial(collate_slm, tokenizer=tok))
    trainer = SLMRecTrainer(model)
    state = trainer.train(loader, epochs=args.epochs)
    print(f"done loss={state['loss']:.4f}")


if __name__ == "__main__":
    main()
