# -*- coding: utf-8 -*-
"""System-1 单步决策模型（DecisionModel）。

范式：state（上下文）+ questions（具名问题）→ 一次前向 → 结构化决策，
零输出 token。三种问题原语与公开的 System One 契约对齐
（vllm-sr Decision 3.0 / LiquidAI d1 / convaiinnovations laya）：
    - choice: N 选 1，返回选中项 + 全选项概率分布
    - noul:   yes/no，返回 P(yes) 校准概率
    - score:  有序量表，返回期望等级 + 等级分布

实现：复用 SLMRecModel 的 sequence_logprob（因果 LM 的打分能力），
把每个问题转写为"选项 token 序列的 logprob 比较"——零新增参数，
LoRA 微调即可训练（unsloth Clef-head 路线的轻量等价实现）。

训练：
    - SFT 决策：decision_loss（state → 正确选项的交叉熵）
    - unsloth：train_decision_unsloth（FastLanguageModel + LoRA，需 GPU；
      unsloth 强依赖 CUDA，CPU 上只抛清晰指引错误）
    - 备选：train_decision_peft（transformers+peft，CPU 可跑通）
    - DPO 决策对齐：dpo_decision_loss（好决策 vs 坏决策，与 gen/dpo.py
      同公式，作用在选项 logprob 上）
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from .slm import SLMRecModel, require_hf, SimpleTokenizer

# 问题类型
QTYPE_CHOICE = "choice"
QTYPE_NOUL = "noul"
QTYPE_SCORE = "score"


def require_unsloth() -> None:
    """unsloth 缺失时抛清晰指引错误（CPU 本机一定走这条）。"""
    try:
        import unsloth  # noqa: F401
    except Exception as e:
        raise RuntimeError(
            "训练决策模型需要 unsloth（GPU/CUDA only）："
            "uv sync --extra gen（unsloth 的 Triton kernel 不支持 CPU；"
            "且 unsloth 对 torch/CUDA 版本有严格配对要求，请按 "
            "https://unsloth.ai/docs 的版本矩阵安装）"
        ) from e


class DecisionDataset:
    """决策 SFT 数据：state → 正确选项。

    每条：{"state": str, "options": [{"id": str, "text": str}], "answer": id}。
    """

    def __init__(self, items: List[Dict]):
        self.items = items

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int) -> Dict:
        return self.items[i]

    @classmethod
    def from_rows(cls, rows: List[Dict], state_key: str = "state",
                  options_key: str = "options",
                  answer_key: str = "answer") -> "DecisionDataset":
        items = [{"state": r[state_key], "options": r[options_key],
                  "answer": r[answer_key]} for r in rows]
        return cls(items)


def build_decision_prompt(state: str, option_text: str) -> str:
    """state + 选项拼成打分输入（与 SLMRecModel.score_candidates 语义一致）。"""
    return f"{state} 选项：{option_text}"


class DecisionModel(nn.Module):
    """单步决策模型：包裹 SLMRecModel，一次前向输出结构化决策。

    用法：
        base = SLMRecModel.from_hf_model(hf_model, tokenizer, lora_rank=8)
        m = DecisionModel(base)
        out = m.decide(state_ids, {"route": {"type": "choice", "options": [...]}})
    """

    def __init__(self, slm: SLMRecModel):
        super().__init__()
        require_hf()
        self.slm = slm
        self.tokenizer = slm.tokenizer

    @classmethod
    def from_hf_model(cls, hf_model, tokenizer,
                      lora_rank: int = 8) -> "DecisionModel":
        return cls(SLMRecModel.from_hf_model(hf_model, tokenizer,
                                             lora_rank=lora_rank))

    def _encode(self, text: str) -> torch.Tensor:
        ids = self.tokenizer(text)["input_ids"]
        return torch.tensor(ids, dtype=torch.long).unsqueeze(0)

    def _seq_logprob_grad(self, input_ids: torch.Tensor,
                            target_len: int) -> torch.Tensor:
        """可导的 sequence logprob（训练用）。

        slm.sequence_logprob 是 @torch.no_grad 的推理版本（P2 重排打分用），
        训练决策 LoRA 时梯度会被切断，这里复刻其计算但保留梯度。
        """
        logits = self.slm._base()(input_ids=input_ids).logits  # (B, T, V)
        logp = torch.log_softmax(logits[:, :-1, :], dim=-1)
        tgt = input_ids[:, -target_len:]
        t = input_ids.shape[1]
        pos = logp[:, t - target_len - 1: t - 1, :]
        return pos.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum(dim=1)

    def option_logprob(self, state_ids: torch.Tensor,
                       option_ids: torch.Tensor) -> torch.Tensor:
        """state 后拼选项，该选项 token 序列的 logprob 之和（标量）。

        用可导版本：decide() 本身在 no_grad 下调用不受影响，
        decision_loss / dpo_decision_loss 需要梯度。
        """
        full = torch.cat([state_ids, option_ids.to(state_ids.device)], dim=1)
        return self._seq_logprob_grad(full, option_ids.shape[1])

    def _option_scores(self, state_ids: torch.Tensor,
                       options: List[Dict]) -> torch.Tensor:
        """每个选项的 logprob 分数（n_opt,)。"""
        scores = []
        for opt in options:
            oid = self._encode(opt["text"]).to(state_ids.device)
            scores.append(self.option_logprob(
                state_ids.to(oid.device), oid).reshape(()))
        return torch.stack(scores)  # (n_opt,)

    @torch.no_grad()
    def decide(self, state_ids: torch.Tensor,
               questions: Dict[str, Dict]) -> Dict[str, Dict]:
        """单步决策：一次前向回答所有问题（每个选项一次打分前向）。

        questions: {name: {"type": "choice"/"noul"/"score",
                           "options": [{"id", "text"}] 或
                           "yes_text"/"no_text" 或
                           "levels": [0, 1, 2] + "level_texts": [...]}}
        """
        self.eval()
        answers: Dict[str, Dict] = {}
        for name, q in questions.items():
            qtype = q["type"]
            if qtype == QTYPE_CHOICE:
                scores = self._option_scores(state_ids, q["options"])
                probs = F.softmax(scores, dim=0)
                best = int(torch.argmax(probs).item())
                answers[name] = {
                    "type": "choice",
                    "choice": q["options"][best]["id"],
                    "confidence": float(probs[best].item()),
                    "probabilities": {
                        o["id"]: float(p.item())
                        for o, p in zip(q["options"], probs)},
                }
            elif qtype == QTYPE_NOUL:
                yes_ids = self._encode(q.get("yes_text", "是"))
                no_ids = self._encode(q.get("no_text", "否"))
                dev = state_ids.device
                lp_yes = self.option_logprob(state_ids, yes_ids.to(dev))
                lp_no = self.option_logprob(state_ids, no_ids.to(dev))
                p_yes = float(torch.sigmoid(lp_yes - lp_no).item())
                answers[name] = {"type": "noul", "p_yes": p_yes,
                                 "p_no": 1.0 - p_yes}
            elif qtype == QTYPE_SCORE:
                levels = q["levels"]
                level_opts = [{"id": str(lv), "text": t}
                              for lv, t in zip(levels, q["level_texts"])]
                scores = self._option_scores(state_ids, level_opts)
                probs = F.softmax(scores, dim=0)
                expected = float((probs * torch.tensor(
                    levels, dtype=probs.dtype)).sum().item())
                answers[name] = {
                    "type": "score", "expected": expected,
                    "probabilities": {str(lv): float(p.item())
                                      for lv, p in zip(levels, probs)},
                }
            else:
                raise ValueError(f"不支持的问题类型: {qtype}")
        return answers

    def decision_loss(self, state_ids: torch.Tensor,
                      options: List[Dict], answer_id: str) -> torch.Tensor:
        """SFT 决策 loss：正确选项的交叉熵（训练 LoRA 用）。"""
        scores = self._option_scores(state_ids, options)  # (n_opt,)
        target = next(i for i, o in enumerate(options)
                      if o["id"] == answer_id)
        return F.cross_entropy(scores.unsqueeze(0),
                               torch.tensor([target], device=scores.device))


def dpo_decision_loss(model: DecisionModel, ref_model: DecisionModel,
                      state_ids: torch.Tensor, options: List[Dict],
                      chosen_id: str, rejected_id: str,
                      beta: float = 0.1) -> Tuple[torch.Tensor, Dict]:
    """决策 DPO loss（与 gen/dpo.py 同公式，作用在选项 logprob 上）。

    偏好对语义：好决策（chosen，如被点击的 item）vs 坏决策
    （rejected，如曝光未点击的 item）。
    """
    def _lp(m: DecisionModel, oid: str) -> torch.Tensor:
        opt = next(o for o in options if o["id"] == oid)
        oids = m._encode(opt["text"]).to(state_ids.device)
        return m.option_logprob(state_ids, oids)

    pi_c, pi_r = _lp(model, chosen_id), _lp(model, rejected_id)
    with torch.no_grad():
        ref_c, ref_r = _lp(ref_model, chosen_id), _lp(ref_model, rejected_id)
    logits = beta * ((pi_c - ref_c) - (pi_r - ref_r))
    loss = -F.logsigmoid(logits)
    margin = (pi_c - pi_r).detach()
    reward_acc = (margin > 0).float()
    return loss, {"margin": margin, "reward_acc": reward_acc,
                  "logits": logits.detach()}


def train_decision_peft(model: DecisionModel, dataset: DecisionDataset,
                        epochs: int = 2, lr: float = 1e-4,
                        device: str = "cpu",
                        callbacks=None) -> Dict:
    """transformers+peft 备选训练路径（CPU 可跑通）：SFT 决策 loss。"""
    from ..train.callbacks import CallbackList, LoggingCallback
    model.train()
    model.to(device)
    opt = torch.optim.Adam(
        [p for p in model.parameters() if p.requires_grad], lr=lr)
    cbs = callbacks or CallbackList([LoggingCallback()])
    cbs.on_train_begin({})
    for ep in range(epochs):
        cbs.on_epoch_begin({"epoch": ep})
        total, n = 0.0, 0
        for item in dataset:
            sids = model._encode(item["state"]).to(device)
            loss = model.decision_loss(sids, item["options"], item["answer"])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            n += 1
            cbs.on_batch_end({"loss": loss.item()})
        cbs.on_epoch_end({"epoch": ep, "loss": total / max(n, 1)})
    cbs.on_train_end({})
    return {"epochs": epochs}


def train_decision_unsloth(model_id: str, dataset: DecisionDataset,
                           max_seq_length: int = 1024,
                           lora_rank: int = 16,
                           epochs: int = 1) -> Dict:
    """unsloth 主训练路径（FastLanguageModel + LoRA，需 GPU）。

    把决策数据转写为 state→action 文本对做 SFT（unsloth Clef-head
    路线的工程实现）。CPU 上调用直接抛清晰指引错误。
    """
    require_unsloth()
    from unsloth import FastLanguageModel
    from trl import SFTConfig, SFTTrainer

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=model_id, max_seq_length=max_seq_length,
        dtype=None, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=lora_rank,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        lora_alpha=lora_rank * 2, lora_dropout=0, bias="none",
        use_gradient_checkpointing="unsloth", random_state=3407)

    def _fmt(item: Dict) -> Dict:
        opt = next(o for o in item["options"] if o["id"] == item["answer"])
        text = (f"### 上下文:\n{item['state']}\n\n"
                f"### 决策:\n{opt['text']}")
        return {"text": text}

    from datasets import Dataset as HFDataset  # trl 依赖 datasets
    hf_ds = HFDataset.from_list([_fmt(it) for it in dataset.items])
    trainer = SFTTrainer(
        model=model, tokenizer=tokenizer, train_dataset=hf_ds,
        args=SFTConfig(output_dir="./decision_out",
                       num_train_epochs=epochs,
                       per_device_train_batch_size=2,
                       dataset_text_field="text"))
    trainer.train()
    return {"model_id": model_id, "epochs": epochs}


def eval_decision(model: DecisionModel,
                  dataset: DecisionDataset) -> Dict[str, float]:
    """离线决策评估：action 准确率 / 覆盖率（输出合法即覆盖）。"""
    model.eval()
    correct, covered, n = 0, 0, 0
    for item in dataset:
        sids = model._encode(item["state"])
        q = {"q": {"type": "choice", "options": item["options"]}}
        try:
            ans = model.decide(sids, q)["q"]
            covered += 1
            if ans["choice"] == item["answer"]:
                correct += 1
        except Exception:
            pass
        n += 1
    return {"accuracy": correct / max(n, 1),
            "coverage": covered / max(n, 1), "n": n}
