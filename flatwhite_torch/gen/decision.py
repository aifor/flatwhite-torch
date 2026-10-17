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
LoRA 微调即可训练（unsloth Clef-head 路线的轻量等价实现）；
另有真正的决策头 DecisionHead（state pooling + linear，可独立训练，
unsloth/peft 双路径可挂）。

打分已两级 batch 化：_option_scores 把单问题的全部选项拼成一个 batch；
decide() 进一步把全部问题的全部选项拼成一个 batch，一次前向完成
（数学上与逐问题/逐选项打分等价）。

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


class DecisionHead(nn.Module):
    """真正的决策头（unsloth 文档中 Clef-head 的对等实现）。

    输入：(state, option) 拼好的序列经 base 模型得到的 hidden_states；
    pooling 取句向量（causal LM 用最后一个有效位置，encoder 用 mean）→
    Linear(hidden, 1) → 该选项的标量分数。

    挂法（unsloth / peft 双路径通用）：
        head = DecisionHead(hidden_size=base.config.hidden_size)
        # base 冻结或挂 LoRA，只训练 head 参数（+ 可选 LoRA）
    与"用 LM logprob 打分"的区别：head 是独立可训参数，专为决策优化；
    logprob 复用语言建模头，零新增参数。两者可并存，decide() 默认走
    logprob 路径（与已有 checkpoint 兼容），score_options_with_head
    走决策头路径。
    """

    def __init__(self, hidden_size: int, dropout: float = 0.0,
                 pooling: str = "last"):
        super().__init__()
        assert pooling in ("last", "mean"), \
            f"pooling 必须是 'last'/'mean'，得到 {pooling!r}"
        self.pooling = pooling
        self.drop = nn.Dropout(dropout)
        self.scorer = nn.Linear(hidden_size, 1)

    def forward(self, hidden_states: torch.Tensor,
                attention_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """hidden_states: (B, T, H) → (B,) 选项分数。"""
        if self.pooling == "last":
            if attention_mask is not None:
                idx = attention_mask.sum(dim=1).long() - 1
            else:
                idx = torch.full((hidden_states.shape[0],),
                                 hidden_states.shape[1] - 1,
                                 dtype=torch.long,
                                 device=hidden_states.device)
            pooled = hidden_states[torch.arange(len(idx),
                                                device=hidden_states.device),
                                   idx]
        else:
            if attention_mask is not None:
                m = attention_mask.unsqueeze(-1).float()
                pooled = (hidden_states * m).sum(1) / m.sum(1).clamp_min(1e-9)
            else:
                pooled = hidden_states.mean(dim=1)
        return self.scorer(self.drop(pooled)).squeeze(-1)


def score_options_with_head(base_model, head: DecisionHead,
                            state_ids: torch.Tensor,
                            option_ids_list: List[torch.Tensor],
                            pad_id: int = 0) -> torch.Tensor:
    """用决策头给多个选项打分：拼 batch，一次 base 前向 + 一次 head 前向。

    base_model: 输出 hidden_states 的 HF 模型（.config.hidden_size）；
    state_ids: (1, S) 或 (S,)；option_ids_list: 每个 (1, L) 或 (L,)；
    返回 (n_opt,) 分数（可导）。
    """
    dev = state_ids.device
    s1 = state_ids.reshape(-1)
    full = [torch.cat([s1, o.reshape(-1).to(dev)], dim=0)
            for o in option_ids_list]
    ml = max(f.shape[0] for f in full)
    pad_id = int(pad_id)
    ids = torch.stack(
        [F.pad(f, (0, ml - f.shape[0]), value=pad_id) for f in full]).to(dev)
    mask = (ids != pad_id).long()
    out = base_model(input_ids=ids, attention_mask=mask,
                     output_hidden_states=True)
    hidden = out.hidden_states[-1]
    return head(hidden, mask)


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

    def _seq_logprob_batched(self, input_ids: torch.Tensor,
                               attention_mask: torch.Tensor,
                               target_lens: torch.Tensor) -> torch.Tensor:
        """batch 版 sequence logprob：一次前向算出每行 target 段的 logprob 和。

        input_ids: (B, T) 右 padding；attention_mask: (B, T)；
        target_lens: (B,) 每行末尾 target token 数；返回 (B,)。
        """
        logits = self.slm._base()(input_ids=input_ids,
                                   attention_mask=attention_mask).logits
        logp = torch.log_softmax(logits[:, :-1, :], dim=-1)  # (B, T-1, V)
        lengths = attention_mask.sum(dim=1).long()
        outs = []
        for i in range(input_ids.shape[0]):
            t = int(lengths[i].item())
            L = int(target_lens[i].item())
            # target token 在 full 中的位置 t-L..t-1，由 logit 位置 t-L-1..t-2 预测
            pos = logp[i, t - L - 1: t - 1]                    # (L, V)
            tgt = input_ids[i, t - L: t]                       # (L,)
            outs.append(pos.gather(-1, tgt.unsqueeze(-1)).squeeze(-1).sum())
        return torch.stack(outs)

    def _option_scores(self, state_ids: torch.Tensor,
                       options: List[Dict]) -> torch.Tensor:
        """每个选项的 logprob 分数（n_opt,)：batch 化，一次前向。

        所有选项拼成一个 batch（右 padding + attention mask），单次
        base 前向完成打分；数学上与逐个 option_logprob 完全等价。
        """
        pad_id = self.tokenizer.pad_token_id
        if pad_id is None:
            pad_id = 0
        dev = state_ids.device
        oids = [self._encode(o["text"]).squeeze(0) for o in options]
        full = [torch.cat([state_ids.squeeze(0), o]) for o in oids]
        lens = torch.tensor([len(o) for o in oids], dtype=torch.long)
        ml = max(len(f) for f in full)
        ids = torch.stack([
            F.pad(f, (0, ml - len(f)), value=pad_id) for f in full]).to(dev)
        mask = (ids != pad_id).long()
        return self._seq_logprob_batched(ids, mask, lens.to(dev))

    def decide_from_text(self, state: str,
                         questions: Dict[str, Dict]) -> Dict[str, Dict]:
        """文本版 decide（serving 层直接用）：state 编码后调 decide()。"""
        return self.decide(self._encode(state), questions)

    @torch.no_grad()
    def decide(self, state_ids: torch.Tensor,
               questions: Dict[str, Dict]) -> Dict[str, Dict]:
        """单步决策：全部问题、全部选项拼成一个 batch，一次前向完成。

        questions: {name: {"type": "choice"/"noul"/"score",
                           "options": [{"id", "text"}] 或
                           "yes_text"/"no_text" 或
                           "levels": [0, 1, 2] + "level_texts": [...]}}

        问题级 batch 化：先把每个问题展开为选项（choice→options；
        noul→yes/no；score→各等级），全部选项一次
        _seq_logprob_batched 前向打分，再按问题切分回填答案；
        数学上与逐问题打分完全等价。
        """
        self.eval()
        # 第一遍：每个问题展开为 (qname, opt_id, opt_text)
        flat: List[Tuple[str, str, str]] = []
        qopts: Dict[str, List[Tuple[str, str]]] = {}
        qtypes: Dict[str, str] = {}
        for name, q in questions.items():
            qtype = q["type"]
            if qtype == QTYPE_CHOICE:
                opts = [(o["id"], o["text"]) for o in q["options"]]
            elif qtype == QTYPE_NOUL:
                opts = [("yes", q.get("yes_text", "是")),
                        ("no", q.get("no_text", "否"))]
            elif qtype == QTYPE_SCORE:
                levels = q["levels"]
                opts = [(str(lv), t)
                        for lv, t in zip(levels, q["level_texts"])]
            else:
                raise ValueError(f"不支持的问题类型: {qtype}")
            qtypes[name] = qtype
            qopts[name] = opts
            flat.extend((name, oid, otext) for oid, otext in opts)
        answers: Dict[str, Dict] = {}
        if not flat:
            return answers
        # 第二遍：全部选项一次前向打分
        fake_opts = [{"id": oid, "text": otext}
                     for _, oid, otext in flat]
        all_scores = self._option_scores(state_ids, fake_opts)  # (N,)
        # 第三遍：按问题切分回填
        pos = 0
        for name in questions:
            qtype = qtypes[name]
            opts = qopts[name]
            n = len(opts)
            scores = all_scores[pos:pos + n]
            pos += n
            if qtype == QTYPE_CHOICE:
                probs = F.softmax(scores, dim=0)
                best = int(torch.argmax(probs).item())
                answers[name] = {
                    "type": "choice",
                    "choice": opts[best][0],
                    "confidence": float(probs[best].item()),
                    "probabilities": {
                        oid: float(p.item())
                        for (oid, _), p in zip(opts, probs)},
                }
            elif qtype == QTYPE_NOUL:
                p_yes = float(torch.sigmoid(scores[0] - scores[1]).item())
                answers[name] = {"type": "noul", "p_yes": p_yes,
                                 "p_no": 1.0 - p_yes}
            elif qtype == QTYPE_SCORE:
                levels = questions[name]["levels"]
                probs = F.softmax(scores, dim=0)
                expected = float((probs * torch.tensor(
                    levels, dtype=probs.dtype)).sum().item())
                answers[name] = {
                    "type": "score", "expected": expected,
                    "probabilities": {str(lv): float(p.item())
                                      for lv, p in zip(levels, probs)},
                }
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
