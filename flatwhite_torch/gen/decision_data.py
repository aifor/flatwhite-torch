# -*- coding: utf-8 -*-
"""System-1 决策数据管理：统一 schema、校验器、格式转换器、训练 mask。

统一样本 schema（json 风格）：
    {
      "state": str,                       # 上下文（文本；多模态以后扩展）
      "questions": [                      # 一个或多个具名问题
        {"name": str, "type": "choice",
         "options": [{"id": str, "text": str}, ...]},
        {"name": str, "type": "noul",
         "yes_text": str, "no_text": str},          # 可省，默认 是/否
        {"name": str, "type": "score",
         "levels": [0, 1, 2], "level_texts": [...]},
      ],
      "answers": {"<name>": "<option_id>" | true/false | 2},
    }

三家公开格式 → 统一格式的转换器按各家公开文档实现；
检索无法完全证实的细节标注"待验证"，转换器遇到未知字段直接透传
到 "meta" 而不丢弃。
"""

from __future__ import annotations

from typing import Dict, List, Optional

import torch

QUESTION_TYPES = ("choice", "noul", "score")


# ---------------- 校验 ----------------

def _qtype(q: Dict, where: str) -> str:
    qt = q.get("type")
    if qt not in QUESTION_TYPES:
        raise ValueError(f"{where}: 非法的问题类型 {qt!r}，"
                         f"必须是 {QUESTION_TYPES} 之一")
    return qt


def validate_sample(sample: Dict) -> Dict:
    """校验统一 schema，不合法抛 ValueError（字段名 + 原因）。

    返回原 sample（链式用）。
    """
    if not isinstance(sample, dict):
        raise ValueError(f"样本必须是 dict，得到 {type(sample)}")
    if "state" not in sample or not isinstance(sample["state"], str):
        raise ValueError("样本缺少 'state'（str）字段")
    qs = sample.get("questions")
    if not isinstance(qs, list) or not qs:
        raise ValueError("样本的 'questions' 必须是非空 list")
    names = set()
    for i, q in enumerate(qs):
        where = f"questions[{i}]"
        if not isinstance(q, dict):
            raise ValueError(f"{where} 必须是 dict")
        name = q.get("name")
        if not name or not isinstance(name, str):
            raise ValueError(f"{where} 缺少 'name'（str）")
        if name in names:
            raise ValueError(f"{where} 问题名重复: {name!r}")
        names.add(name)
        qt = _qtype(q, where)
        if qt == "choice":
            opts = q.get("options")
            if not isinstance(opts, list) or len(opts) < 1:
                raise ValueError(f"{where} choice 需要 ≥1 个 options")
            for j, o in enumerate(opts):
                if not isinstance(o, dict) or "id" not in o or "text" not in o:
                    raise ValueError(f"{where}.options[{j}] 需要 'id'/'text'")
        elif qt == "score":
            lv, lt = q.get("levels"), q.get("level_texts")
            if not (isinstance(lv, list) and isinstance(lt, list)
                    and len(lv) == len(lt) and len(lv) >= 2):
                raise ValueError(f"{where} score 需要等长的 levels/level_texts（≥2）")
    ans = sample.get("answers", {})
    if not isinstance(ans, dict):
        raise ValueError("样本的 'answers' 必须是 dict")
    for name, a in ans.items():
        if name not in names:
            raise ValueError(f"answers 里的问题名 {name!r} 不在 questions 中")
        q = next(q for q in qs if q["name"] == name)
        qt = q["type"]
        if qt == "choice":
            opt_ids = [o["id"] for o in q["options"]]
            if a not in opt_ids:
                raise ValueError(f"answers[{name!r}]={a!r} 不在 options 中 {opt_ids}")
        elif qt == "noul":
            if not isinstance(a, bool):
                raise ValueError(f"answers[{name!r}] noul 答案必须是 bool")
        elif qt == "score":
            if a not in q["levels"]:
                raise ValueError(f"answers[{name!r}]={a!r} 不在 levels 中")
    return sample


def from_legacy(item: Dict) -> Dict:
    """旧格式 {state, options, answer} → 统一 schema（单 choice 问题）。"""
    return {
        "state": item["state"],
        "questions": [{"name": "q", "type": "choice",
                       "options": item["options"]}],
        "answers": {"q": item["answer"]},
    }


def to_legacy(sample: Dict) -> Dict:
    """统一 schema → 旧格式（仅当恰好一个 choice 问题且有答案时）。"""
    qs = sample["questions"]
    if len(qs) != 1 or qs[0]["type"] != "choice":
        raise ValueError("to_legacy 只支持单个 choice 问题的样本")
    q = qs[0]
    return {"state": sample["state"], "options": q["options"],
            "answer": sample["answers"][q["name"]]}


# ---------------- 三家格式转换器 ----------------

def from_semantic_router(obj: Dict) -> Dict:
    """vllm semantic-router 风格 → 统一 schema。

    已证实的 /v1/systemone 请求体形状（vllm-sr 官方文档/d3 模型卡）：
        {"model": ..., "state": ...,
         "questions": {name: {"type": "choice"/"noul",
                              "instructions": ...,
                              "criteria": {id: 描述}}}}
    choice 用 criteria 字典（非 options 列表）；回答形状：
    choice → {"choice", "probabilities", "confidence"}，
    noul → {"noul": P(yes)}。未知字段透传到 meta。
    """
    questions = []
    for name, q in (obj.get("questions") or {}).items():
        nq: Dict = {"name": name, "type": q.get("type", "choice")}
        if nq["type"] == "choice":
            # 兼容 options=[{id,text}] 或 criteria={id: text}
            if "options" in q:
                nq["options"] = q["options"]
            elif "criteria" in q:
                nq["options"] = [{"id": k, "text": v}
                                 for k, v in q["criteria"].items()]
            else:
                raise ValueError(f"semantic_router 问题 {name!r} 缺少 options/criteria")
        elif nq["type"] == "score":
            nq["levels"] = q.get("levels") or list(range(len(q["criteria"])))
            nq["level_texts"] = (q.get("level_texts")
                                 or list(q.get("criteria", {}).values())
                                 or list(q.get("criteria", {}).keys()))
        for k in ("yes_text", "no_text", "instructions"):
            if k in q:
                nq[k] = q[k]
        questions.append(nq)
    sample = {"state": obj.get("state", obj.get("text", "")),
              "questions": questions,
              "answers": obj.get("answers", {})}
    if "meta" in obj:
        sample["meta"] = obj["meta"]
    return validate_sample(sample)


def from_laya(obj: Dict) -> Dict:
    """laya SDK 风格 → 统一 schema。

    laya 的问题形如 {"type": "choice", "instructions": ...,
    "criteria": {"billing": "invoices, payments, refunds", ...}}（公开 README
    示例）；score 型 criteria 为 list。未知字段透传到 meta。
    """
    questions = []
    for name, q in (obj.get("questions") or {}).items():
        nq: Dict = {"name": name, "type": q.get("type", "choice")}
        if nq["type"] == "choice":
            crit = q.get("criteria", {})
            if isinstance(crit, dict):
                nq["options"] = [{"id": k, "text": v}
                                 for k, v in crit.items()]
            else:  # list 兜底
                nq["options"] = [{"id": str(i), "text": str(v)}
                                 for i, v in enumerate(crit)]
        elif nq["type"] == "score":
            crit = q.get("criteria", [])
            nq["levels"] = list(range(len(crit)))
            nq["level_texts"] = [str(v) for v in crit]
        if "instructions" in q:
            nq["instructions"] = q["instructions"]
        questions.append(nq)
    sample = {"state": obj.get("state", obj.get("text", "")),
              "questions": questions,
              "answers": obj.get("answers", {})}
    # laya 的 answers 形如 {"department": {"choice": "billing", ...}} 时展平
    flat: Dict = {}
    for name, a in sample["answers"].items():
        if isinstance(a, dict):
            q = next((x for x in questions if x["name"] == name), None)
            qt = (q or {}).get("type")
            if qt == "choice" and "choice" in a:
                flat[name] = a["choice"]
            elif qt == "noul" and "noul" in a:
                flat[name] = bool(a["noul"] > 0.5) if isinstance(
                    a["noul"], (int, float)) else bool(a["noul"])
            elif qt == "score" and "expected" in a:
                flat[name] = a["expected"]
            else:
                flat[name] = a
        else:
            flat[name] = a
    sample["answers"] = flat
    if "meta" in obj or "routing" in obj:
        sample["meta"] = {k: obj[k] for k in ("meta", "routing") if k in obj}
    # laya 答案可能是连续值（score expected），放宽到最近 level
    for q in questions:
        name = q["name"]
        if q["type"] == "score" and name in sample["answers"]:
            a = sample["answers"][name]
            if a not in q["levels"] and isinstance(a, (int, float)):
                sample["answers"][name] = min(
                    q["levels"], key=lambda lv: abs(lv - a))
    return validate_sample(sample)


def from_unsloth(obj: Dict) -> Dict:
    """unsloth 决策训练样本风格 → 统一 schema。

    unsloth 文档的决策训练把样本转写为 state→action 文本对做 SFT
    （Clef-head 路线）；这里接受 {"state"/"context", "action"/"decision",
    "options"?}（细节待验证），无 options 时退化为单选项的 choice。
    """
    state = obj.get("state", obj.get("context", obj.get("prompt", "")))
    action = obj.get("action", obj.get("decision", obj.get("chosen", "")))
    options = obj.get("options")
    if options is None:
        options = [{"id": "action", "text": str(action)}]
        answer = "action"
    else:
        options = [{"id": o.get("id", str(i)), "text": o.get("text", str(o))}
                   for i, o in enumerate(options)]
        answer = obj.get("answer", obj.get("chosen_id", options[0]["id"]))
    sample = {"state": state,
              "questions": [{"name": "q", "type": "choice",
                             "options": options}],
              "answers": {"q": answer}}
    if "meta" in obj:
        sample["meta"] = obj["meta"]
    return validate_sample(sample)


# ---------------- 训练 mask ----------------

def mask_decision_labels(input_ids: torch.Tensor, prompt_len: int,
                         mask_value: int = -100) -> torch.Tensor:
    """决策训练 labels mask：只有决策 token 计 loss。

    input_ids: (B, T)；prompt_len: prompt（state 部分）长度；
    返回 labels：前 prompt_len 列置 mask_value（-100），与 collate_slm
    的 -100 约定一致。prompt_len 可为 int 或 (B,) 每样本长度。
    """
    labels = input_ids.clone()
    if isinstance(prompt_len, int):
        labels[:, :prompt_len] = mask_value
    else:
        for i, pl in enumerate(prompt_len):
            labels[i, :int(pl)] = mask_value
    return labels


def mask_position_targets(seq_len: int, mask_pos: int,
                          vocab_size: int, target_id: int,
                          device=None) -> torch.Tensor:
    """encoder [MASK] 位打分的 target：(vocab,) one-hot 风格的 -100/目标 id。

    用于 MLM 式决策头训练：只有 mask 位置计 loss，其余 -100。
    返回 (seq_len,) labels，mask 位为 target_id，其余 mask_value。
    """
    labels = torch.full((seq_len,), -100, dtype=torch.long, device=device)
    labels[mask_pos] = target_id
    return labels


# ---------------- Dataset（升级版，兼容旧格式） ----------------

class UnifiedDecisionDataset:
    """吃统一 schema 的决策数据集；同时兼容旧 {state, options, answer}。

    from_parser_rows：从 io parser 行格式组装
        （state_key/options_key/answer_key 可配，options 存 JSON 字符串时自动解析）。
    """

    def __init__(self, samples: List[Dict]):
        self.samples = [self._normalize(s) for s in samples]

    @staticmethod
    def _normalize(s: Dict) -> Dict:
        if "questions" in s:
            return validate_sample(s)
        return from_legacy(s)  # 旧格式自动升级

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, i: int) -> Dict:
        return self.samples[i]

    @classmethod
    def from_parser_rows(cls, rows: List[Dict],
                         state_key: str = "state",
                         questions_key: str = "questions",
                         answers_key: str = "answers") -> "UnifiedDecisionDataset":
        import json
        samples = []
        for r in rows:
            s = {"state": r[state_key]}
            q = r.get(questions_key, r.get("question"))
            s["questions"] = json.loads(q) if isinstance(q, str) else q
            a = r.get(answers_key, r.get("answer", {}))
            s["answers"] = json.loads(a) if isinstance(a, str) else a
            samples.append(s)
        return cls(samples)
