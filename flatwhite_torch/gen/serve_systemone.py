# -*- coding: utf-8 -*-
"""System-1 决策 serving：FastAPI 实现 /v1/systemone 端点。

对标 vllm semantic-router 的 SystemOne 协议（OpenAI 兼容风格，
借鉴 docs/from_model_fs_chat.md 的协议清单思路）：

    POST /v1/systemone
    请求体：{"state": str, "questions": {name: {type, ...}}, "model": str?}
    返回体：{"answers": {name: {...}}, "model": str}

    GET /health → {"status": "ok"}

依赖 fastapi（`pyproject [serve]` extra，`uv sync --extra serve`）；
import 时不强依赖，缺失时抛清晰错误。

用法：
    from flatwhite_torch.gen.serve_systemone import create_app
    app = create_app(decision_model)   # DecisionModel 或 EncoderDecisionModel
    uvicorn flatwhite_torch.gen.serve_systemone:app --port 8000
"""

from __future__ import annotations

from typing import Any, Dict, Optional

try:
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel
    _SERVE_AVAILABLE = True
    _SERVE_ERR: Optional[Exception] = None
except Exception as e:  # pragma: no cover - 缺依赖分支
    _SERVE_AVAILABLE = False
    _SERVE_ERR = e
    FastAPI = HTTPException = None
    BaseModel = object


def require_serve() -> None:
    if not _SERVE_AVAILABLE:
        raise RuntimeError(
            "决策 serving 需要 fastapi，请执行 `uv sync --extra serve` 安装。"
            f"原始错误：{_SERVE_ERR}")


class SystemOneRequest(BaseModel):
    state: str
    questions: Dict[str, Dict[str, Any]]
    model: Optional[str] = "system-one"


class SystemOneResponse(BaseModel):
    answers: Dict[str, Dict[str, Any]]
    model: str


def _decide_from_text(model, state: str,
                      questions: Dict[str, Dict]) -> Dict[str, Dict]:
    """统一两种模型的 decide 调用：优先 decide_from_text，否则编码后调 decide。"""
    if hasattr(model, "decide_from_text"):
        return model.decide_from_text(state, questions)
    if hasattr(model, "_encode"):  # DecisionModel（causal）：state 转 ids
        return model.decide(model._encode(state), questions)
    # EncoderDecisionModel：decide 直接吃文本
    return model.decide(state, questions)


def create_app(model, model_name: str = "system-one"):
    """创建 FastAPI app（model 为 DecisionModel 或 EncoderDecisionModel）。"""
    require_serve()
    app = FastAPI(title="flatwhite-torch system-one",
                  version="0.1.0")

    @app.get("/health")
    def _health():
        return {"status": "ok", "model": model_name}

    @app.post("/v1/systemone", response_model=SystemOneResponse)
    def _systemone(req: SystemOneRequest):
        try:
            answers = _decide_from_text(model, req.state, req.questions)
        except ValueError as e:
            raise HTTPException(status_code=422, detail=str(e))
        except Exception as e:  # 推理异常转为 500，信息脱敏
            raise HTTPException(status_code=500,
                                detail=f"inference failed: {type(e).__name__}")
        return SystemOneResponse(
            answers=answers, model=req.model or model_name)

    return app
