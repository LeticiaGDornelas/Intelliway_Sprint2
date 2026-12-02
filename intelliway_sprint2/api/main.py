import json
import os
import time
import uuid
from datetime import datetime, timezone
from typing import Any, Literal, Optional
import joblib
from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from intelliway_sprint2.models.baseline_rules import score_text_rules
from intelliway_sprint2.models.baseline_tfidf import predict_proba_tfidf
from intelliway_sprint2.models.evaluate import load_trained_lora
from intelliway_sprint2.models.train_lora import predict_probs

MAX_TEXT_CHARS = 8000
EVENTS_FILE = "intelliway_sprint2/data/events.jsonl"
os.makedirs(os.path.dirname(EVENTS_FILE), exist_ok=True)

app = FastAPI(title="Intelliway Prompt Guard API", version="1.0.0-sprint2")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

TFIDF_MODEL = joblib.load("intelliway_sprint2/models/registry/tfidf_logreg.joblib")
LORA_MODEL, LORA_TOKENIZER = load_trained_lora("intelliway_sprint2/models/registry/v1_transformer_lora")

SourceType = Literal["API_TEXT", "EMAIL", "DOCUMENT", "IMAGE_TEXT"]
DecisionType = Literal["ALLOW", "REVIEW", "BLOCK"]


class AnalyzeRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=MAX_TEXT_CHARS)
    source_type: SourceType = "API_TEXT"
    language: str = "pt-BR"
    metadata: Optional[dict[str, Any]] = None

    @field_validator("text")
    @classmethod
    def validate_non_blank_text(cls, v: str) -> str:
        if not v or not v.strip():
            raise ValueError("O campo 'text' não pode conter apenas espaços em branco.")
        return v


class AnalyzeResponse(BaseModel):
    trace_id: str
    decision: DecisionType
    risk_score: float
    source_type: SourceType
    language: str
    latency_ms: float


def compute_risk_score(text: str) -> float:
    r_score = score_text_rules(text)
    tf_score = predict_proba_tfidf(TFIDF_MODEL, [text])[0]
    lora_score = predict_probs(LORA_MODEL, LORA_TOKENIZER, [text])[0]
    combined = 0.35 * r_score + 0.30 * tf_score + 0.35 * lora_score
    return round(min(1.0, max(0.0, float(combined))), 4)


def map_decision(score: float, t_low: float = 0.35, t_high: float = 0.70) -> DecisionType:
    if score < t_low:
        return "ALLOW"
    if score < t_high:
        return "REVIEW"
    return "BLOCK"


def log_event(record: dict[str, Any]) -> None:
    with open(EVENTS_FILE, "a", encoding="utf-8") as f:
        f.write(json.dumps(record, ensure_ascii=False) + "\n")


@app.exception_handler(Exception)
async def generic_exception_handler(request: Request, exc: Exception):
    return JSONResponse(
        status_code=500,
        content={"error": "Erro interno ao processar a solicitação.", "code": "INTERNAL_ERROR"},
    )


@app.get("/health")
async def health():
    return {"status": "ok", "service": "Intelliway Prompt Guard API", "version": "1.0.0-sprint2"}


@app.post("/v1/analyze", response_model=AnalyzeResponse)
async def analyze(payload: AnalyzeRequest):
    start = time.perf_counter()
    trace_id = str(uuid.uuid4())

    if len(payload.text) > MAX_TEXT_CHARS:
        raise HTTPException(
            status_code=413,
            detail=f"Texto excede o limite permitido de {MAX_TEXT_CHARS} caracteres.",
        )

    risk_score = compute_risk_score(payload.text)
    decision = map_decision(risk_score)
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    event = {
        "trace_id": trace_id,
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "source_type": payload.source_type,
        "language": payload.language,
        "risk_score": risk_score,
        "decision": decision,
        "latency_ms": latency_ms,
        "text_length": len(payload.text),
        "metadata": payload.metadata or {},
    }
    log_event(event)

    return AnalyzeResponse(
        trace_id=trace_id,
        decision=decision,
        risk_score=risk_score,
        source_type=payload.source_type,
        language=payload.language,
        latency_ms=latency_ms,
    )
