"""HTTP API and analyst page. Run with: uvicorn fraudlens.api:app"""

from __future__ import annotations

import os
from functools import lru_cache
from importlib.resources import files
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .notes import NoteResult, NoteWriter
from .retrieval import PolicyRetriever
from .service import FraudService

app = FastAPI(title="FraudLens", description="Explainable fraud scoring with grounded case notes")


@lru_cache
def service() -> FraudService:
    return FraudService(Path(os.getenv("FRAUDLENS_ARTIFACTS", "artifacts")))


@lru_cache
def retriever() -> PolicyRetriever:
    return PolicyRetriever()


@lru_cache
def writer() -> NoteWriter:
    return NoteWriter()


class Payment(BaseModel):
    """Model inputs, normally supplied by a feature store. Null average = no history."""

    amount: float = Field(gt=0)
    is_night: bool = False
    is_weekend: bool = False
    cust_tx_1d: int = Field(0, ge=0)
    cust_tx_7d: int = Field(0, ge=0)
    cust_tx_30d: int = Field(0, ge=0)
    cust_avg_1d: float | None = Field(None, ge=0)
    cust_avg_7d: float | None = Field(None, ge=0)
    cust_avg_30d: float | None = Field(None, ge=0)
    term_tx_1d: int = Field(0, ge=0)
    term_tx_7d: int = Field(0, ge=0)
    term_tx_30d: int = Field(0, ge=0)
    term_fraud_rate_1d: float = Field(0, ge=0, le=1)
    term_fraud_rate_7d: float = Field(0, ge=0, le=1)
    term_fraud_rate_30d: float = Field(0, ge=0, le=1)

    def features(self) -> dict:
        average = self.cust_avg_30d
        ratio = None if average is None else self.amount / max(average, 0.01)
        return {**self.model_dump(), "amount_ratio_30d": ratio}


def _alert(tx_id: int) -> dict:
    alert = service().alerts.get(tx_id)
    if alert is None:
        raise HTTPException(404, "No such alert")
    return alert


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def page() -> str:
    return files("fraudlens").joinpath("static/index.html").read_text(encoding="utf-8")


@app.get("/api/metrics")
def metrics() -> dict:
    return service().metrics


@app.post("/api/score")
def score(payment: Payment) -> dict:
    row = payment.features()
    value = service().score(row)
    return {
        "score": round(value, 4),
        "flagged": value >= service().threshold,
        "facts": [f.to_dict() for f in service().facts(row)],
    }


@app.get("/api/alerts")
def alerts(limit: int = 50) -> list[dict]:
    keys = ("tx_id", "timestamp", "customer_id", "terminal_id", "amount", "score")
    return [{k: a[k] for k in keys} for a in list(service().alerts.values())[: max(limit, 0)]]


@app.get("/api/alerts/{tx_id}")
def alert(tx_id: int) -> dict:
    row = _alert(tx_id)
    return {
        "tx_id": tx_id,
        "score": round(row["score"], 4),
        "facts": [f.to_dict() for f in service().facts(row)],
    }


@app.post("/api/alerts/{tx_id}/note")
def note(tx_id: int) -> NoteResult:
    facts = service().facts(_alert(tx_id))
    return writer().write(facts, retriever().search(facts))
