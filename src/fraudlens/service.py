"""Loads the exported artifacts and scores payments."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import xgboost as xgb

from .explain import Fact, explain
from .features import FEATURES


class FraudService:
    def __init__(self, artifacts: Path):
        self.model = xgb.XGBClassifier()
        self.model.load_model(artifacts / "model.json")
        self.metrics = json.loads((artifacts / "metrics.json").read_text())
        self.threshold = self.metrics["test"]["xgboost"]["threshold"]
        alerts = json.loads((artifacts / "alerts.json").read_text())
        self.alerts = {a["tx_id"]: a for a in alerts}

    def score(self, row: dict) -> float:
        frame = pd.DataFrame([{f: row.get(f) for f in FEATURES}]).astype("float64")
        return float(self.model.predict_proba(frame)[0, 1])

    def facts(self, row: dict) -> list[Fact]:
        return explain(self.model, row)
