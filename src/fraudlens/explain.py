"""Turn a model score into numbered, plain-language facts.

Contributions are exact TreeSHAP values computed by XGBoost itself (log-odds).
These facts are the ONLY evidence the language model is ever shown.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import pandas as pd
import xgboost as xgb

from .features import FEATURES, LABEL_DELAY_DAYS


@dataclass(frozen=True)
class Fact:
    id: str
    feature: str
    text: str
    contribution: float

    def to_dict(self) -> dict:
        return asdict(self)


def describe(feature: str, row: dict) -> str:
    value = row.get(feature)
    missing = value is None or (isinstance(value, float) and math.isnan(value))
    window = feature.rsplit("_", 1)[-1].removesuffix("d")
    period = "day" if window == "1" else f"{window} days"
    if feature == "amount":
        return f"The payment amount is {value:.2f}."
    if feature == "is_night":
        return "The payment was made at night." if value else "The payment was made in daytime."
    if feature == "is_weekend":
        return "The payment was made on a weekend." if value else "The payment was made on a weekday."
    if feature == "amount_ratio_30d":
        if missing:
            return "The customer has no recent spending history to compare the amount with."
        return f"The amount is {value:.1f} times the customer's usual spend."
    if feature.startswith("cust_tx"):
        return f"The customer made {int(value)} earlier payments in the last {period}."
    if feature.startswith("cust_avg"):
        if missing:
            return f"The customer made no earlier payments in the last {period}."
        return f"The customer's average spend over the last {period} is {value:.2f}."
    if feature.startswith("term_tx"):
        return (
            f"The terminal took {int(value)} payments in the {window}-day window "
            f"ending {LABEL_DELAY_DAYS} days ago."
        )
    return (
        f"{100 * value:.1f}% of the terminal's payments were confirmed fraud in the "
        f"{window}-day window ending {LABEL_DELAY_DAYS} days ago."
    )


def explain(model: xgb.XGBClassifier, row: dict, top: int = 6) -> list[Fact]:
    """The `top` most influential features for one payment, strongest first."""
    frame = pd.DataFrame([{f: row.get(f) for f in FEATURES}]).astype("float64")
    contributions = model.get_booster().predict(xgb.DMatrix(frame), pred_contribs=True)[0]
    ranked = sorted(zip(FEATURES, contributions[:-1], strict=True), key=lambda p: -abs(p[1]))[:top]
    return [
        Fact(f"F{i}", name, describe(name, row), round(float(c), 3))
        for i, (name, c) in enumerate(ranked, start=1)
    ]
