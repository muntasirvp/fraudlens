"""Train, evaluate on a later time period, and export the model plus demo alerts.

python -m fraudlens.train
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import xgboost as xgb
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .features import FEATURES, add_features
from .simulate import simulate

# Days. The first 37 only warm up the 30-day window behind a 7-day label delay;
# the 7-day gaps stop training on labels that would not have arrived yet.
TRAIN, VALID, TEST = (37, 118), (125, 145), (152, 183)
REVIEW_BUDGET = 0.005  # share of payments the analysts can review


def between(df: pd.DataFrame, days: tuple[int, int]) -> pd.DataFrame:
    return df[(df["day"] >= days[0]) & (df["day"] < days[1])]


def evaluate(y: np.ndarray, score: np.ndarray, threshold: float) -> dict:
    flagged = score >= threshold
    caught = int((flagged & (y == 1)).sum())
    return {
        "roc_auc": round(float(roc_auc_score(y, score)), 4),
        "average_precision": round(float(average_precision_score(y, score)), 4),
        "precision": round(caught / max(int(flagged.sum()), 1), 4),
        "recall": round(caught / int(y.sum()), 4),
        "share_flagged": round(float(flagged.mean()), 5),
    }


def fit_xgb(X, y, Xv, yv, seed: int = 7) -> xgb.XGBClassifier:
    model = xgb.XGBClassifier(
        n_estimators=600,
        learning_rate=0.05,
        max_depth=6,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        # The default 256 quantile bins are too coarse for the rare large amounts, so
        # trees could not isolate them. Picked on validation average precision.
        max_bin=16_384,
        eval_metric="aucpr",
        early_stopping_rounds=40,
        random_state=seed,
    )
    return model.fit(X, y, eval_set=[(Xv, yv)], verbose=False)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--customers", type=int, default=5_000)
    parser.add_argument("--terminals", type=int, default=10_000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--out", type=Path, default=Path("artifacts"))
    args = parser.parse_args()

    print("simulating payments and building features...")
    df = add_features(simulate(args.customers, args.terminals, seed=args.seed))
    train, valid, test = (between(df, d) for d in (TRAIN, VALID, TEST))
    ytr, yva, yte = (part["fraud"].to_numpy() for part in (train, valid, test))

    print(f"training on {len(train):,} payments...")
    model = fit_xgb(train[FEATURES], ytr, valid[FEATURES], yva, args.seed)
    logistic = make_pipeline(SimpleImputer(), StandardScaler(), LogisticRegression(max_iter=1000)).fit(
        train[FEATURES], ytr
    )

    scorers = {
        "amount_only": lambda d: d["amount"].to_numpy(),
        "logistic_regression": lambda d: logistic.predict_proba(d[FEATURES])[:, 1],
        "xgboost": lambda d: model.predict_proba(d[FEATURES])[:, 1],
    }
    results = {}
    for name, scorer in scorers.items():
        # Thresholds come from validation, never from the test period.
        threshold = float(np.quantile(scorer(valid), 1 - REVIEW_BUDGET))
        results[name] = evaluate(yte, scorer(test), threshold)
        results[name]["threshold"] = round(threshold, 4)

    score = scorers["xgboost"](test)
    threshold = results["xgboost"]["threshold"]
    test = test.assign(score=score)
    metrics = {
        "seed": args.seed,
        "payments": len(df),
        "fraud_rate": round(float(df["fraud"].mean()), 5),
        "split": {"train": len(train), "valid": len(valid), "test": len(test)},
        "review_budget": REVIEW_BUDGET,
        "test": results,
        "xgboost_recall_by_scenario": {
            str(s): round(float((g["score"] >= threshold).mean()), 4)
            for s, g in test[test["fraud"] == 1].groupby("scenario")
        },
        # With more fraud than review capacity, recall cannot exceed this.
        "max_possible_recall": round(min(1.0, float((score >= threshold).mean()) / float(yte.mean())), 4),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    model.save_model(args.out / "model.json")
    (args.out / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    alerts = test[test["score"] >= threshold]
    alerts = alerts.sample(min(200, len(alerts)), random_state=args.seed)
    alerts.sort_values("score", ascending=False).to_json(
        args.out / "alerts.json", orient="records", date_format="iso", indent=1
    )
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
