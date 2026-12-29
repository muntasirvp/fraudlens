"""Check the modelling approach on REAL data: the public ULB credit-card dataset.

284,807 European card payments from 2013. Its features are anonymised (V1..V28), so
it is good for measuring a classifier but useless for readable explanations;
that is why the application itself runs on simulated payments.

    python -m fraudlens.benchmark
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .train import evaluate, fit_xgb

URL = "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=URL, help="local path or URL of creditcard.csv")
    parser.add_argument("--out", type=Path, default=Path("artifacts/benchmark.json"))
    args = parser.parse_args()

    df = pd.read_csv(args.data).sort_values("Time", kind="stable")
    cols = [c for c in df.columns if c not in ("Time", "Class")]
    # Chronological 60/20/20 split: predict the future from the past.
    a, b = int(len(df) * 0.6), int(len(df) * 0.8)
    train, valid, test = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
    model = fit_xgb(train[cols], train["Class"], valid[cols], valid["Class"])
    threshold = float(np.quantile(model.predict_proba(valid[cols])[:, 1], 1 - 0.002))
    result = {
        "payments": len(df),
        "test_payments": len(test),
        "test_frauds": int(test["Class"].sum()),
        **evaluate(test["Class"].to_numpy(), model.predict_proba(test[cols])[:, 1], threshold),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
