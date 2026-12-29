"""Leakage-safe behavioural features.

Customer features use only payments strictly *before* the current one. Terminal
fraud rates additionally ignore the last `LABEL_DELAY_DAYS` days, because in
practice a payment is only confirmed as fraud days later, once it is disputed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .simulate import DAY

LABEL_DELAY_DAYS = 7
WINDOWS = (1, 7, 30)

FEATURES = [
    "amount",
    "is_night",
    "is_weekend",
    *[f"cust_tx_{w}d" for w in WINDOWS],
    *[f"cust_avg_{w}d" for w in WINDOWS],
    "amount_ratio_30d",
    *[f"term_tx_{w}d" for w in WINDOWS],
    *[f"term_fraud_rate_{w}d" for w in WINDOWS],
]


def _window_sums(group, t, values, lo_age, hi_age):
    """For each row, count and sum `values` of same-group rows with time in [t-hi_age, t-lo_age).

    A combined (group, time) key makes every window a pair of binary searches
    over a prefix sum, i.e. O(n log n) with no Python loop.
    """
    span = int(t.max()) + 1 + hi_age
    key = group.astype("int64") * span + t + hi_age  # shift so t-hi_age >= 0
    order = np.argsort(key, kind="stable")
    sorted_key = key[order]
    prefix = np.concatenate([[0.0], np.cumsum(values[order], dtype="float64")])
    floor = group.astype("int64") * span
    lo = np.searchsorted(sorted_key, np.maximum(key - hi_age, floor), side="left")
    hi = np.searchsorted(sorted_key, np.maximum(key - lo_age, floor), side="left")
    return hi - lo, prefix[hi] - prefix[lo]


def _mean(total, count, default):
    return np.divide(total, count, out=np.full(len(count), default, dtype="float64"), where=count > 0)


def add_features(tx: pd.DataFrame) -> pd.DataFrame:
    out = tx.copy()
    t = tx["t"].to_numpy("int64")
    customer = tx["customer_id"].to_numpy("int64")
    terminal = tx["terminal_id"].to_numpy("int64")
    amount = tx["amount"].to_numpy("float64")
    fraud = tx["fraud"].to_numpy("float64")

    out["is_night"] = ((t % DAY) < 6 * 3600).astype("int8")
    out["is_weekend"] = (tx["timestamp"].dt.day_of_week >= 5).astype("int8")

    delay = LABEL_DELAY_DAYS * DAY
    for w in WINDOWS:
        n, total = _window_sums(customer, t, amount, 0, w * DAY)
        out[f"cust_tx_{w}d"] = n
        out[f"cust_avg_{w}d"] = _mean(total, n, np.nan)
        n, total = _window_sums(terminal, t, fraud, delay, delay + w * DAY)
        out[f"term_tx_{w}d"] = n
        out[f"term_fraud_rate_{w}d"] = _mean(total, n, 0.0)
    out["amount_ratio_30d"] = amount / np.maximum(out["cust_avg_30d"], 0.01)
    return out
