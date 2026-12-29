"""Synthetic card-payment generator.

Independent, vectorised implementation of the simulator *described* in the open
"Reproducible Machine Learning for Credit Card Fraud Detection" handbook
(Le Borgne et al.), including its three fraud scenarios:

1. any payment above 220 is fraudulent;
2. two terminals are compromised per day, for 28 days (e.g. skimming);
3. three customers are compromised per day, for 14 days, and a third of their
   payments are fraudulent with the amount multiplied by five.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

DAY = 86_400
START = "2025-01-01"


def simulate(
    n_customers: int = 5_000,
    n_terminals: int = 10_000,
    n_days: int = 183,
    radius: float = 5.0,
    seed: int = 7,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    cust_xy = rng.uniform(0, 100, (n_customers, 2))
    term_xy = rng.uniform(0, 100, (n_terminals, 2))
    mean_amount = rng.uniform(5, 100, n_customers)
    daily_rate = rng.uniform(0, 4, n_customers)

    # Each customer pays only at terminals within `radius` of home.
    parts = []
    for c in range(n_customers):
        near = np.flatnonzero(((term_xy - cust_xy[c]) ** 2).sum(axis=1) < radius**2)
        if near.size == 0:
            continue
        per_day = rng.poisson(daily_rate[c], n_days)
        n = int(per_day.sum())
        day = np.repeat(np.arange(n_days), per_day)
        second = rng.normal(DAY / 2, 20_000, n)
        amount = rng.normal(mean_amount[c], mean_amount[c] / 2, n)
        negative = amount < 0
        amount[negative] = rng.uniform(0, 2 * mean_amount[c], int(negative.sum()))
        ok = (second > 0) & (second < DAY)
        parts.append(
            pd.DataFrame(
                {
                    "customer_id": c,
                    "terminal_id": rng.choice(near, n),
                    "day": day,
                    "t": day * DAY + second.astype("int64"),
                    "amount": amount.round(2),
                }
            )[ok]
        )

    tx = pd.concat(parts, ignore_index=True).sort_values("t", kind="stable", ignore_index=True)
    _inject_fraud(tx, n_customers, n_terminals, n_days, rng)
    tx.insert(0, "tx_id", np.arange(len(tx)))
    tx["timestamp"] = pd.Timestamp(START) + pd.to_timedelta(tx["t"], unit="s")
    return tx


def _inject_fraud(tx, n_customers, n_terminals, n_days, rng) -> None:
    day = tx["day"].to_numpy()
    amount = tx["amount"].to_numpy(copy=True)
    scenario = np.where(amount > 220, 1, 0)

    # compromised[entity, day] tables turn both scenarios into a single lookup.
    terminals = np.zeros((n_terminals, n_days), dtype=bool)
    customers = np.zeros((n_customers, n_days), dtype=bool)
    for d in range(n_days):
        terminals[rng.choice(n_terminals, 2, replace=False), d : d + 28] = True
        customers[rng.choice(n_customers, 3, replace=False), d : d + 14] = True

    scenario[terminals[tx["terminal_id"].to_numpy(), day]] = 2
    hit = customers[tx["customer_id"].to_numpy(), day] & (rng.random(len(tx)) < 1 / 3)
    amount[hit] *= 5
    scenario[hit] = 3

    tx["amount"] = amount.round(2)
    tx["fraud"] = (scenario > 0).astype("int8")
    tx["scenario"] = scenario.astype("int8")
