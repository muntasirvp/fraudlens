import numpy as np
import pandas as pd

from fraudlens.features import FEATURES, LABEL_DELAY_DAYS, WINDOWS, add_features
from fraudlens.simulate import DAY, simulate


def small():
    return simulate(n_customers=60, n_terminals=300, n_days=50, radius=15, seed=3)


def test_simulator_is_deterministic_and_labels_large_amounts():
    a, b = small(), small()
    pd.testing.assert_frame_equal(a, b)
    assert a["t"].is_monotonic_increasing
    assert (a.loc[a["amount"] > 220, "fraud"] == 1).all()


def test_windows_match_a_brute_force_calculation():
    df = add_features(small())
    delay = LABEL_DELAY_DAYS * DAY
    for i in np.random.default_rng(0).choice(len(df), 150, replace=False):
        row = df.iloc[i]
        cust = df[df["customer_id"] == row["customer_id"]]
        term = df[df["terminal_id"] == row["terminal_id"]]
        for w in WINDOWS:
            past = cust[(cust["t"] < row["t"]) & (cust["t"] >= row["t"] - w * DAY)]
            assert row[f"cust_tx_{w}d"] == len(past)
            if len(past):
                assert np.isclose(row[f"cust_avg_{w}d"], past["amount"].mean())
            old = term[(term["t"] < row["t"] - delay) & (term["t"] >= row["t"] - delay - w * DAY)]
            assert row[f"term_tx_{w}d"] == len(old)
            assert np.isclose(row[f"term_fraud_rate_{w}d"], old["fraud"].mean() if len(old) else 0)


def test_unconfirmed_labels_cannot_leak_into_features():
    tx = small()
    last = tx["t"].max()
    recent = tx["t"] >= last - LABEL_DELAY_DAYS * DAY
    flipped = tx.assign(fraud=np.where(recent, 1 - tx["fraud"], tx["fraud"]))
    a, b = add_features(tx).iloc[-1], add_features(flipped).iloc[-1]
    assert a[FEATURES].equals(b[FEATURES])
