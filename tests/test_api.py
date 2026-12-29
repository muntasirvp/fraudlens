import sys

import pytest
from fastapi.testclient import TestClient

from fraudlens import api, train


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    """Train a small model end to end, then serve it."""
    out = tmp_path_factory.mktemp("artifacts")
    patch = pytest.MonkeyPatch()
    patch.setattr(sys, "argv", ["train", "--customers", "500", "--terminals", "1000", "--out", str(out)])
    train.main()
    patch.setenv("FRAUDLENS_ARTIFACTS", str(out))
    patch.delenv("FRAUDLENS_LLM_MODEL", raising=False)
    api.service.cache_clear()
    api.writer.cache_clear()
    yield TestClient(api.app)
    patch.undo()


def test_alert_flow(client):
    assert client.get("/").status_code == 200
    alert = client.get("/api/alerts?limit=1").json()[0]
    detail = client.get(f"/api/alerts/{alert['tx_id']}").json()
    assert detail["facts"][0]["id"] == "F1"
    note = client.post(f"/api/alerts/{alert['tx_id']}/note").json()
    assert note["source"] == "template" and note["note"]["reasons"]


def test_scoring_ranks_a_compromised_terminal_higher(client):
    normal = {
        "amount": 40, "cust_tx_1d": 2, "cust_tx_7d": 14, "cust_tx_30d": 60,
        "cust_avg_1d": 42, "cust_avg_7d": 41, "cust_avg_30d": 40,
        "term_tx_1d": 1, "term_tx_7d": 7, "term_tx_30d": 30,
    }  # fmt: skip
    bad = {**normal, "term_fraud_rate_1d": 1, "term_fraud_rate_7d": 1, "term_fraud_rate_30d": 0.6}
    low, high = (client.post("/api/score", json=p).json() for p in (normal, bad))
    assert low["score"] < high["score"]
    assert not low["flagged"]


def test_bad_requests(client):
    assert client.post("/api/score", json={"amount": -5}).status_code == 422
    assert client.get("/api/alerts/999999999").status_code == 404
