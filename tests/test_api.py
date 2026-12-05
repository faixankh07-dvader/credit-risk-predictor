import sys
from pathlib import Path

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")
from fastapi.testclient import TestClient  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
if not (ROOT / "models" / "champion.joblib").exists():
    pytest.skip("models/champion.joblib not found", allow_module_level=True)

from api.main import app  # noqa: E402

VALID = {"limit_bal": 50000, "education": 2, "pay_status": [0, 0, 1, 0, 0, 0],
         "bill_amounts": [12000, 11500, 11000, 10000, 9500, 9000],
         "payment_amounts": [1500, 1500, 1200, 1000, 1000, 900]}


@pytest.fixture(scope="module")
def client():
    with TestClient(app) as c:      # runs the startup that loads the model
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_model_info(client):
    body = client.get("/model-info").json()
    assert body["n_features"] == 20 and "disclaimer" in body


def test_predict_valid(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["default_probability"] <= 1
    assert body["band"] in ("Approve", "Review", "Decline")
    assert "disclaimer" in body


def test_predict_without_explanation(client):
    r = client.post("/predict", json={**VALID, "explain": False})
    assert r.status_code == 200 and r.json()["top_factors"] is None


def test_delay_raises_risk(client):
    low = client.post("/predict", json={**VALID, "pay_status": [-1, -1, -1, -1, -1, -1]}).json()
    high = client.post("/predict", json={**VALID, "pay_status": [3, 3, 2, 2, 2, 2]}).json()
    assert high["default_probability"] > low["default_probability"]


@pytest.mark.parametrize("bad", [
    {"pay_status": [0, 0, 0]},                       # wrong length
    {"pay_status": [0, 0, 0, 0, 0, 99]},             # out of range
    {"payment_amounts": [-5, 0, 0, 0, 0, 0]},        # negative payment
    {"limit_bal": -1},                               # negative limit
    {"education": 9},                                # unknown education code
])
def test_invalid_input_is_rejected(client, bad):
    assert client.post("/predict", json={**VALID, **bad}).status_code == 422


def test_missing_field_is_rejected(client):
    body = dict(VALID)
    del body["bill_amounts"]
    assert client.post("/predict", json=body).status_code == 422
