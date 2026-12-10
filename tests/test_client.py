import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("requests")
import requests  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from app.client import (PRESETS, band_message, build_payload, call_api,  # noqa: E402
                        format_validation_errors, predict_embedded, validate_payload)


def fake_response(status, body):
    r = MagicMock()
    r.status_code, r.ok = status, 200 <= status < 300
    r.json.return_value = body
    return r


def test_build_payload_converts_types():
    p = PRESETS["One month late"]
    out = build_payload(p["limit_bal"], p["education"], p["pay_status"], p["bill_amounts"],
                        p["payment_amounts"], explain=False)
    assert out["limit_bal"] == 100000 and out["explain"] is False
    assert out["pay_status"] == [1, 0, 0, 0, 0, 0]
    assert all(isinstance(x, float) for x in out["bill_amounts"])
    assert len(out["payment_amounts"]) == 6


def test_build_payload_rejects_empty_cells():
    with pytest.raises(ValueError):
        build_payload(1000, 2, [0, 0, float("nan"), 0, 0, 0], [1.0] * 6, [1.0] * 6)
    with pytest.raises(ValueError):
        build_payload(1000, 2, [0] * 6, [1.0, None, 1.0, 1.0, 1.0, 1.0], [1.0] * 6)


def test_format_validation_errors():
    body = {"detail": [{"loc": ["body", "pay_status"], "msg": "must be between -2 and 9", "type": "value_error"}]}
    assert format_validation_errors(body) == ["pay_status: must be between -2 and 9"]
    assert format_validation_errors({"detail": "missing features"}) == ["missing features"]


def test_call_api_success_and_errors():
    with patch("requests.request", return_value=fake_response(200, {"ok": 1})):
        assert call_api("GET", "http://x", "/health") == (True, {"ok": 1}, None)
    bad = {"detail": [{"loc": ["body", "limit_bal"], "msg": "too small"}]}
    with patch("requests.request", return_value=fake_response(422, bad)):
        ok, data, err = call_api("POST", "http://x", "/predict", {})
        assert not ok and "limit_bal: too small" in err
    with patch("requests.request", return_value=fake_response(500, {})):
        assert not call_api("GET", "http://x", "/health")[0]
    with patch("requests.request", side_effect=requests.exceptions.ConnectionError()):
        ok, data, err = call_api("GET", "http://x", "/health")
        assert not ok and "uvicorn" in err
    with patch("requests.request", side_effect=requests.exceptions.Timeout()):
        assert "too long" in call_api("GET", "http://x", "/health")[2]


def test_band_messages_and_presets():
    assert band_message("Approve")[0] == "success"
    assert band_message("Review")[0] == "warning"
    assert band_message("Decline")[0] == "error"
    for p in PRESETS.values():
        assert len(p["pay_status"]) == len(p["bill_amounts"]) == len(p["payment_amounts"]) == 6


def valid_payload():
    p = PRESETS["One month late"]
    return build_payload(p["limit_bal"], p["education"], p["pay_status"], p["bill_amounts"],
                         p["payment_amounts"])


def test_validate_payload_accepts_presets_and_rejects_bad_values():
    assert validate_payload(valid_payload()) == []
    for change in ({"pay_status": [0, 0, 0, 0, 0, 99]}, {"payment_amounts": [-5, 0, 0, 0, 0, 0]},
                   {"limit_bal": -1}, {"education": 9}, {"pay_status": [0, 0, 0]}):
        assert validate_payload({**valid_payload(), **change}), change


def test_predict_embedded_uses_the_service_and_validates_first():
    class FakeService:
        def predict_one(self, features, explain=True):
            assert features["PAY_0"] == 1 and features["LIMIT_BAL"] == 100000 and len(features) == 20
            return {"default_probability": 0.2}

    ok, result, err = predict_embedded(FakeService(), valid_payload())
    assert ok and result == {"default_probability": 0.2} and err is None
    ok, result, err = predict_embedded(FakeService(), {**valid_payload(), "pay_status": [0, 0, 0, 0, 0, 99]})
    assert not ok and "pay_status" in err
