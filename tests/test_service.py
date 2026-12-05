import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from api.service import ModelService, band_for, build_feature_dict, feature_label  # noqa: E402
from src.preprocess import build_preprocessor  # noqa: E402

PAY = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]
FEATURES = (["LIMIT_BAL", "EDUCATION"] + PAY + [f"BILL_AMT{i}" for i in range(1, 7)]
            + [f"PAY_AMT{i}" for i in range(1, 7)])


def sample(pay_status, n_pay=None):
    return build_feature_dict(50000, 2, pay_status, [10000] * 6, [1000] * 6)


@pytest.fixture(scope="module")
def service(tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    rng = np.random.default_rng(0)
    n = 4000
    X = pd.DataFrame({
        "LIMIT_BAL": rng.integers(10000, 500000, n), "EDUCATION": rng.integers(1, 5, n),
        **{c: rng.integers(-2, 4, n) for c in PAY},
        **{f"BILL_AMT{i}": rng.integers(0, 200000, n) for i in range(1, 7)},
        **{f"PAY_AMT{i}": rng.integers(0, 20000, n) for i in range(1, 7)}})[FEATURES]
    y = (rng.random(n) < 1 / (1 + np.exp(-(-1.8 + 0.9 * X["PAY_0"].clip(-1, 3))))).astype(int)
    pipe = Pipeline([("prep", build_preprocessor(FEATURES, scale=False)),
                     ("clf", HistGradientBoostingClassifier(max_iter=60, random_state=0))]).fit(X, y)
    joblib.dump(pipe, d / "m.joblib")
    (d / "meta.json").write_text(json.dumps({
        "model": "Gradient boosting (sklearn)", "features": FEATURES, "trained_on": "2026-01-01",
        "thresholds_by_cost_ratio": {"1": 0.5, "2": 0.3, "5": 0.15, "10": 0.1},
        "scikit_learn": sklearn.__version__, "n_training_rows": n, "intended_use": "test"}))
    (d / "ref.json").write_text(json.dumps({
        "median": {c: float(X[c].median()) for c in FEATURES},
        "range": {c: [float(X[c].min()), float(X[c].max())] for c in FEATURES}}))
    return ModelService(d / "m.joblib", d / "meta.json", d / "ref.json", explain_method="occlusion")


def test_build_feature_dict_maps_latest_first_and_has_all_features():
    f = build_feature_dict(1, 2, [1, 2, 3, 4, 5, 6], [10, 20, 30, 40, 50, 60], [7, 8, 9, 10, 11, 12])
    assert set(f) == set(FEATURES)
    assert f["PAY_0"] == 1 and f["PAY_6"] == 6          # list index 0 is the latest month
    assert f["BILL_AMT1"] == 10 and f["PAY_AMT6"] == 12


def test_band_boundaries():
    assert band_for(0.149, 0.15, 0.30) == "Approve"
    assert band_for(0.15, 0.15, 0.30) == "Review"
    assert band_for(0.30, 0.15, 0.30) == "Decline"


def test_prediction_structure_and_risk_ordering(service):
    low = service.predict_one(sample([-1, -1, -1, -1, -1, -1]))
    high = service.predict_one(sample([3, 3, 2, 2, 2, 2]))
    assert 0 < low["default_probability"] < high["default_probability"] < 1
    assert high["band"] in ("Review", "Decline")
    assert low["thresholds"] == {"review_from": 0.15, "decline_from": 0.3}
    assert high["model_version"] == "2026-01-01-gradient"
    assert "not a lending tool" in high["disclaimer"]


def test_explanation_points_at_the_delay(service):
    out = service.predict_one(sample([3, 0, 0, 0, 0, 0]), top_k=3)
    top = out["top_factors"][0]
    assert top["feature"] == "PAY_0" and top["direction"] == "increases risk" and top["effect"] > 0
    assert out["explanation_method"] == "occlusion" and out["effect_unit"] == "probability"
    assert len(out["top_factors"]) <= 3
    effects = [abs(f["effect"]) for f in out["top_factors"]]
    assert effects == sorted(effects, reverse=True)


def test_explain_false_returns_no_factors(service):
    out = service.predict_one(sample([1, 0, 0, 0, 0, 0]), explain=False)
    assert out["top_factors"] is None and out["explanation_method"] is None


def test_out_of_range_input_gives_warning(service):
    rec = sample([0, 0, 0, 0, 0, 0])
    rec["LIMIT_BAL"] = 9_000_000
    out = service.predict_one(rec)
    assert any("Credit limit" in w for w in out["warnings"])


def test_missing_feature_raises(service):
    rec = sample([0, 0, 0, 0, 0, 0])
    del rec["PAY_AMT3"]
    with pytest.raises(ValueError):
        service.predict_one(rec)


def test_info_and_labels(service):
    info = service.info()
    assert info["n_features"] == 20 and info["bands"]["decline_from"] == 0.3
    assert feature_label("PAY_3") == "Repayment status, 2 months earlier"
    assert feature_label("BILL_AMT1") == "Bill amount, latest month"
