import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.nested_cv import best_thresholds  # noqa: E402


def test_best_thresholds_picks_cheapest_threshold_and_compares_with_trivial():
    rng = np.random.default_rng(0)
    y = (rng.random(2000) < 0.2).astype(int)
    proba = np.clip(0.2 + 0.5 * (y - 0.2) + rng.normal(0, 0.15, 2000), 0.01, 0.99)   # informative scores
    rows = best_thresholds(y, proba, "demo", ratios=(1, 5))
    assert [r["ratio"] for r in rows] == [1, 5]
    for r in rows:
        assert r["best_cost"] < r["best_trivial_cost"]        # informative model beats trivial policies
    assert rows[1]["best_threshold"] <= rows[0]["best_threshold"]   # higher r -> lower threshold
