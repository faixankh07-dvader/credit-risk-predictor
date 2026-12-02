import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.final_eval import CHAMPION, REFERENCE, bootstrap, cost, trivial_cost  # noqa: E402


def test_cost_and_trivial_cost():
    y = np.array([1, 1, 0, 0, 0, 0])
    pred = np.array([1, 0, 1, 0, 0, 0])          # one false negative, one false positive
    assert cost(y, pred, 1) == 2
    assert cost(y, pred, 5) == 6
    assert trivial_cost(y, 1) == 2                # approve all: 1 x 2 defaulters
    assert trivial_cost(y, 10) == 4               # decline all: 4 good customers


def test_bootstrap_gives_sensible_intervals():
    rng = np.random.default_rng(0)
    y = (rng.random(1500) < 0.2).astype(int)
    good = np.clip(0.2 + 0.5 * (y - 0.2) + rng.normal(0, 0.15, 1500), 0.01, 0.99)
    weak = np.clip(0.2 + 0.1 * (y - 0.2) + rng.normal(0, 0.15, 1500), 0.01, 0.99)
    thr = {m: {1: 0.5, 2: 0.3, 5: 0.2, 10: 0.1} for m in (CHAMPION, REFERENCE)}
    b = bootstrap(y, {CHAMPION: good, REFERENCE: weak}, thr, ratios=(1, 5), n_boot=200)
    assert len(b) > 150
    assert b[(CHAMPION, "roc_auc")].mean() > b[(REFERENCE, "roc_auc")].mean()
    assert (b[("delta", 5)] > 0).mean() > 0.9      # champion is cheaper in almost every resample
