import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.train import trivial_costs  # noqa: E402


def test_trivial_costs_match_hand_calculation():
    y = np.array([1] * 5 + [0] * 20)            # 5 defaulters, 20 good customers
    t = trivial_costs(y, ratios=(1, 5, 10))
    assert t[1]["approve_all"] == 5 and t[1]["decline_all"] == 20
    assert t[1]["best_trivial"] == 5            # approving everyone is cheaper at r=1
    assert t[10]["best_trivial"] == 20          # declining everyone is cheaper at r=10
