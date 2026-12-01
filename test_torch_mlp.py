import sys
from pathlib import Path

import numpy as np
import pytest
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

pytest.importorskip("torch")   # skipped automatically if PyTorch is not installed
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.torch_mlp import TorchMLPClassifier  # noqa: E402


def make_data(n=1500, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 5))
    y = (X[:, 0] + 0.5 * X[:, 1] ** 2 + rng.normal(0, 0.5, n) > 1.0).astype(int)
    return X, y


def test_fit_predict_proba_shapes_and_signal():
    X, y = make_data()
    clf = TorchMLPClassifier(hidden=(16,), max_epochs=30).fit(X[:1000], y[:1000])
    proba = clf.predict_proba(X[1000:])
    assert proba.shape == (500, 2)
    assert np.allclose(proba.sum(axis=1), 1.0, atol=1e-5)
    assert roc_auc_score(y[1000:], proba[:, 1]) > 0.7


def test_clone_and_reproducibility():
    X, y = make_data()
    a = TorchMLPClassifier(hidden=(8,), max_epochs=5)
    b = clone(a)
    pa = a.fit(X, y).predict_proba(X)
    pb = b.fit(X, y).predict_proba(X)
    assert np.allclose(pa, pb, atol=1e-5)
