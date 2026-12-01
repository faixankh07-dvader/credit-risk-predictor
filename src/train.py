"""Phase 2: compare models under identical splits, preprocessing and metrics.

    python src/train.py            # full grids (several minutes on a laptop CPU)
    python src/train.py --fast     # tiny grids, for a quick check that everything runs
    python src/train.py --rbf      # also train the slow RBF SVM (extra ~10+ minutes)
    python src/train.py --torch    # also train the PyTorch neural network (needs torch)

For every model:
  1. GridSearchCV (5-fold stratified CV on the TRAIN split) picks hyperparameters by ROC-AUC.
  2. Cross-validated probabilities of the best setting give a threshold/cost analysis.
The test split is NOT used here. It is reserved for one final evaluation.

Outputs:
  results/model_comparison.csv   CV ROC-AUC / PR-AUC (mean, std), train score, gap, best params
  results/model_costs.csv        best threshold and cost per cost ratio, vs trivial policies
  images/model_comparison.png
Caveat: hyperparameters and thresholds are chosen on the same CV data they are scored on,
so numbers are slightly optimistic. Nested CV / a validation split comes in Phase 3.
"""
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC, LinearSVC
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_data, model_features, split_data  # noqa: E402
from src.metrics import threshold_table  # noqa: E402
from src.preprocess import build_preprocessor  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
RATIOS = (1, 2, 5, 10)
# 0.05-0.60 as before, plus high thresholds: models with inflated probabilities (Naive Bayes) need them
THRESHOLDS = np.r_[np.round(np.arange(0.05, 0.65, 0.05), 2), [0.70, 0.80, 0.90, 0.95, 0.99]]
SEED = 42


def model_specs(fast: bool, rbf: bool = False, torch_mlp: bool = False):
    """name -> (estimator, param grid, scale features?, GridSearchCV n_jobs)."""
    specs = {
        "Majority baseline": (DummyClassifier(strategy="prior"), {}, True, 1),
        "Logistic regression": (LogisticRegression(max_iter=1000),
                                {"clf__C": [1.0]}, True, 1),
        "Decision tree": (
            DecisionTreeClassifier(random_state=SEED),
            {"clf__max_depth": [6, 10], "clf__min_samples_leaf": [100, 200]} if fast else
            {"clf__max_depth": [4, 5, 6, 7, 8, 10], "clf__min_samples_leaf": [1, 20, 50, 100, 200]},
            False, -1),
        "Random forest": (
            RandomForestClassifier(n_estimators=100 if fast else 200, random_state=SEED, n_jobs=-1),
            {"clf__min_samples_leaf": [50], "clf__max_depth": [None]} if fast else
            {"clf__min_samples_leaf": [5, 20, 50], "clf__max_depth": [10, None]},
            False, 1),
        "Gradient boosting (sklearn)": (
            HistGradientBoostingClassifier(max_iter=500, early_stopping=True, random_state=SEED),
            {"clf__learning_rate": [0.03], "clf__max_leaf_nodes": [15], "clf__min_samples_leaf": [50]} if fast else
            {"clf__learning_rate": [0.03, 0.1], "clf__max_leaf_nodes": [8, 15, 31],
             "clf__min_samples_leaf": [50, 200]},
            False, 1),
    }
    # Distance-based and probabilistic models. Both need scaled features (scale=True).
    specs["kNN"] = (
        KNeighborsClassifier(n_jobs=-1),
        {"clf__n_neighbors": [100]} if fast else {"clf__n_neighbors": [25, 100, 200]},
        True, 1)
    specs["Naive Bayes (Gaussian)"] = (
        GaussianNB(),
        {"clf__var_smoothing": [1e-3]} if fast else {"clf__var_smoothing": [1e-9, 1e-3]},
        True, 1)
    # Neural network (scikit-learn). Needs scaled inputs; early stopping holds out 10% of
    # each training fold and stops when that validation loss stops improving.
    specs["Neural network (MLP, sklearn)"] = (
        MLPClassifier(learning_rate_init=1e-3, early_stopping=True, n_iter_no_change=10,
                      max_iter=300, random_state=SEED),
        {"clf__hidden_layer_sizes": [(32,)], "clf__alpha": [1e-3]} if fast else
        {"clf__hidden_layer_sizes": [(32,), (64, 32)], "clf__alpha": [1e-4, 1e-2]},
        True, -1)
    # Same Naive Bayes ranking, but probabilities re-fitted (isotonic calibration).
    specs["Naive Bayes (calibrated)"] = (
        CalibratedClassifierCV(GaussianNB(var_smoothing=1e-9), method="isotonic", cv=3),
        {}, True, 1)
    # SVM scores are not probabilities; calibration turns them into probabilities.
    specs["Linear SVM (calibrated)"] = (
        CalibratedClassifierCV(LinearSVC(C=0.1, max_iter=5000), cv=3), {}, True, 1)
    if rbf:  # opt-in: RBF SVM training time grows roughly with n^2.5
        specs["RBF SVM (calibrated)"] = (
            CalibratedClassifierCV(SVC(kernel="rbf", C=1.0, gamma=0.05), cv=3), {}, True, 1)
    if torch_mlp:  # opt-in: needs PyTorch (CPU build is enough)
        try:
            import torch  # noqa: F401
            from src.torch_mlp import TorchMLPClassifier
            specs["Neural network (PyTorch)"] = (
                TorchMLPClassifier(max_epochs=15 if fast else 100, random_state=SEED),
                {"clf__hidden": [(32,)], "clf__weight_decay": [1e-4]} if fast else
                {"clf__hidden": [(64, 32)], "clf__weight_decay": [1e-4, 1e-2]},
                True, 1)
        except ImportError:
            print("PyTorch is not installed; skipping it (see README for the CPU install command)")
    try:
        from xgboost import XGBClassifier
        specs["XGBoost"] = (
            XGBClassifier(n_estimators=100 if fast else 300, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", eval_metric="logloss",
                          random_state=SEED, n_jobs=-1),
            {"clf__max_depth": [3], "clf__min_child_weight": [10]} if fast else
            {"clf__max_depth": [3, 4, 6], "clf__min_child_weight": [1, 10]},
            False, 1)
    except ImportError:
        print("xgboost is not installed; skipping it (pip install xgboost)")
    return specs


def trivial_costs(y, ratios=RATIOS) -> dict:
    """Cost of 'approve everyone' (r x all defaulters) and 'decline everyone' (all good customers)."""
    y = np.asarray(y)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    return {r: {"approve_all": r * n_pos, "decline_all": n_neg,
                "best_trivial": min(r * n_pos, n_neg)} for r in ratios}


def run_model(name, est, grid, scale, gs_jobs, cols, X, y, cv):
    pipe = Pipeline([("prep", build_preprocessor(cols, scale=scale)), ("clf", est)])
    gs = GridSearchCV(pipe, grid, cv=cv, n_jobs=gs_jobs, refit="roc_auc", return_train_score=True,
                      scoring={"roc_auc": "roc_auc", "pr_auc": "average_precision"})
    gs.fit(X[cols], y)
    i, res = gs.best_index_, gs.cv_results_
    row = {
        "model": name,
        "cv_roc_mean": round(res["mean_test_roc_auc"][i], 4),
        "cv_roc_std": round(res["std_test_roc_auc"][i], 4),
        "cv_pr_mean": round(res["mean_test_pr_auc"][i], 4),
        "cv_pr_std": round(res["std_test_pr_auc"][i], 4),
        "train_roc": round(res["mean_train_roc_auc"][i], 4),
        "best_params": {k.replace("clf__", ""): v for k, v in gs.best_params_.items()},
    }
    row["gap_roc"] = round(row["train_roc"] - row["cv_roc_mean"], 4)

    best = clone(gs.best_estimator_)
    proba = cross_val_predict(best, X[cols], y, cv=cv, method="predict_proba")[:, 1]
    table = threshold_table(y, proba, THRESHOLDS, RATIOS)
    triv = trivial_costs(y)
    costs = []
    for r in RATIOS:
        b = table.loc[table[f"cost_r{r}"].idxmin()]
        cost = int(b[f"cost_r{r}"])
        costs.append({
            "model": name, "ratio": r, "best_threshold": float(b["threshold"]), "best_cost": cost,
            "best_trivial_cost": triv[r]["best_trivial"],
            "improvement_pct": round(100 * (1 - cost / triv[r]["best_trivial"]), 1)})
    return row, costs


def plot(comp, costs, path):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.6))
    order = comp.iloc[::-1]
    ax[0].barh(order["model"], order["cv_roc_mean"], xerr=order["cv_roc_std"], capsize=3)
    ax[0].axvline(0.5, color="grey", lw=0.8)
    ax[0].set_xlim(0.45, max(0.85, comp["cv_roc_mean"].max() + 0.03))
    ax[0].set_xlabel("CV ROC-AUC (mean, error bar = std across folds)")
    ax[0].set_title("Ranking quality")
    for name, g in costs.groupby("model", sort=False):
        ax[1].plot(g["ratio"], g["best_cost"] / g["best_trivial_cost"], marker="o", label=name)
    ax[1].axhline(1, color="grey", lw=0.8)
    ax[1].set_xscale("log")
    ax[1].set_xticks(list(RATIOS))
    ax[1].set_xticklabels([str(r) for r in RATIOS])
    ax[1].set_xlabel("Cost ratio r")
    ax[1].set_ylabel("Best cost / best trivial policy (below 1 = useful)")
    ax[1].set_title("Business cost")
    ax[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(path, dpi=120)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true", help="tiny grids for a quick check")
    parser.add_argument("--rbf", action="store_true", help="also train the slow RBF SVM")
    parser.add_argument("--torch", action="store_true", help="also train the PyTorch neural network")
    args = parser.parse_args()

    (ROOT / "results").mkdir(exist_ok=True)
    (ROOT / "images").mkdir(exist_ok=True)

    df = load_data()
    X_train, _X_test, y_train, _y_test = split_data(df)
    cols = model_features(df)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

    comp_rows, cost_rows = [], []
    for name, (est, grid, scale, jobs) in model_specs(args.fast, args.rbf, args.torch).items():
        print(f"running {name} ...", flush=True)
        row, costs = run_model(name, est, grid, scale, jobs, cols, X_train, y_train, cv)
        comp_rows.append(row)
        cost_rows += costs
        print(f"  CV ROC-AUC {row['cv_roc_mean']} (+/- {row['cv_roc_std']}), params {row['best_params']}")

    comp, costs = pd.DataFrame(comp_rows), pd.DataFrame(cost_rows)
    comp.to_csv(ROOT / "results" / "model_comparison.csv", index=False)
    costs.to_csv(ROOT / "results" / "model_costs.csv", index=False)
    plot(comp, costs, ROOT / "images" / "model_comparison.png")

    print("\n", comp.drop(columns="best_params").to_string(index=False))
    print("\nBest cost per ratio (model: threshold / cost / improvement over best trivial policy)")
    print(costs.pivot(index="model", columns="ratio", values="best_cost").loc[comp["model"]].to_string())
    print("\nThreshold at which that cost is reached")
    print(costs.pivot(index="model", columns="ratio", values="best_threshold").loc[comp["model"]].to_string())


if __name__ == "__main__":
    main()
