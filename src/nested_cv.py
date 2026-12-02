"""Phase 3, step 1: nested cross-validation for the shortlisted models.

    python src/nested_cv.py            # a few minutes to ~15 minutes on a laptop CPU
    python src/nested_cv.py --fast     # tiny grids, quick check that everything runs

Why: in Phase 2 the hyperparameters were chosen with the same cross-validation folds that
produced the reported score, which is slightly optimistic. Here:
  * OUTER 5-fold CV (same folds as Phase 2) only MEASURES the score.
  * INNER 3-fold GridSearchCV, run on each outer training part only, CHOOSES hyperparameters.
So every outer test fold is scored by a model that never saw it, not even for tuning.

The pooled out-of-fold (OOF) probabilities are then used to choose decision thresholds, which
is far less biased than choosing them on predictions of a model tuned on the same rows.
The held-out TEST split is not touched here.

Outputs (results/):
  nested_cv_folds.csv        per-fold scores and the hyperparameters chosen in each fold
  nested_cv_summary.csv      nested vs Phase 2 scores (the difference is the optimism)
  nested_thresholds.csv      best threshold and cost per model and cost ratio, from OOF predictions
  oof_predictions.csv        row index, true label, OOF probability per model (for calibration/fairness)
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_data, model_features, split_data  # noqa: E402
from src.metrics import threshold_table  # noqa: E402
from src.preprocess import build_preprocessor  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
SEED = 42
RATIOS = (1, 2, 5, 10)
THRESHOLDS = np.r_[np.round(np.arange(0.05, 0.65, 0.05), 2), [0.70, 0.80, 0.90, 0.95, 0.99]]


def specs(fast: bool):
    """Shortlist (+ logistic regression as a reference). Grids are deliberately coarse:
    in Phase 2 the score barely moved across hyperparameters (about 0.003 for boosting)."""
    s = {
        "Logistic regression": (LogisticRegression(max_iter=1000), {"clf__C": [1.0]}, True),
        "Random forest": (
            RandomForestClassifier(n_estimators=100 if fast else 200, random_state=SEED, n_jobs=-1),
            {"clf__min_samples_leaf": [50], "clf__max_depth": [None]} if fast else
            {"clf__min_samples_leaf": [20, 50], "clf__max_depth": [None]},
            False),
        "Gradient boosting (sklearn)": (
            HistGradientBoostingClassifier(max_iter=500, early_stopping=True, random_state=SEED),
            {"clf__learning_rate": [0.03], "clf__max_leaf_nodes": [15], "clf__min_samples_leaf": [50]} if fast else
            {"clf__learning_rate": [0.03, 0.1], "clf__max_leaf_nodes": [15, 31], "clf__min_samples_leaf": [50]},
            False),
    }
    try:
        from xgboost import XGBClassifier
        s["XGBoost"] = (
            XGBClassifier(n_estimators=100 if fast else 300, learning_rate=0.05, subsample=0.8,
                          colsample_bytree=0.8, tree_method="hist", eval_metric="logloss",
                          random_state=SEED, n_jobs=-1),
            {"clf__max_depth": [3], "clf__min_child_weight": [10]} if fast else
            {"clf__max_depth": [3, 4], "clf__min_child_weight": [10]},
            False)
    except ImportError:
        print("xgboost is not installed; skipping it")
    return s


def best_thresholds(y, proba, name, ratios=RATIOS, thresholds=THRESHOLDS):
    """Best threshold and cost per ratio, plus the best trivial policy for comparison."""
    y = np.asarray(y)
    table = threshold_table(y, proba, thresholds, ratios)
    n_pos, n_neg = int(y.sum()), int((y == 0).sum())
    rows = []
    for r in ratios:
        b = table.loc[table[f"cost_r{r}"].idxmin()]
        trivial = min(r * n_pos, n_neg)
        cost = int(b[f"cost_r{r}"])
        rows.append({"model": name, "ratio": r, "theory_threshold": round(1 / (1 + r), 2),
                     "best_threshold": float(b["threshold"]), "best_cost": cost,
                     "best_trivial_cost": trivial,
                     "improvement_pct": round(100 * (1 - cost / trivial), 1)})
    return rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--fast", action="store_true")
    args = parser.parse_args()
    (ROOT / "results").mkdir(exist_ok=True)

    df = load_data()
    X_train, _X_test, y_train, _y_test = split_data(df)   # the test split stays untouched
    cols = model_features(df)
    X, y = X_train[cols], y_train
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=SEED)

    fold_rows, oof, threshold_rows = [], {}, []
    for name, (est, grid, scale) in specs(args.fast).items():
        print(f"nested CV: {name} ...", flush=True)
        proba = np.zeros(len(X))
        for k, (tr, te) in enumerate(outer.split(X, y), start=1):
            pipe = Pipeline([("prep", build_preprocessor(cols, scale=scale)), ("clf", clone(est))])
            gs = GridSearchCV(pipe, grid, cv=inner, scoring="roc_auc", refit=True, n_jobs=1)
            gs.fit(X.iloc[tr], y.iloc[tr])
            p = gs.predict_proba(X.iloc[te])[:, 1]
            proba[te] = p
            fold_rows.append({
                "model": name, "fold": k,
                "roc_auc": round(roc_auc_score(y.iloc[te], p), 4),
                "pr_auc": round(average_precision_score(y.iloc[te], p), 4),
                "best_params": {a.replace("clf__", ""): b for a, b in gs.best_params_.items()}})
        oof[name] = proba
        threshold_rows += best_thresholds(y, proba, name)

    folds = pd.DataFrame(fold_rows)
    folds.to_csv(ROOT / "results" / "nested_cv_folds.csv", index=False)
    summary = (folds.groupby("model", sort=False)
               .agg(nested_roc_mean=("roc_auc", "mean"), nested_roc_std=("roc_auc", "std"),
                    nested_pr_mean=("pr_auc", "mean")).round(4).reset_index())

    prev = ROOT / "results" / "model_comparison.csv"
    if prev.exists():
        old = pd.read_csv(prev)[["model", "cv_roc_mean", "cv_pr_mean"]].rename(
            columns={"cv_roc_mean": "phase2_roc", "cv_pr_mean": "phase2_pr"})
        summary = summary.merge(old, on="model", how="left")
        summary["optimism_roc"] = (summary["phase2_roc"] - summary["nested_roc_mean"]).round(4)
    summary.to_csv(ROOT / "results" / "nested_cv_summary.csv", index=False)

    thresholds = pd.DataFrame(threshold_rows)
    thresholds.to_csv(ROOT / "results" / "nested_thresholds.csv", index=False)
    pd.DataFrame({"index": X.index, "y": y.values, **oof}).to_csv(
        ROOT / "results" / "oof_predictions.csv", index=False)

    print("\n", summary.to_string(index=False))
    print("\nBest threshold from out-of-fold predictions")
    print(thresholds.pivot(index="model", columns="ratio", values="best_threshold").to_string())
    print("\nBest cost (and best trivial policy)")
    print(thresholds.pivot(index="model", columns="ratio", values="best_cost").to_string())
    print(thresholds.drop_duplicates("ratio").set_index("ratio")["best_trivial_cost"].to_frame().T.to_string())


if __name__ == "__main__":
    main()
