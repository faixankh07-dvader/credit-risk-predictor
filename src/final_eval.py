"""Phase 3, step 2: the one-time evaluation on the held-out test split.

    python src/final_eval.py

Pre-commitments, made BEFORE any test result was seen:
  * Champion = gradient boosting (scikit-learn HistGradientBoosting), picked by the written rule
    in the project docs (within one std of the best nested ROC-AUC, then smallest / fastest /
    explainable / well calibrated). Its hyperparameters are fixed below.
  * Decision thresholds per cost ratio come from the nested-CV out-of-fold predictions
    (results/nested_thresholds.csv). They are read from that file, not typed in and not tuned here.
  * Logistic regression is evaluated as the reference. No other model touches the test split.
  * Whatever the outcome, the champion is not swapped for another model.

The test split should be used once. The script refuses to run again unless you pass --force.

Outputs:
  results/test_metrics.csv, test_costs.csv, test_champion_vs_reference.csv, test_predictions.csv
  models/champion.joblib, models/champion_metadata.json
"""
import argparse
import json
import platform
import sys
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, brier_score_loss, confusion_matrix,
                             log_loss, roc_auc_score)
from sklearn.pipeline import Pipeline

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_data, model_features, split_data  # noqa: E402
from src.preprocess import build_preprocessor  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
CHAMPION = "Gradient boosting (sklearn)"
REFERENCE = "Logistic regression"
RATIOS = (1, 2, 5, 10)
CHAMPION_PARAMS = dict(learning_rate=0.03, max_leaf_nodes=31, min_samples_leaf=50,
                       max_iter=500, early_stopping=True, random_state=42)


def champion_pipeline(cols):
    return Pipeline([("prep", build_preprocessor(cols, scale=False)),
                     ("clf", HistGradientBoostingClassifier(**CHAMPION_PARAMS))])


def reference_pipeline(cols):
    return Pipeline([("prep", build_preprocessor(cols, scale=True)),
                     ("clf", LogisticRegression(max_iter=1000))])


def load_thresholds(path, model):
    t = pd.read_csv(path)
    t = t[t["model"] == model].set_index("ratio")["best_threshold"]
    missing = [r for r in RATIOS if r not in t.index]
    if missing:
        raise ValueError(f"No threshold for {model} at ratios {missing} in {path}. Run src/nested_cv.py first.")
    return {int(r): float(t[r]) for r in RATIOS}


def cost(y, pred, r):
    y, pred = np.asarray(y), np.asarray(pred)
    fn = int(((pred == 0) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    return r * fn + fp


def trivial_cost(y, r):
    y = np.asarray(y)
    return min(r * int(y.sum()), int((y == 0).sum()))


def bootstrap(y, probs, thresholds, ratios=RATIOS, n_boot=2000, seed=42):
    """Resample the test rows with replacement; recompute every metric each time."""
    y = np.asarray(y)
    rng = np.random.default_rng(seed)
    n, rows = len(y), []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yb = y[idx]
        if yb.min() == yb.max():
            continue
        rec = {}
        for m, p in probs.items():
            pb = np.asarray(p)[idx]
            rec[(m, "roc_auc")] = roc_auc_score(yb, pb)
            rec[(m, "pr_auc")] = average_precision_score(yb, pb)
            for r in ratios:
                c = cost(yb, (pb >= thresholds[m][r]).astype(int), r)
                rec[(m, "cost", r)] = c
                rec[(m, "improvement_pct", r)] = 100 * (1 - c / trivial_cost(yb, r))
        for r in ratios:
            rec[("delta", r)] = rec[(REFERENCE, "cost", r)] - rec[(CHAMPION, "cost", r)]
        rows.append(rec)
    return pd.DataFrame(rows)


def ci(series):
    return float(series.quantile(0.025)), float(series.quantile(0.975))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--force", action="store_true", help="allow a second look at the test split")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()

    results, models = ROOT / "results", ROOT / "models"
    results.mkdir(exist_ok=True)
    models.mkdir(exist_ok=True)
    if (results / "test_metrics.csv").exists() and not args.force:
        sys.exit("The test split was already evaluated (results/test_metrics.csv exists). "
                 "It is meant to be used once. Use --force only if you accept that.")

    df = load_data()
    X_train, X_test, y_train, y_test = split_data(df)
    cols = model_features(df)
    thr_file = results / "nested_thresholds.csv"
    thresholds = {m: load_thresholds(thr_file, m) for m in (CHAMPION, REFERENCE)}
    print("thresholds (from nested out-of-fold predictions):", thresholds)

    fitted = {CHAMPION: champion_pipeline(cols).fit(X_train[cols], y_train),
              REFERENCE: reference_pipeline(cols).fit(X_train[cols], y_train)}
    probs = {m: p.predict_proba(X_test[cols])[:, 1] for m, p in fitted.items()}
    y = y_test.values

    metric_rows, cost_rows = [], []
    boot = bootstrap(y, probs, thresholds, n_boot=args.n_boot)
    for m, p in probs.items():
        lo_r, hi_r = ci(boot[(m, "roc_auc")])
        lo_p, hi_p = ci(boot[(m, "pr_auc")])
        metric_rows.append({
            "model": m, "roc_auc": round(roc_auc_score(y, p), 4), "roc_ci_low": round(lo_r, 4), "roc_ci_high": round(hi_r, 4),
            "pr_auc": round(average_precision_score(y, p), 4), "pr_ci_low": round(lo_p, 4), "pr_ci_high": round(hi_p, 4),
            "brier": round(brier_score_loss(y, p), 4), "log_loss": round(log_loss(y, p), 4),
            "mean_pred": round(float(p.mean()), 4), "test_default_rate": round(float(y.mean()), 4)})
        for r in RATIOS:
            t = thresholds[m][r]
            pred = (p >= t).astype(int)
            tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
            c = cost(y, pred, r)
            lo, hi = ci(boot[(m, "improvement_pct", r)])
            cost_rows.append({
                "model": m, "ratio": r, "threshold": t, "cost": c, "trivial_cost": trivial_cost(y, r),
                "improvement_pct": round(100 * (1 - c / trivial_cost(y, r)), 1),
                "improvement_ci_low": round(lo, 1), "improvement_ci_high": round(hi, 1),
                "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
                "precision": round(tp / (tp + fp), 3) if tp + fp else 0.0,
                "recall": round(tp / (tp + fn), 3)})
    compare_rows = []
    for r in RATIOS:
        lo, hi = ci(boot[("delta", r)])
        compare_rows.append({"ratio": r, "cost_reference_minus_champion": round(float(boot[("delta", r)].mean()), 1),
                             "ci_low": round(lo, 1), "ci_high": round(hi, 1),
                             "champion_cheaper_share": round(float((boot[("delta", r)] > 0).mean()), 3)})

    pd.DataFrame(metric_rows).to_csv(results / "test_metrics.csv", index=False)
    pd.DataFrame(cost_rows).to_csv(results / "test_costs.csv", index=False)
    pd.DataFrame(compare_rows).to_csv(results / "test_champion_vs_reference.csv", index=False)
    pd.DataFrame({"index": X_test.index, "y": y, **{m: p for m, p in probs.items()}}).to_csv(
        results / "test_predictions.csv", index=False)

    joblib.dump(fitted[CHAMPION], models / "champion.joblib")
    meta = {"model": CHAMPION, "hyperparameters": CHAMPION_PARAMS, "features": cols,
            "thresholds_by_cost_ratio": {str(r): thresholds[CHAMPION][r] for r in RATIOS},
            "threshold_source": "nested cross-validation out-of-fold predictions",
            "n_training_rows": int(len(X_train)), "training_default_rate": round(float(y_train.mean()), 4),
            "trained_on": str(date.today()), "scikit_learn": sklearn.__version__, "python": platform.python_version(),
            "intended_use": "learning project; not for real lending decisions"}
    (models / "champion_metadata.json").write_text(json.dumps(meta, indent=2))

    print("\nTEST SET (6,000 customers, used once)")
    print(pd.DataFrame(metric_rows).to_string(index=False))
    print()
    print(pd.DataFrame(cost_rows)[["model", "ratio", "threshold", "cost", "trivial_cost", "improvement_pct",
                                   "improvement_ci_low", "improvement_ci_high", "precision", "recall"]].to_string(index=False))
    print("\nChampion vs reference (positive = champion cheaper)")
    print(pd.DataFrame(compare_rows).to_string(index=False))


if __name__ == "__main__":
    main()
