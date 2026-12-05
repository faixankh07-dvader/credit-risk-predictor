"""Prediction logic for the API. It does not import FastAPI, so it can be tested on its own."""
import json
import logging
import os
from pathlib import Path

import joblib
import pandas as pd
import sklearn

ROOT = Path(__file__).resolve().parent.parent
log = logging.getLogger("credit_api")

DISCLAIMER = ("Learning project, not a lending tool. The output is a statistical estimate from public 2005 "
              "data and must not be used for real credit decisions.")

PAY_COLUMNS = ["PAY_0", "PAY_2", "PAY_3", "PAY_4", "PAY_5", "PAY_6"]


def feature_label(name: str) -> str:
    """Human-readable name for a model feature."""
    ago = {"1": "latest month", "2": "1 month earlier", "3": "2 months earlier",
           "4": "3 months earlier", "5": "4 months earlier", "6": "5 months earlier"}
    if name == "LIMIT_BAL":
        return "Credit limit"
    if name == "EDUCATION":
        return "Education level"
    if name == "PAY_0":
        return "Repayment status, latest month"
    if name.startswith("PAY_AMT"):
        return f"Payment amount, {ago[name[-1]]}"
    if name.startswith("BILL_AMT"):
        return f"Bill amount, {ago[name[-1]]}"
    if name.startswith("PAY_"):
        return f"Repayment status, {ago[name[-1]]}"
    return name


def build_feature_dict(limit_bal, education, pay_status, bill_amounts, payment_amounts) -> dict:
    """Map the API's friendly fields to the model's column names.

    Index 0 of every list is the LATEST month. pay_status[0] is the model's PAY_0 (the dataset has no PAY_1).
    """
    f = {"LIMIT_BAL": limit_bal, "EDUCATION": education}
    f.update(zip(PAY_COLUMNS, pay_status))
    f.update({f"BILL_AMT{i + 1}": v for i, v in enumerate(bill_amounts)})
    f.update({f"PAY_AMT{i + 1}": v for i, v in enumerate(payment_amounts)})
    return f


def band_for(p: float, review_threshold: float, decline_threshold: float) -> str:
    if p >= decline_threshold:
        return "Decline"
    if p >= review_threshold:
        return "Review"
    return "Approve"


class ModelService:
    def __init__(self, model_path, metadata_path, reference_path=None, explain_method="auto"):
        self.pipeline = joblib.load(model_path)
        self.meta = json.loads(Path(metadata_path).read_text())
        self.features = list(self.meta["features"])

        thr = {int(k): float(v) for k, v in self.meta["thresholds_by_cost_ratio"].items()}
        # Bands: below the r=5 threshold -> Approve; r=5 up to r=2 threshold -> Review; above -> Decline.
        self.review_threshold = thr.get(5, min(thr.values()))
        self.decline_threshold = thr.get(2, max(thr.values()))

        self.reference, self.ranges = None, None
        if reference_path and Path(reference_path).exists():
            ref = json.loads(Path(reference_path).read_text())
            self.reference, self.ranges = ref["median"], ref.get("range")

        self.version = f"{self.meta.get('trained_on', 'unknown')}-{self.meta['model'].split()[0].lower()}"
        if self.meta.get("scikit_learn") != sklearn.__version__:
            log.warning("Model was trained with scikit-learn %s but %s is installed; pin the trained version.",
                        self.meta.get("scikit_learn"), sklearn.__version__)
        self._shap = None
        self.explain_method = self._resolve_explainer(explain_method)

    @classmethod
    def from_env(cls):
        return cls(
            os.getenv("MODEL_PATH", ROOT / "models" / "champion.joblib"),
            os.getenv("METADATA_PATH", ROOT / "models" / "champion_metadata.json"),
            os.getenv("REFERENCE_PATH", ROOT / "models" / "reference_values.json"),
            os.getenv("EXPLAIN_METHOD", "auto"))

    # ---- explanations -------------------------------------------------------------------------
    def _resolve_explainer(self, method):
        if method == "none":
            return "none"
        if method in ("auto", "shap"):
            try:
                import shap
                self._shap = shap.TreeExplainer(self.pipeline[-1])
                return "shap"
            except Exception as e:  # shap missing or unsupported
                if method == "shap":
                    raise
                log.info("SHAP not available (%s); falling back.", type(e).__name__)
        if self.reference is not None:
            return "occlusion"
        return "none"

    def _factors_occlusion(self, record, p0, top_k):
        """Effect of replacing one feature at a time by the typical (median) value.

        effect = p(original) - p(feature set to typical). Positive: this value raises risk
        compared with a typical customer. Effects are not additive.
        """
        rows, changed = [], []
        for f in self.features:
            if record[f] != self.reference[f]:
                r = dict(record)
                r[f] = self.reference[f]
                rows.append(r)
                changed.append(f)
        if not rows:
            return []
        probs = self.pipeline.predict_proba(pd.DataFrame(rows, columns=self.features))[:, 1]
        return [(f, float(p0 - probs[i])) for i, f in enumerate(changed)]

    def _factors_shap(self, frame):
        Z = self.pipeline[0].transform(frame)
        if hasattr(Z, "toarray"):
            Z = Z.toarray()
        sv = self._shap.shap_values(Z)
        vals = sv[1] if isinstance(sv, list) else sv
        if getattr(vals, "ndim", 2) == 3:
            vals = vals[:, :, 1]
        names = [n.split("__", 1)[1] for n in self.pipeline[0].named_steps["prep"].get_feature_names_out()]
        contrib = {}
        for n, v in zip(names, vals[0]):
            key = "EDUCATION" if n.startswith("EDUCATION_") else n
            contrib[key] = contrib.get(key, 0.0) + float(v)
        return list(contrib.items())

    def _top_factors(self, record, frame, p0, top_k):
        if self.explain_method == "shap":
            pairs, unit = self._factors_shap(frame), "log_odds"
        elif self.explain_method == "occlusion":
            pairs, unit = self._factors_occlusion(record, p0, top_k), "probability"
        else:
            return None, None
        pairs = sorted(pairs, key=lambda kv: abs(kv[1]), reverse=True)[:top_k]
        # SHAP effects are measured against the model's average prediction, not against a typical value,
        # so a "reference" value is only reported for the typical-value (occlusion) method.
        ref = self.reference if unit == "probability" else {}
        out = [{"feature": f, "label": feature_label(f), "value": record[f],
                "reference": (ref or {}).get(f), "effect": round(e, 4),
                "direction": "increases risk" if e > 0 else "decreases risk"}
               for f, e in pairs if e != 0]
        return out, unit

    # ---- prediction ---------------------------------------------------------------------------
    def to_frame(self, record: dict) -> pd.DataFrame:
        missing = [f for f in self.features if f not in record]
        if missing:
            raise ValueError(f"missing features: {missing}")
        return pd.DataFrame([[record[f] for f in self.features]], columns=self.features)

    def warnings_for(self, record) -> list:
        if not self.ranges:
            return []
        out = []
        for f in self.features:
            lo, hi = self.ranges[f]
            if record[f] < lo or record[f] > hi:
                out.append(f"{feature_label(f)} ({record[f]}) is outside the range seen in training "
                           f"({lo:g} to {hi:g}); the estimate may be unreliable.")
        return out

    def predict_one(self, record: dict, explain: bool = True, top_k: int = 5) -> dict:
        frame = self.to_frame(record)
        p = float(self.pipeline.predict_proba(frame)[0, 1])
        factors, unit = (self._top_factors(record, frame, p, top_k) if explain else (None, None))
        return {
            "default_probability": round(p, 4),
            "band": band_for(p, self.review_threshold, self.decline_threshold),
            "thresholds": {"review_from": self.review_threshold, "decline_from": self.decline_threshold},
            "top_factors": factors,
            "explanation_method": self.explain_method if factors is not None else None,
            "effect_unit": unit,
            "warnings": self.warnings_for(record),
            "model_version": self.version,
            "disclaimer": DISCLAIMER,
        }

    def info(self) -> dict:
        return {
            "model": self.meta["model"], "model_version": self.version,
            "trained_on": self.meta.get("trained_on"), "n_training_rows": self.meta.get("n_training_rows"),
            "n_features": len(self.features), "features": self.features,
            "thresholds_by_cost_ratio": self.meta["thresholds_by_cost_ratio"],
            "bands": {"approve_below": self.review_threshold, "review_from": self.review_threshold,
                      "decline_from": self.decline_threshold},
            "explanation_method": self.explain_method,
            "scikit_learn_trained": self.meta.get("scikit_learn"),
            "intended_use": self.meta.get("intended_use"),
            "disclaimer": DISCLAIMER,
        }
