"""Write models/reference_values.json: median and range of every model feature in the TRAINING split.

    python src/export_reference.py

The API uses the medians as a "typical customer" for explanations ("what would the risk be if this
feature had a typical value?") and the ranges to warn when an input is outside what the model saw.
Only the training split is used.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from src.data import load_data, model_features, split_data  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent


def main():
    df = load_data()
    X_train, _X_test, _y_train, _y_test = split_data(df)
    cols = model_features(df)
    X = X_train[cols]
    out = {
        "source": f"training split ({len(X):,} customers)",
        "median": {c: float(X[c].median()) for c in cols},
        "range": {c: [float(X[c].min()), float(X[c].max())] for c in cols},
    }
    path = ROOT / "models" / "reference_values.json"
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(out, indent=2))
    print(f"wrote {path}")
    print({c: out["median"][c] for c in cols})


if __name__ == "__main__":
    main()
