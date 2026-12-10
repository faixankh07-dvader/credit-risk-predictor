"""Streamlit front end.

Two modes, chosen by the PREDICTION_MODE setting (environment variable or Streamlit secret):
  api       (default) calls the FastAPI service over HTTP
                uvicorn api.main:app --reload             (terminal 1)
                streamlit run app/streamlit_app.py        (terminal 2)
  embedded  loads the model inside the app, with no separate API (used for the free hosted demo)
"""
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app.client import (DEFAULT_API_URL, EDUCATION, MONTHS, PRESETS, band_message,  # noqa: E402
                        build_payload, call_api, predict_embedded)

DISCLAIMER = ("Learning project, not a lending tool. Estimates come from public 2005 data and must not be "
              "used for real credit decisions.")

st.set_page_config(page_title="Credit Default Risk Predictor", layout="wide")
st.title("Credit Default Risk Predictor")
st.warning(DISCLAIMER)

def default_api_url():
    try:
        return st.secrets["API_URL"]          # set in the hosting dashboard
    except Exception:                         # no secrets file (local run)
        return DEFAULT_API_URL


def setting(name, default):
    try:
        return st.secrets[name]
    except Exception:
        return os.getenv(name, default)


MODE = setting("PREDICTION_MODE", "api")


@st.cache_resource
def load_service():
    from api.service import ModelService
    return ModelService.from_env()


with st.sidebar:
    st.header("Service")
    if MODE == "embedded":
        service = load_service()
        st.success("The model runs inside this app")
        st.caption(f"Model: {service.meta['model']}  \nVersion: {service.version}")
        api_url = None
    else:
        api_url = st.text_input("API URL", default_api_url())
        ok, _health, err = call_api("GET", api_url, "/health", timeout=8)
        if ok:
            st.success("API is running")
            ok_info, info, _ = call_api("GET", api_url, "/model-info", timeout=8)
            if ok_info:
                st.caption(f"Model: {info['model']}  \nVersion: {info['model_version']}")
        else:
            st.error(err)


@st.cache_data
def read_csv(name):
    path = ROOT / "results" / name
    return pd.read_csv(path) if path.exists() else None


def factor_chart(factors, unit):
    labels = [f"{f['label']} = {f['value']:g}" for f in factors][::-1]
    effects = [f["effect"] for f in factors][::-1]
    colors = ["#d62728" if e > 0 else "#2ca02c" for e in effects]
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(factors) + 1.2))
    ax.barh(labels, effects, color=colors)
    ax.axvline(0, color="black", linewidth=0.8)
    ax.set_xlabel("Change in default probability compared with a typical customer"
                  if unit == "probability" else "Contribution to the risk score (log-odds)")
    fig.tight_layout()
    return fig


def show_result(result):
    prob = result["default_probability"]
    thr = result["thresholds"]
    left, right = st.columns([1, 2])
    left.metric("Estimated probability of default", f"{prob:.1%}")
    level, text = band_message(result["band"])
    getattr(right, level)(text)
    st.caption(f"Bands: Approve below {thr['review_from']:.0%}, Review from {thr['review_from']:.0%} "
               f"to {thr['decline_from']:.0%}, Decline from {thr['decline_from']:.0%}. "
               "The cut-offs come from assumed cost ratios (see the About tab).")
    for w in result.get("warnings", []):
        st.warning(w)
    factors = result.get("top_factors")
    if factors:
        st.subheader("Main factors")
        unit = result.get("effect_unit")
        st.pyplot(factor_chart(factors, unit))
        if unit == "probability":
            st.caption("Red bars: this value raises the probability compared with a typical customer "
                       "(median values); green bars lower it. This describes the model, not real-world causes.")
            columns = ["label", "value", "reference", "effect", "direction"]
        else:
            st.caption("Red bars push the estimate up and green bars push it down, relative to the model's "
                       "average prediction over the training customers (SHAP). A value can lower the risk even "
                       "if it is common, because the average includes late payers. This describes the model, "
                       "not real-world causes.")
            columns = ["label", "value", "effect", "direction"]
        st.dataframe(pd.DataFrame(factors)[columns], hide_index=True)
    st.caption(f"Model version: {result['model_version']}")


tab_est, tab_models, tab_about = st.tabs(["Estimate risk", "Model comparison", "About"])

with tab_est:
    preset = st.selectbox("Start from an example customer", list(PRESETS))
    p = PRESETS[preset]
    c1, c2 = st.columns(2)
    limit_bal = c1.number_input("Credit limit", min_value=0, max_value=10_000_000,
                                value=p["limit_bal"], step=10_000, key=f"limit_{preset}")
    edu_options = list(EDUCATION)
    education = c2.selectbox("Education", edu_options, index=edu_options.index(p["education"]),
                             format_func=EDUCATION.get, key=f"edu_{preset}")
    table = pd.DataFrame({"Month": MONTHS, "Repayment status": p["pay_status"],
                          "Bill amount": p["bill_amounts"], "Payment amount": p["payment_amounts"]})
    edited = st.data_editor(
        table, key=f"table_{preset}", hide_index=True, disabled=["Month"], num_rows="fixed",
        column_config={
            "Repayment status": st.column_config.NumberColumn(min_value=-2, max_value=9, step=1),
            "Bill amount": st.column_config.NumberColumn(step=100),
            "Payment amount": st.column_config.NumberColumn(min_value=0, step=100)})
    st.caption("Repayment status: -2, -1 and 0 mean paid on time or revolving credit; 1 to 9 is the number "
               "of months a payment is late. The latest month comes first.")
    explain = st.checkbox("Show the main factors behind the estimate", value=True)

    if st.button("Estimate risk", type="primary"):
        try:
            payload = build_payload(limit_bal, education, edited["Repayment status"].tolist(),
                                    edited["Bill amount"].tolist(), edited["Payment amount"].tolist(), explain)
        except ValueError as e:
            st.error(str(e))
        else:
            if MODE == "embedded":
                ok, result, err = predict_embedded(service, payload)
            else:
                with st.spinner("Contacting the API (a free server can take up to a minute to wake up)..."):
                    ok, result, err = call_api("POST", api_url, "/predict", payload, timeout=90)
            if ok:
                show_result(result)
            else:
                st.error(err)

with tab_models:
    st.subheader("Eleven models, same data and same cross-validation")
    comp = read_csv("model_comparison.csv")
    if comp is None:
        st.info("results/model_comparison.csv was not found.")
    else:
        view = comp[["model", "cv_roc_mean", "cv_roc_std", "cv_pr_mean", "gap_roc"]].rename(columns={
            "model": "Model", "cv_roc_mean": "CV ROC-AUC", "cv_roc_std": "Std", "cv_pr_mean": "CV PR-AUC",
            "gap_roc": "Train minus CV"}).sort_values("CV ROC-AUC", ascending=False)
        st.dataframe(view, hide_index=True)
        st.caption("Models within about one standard deviation of each other are statistically tied.")
    image = ROOT / "images" / "model_comparison.png"
    if image.exists():
        st.image(str(image))
    tests = read_csv("test_costs.csv")
    if tests is not None:
        st.subheader("Held-out test results for the chosen model")
        champ = tests[tests["model"].str.startswith("Gradient")][
            ["ratio", "threshold", "recall", "precision", "improvement_pct", "improvement_ci_low",
             "improvement_ci_high"]]
        st.dataframe(champ.rename(columns={
            "ratio": "Cost ratio r", "threshold": "Threshold", "recall": "Recall", "precision": "Precision",
            "improvement_pct": "Cost saved vs trivial policy (%)", "improvement_ci_low": "CI low",
            "improvement_ci_high": "CI high"}), hide_index=True)

with tab_about:
    card = ROOT / "MODEL_CARD.md"
    if card.exists():
        st.markdown(card.read_text(encoding="utf-8"))
    else:
        st.write(DISCLAIMER)
