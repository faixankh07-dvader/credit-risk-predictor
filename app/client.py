"""Helpers for the Streamlit app: build the request, call the API, format messages.

Kept free of Streamlit so it can be tested on its own. The app talks to the API over HTTP only;
it never loads the model file itself.
"""
import os

DEFAULT_API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

MONTHS = ["Latest month", "1 month earlier", "2 months earlier",
          "3 months earlier", "4 months earlier", "5 months earlier"]
EDUCATION = {1: "Graduate school", 2: "University", 3: "High school", 4: "Others"}

# Example customers for trying the app (not results; the model decides the risk).
PRESETS = {
    "Pays on time": {
        "limit_bal": 200000, "education": 2, "pay_status": [0, 0, 0, 0, 0, 0],
        "bill_amounts": [30000, 28000, 27000, 25000, 24000, 22000],
        "payment_amounts": [5000, 5000, 4500, 4000, 4000, 3500]},
    "One month late": {
        "limit_bal": 100000, "education": 2, "pay_status": [1, 0, 0, 0, 0, 0],
        "bill_amounts": [45000, 42000, 40000, 38000, 36000, 35000],
        "payment_amounts": [1500, 3000, 3000, 2500, 2500, 2000]},
    "Three months late": {
        "limit_bal": 50000, "education": 3, "pay_status": [3, 3, 2, 2, 2, 2],
        "bill_amounts": [48000, 47000, 46000, 45000, 44000, 43000],
        "payment_amounts": [0, 0, 1000, 0, 0, 0]},
}


def build_payload(limit_bal, education, pay_status, bill_amounts, payment_amounts, explain=True) -> dict:
    """Turn form values into the API request. Raises ValueError for empty cells."""
    def clean(values, cast):
        out = []
        for v in values:
            if v is None or (isinstance(v, float) and v != v):      # empty cell or NaN
                raise ValueError("Please fill in every cell of the monthly table.")
            out.append(cast(v))
        return out

    return {
        "limit_bal": int(limit_bal), "education": int(education),
        "pay_status": clean(pay_status, int),
        "bill_amounts": clean(bill_amounts, float),
        "payment_amounts": clean(payment_amounts, float),
        "explain": bool(explain),
    }


def format_validation_errors(body) -> list:
    """Turn the API's 422 response into short readable lines."""
    detail = body.get("detail") if isinstance(body, dict) else body
    if isinstance(detail, str):
        return [detail]
    lines = []
    for item in detail or []:
        where = [str(p) for p in item.get("loc", []) if p != "body"]
        lines.append(f"{'.'.join(where) or 'input'}: {item.get('msg', 'invalid value')}")
    return lines or ["The API rejected the input."]


def call_api(method, api_url, path, payload=None, timeout=15):
    """Return (ok, data, error_message). Never raises for network or HTTP problems."""
    import requests

    url = api_url.rstrip("/") + path
    try:
        r = requests.request(method, url, json=payload, timeout=timeout)
    except requests.exceptions.ConnectionError:
        return False, None, (f"Cannot reach the API at {api_url}. Start it with: "
                             "uvicorn api.main:app --reload")
    except requests.exceptions.Timeout:
        return False, None, "The API took too long to answer. A free-tier server may be waking up; try again."
    if r.status_code == 422:
        return False, None, "Some inputs are not valid:\n- " + "\n- ".join(format_validation_errors(r.json()))
    if not r.ok:
        return False, None, f"The API returned an error (HTTP {r.status_code})."
    return True, r.json(), None


def band_message(band: str):
    """(streamlit level, text) for a band."""
    return {
        "Approve": ("success", "Approve: estimated risk is below the review threshold."),
        "Review": ("warning", "Review: a credit officer should look at this application."),
        "Decline": ("error", "Decline: estimated risk is above the decline threshold."),
    }.get(band, ("info", band))
