# Manual test report: prediction API and Streamlit app

December 2026. Manual (exploratory and scripted) testing of the Streamlit app and the FastAPI service, run by the project author. It complements the automated suite (41 pytest tests, run in GitHub Actions on every push).

**Environment:** Windows, Python 3.13, FastAPI (built-in telemetry switched off), Streamlit, API and app running locally. Model `Gradient boosting (sklearn)`, version `2026-12-02-gradient`, explanations by SHAP.

**Status key:** Pass = behaved as expected. Pass with note = behaved acceptably but worth recording. Pending = not run yet.

## 1. Results

| ID | Area | Steps | Expected | Actual | Status |
|---|---|---|---|---|---|
| A1 | Estimate | Example "Pays on time", press Estimate risk | Low probability, band Approve, factors chart and table | 5.2%, Approve. All five main factors lower the risk (latest repayment status 0: -0.43) | Pass |
| A2 | Estimate | Example "One month late" | Higher probability than A1, band Review | 21.1%, Review. Latest repayment status 1 is the largest factor (+0.53) | Pass |
| A3 | Estimate | Example "Three months late" | Highest probability, band Decline, latest repayment status the largest factor | 77.0%, Decline. Latest repayment status 3 is the largest factor (+1.43) | Pass |
| B4 | Edit | Start from "Pays on time", set latest repayment status to 3 | Probability rises strongly, latest repayment status dominates | 62.5%, Decline. Latest repayment status +2.55 | Pass (see O1) |
| B5 | Edit | Start from "Pays on time" (form reset), set credit limit 200,000 to 10,000 | Probability rises; credit limit becomes a red bar | 12.3% (from 5.2%), band stays Approve (below 15%). Credit limit is a red bar. A first attempt made on top of B4 changed the probability by only 0.6 point because the latest repayment status was already 3 and dominated | Pass |
| B6 | Edit | Untick "Show the main factors" | Probability and band only | Probability and band shown, no chart or table | Pass |
| C7 | Validation | Leave a table cell empty, press Estimate risk | Message asking to fill every cell | As expected (confirmed by tester) | Pass |
| C8 | Validation | Type 99 as a repayment status | Blocked or clear message | The field accepted only 9 (the column maximum) | Pass with note (O2) |
| C9 | Validation | Type -4000 as a payment amount | Blocked or clear message | The minus sign was ignored and 4000 was entered; negative values cannot be entered | Pass with note (O2) |
| C10 | Warnings | Set credit limit to 10,000,000, press Estimate risk | Result plus a warning that the value is outside the training range | As expected (confirmed by tester) | Pass |
| D11 | Resilience | Stop the API (Ctrl+C), press Estimate risk, then restart the API and press again | Readable "Cannot reach the API" message, no traceback; works again after restart | Not run yet | Pending |
| D12 | Resilience | Set the API URL in the sidebar to a wrong address | Readable error, no crash | Error message shown | Pass |
| E13 | Tabs | Open "Model comparison" | Model table, comparison plot, champion test results (cost saved 18.1, 31.1, 27.7, 10.9) | As expected | Pass |
| E14 | Tabs | Open "About" | Model card rendered with tables, code and bullets | Rendered correctly | Pass |
| F15 | Consistency | Send the "One month late" input to `POST /predict` in the API docs and compare with the app | Same probability | API returned 0.2108; the app showed 21.1%. Factor effects were identical (0.5315 and 0.0889 for the first two) | Pass |
| G | Logs | Inspect both terminals after the session | `200` and `422` responses only; no `500`, no traceback | Not run yet | Pending |

### Hosted app (Streamlit Community Cloud, model embedded in the app)

| ID | Area | Steps | Expected | Actual | Status |
|---|---|---|---|---|---|
| H1 | Hosted | Open the public app; check the sidebar | Model runs inside the app, with the model version | "The model runs inside this app", version `2026-12-02-gradient` | Pass |
| H2 | Hosted | Example "One month late", Estimate risk | Same probability and band as the local app and API | 21.1%, Review | Pass |
| H3 | Hosted | Example "Three months late", Estimate risk | Same probability and band as local | 77.0%, Decline. Latest repayment status is the largest factor (+0.20 probability points) | Pass |

## 2. Defects found and fixed

| ID | Found in | Description | Severity | Fix | Retest |
|---|---|---|---|---|---|
| DEF-1 | A1 | The factors table showed a "reference" column (typical value) next to SHAP effects, and the caption said "compared with a typical customer". A row with value equal to the reference still showed an effect (value 0, reference 0, effect -0.43). SHAP measures effects against the model's average prediction, so the wording and the column were misleading | Minor (misleading explanation) | The API reports `reference` only for the typical-value method; the app caption and table depend on the explanation method | A2 and A3: new caption, no reference column |
| DEF-2 | Automated tests | All 11 API tests failed with a `TypeError` inside FastAPI's built-in OpenTelemetry module (FastAPI 0.142 and newer record telemetry by default; version clash in the environment) | Blocker for the API | Telemetry is switched off in `api/main.py`, with a fallback for older FastAPI versions | Full automated suite passed (39 tests) and the API worked in the browser |
| DEF-3 | Manual check | `GET /` returned 404 | Cosmetic | `/` redirects to the interactive docs | Confirmed by inspection |

## 3. Observations (not defects)

- **O1: inconsistent repayment history is accepted.** In B4 the latest month is 3 months late but the previous month is on time, which does not describe a real account (a 3-month delay implies earlier delays). The API accepts it without a warning and the model gives 62.5%, mostly from the latest repayment status. A consistency warning for such sequences would be a sensible later improvement. It is also related to odd repayment-status sequences noticed in the source data (see the model card limitations).
- **O2: the table corrects some input silently.** Typing 99 gives 9, and typing -4000 gives 4000 (the minus sign is dropped). The API validates independently and rejects 99 and negative payments with a 422 error; that behaviour is covered by automated tests (`tests/test_api.py`). A user who types a negative number could be surprised by the sign change.
- **O3: sorting the table by a column is a display change only.** After sorting by bill amount (rows appeared in reverse order), the factors still showed the correct months' values (latest month bill 30,000 and payment 5,000), so the values sent to the API stayed matched to their months.
- **O5: the typical-value explanation (used on the hosted app) can show counter-intuitive bars.** For "Three months late", a payment of 0 three months earlier and education "high school" are shown as lowering the risk (green). That method changes one feature at a time to a typical value, which creates combinations that rarely occur (a customer three months late who also paid 2,000), so it is less faithful than SHAP. The probabilities are unaffected; only the factor bars differ from the local app, which uses SHAP.
- **O4: a single feature's effect depends on the others.** Lowering the credit limit raised the probability by 0.6 point when the latest repayment status was already 3, and by 7 points (5.2% to 12.3%) on an on-time customer. The factors describe the model's behaviour for that customer, not causes in the real world.

## 4. Not yet covered

- D11 and G (above).
- Browsers other than the one used, mobile layout, and concurrent use.
- The Docker images and hosted deployment (not built or deployed yet).
- Load and performance testing.
