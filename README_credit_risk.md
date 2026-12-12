# Credit Default Risk Predictor

![tests](https://github.com/faixankh07-dvader/credit-risk-predictor/actions/workflows/tests.yml/badge.svg)

**Live demo:** https://credit-risk-demo.streamlit.app (free hosting: after a quiet period the app sleeps, so the first visit may need a click on the wake-up button and a few seconds).

Predict the probability that a credit card customer defaults next month, compare the main supervised classification models fairly, choose a decision threshold from an explicit cost assumption, and (in later phases) serve the champion model with FastAPI and Streamlit.

> **Learning project, not a lending tool.** It uses a public research dataset and makes no claim of regulatory compliance.

**Status:** Phases 1 to 3 complete (data, 11 models compared, nested cross-validation, champion selection, calibration, one-time test evaluation, SHAP explanations, fairness audit and a [model card](MODEL_CARD.md)). Phases 1 to 4 are complete: the prediction API (FastAPI), the web app (Streamlit), Docker images and CI are built and tested, and the app is deployed as a public demo.

## Problem

A lender must decide whether to extend credit. Approving a customer who later defaults causes a direct loss; declining a customer who would have repaid loses revenue. Accuracy hides this trade-off, because only about one customer in five defaults.

**Task:** binary classification. **Output:** probability of default, turned into a decision using a threshold chosen from a cost ratio.

## Data

UCI *Default of Credit Card Clients* (Taiwan, 2005): 30,000 customers, 23 features (credit limit, demographics, six months of repayment status, bill amounts and payments), target = default next month. Default rate: **22.12%**. Licence: CC BY 4.0.

> Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

Decisions made from exploratory analysis (`notebooks/01_eda.ipynb`):

- **Undocumented codes**: `EDUCATION` 0, 5, 6 (345 rows) and `MARRIAGE` 0 (54 rows) are merged into the documented "others" category. `PAY_0` values -2 and 0 are not described in the documentation, so they are kept as they are.
- **Sensitive attributes** (`SEX`, `AGE`, `MARRIAGE`) are **not model inputs**. They are kept in the data only for a fairness audit later.
- **Evaluation protocol**: stratified 80/20 split with a fixed seed; model selection with 5-fold stratified cross-validation on the training part only; the test split was used once, at the end of Phase 3, for the champion model only (see below). All preprocessing sits inside a scikit-learn pipeline so no fold sees information from outside its training part.

## Results so far

All numbers are 5-fold cross-validation on the 24,000-row training split. "Std" is the standard deviation of the score across the five folds.

### Ranking quality

| Model | CV ROC-AUC | Std | CV PR-AUC | Train - CV gap |
|---|---|---|---|---|
| Random forest | **0.7850** | 0.0044 | 0.5561 | 0.052 |
| Gradient boosting (scikit-learn) | 0.7842 | 0.0044 | **0.5609** | 0.054 |
| XGBoost | 0.7824 | 0.0062 | 0.5573 | 0.032 |
| Neural network (PyTorch) | 0.7780 | 0.0039 | 0.5447 | 0.015 |
| Neural network (scikit-learn MLP) | 0.7710 | 0.0096 | 0.5417 | 0.017 |
| Decision tree | 0.7677 | 0.0047 | 0.5300 | 0.025 |
| kNN | 0.7649 | 0.0066 | 0.5256 | 0.017 |
| Naive Bayes (calibrated) | 0.7376 | 0.0098 | 0.4871 | 0.004 |
| Naive Bayes (Gaussian) | 0.7347 | 0.0110 | 0.4931 | 0.001 |
| Logistic regression | 0.7265 | 0.0101 | 0.5078 | 0.002 |
| Linear SVM (calibrated) | 0.7238 | 0.0101 | 0.5057 | 0.002 |
| Majority baseline | 0.5000 | 0 | 0.2212 | 0 |

![Model comparison](images/model_comparison.png)

### Business cost

Cost = r x (false negatives) + (false positives): approving a defaulter costs r times as much as declining a customer who would have repaid. Each model's decision threshold is chosen to minimise cost. Lower is better.

| Model | r = 1 | r = 2 | r = 5 | r = 10 |
|---|---|---|---|---|
| Random forest | 4,290 | 7,245 | **13,086** | **16,514** |
| Gradient boosting | **4,272** | 7,272 | 13,262 | 16,696 |
| XGBoost | 4,295 | **7,207** | 13,206 | 16,903 |
| Neural network (PyTorch) | 4,329 | 7,324 | 13,408 | 17,225 |
| Neural network (scikit-learn) | 4,325 | 7,374 | 13,571 | 17,644 |
| Decision tree | 4,311 | 7,454 | 13,727 | 17,758 |
| kNN | 4,435 | 7,521 | 13,884 | 17,697 |
| Logistic regression | 4,378 | 7,508 | 15,002 | 18,760 |
| Linear SVM (calibrated) | 4,380 | 7,520 | 15,163 | 18,802 |
| Naive Bayes (calibrated) | 4,664 | 7,704 | 14,345 | 18,670 |
| Naive Bayes (Gaussian) | 4,640 | 7,709 | 14,580 | 18,961 |
| Best trivial policy (approve all or decline all) | 5,309 | 10,618 | 18,691 | 18,691 |

The best models cut cost by roughly 19% (r = 1) to 32% (r = 2) and 30% (r = 5) compared with the best trivial policy, and by about 12% at r = 10.

### Findings

1. **Accuracy is misleading.** Predicting "no default" for everyone scores 77.9% accuracy and catches no defaulters.
2. **Non-linearity matters, more complexity does not.** Linear models (logistic regression, linear SVM) are clearly the weakest real models. Tree ensembles are about 0.06 ROC-AUC better. After that, the top models are close: random forest, gradient boosting and XGBoost differ by at most 0.003, which is smaller than the fold-to-fold standard deviation (0.004 to 0.006), so they are statistically indistinguishable. The PyTorch network is within about 0.007 of them. This suggests the limit is the information in the 20 input features, not the algorithm.
3. **Overfitting is easy to see and to fix.** An unrestricted decision tree scores 0.9998 ROC-AUC on its training folds but 0.62 on held-out folds. Limiting leaf size (`min_samples_leaf`) lifted held-out ROC-AUC to 0.7677. Random forests tolerate deep trees because averaging 200 trees cancels their individual noise.
4. **Ranking quality and business cost are different things.** Naive Bayes ranks customers about as well as logistic regression (0.7347 vs 0.7265) but its probabilities are inflated and extreme: its average predicted default probability was 0.466 against a true rate of 0.221, and 32% of its predictions were below 0.05 or above 0.95 (`notebooks/05_nb_calibration_and_svm.ipynb`). Its best thresholds were far from the theoretical 1/(1+r):

   | r | Theory 1/(1+r) | Naive Bayes | Naive Bayes (calibrated) |
   |---|---|---|---|
   | 1 | 0.50 | 0.99 | 0.50 |
   | 2 | 0.33 | 0.80 | 0.35 |
   | 5 | 0.17 | 0.55 | 0.15 |
   | 10 | 0.09 | 0.05 | 0.10 |

   Calibration did not change the best achievable cost much, but it made the right threshold predictable from the cost ratio alone. The PyTorch network, trained directly on log-loss, was also well calibrated on average (mean predicted probability 0.225 vs 0.221 on a validation split).
5. **The value of a model depends on the cost ratio.** "Approve everyone" and "decline everyone" cost the same at r of about 3.5. The best models gain the most over those trivial policies between r = 2 and r = 5 (roughly 30%), and less at r = 1 (about 19%) and r = 10 (about 12%), where one trivial policy is already strong.
6. **An RBF-kernel SVM was not worth its cost.** Training time grew about 5 to 6 times each time the data doubled. On an 8,000-row subsample it scored 0.7212 (best setting) vs 0.7183 for a linear SVM, within noise (std about 0.015 to 0.02), and was about 18 times slower. It was therefore not tuned on the full data. Large `C` and `gamma` values clearly overfit (down to 0.679). Timings are from a laptop CPU; see `notebooks/05_nb_calibration_and_svm.ipynb`.

### Nested cross-validation (Phase 3)

The Phase 2 numbers choose hyperparameters on the same folds that score them. Nested cross-validation separates the two jobs: an outer 5-fold loop only measures, an inner 3-fold grid search (run on each outer training part only) only chooses.

| Model | Phase 2 ROC-AUC | Nested ROC-AUC | Std | Optimism |
|---|---|---|---|---|
| Random forest | 0.7850 | 0.7849 | 0.0048 | 0.0001 |
| Gradient boosting | 0.7842 | 0.7828 | 0.0061 | 0.0014 |
| XGBoost | 0.7824 | 0.7824 | 0.0070 | 0.0000 |
| Logistic regression (no tuning) | 0.7265 | 0.7265 | 0.0113 | 0.0000 |

Tuning optimism is at most 0.0014 ROC-AUC, several times smaller than the fold-to-fold standard deviation, so the Phase 2 ranking was trustworthy. Logistic regression has nothing to tune, and its optimism is exactly zero, which is a useful sanity check of the procedure. The out-of-fold predictions from this step are used to choose decision thresholds.

### Champion choice (made before looking at the test split)

Rule written in advance: among models within one standard deviation of the best nested ROC-AUC, prefer the one that is smallest, fastest, explainable and well calibrated.

| | Random forest | Gradient boosting | XGBoost |
|---|---|---|---|
| Nested ROC-AUC | 0.7849 | 0.7828 | 0.7824 |
| Model size | 7.09 MB | 0.62 MB | 0.35 MB |
| One prediction (including preprocessing) | 184 ms | 19 ms | 20 ms |
| SHAP time, 500 rows | 32.7 s | 5.2 s | 0.9 s |
| Brier score (out-of-fold) | 0.1342 | 0.1337 | 0.1339 |
| Extra package needed | no | no | yes (`xgboost`) |

**Champion: scikit-learn HistGradientBoosting** (learning rate 0.03, 31 leaves, minimum leaf size 50, early stopping). Accuracy is statistically tied across the three; boosting is much smaller and faster than the forest, as well calibrated as any, needs no extra dependency, and works with SHAP. XGBoost is the runner-up. The forest's latency may be inflated by per-call thread start-up (`n_jobs=-1`); its size and SHAP time would still be much larger.

### Calibration

Out-of-fold probabilities, 24,000 customers (default rate 22.12%). The no-skill baseline is Brier 0.172 and log-loss 0.528.

| Model | Brier | Log-loss |
|---|---|---|
| Logistic regression | 0.1447 | 0.4657 |
| Random forest | 0.1342 | 0.4275 |
| Gradient boosting | 0.1337 | 0.4269 |
| XGBoost | 0.1339 | 0.4275 |

Gradient boosting and XGBoost follow the diagonal of the reliability plot closely, and the forest is slightly under-confident at high risk. Logistic regression is not monotonic: it over-predicts risk for customers it scores around 0.18 to 0.23 (actual default rate about 0.10 to 0.16 in the plot), which is exactly the range that determines the r = 5 threshold. This explains why its best r = 5 threshold (0.25) sits above the 0.17 expected from 1/(1+r), while the tree models' thresholds (0.15 to 0.20) do not. No extra calibration step is needed for the champion.

### Final test evaluation (6,000 customers, used once)

Thresholds were read from the nested out-of-fold predictions, not tuned on the test split. Only the champion and logistic regression (as a reference) were evaluated; no other model touched the test split, and the champion was not allowed to be swapped afterwards. Intervals are 95% bootstrap intervals (2,000 resamples).

| Model | ROC-AUC | PR-AUC | Brier | Log-loss | Mean prediction (true rate 0.2212) |
|---|---|---|---|---|---|
| Gradient boosting (champion) | 0.7781 (0.7630 to 0.7930) | 0.5525 (0.5230 to 0.5818) | 0.1352 | 0.4303 | 0.2212 |
| Logistic regression | 0.7071 (0.6895 to 0.7241) | 0.4923 (0.4626 to 0.5223) | 0.1470 | 0.4715 | 0.2210 |

Cost reduction against the best trivial policy ("approve everyone" or "decline everyone"):

| r | Champion threshold | Champion cost | Trivial cost | Champion improvement (95% CI) | Logistic improvement (95% CI) |
|---|---|---|---|---|---|
| 1 | 0.50 | 1,087 | 1,327 | 18.1% (14.4 to 21.6) | 16.6% (13.0 to 20.1) |
| 2 | 0.30 | 1,828 | 2,654 | 31.1% (27.6 to 34.4) | 27.0% (23.7 to 30.0) |
| 5 | 0.15 | 3,377 | 4,673 | 27.7% (23.7 to 31.5) | 16.6% (11.1 to 21.9) |
| 10 | 0.10 | 4,164 | 4,673 | 10.9% (5.9 to 15.5) | -1.0% (-3.9 to 1.6) |

Paired comparison (cost of logistic regression minus cost of the champion, positive means the champion is cheaper): r = 1: 20 (interval -5 to 46, not distinguishable); r = 2: 110 (52 to 171); r = 5: 521 (328 to 703); r = 10: 557 (329 to 781). The champion's advantage over the linear model is clear from r = 2 upward and not demonstrable at r = 1.

What this shows:
- The test results agree with the cross-validation estimates: the nested ROC-AUC (0.7828) lies inside the test interval, and each nested cost improvement (19.6%, 31.5%, 29.1%, 9.7%) lies inside the corresponding test interval.
- At the chosen thresholds the champion trades precision and recall as the cost ratio demands: at r = 2 it catches 54% of defaulters with 54% precision; at r = 5, 78% with 35%; at r = 10, 91% with 29%.
- The champion's average predicted probability equals the true default rate on the test split.
- Logistic regression scored lower on the test split (0.7071) than in cross-validation (0.7265, just above the top of its test interval). Part of this may be that this particular split is harder for a linear model. Nothing was tuned in response.
- At r = 10 logistic regression does no better than "decline everyone".

### Explanations (SHAP)

SHAP values for the champion reproduce its predicted probabilities exactly (maximum difference below 0.0001), so the explanations are an exact accounting of the model, not an approximation. Mean absolute SHAP value (log-odds) on 1,500 test customers: `PAY_0` 0.491, `LIMIT_BAL` 0.208, `BILL_AMT1` 0.131, `PAY_AMT2` 0.112, `PAY_AMT1` 0.101. Two or more months of delay in the latest month adds roughly +1.1 to +2.6 log-odds; a low credit limit raises risk, and larger payments lower it. SHAP explains the model, not real-world causes, and its ranking differs from the random forest's impurity importance, so rankings are specific to a model and a method.

### Fairness audit

Sex, age and marital status are not model inputs, but the model can still treat groups differently through correlated features. Findings on the test split (details in [MODEL_CARD.md](MODEL_CARD.md)):

- Average predictions are within about 0.02 of the actual default rate in every sizeable group (calibration within groups is good).
- Recall (TPR) is similar across sex and differs modestly across age.
- The false positive rate differs: at r = 5, 46% of customers under 30 who would not default are flagged, against 37% of those aged 30 to 39 (a clear difference). At r = 2, 15% of men and 12% of women who would not default are flagged.
- Because actual default rates differ between groups and the scores are calibrated, equal TPR, equal FPR and equal calibration cannot all hold at once.
- The median credit limit is 90,000 for customers under 30 and 180,000 for ages 30 to 39, a plausible route by which `LIMIT_BAL` acts as an age proxy.
- In a what-if experiment, a separate threshold per age band chosen to equalise FPR (0.142 to 0.160 instead of 0.15) brought the r = 5 FPR of all age bands to 0.41 to 0.42 at no measurable change in cost (3,377 to 3,349). It is not used: setting thresholds by age can be restricted by law, and this project only measures the trade-off.

Stance: calibration within groups is the requirement, FPR gaps are monitored and documented.

### Caveats

- The Phase 2 tables choose hyperparameters and thresholds on the same folds they score, which is slightly optimistic. Nested cross-validation measured this optimism at no more than 0.0014 ROC-AUC for the tuned models.
- Cost ratios are assumptions, not measured business costs.
- Differences within one standard deviation should not be read as one model being better than another.
- For r = 5 the best thresholds of the tree models (0.15 to 0.20) are close to the 0.17 expected from good calibration. Logistic regression's 0.25 is explained by its poor calibration (see Calibration).
- The test split has 6,000 customers (about 1,300 defaulters), so single test numbers are noisy: the ROC-AUC interval is about +/- 0.015. Small groups in the fairness audit (marital status "other", 75 customers) cannot support conclusions.

## Project structure

```
data/download.py          download and clean the UCI data (raw data is not committed)
src/data.py               loading, stratified split, sensitive-attribute handling
src/preprocess.py         shared preprocessing pipeline
src/metrics.py            ROC-AUC, PR-AUC, precision/recall, threshold and cost tables
src/baseline.py           Phase 1 baselines and threshold analysis
src/train.py              Phase 2: compares all models under identical splits and metrics
src/nested_cv.py          Phase 3: nested cross-validation, out-of-fold predictions and thresholds
src/final_eval.py         Phase 3: one-time test evaluation, saves the champion model
models/                   champion.joblib and champion_metadata.json
MODEL_CARD.md             intended use, data, results, explanations, fairness audit, limitations
api/                      FastAPI service: service.py (logic), schemas.py (validation), main.py (routes)
app/                      Streamlit app: client.py (API calls), streamlit_app.py (interface)
requirements-api.txt      slim runtime for the API; requirements-app.txt for the app
Dockerfile.api, Dockerfile.app, docker-compose.yml   containers for the API and the app
.github/workflows/        GitHub Actions: tests on every push
src/torch_mlp.py          PyTorch neural network wrapped as a scikit-learn classifier
notebooks/                01_eda, 02_baseline, 03_decision_tree, 04_pytorch_mlp,
                          05_nb_calibration_and_svm (Naive Bayes probabilities, SVM timing and kernels),
                          06_champion_selection (size, speed, SHAP support, calibration),
                          07_shap_explanations, 08_fairness_audit
tests/                    pytest suite
results/, images/         generated outputs (metrics CSVs and plots)
```

## How to run

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python data/download.py         # fetches the dataset into data/raw/
python src/baseline.py          # Phase 1 tables and plot
python src/train.py             # Phase 2 comparison (several minutes)
python src/nested_cv.py         # Phase 3: nested CV, thresholds from out-of-fold predictions
python src/final_eval.py        # Phase 3: ONE-TIME test evaluation (refuses to run twice)
python -m pytest -q
```

Optional: `python src/train.py --torch` adds the PyTorch network (install the CPU build with `pip install torch --index-url https://download.pytorch.org/whl/cpu`); `--rbf` adds the slow RBF SVM; `--fast` uses tiny grids for a quick check.

## Running the API and the app

```bash
python src/export_reference.py       # once: writes models/reference_values.json (typical values, ranges)
uvicorn api.main:app --reload        # terminal 1: API on http://127.0.0.1:8000 (interactive docs at /docs)
streamlit run app/streamlit_app.py   # terminal 2: web app on http://localhost:8501
```

**API.** `POST /predict` takes a customer's credit limit, education, and six months of repayment status, bill amounts and payment amounts (latest month first) and returns the default probability, a recommended band, the thresholds, the main factors behind the estimate and warnings. `GET /health` and `GET /model-info` report service and model details. Input is validated (wrong lengths, out-of-range codes, negative payments return a 422 error), and inputs outside the training range produce a warning. The model is loaded once at start-up. The bands come from the champion's thresholds: Approve below 0.15 (the r = 5 threshold), Review from 0.15 to 0.30, Decline from 0.30 (the r = 2 threshold). They are recommendations for a human reviewer, not decisions.

Explanations use SHAP when the `shap` package is installed (effects in log-odds, measured against the model's average prediction). Without it the API falls back to a lighter "typical value" method (effects in probability points compared with a customer with median values). The response states which method was used.

Example customers in the app (estimates from the champion model, shown to illustrate the behaviour; the effect sizes in the last column come from the local SHAP explanations, while the hosted demo uses the lighter typical-value method, so its bars are in probability points. The probabilities are identical):

| Example | Estimated default probability | Band | Main factor |
|---|---|---|---|
| Pays on time | 5.2% | Approve | Latest repayment status 0 lowers the estimate |
| One month late | 21.1% | Review | Latest repayment status 1 raises it (+0.53 log-odds) |
| Three months late | 77.0% | Decline | Latest repayment status 3 raises it (+1.43 log-odds) |

By default the app talks to the API over HTTP only and shows the factors as a chart. With `PREDICTION_MODE=embedded` (environment variable or Streamlit secret) it loads the model inside the app instead, with no separate API. The hosted demo runs this way, because the free hosts that run containers asked for a card or a paid plan when this project was deployed; the API and its Docker images are tested in CI and run locally with `docker compose up --build`. A disclaimer is always visible: this is a learning project, not a lending tool.

### Testing

41 automated pytest tests (data splitting, preprocessing, metrics, nested cross-validation, final evaluation, the prediction service, the API endpoints and input validation, the app's API client) run on every push in GitHub Actions. The app and API were also tested by hand: [docs/MANUAL_TEST_REPORT.md](docs/MANUAL_TEST_REPORT.md) lists 19 manual checks (16 local, 3 on the hosted app) with expected and actual results, the defects found and fixed, and observations about edge cases.

### Docker

```bash
docker compose up --build
```

starts two containers: the API on http://localhost:8000 (docs at `/docs`) and the app on http://localhost:8501, which reaches the API at `http://api:8000` inside the Docker network. The API image is slim (no training, plotting or SHAP packages) and runs as a non-root user with a health check. It needs only `api/`, `src/preprocess.py` (the saved model refers to it) and `models/`. scikit-learn is pinned in `requirements-api.txt` to the version that trained the model. GitHub Actions builds both images on every push, starts them, and sends a real `/predict` request as a smoke test.

## Roadmap

| Phase | Focus | Status |
|---|---|---|
| 1 | Data, preprocessing, baselines, metrics, threshold and cost analysis | done |
| 2 | Compare linear, tree, ensemble, instance-based, probabilistic, SVM and neural models | done |
| 3 | Nested CV, thresholds, test set once, calibration, SHAP explanations, fairness audit, model card | done |
| 4 | FastAPI service, Streamlit app, CI, Docker, hosted demo | done |

## Limitations

- The data is from one Taiwanese card issuer in 2005 and may not generalise to other markets or periods.
- Cost ratios are assumptions, not measured business costs.
- No test-set numbers have been reported yet.
