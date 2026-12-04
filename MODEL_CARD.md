# Model card: Credit Default Risk Predictor (v0.1)

December 2026. This card describes the champion model of a learning project. It is not a lending tool and makes no claim of regulatory compliance.

## 1. Model details

| Item | Detail |
|---|---|
| Task | Estimate the probability that a credit card customer defaults on next month's payment (binary classification) |
| Model | scikit-learn `HistGradientBoostingClassifier` inside a preprocessing pipeline |
| Hyperparameters | learning rate 0.03, 31 leaves, minimum leaf size 50, up to 500 iterations, early stopping, random seed 42 |
| Inputs | 20 features: credit limit, education, six months of repayment status, six months of bill amounts and six months of payment amounts |
| Not used as inputs | `SEX`, `AGE`, `MARRIAGE` (kept only for the fairness audit) |
| Preprocessing | Undocumented category codes merged into "others"; `EDUCATION` one-hot encoded; no scaling (tree model) |
| Output | Default probability, turned into a decision by a threshold that depends on an assumed cost ratio |
| Files | `models/champion.joblib`, `models/champion_metadata.json` (library versions are recorded there; the file must be loaded with a matching scikit-learn version) |

How it was chosen: 11 model families were compared under identical splits and cross-validation. The three tree ensembles were statistically tied (nested ROC-AUC 0.7824 to 0.7849). By a rule written before the test split was opened (smallest, fastest, explainable, well calibrated), gradient boosting was chosen over random forest and XGBoost.

## 2. Intended use and out-of-scope use

**Intended:** learning and portfolio demonstration of a full supervised-learning workflow: evaluation, cost-based thresholds, calibration, explanations, fairness auditing and deployment.

**Out of scope:** making or supporting real credit decisions, any use on populations other than the one in the data, any use that treats the output as a statement about an individual's character or intent. Real credit scoring is regulated and needs legal review, representative data and ongoing monitoring that this project does not have.

## 3. Data

UCI *Default of Credit Card Clients* (Taiwan, 2005), 30,000 customers, 23 features, default rate 22.12%. Licence CC BY 4.0. Yeh, I. (2009), UCI Machine Learning Repository, https://doi.org/10.24432/C55S3H.

Stratified 80/20 split with a fixed seed: 24,000 customers for training and model selection, 6,000 held out as a test split. Data quirks found in exploration: undocumented codes in `EDUCATION` (0, 5, 6) and `MARRIAGE` (0), and undocumented repayment-status values (-2 and 0), which were kept unchanged.

## 4. Evaluation

Procedure: 5-fold stratified cross-validation on the training part for model comparison; nested cross-validation (outer 5 folds measure, inner 3 folds tune) to check that tuning did not inflate scores (optimism at most 0.0014 ROC-AUC); thresholds chosen from the pooled out-of-fold predictions; test split used once, for the champion and a logistic regression reference only. Intervals are 95% bootstrap intervals (2,000 resamples).

### Test split results (6,000 customers)

| Metric | Champion | Logistic regression (reference) |
|---|---|---|
| ROC-AUC | 0.7781 (0.7630 to 0.7930) | 0.7071 (0.6895 to 0.7241) |
| PR-AUC | 0.5525 (0.5230 to 0.5818) | 0.4923 (0.4626 to 0.5223) |
| Brier score (no-skill 0.172) | 0.1352 | 0.1470 |
| Log-loss (no-skill 0.528) | 0.4303 | 0.4715 |
| Mean predicted probability (true rate 0.2212) | 0.2212 | 0.2210 |

Cross-validation predicted these results well: the nested ROC-AUC (0.7828) lies inside the test interval.

### Business cost at the chosen thresholds

Cost = r x (defaulters approved) + (good customers declined), where r is the assumed ratio of the two losses. This is an assumption, not a measured business cost, so results are shown for several values. Improvement is relative to the better of "approve everyone" and "decline everyone".

| r | Threshold | Recall | Precision | Cost | Improvement over trivial policy (95% CI) |
|---|---|---|---|---|---|
| 1 | 0.50 | 0.364 | 0.665 | 1,087 | 18.1% (14.4 to 21.6) |
| 2 | 0.30 | 0.542 | 0.540 | 1,828 | 31.1% (27.6 to 34.4) |
| 5 | 0.15 | 0.781 | 0.350 | 3,377 | 27.7% (23.7 to 31.5) |
| 10 | 0.10 | 0.913 | 0.287 | 4,164 | 10.9% (5.9 to 15.5) |

Against the logistic regression reference, the champion's cost advantage is clear for r = 2, 5 and 10 and not demonstrable at r = 1 (paired bootstrap interval for the cost difference includes zero).

## 5. Calibration

On out-of-fold predictions the champion follows the diagonal of the reliability plot closely (Brier 0.1337, log-loss 0.4269), and on the test split its mean prediction equals the true default rate. The best thresholds (0.50, 0.30, 0.15, 0.10 for r = 1, 2, 5, 10) are close to the 1/(1+r) values expected from a well-calibrated model (0.50, 0.33, 0.17, 0.09). No extra calibration step was applied.

## 6. Explanations

SHAP values from `TreeExplainer` reconstruct the model's probability exactly (maximum difference below 0.0001 on 1,500 test customers). Mean absolute SHAP value, in log-odds:

| Feature | Mean \|SHAP\| |
|---|---|
| `PAY_0` (latest repayment status) | 0.491 |
| `LIMIT_BAL` | 0.208 |
| `BILL_AMT1` | 0.131 |
| `PAY_AMT2` | 0.112 |
| `PAY_AMT1` | 0.101 |

Customers two or more months late in the latest month receive large positive contributions (about +1.1 to +2.6 log-odds). A lower credit limit raises predicted risk and larger payments lower it. Being late raises risk much more than being on time lowers it. SHAP explains the model, not causes in the real world, and importance rankings depend on the model and method (a random forest's impurity importance ranked features differently).

## 7. Fairness audit

`SEX`, `AGE` and `MARRIAGE` are not model inputs, but the model can still treat groups differently through correlated features. Audit on the test split at the r = 2 (threshold 0.30) and r = 5 (threshold 0.15) operating points. TPR is the share of actual defaulters flagged; FPR is the share of customers who would not default who are flagged anyway. Brackets are 95% bootstrap intervals.

**By sex**

| Group | n | Actual rate | Mean prediction | r = 2: TPR | r = 2: FPR | r = 5: TPR | r = 5: FPR |
|---|---|---|---|---|---|---|---|
| Female | 3,598 | 0.213 | 0.216 | 0.535 (0.50 to 0.57) | 0.118 (0.11 to 0.13) | 0.775 (0.75 to 0.81) | 0.401 (0.38 to 0.42) |
| Male | 2,402 | 0.234 | 0.229 | 0.551 (0.51 to 0.60) | 0.150 (0.14 to 0.17) | 0.788 (0.75 to 0.82) | 0.427 (0.41 to 0.45) |

**By age band**

| Group | n | Actual rate | Mean prediction | r = 2: TPR | r = 2: FPR | r = 5: TPR | r = 5: FPR |
|---|---|---|---|---|---|---|---|
| Under 30 | 1,912 | 0.223 | 0.239 | 0.590 (0.54 to 0.63) | 0.145 (0.12 to 0.17) | 0.822 (0.79 to 0.85) | 0.461 (0.44 to 0.49) |
| 30 to 39 | 2,198 | 0.206 | 0.205 | 0.523 (0.48 to 0.57) | 0.118 (0.10 to 0.13) | 0.768 (0.72 to 0.80) | 0.370 (0.35 to 0.39) |
| 40 to 49 | 1,341 | 0.233 | 0.217 | 0.513 (0.46 to 0.56) | 0.130 (0.11 to 0.15) | 0.750 (0.70 to 0.80) | 0.398 (0.37 to 0.43) |
| 50 and over | 549 | 0.246 | 0.236 | 0.519 (0.43 to 0.61) | 0.138 (0.10 to 0.17) | 0.763 (0.69 to 0.82) | 0.437 (0.39 to 0.48) |

**By marital status.** Married (2,767 customers): actual rate 0.241, mean prediction 0.220. Single (3,158): 0.205 and 0.222. TPR and FPR are similar for the two (r = 5 FPR 0.387 vs 0.430). The "other" group has only 75 customers and 12 defaulters, so no conclusion can be drawn for it.

Findings:
- **Calibration within groups is good**: average predictions are within about 0.02 of the actual rate in every sizeable group. The clearest gap is married vs single (the model under-predicts risk for married customers and over-predicts for single ones, about 2.5 standard errors), which suggests marital status carries information the model cannot see.
- **TPR is similar across sex** and differs modestly across age.
- **FPR differs.** Customers under 30 who would not default are flagged more often than those aged 30 to 39 (0.461 vs 0.370 at r = 5, a clear difference). Men who would not default are flagged more often than women at r = 2 (0.150 vs 0.118). Actual default rates differ between groups, and when scores are calibrated and base rates differ, equal TPR, equal FPR and equal calibration cannot all hold at once.
- A plausible mechanism, supported by the data but not proven: the median credit limit is much lower for customers under 30 (90,000) than for 30 to 39 (180,000), and a low limit raises predicted risk, so `LIMIT_BAL` may act as an age proxy.

What-if experiment (not deployed): choosing a separate threshold per age band so that each band has the same FPR (thresholds 0.160, 0.142, 0.147, 0.156 instead of 0.15, chosen on out-of-fold predictions) narrowed the r = 5 FPR range from 0.370 to 0.461 to 0.408 to 0.416. The test cost changed from 3,377 to 3,349, which is within noise, so equalising FPR was almost free in cost terms here. TPR stayed within a range of about 0.07 (0.741 to 0.806). Using age to set the threshold at decision time can be unlawful or restricted in many places; this experiment only measures the trade-off. The test split was looked at again for the audit, so these numbers are descriptive.

Position taken in this project: treat calibration within groups as the requirement, monitor FPR gaps, and document them. No group-specific thresholds are used.

## 8. Limitations and risks

- Data from one Taiwanese card issuer in 2005; behaviour, products and the economy have changed. Do not assume it transfers to other markets or periods.
- The cost ratio is an assumption. The best threshold moves with it.
- Test split of 6,000 customers (about 1,300 defaulters): single numbers are noisy (ROC-AUC interval about +/- 0.015); small groups (marital status "other", ages 50 and over) cannot support conclusions.
- Differences within about one standard deviation between models should not be read as one being better.
- Proxy effects: removing sensitive attributes does not remove their influence.
- Possible data quality issues were noticed (for example inconsistent repayment-status sequences for some customers) and not investigated further.
- Static model: no monitoring, retraining or drift checks.

## 9. Reproduce

```bash
python data/download.py
python src/train.py          # Phase 2 comparison
python src/nested_cv.py      # nested CV and out-of-fold thresholds
python src/final_eval.py     # one-time test evaluation (refuses to run twice)
```

Notebooks `06_champion_selection`, `07_shap_explanations` and `08_fairness_audit` contain the champion comparison, the explanations and the fairness audit.
