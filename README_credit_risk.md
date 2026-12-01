# Credit Default Risk Predictor

Predict the probability that a credit card customer defaults next month, compare the main supervised classification models fairly, choose a decision threshold from an explicit cost assumption, and (in later phases) serve the champion model with FastAPI and Streamlit.

> **Learning project, not a lending tool.** It uses a public research dataset and makes no claim of regulatory compliance.

**Status:** Phases 1 and 2 complete (data, baselines, 11 models compared, cost analysis). Phase 3 (final test evaluation, calibration, explanations, fairness audit) and Phase 4 (API, app, deployment) are next.

## Problem

A lender must decide whether to extend credit. Approving a customer who later defaults causes a direct loss; declining a customer who would have repaid loses revenue. Accuracy hides this trade-off, because only about one customer in five defaults.

**Task:** binary classification. **Output:** probability of default, turned into a decision using a threshold chosen from a cost ratio.

## Data

UCI *Default of Credit Card Clients* (Taiwan, 2005): 30,000 customers, 23 features (credit limit, demographics, six months of repayment status, bill amounts and payments), target = default next month. Default rate: **22.12%**. Licence: CC BY 4.0.

> Yeh, I. (2009). Default of Credit Card Clients [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C55S3H

Decisions made from exploratory analysis (`notebooks/01_eda.ipynb`):

- **Undocumented codes**: `EDUCATION` 0, 5, 6 (345 rows) and `MARRIAGE` 0 (54 rows) are merged into the documented "others" category. `PAY_0` values -2 and 0 are not described in the documentation, so they are kept as they are.
- **Sensitive attributes** (`SEX`, `AGE`, `MARRIAGE`) are **not model inputs**. They are kept in the data only for a fairness audit later.
- **Evaluation protocol**: stratified 80/20 split with a fixed seed; model selection with 5-fold stratified cross-validation on the training part only; the test set has not been used yet. All preprocessing sits inside a scikit-learn pipeline so no fold sees information from outside its training part.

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

### Caveats

- Hyperparameters and thresholds are chosen on the same cross-validation predictions they are scored on, so numbers are slightly optimistic. Phase 3 chooses the threshold on validation data, uses nested cross-validation, and evaluates on the test set once.
- Cost ratios are assumptions, not measured business costs.
- Differences within one standard deviation should not be read as one model being better than another.
- For r = 5 the best thresholds of several models (about 0.20 to 0.25) are above the 0.17 expected from perfect calibration. Phase 3 includes reliability curves to check calibration directly.

## Project structure

```
data/download.py          download and clean the UCI data (raw data is not committed)
src/data.py               loading, stratified split, sensitive-attribute handling
src/preprocess.py         shared preprocessing pipeline
src/metrics.py            ROC-AUC, PR-AUC, precision/recall, threshold and cost tables
src/baseline.py           Phase 1 baselines and threshold analysis
src/train.py              Phase 2: compares all models under identical splits and metrics
src/torch_mlp.py          PyTorch neural network wrapped as a scikit-learn classifier
notebooks/                01_eda, 02_baseline, 03_decision_tree, 04_pytorch_mlp,
                          05_nb_calibration_and_svm (Naive Bayes probabilities, SVM timing and kernels)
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
python -m pytest -q
```

Optional: `python src/train.py --torch` adds the PyTorch network (install the CPU build with `pip install torch --index-url https://download.pytorch.org/whl/cpu`); `--rbf` adds the slow RBF SVM; `--fast` uses tiny grids for a quick check.

## Roadmap

| Phase | Focus | Status |
|---|---|---|
| 1 | Data, preprocessing, baselines, metrics, threshold and cost analysis | done |
| 2 | Compare linear, tree, ensemble, instance-based, probabilistic, SVM and neural models | done |
| 3 | Threshold on validation data, nested CV, test set once, calibration, SHAP explanations, fairness audit, model card | next |
| 4 | FastAPI service, Streamlit app, Docker, CI, hosted demo | planned |

## Limitations

- The data is from one Taiwanese card issuer in 2005 and may not generalise to other markets or periods.
- Cost ratios are assumptions, not measured business costs.
- No test-set numbers have been reported yet.
