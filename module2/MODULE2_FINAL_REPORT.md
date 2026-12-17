# Module 2 Final Submission Report

## Submission status

**Status:** Complete for the implemented Module 2 scope.

Dataset exploration, preprocessing, feature engineering, feature analysis,
and all five mandatory baseline implementations were present and were
re-executed successfully. The original CSV files remained unchanged.

No Module 3 work was performed.

## 1. Deliverable verification

| Requirement | Status | Evidence |
|---|---:|---|
| Reusable preprocessing pipelines | Complete | Five `.joblib` pipelines in `module2/outputs/pipelines/` |
| Cleaned and transformed datasets | Complete | 16 task split CSVs and 1 unlabeled sentiment CSV in `module2/outputs/cleaned_datasets/` |
| Advanced feature engineering scripts | Complete | `module2/src/feature_engineering.py` and `run_feature_engineering.py` |
| Feature engineering documentation | Complete | `module2/outputs/feature_engineering_report.md`, `feature_catalog.csv`, `feature_verification.json` |
| Correlation and heatmaps | Complete | Correlation report, matrices, pair analysis, and 5 heatmaps |
| VIF multicollinearity analysis | Complete | `multicollinearity_report.md` and `multicollinearity_vif.csv` |
| Feature selection and selected lists | Complete | Feature selection report, scores, low-relevance candidates, and JSON/CSV selections |
| Class imbalance analysis | Complete | `class_imbalance_report.md` and `class_imbalance_report.csv` |
| Training/validation/test scripts | Complete | Split logic is implemented in preprocessing and baseline scripts |
| Five mandatory baseline implementations | Complete | Logistic Regression, Decision Tree, balanced Logistic Regression, two demand baselines, TF-IDF + MultinomialNB |
| Saved trained model bundles | Complete | Five model bundles plus `training_metadata.json` |
| Model evaluation reports | Complete | Baseline report, per-task split reports, JSON/CSV metrics |
| Performance comparison table | Complete | `baseline_performance_comparison.csv` |
| Confusion matrix visualizations | Complete | Four task pairs for validation/test, with 8 PNG and 8 CSV files |
| Demand forecasting visualizations | Complete | Validation/test forecast plots and `product_demand_forecasts.csv` |
| Model reload verification | Complete | `saved_model_reload_verification.json` and reload assertions in the training script |
| README and final report | Complete | This report and `module2/README.md` |

## 2. Actual baseline results

### Validation

| Task | Algorithm | Accuracy | Macro F1 | ROC-AUC |
|---|---|---:|---:|---:|
| Customer retention | Logistic Regression | 0.7051 | 0.6449 | 0.7333 |
| Delivery delay | Decision Tree | 0.6880 | 0.6767 | 0.6766 |
| Marketing conversion | Logistic Regression, balanced weights | 0.4574 | 0.4223 | 0.6170 |
| Review sentiment | TF-IDF + MultinomialNB | 0.8473 | 0.8467 | 1.0000 |

### Held-out test

| Task | Algorithm | Accuracy | Macro F1 | ROC-AUC |
|---|---|---:|---:|---:|
| Customer retention | Logistic Regression | 0.7033 | 0.6389 | 0.7307 |
| Delivery delay | Decision Tree | 0.6772 | 0.6666 | 0.6671 |
| Marketing conversion | Logistic Regression, balanced weights | 0.7461 | 0.5623 | 0.6710 |
| Review sentiment | TF-IDF + MultinomialNB | 0.8457 | 0.8454 | 1.0000 |

Marketing test accuracy is sensitive to class weighting and class
distribution; macro metrics should be considered alongside weighted metrics
and the right-censoring limitation.

### Demand forecasting

Forecasts use 16,350 validation observations and 16,650 test observations.
The historical-average strategy was selected using validation MAE; test
data did not influence model or strategy selection.

| Split | Strategy | MAE | RMSE | MAPE, nonzero actuals |
|---|---|---:|---:|---:|
| Validation | Naive | 5.8360 | 8.6404 | 36.1840% |
| Validation | Historical average | 4.7723 | 6.9618 | 31.7148% |
| Test | Naive | 5.9972 | 8.9475 | 36.0722% |
| Test | Historical average | 4.8886 | 7.1851 | 31.2960% |

MAPE excludes zero-actual rows. Validation excluded 1 row and test excluded
2 rows because percentage error is undefined for zero denominators.

## 3. Technical decisions

- Preprocessing uses training-fitted median/mode imputers, robust scaling,
  one-hot encoding, and TF-IDF.
- Numerical outlier clipping uses selected 1st/99th percentile thresholds
  learned from training data.
- SelectKBest and Mutual Information are fitted on training partitions only.
  Protected domain features are retained.
- Marketing conversion uses `converted_to_closed_deal` as the target:
  a lead is positive when a closed-deal record exists and `won_date` is on
  or after `first_contact_date`; otherwise it is negative.
- Marketing uses chronological splits and `class_weight="balanced"`.
- Sentiment MultinomialNB uses balanced per-row `sample_weight` calculated
  from training class frequencies because the estimator has no
  `class_weight` parameter.
- Retention and delivery class weights were not applied because the
  reported imbalance was not judged severe enough by the Step 4 analysis.
- No SMOTE or other resampling was applied.
- Demand lag and rolling features are past observations only. Forecast
  evaluation is rolling one-step, with each prior actual available before
  the next forecast.

## 4. Leakage and split verification

The leakage report marks all targets and forbidden post-outcome fields as
excluded:

- Retention excludes `customer_id`, `snapshot_date`, and
  `no_purchase_next_90d`.
- Delivery excludes `actual_delivery_days`, `delay_days`,
  `delivery_id`, and `late_delivery`.
- Demand excludes `units_sold` from inputs and uses shifted lags and past
  rolling observations.
- Marketing excludes `mql_id`, `won_date`, closed-deal attributes,
  `converted_to_closed_deal`, and target proxies from inputs.
- Sentiment excludes `review_id` and `sentiment_label`; text and derived
  text statistics are used.

Validation and test rows were not resampled or used to fit transformers,
selectors, or class-weight calculations.

## 5. Limitations

- **Retention temporal validity:** all 30,000 rows share snapshot date
  `2024-01-01`, so the retained stratified split cannot establish temporal
  generalization.
- **Marketing right-censoring:** negatives may mean no closed deal within
  the available observation period rather than confirmed nonconversion.
  A fixed follow-up window is not present in the supplied data.
- **Marketing temporal inconsistency:** preprocessing excludes 1 lead whose
  closed-deal `won_date` precedes its `first_contact_date`.
- **Delivery cutoff:** the synthetic data has dispatch-available fields and
  no timestamp for temporal splitting. The Olist engineered data uses
  purchase, approval, and carrier-handoff timing; actual delivery outcome
  fields remain excluded.
- **Olist feature verification:** the 96,470-row Olist engineered dataset
  contains missing process-timing and product dimension values
  (14 purchase-to-approval, 1,365 approval-to-carrier, 16 maximum weight,
  and 16 average volume). These values are documented and not used as
  fabricated outcomes.
- **Feature importance:** Logistic coefficients and Decision Tree impurity
  importance are descriptive, not causal.
- **Correlation/VIF:** correlation does not establish causality and VIF
  results should be interpreted alongside domain behavior.
- **Sentiment imbalance:** balancing uses training-only sample weights;
  it is not independent resampling and cannot add information beyond the
  supplied training classes.
- **ROC-AUC:** all four binary/multiclass classifiers have recorded
  ROC-AUC values; demand forecasting has no applicable ROC-AUC metric.

## 6. Reproducibility verification

The complete syntax and execution run passed:

- Python syntax compilation passed for `module2/src/`.
- `run_preprocessing.py` passed.
- `run_feature_engineering.py` passed.
- `step4_feature_analysis.py` passed.
- `train_baseline_models.py` passed.
- 17 original CSV files were hashed before and after the scripts:
  6 project-root CSVs and 11 Olist/archive CSVs.
- No original CSV hash changed.
- All five model bundles reloaded successfully.
- Reload verification generated 10 predictions for each classifier and
  10 forecasts for both demand strategies.
- The corrected reload assertion also limits ROC-AUC checks to
  classification tasks; forecasting correctly has no ROC-AUC value.

## 7. Submission checklist

- [x] Existing exploration outputs inspected
- [x] Existing preprocessing and engineered datasets inspected
- [x] All scripts syntax-checked
- [x] All preprocessing and feature-analysis scripts executed
- [x] All five baseline models executed
- [x] Model bundles and metadata saved
- [x] Reload verification completed
- [x] Validation metrics used for baseline comparison
- [x] Test metrics generated only for final held-out evaluation
- [x] Leakage and temporal-leakage reports present
- [x] Original datasets proven unchanged by SHA-256 hashes
- [x] Confusion matrices and forecast plots generated
- [x] README and comprehensive final report generated
- [x] No advanced model tuning or Module 3 implementation added

## 8. Incomplete requirements

No required Module 2 deliverable is identified as missing. The following
items are intentionally absent or undefined rather than incomplete:

- SMOTE was not applied because the Step 4 and baseline decisions found
  resampling unnecessary or inappropriate for the documented splits.
- No advanced hyperparameter tuning was performed.
- No test-based tuning was performed.
- Demand has no classification ROC-AUC by design.
- Causal feature importance is not claimed.
