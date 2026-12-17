# Baseline Model Reproducibility

## Run

From the project root run:

```powershell
python -m module2.src.train_baseline_models
```

The script reads source data and existing Module 2 outputs. It writes models to `module2/models/` and evaluation artifacts to `module2/reports/`; it does not modify source CSVs.

## Determinism and split policy

- Random seed: `42`.
- Uses the existing saved train/validation/test datasets and selected feature lists.
- Reuses existing fitted preprocessing and TF-IDF pipelines. Any additional selected engineered numerical/categorical features are transformed using objects fitted on the training partition only.
- Product demand and marketing conversion preserve chronological split boundaries.
- Validation is for comparison (historical demand choice); test data is only used for final held-out evaluation.
- No model hyperparameter search or test-based tuning is performed.

## Saved artifacts

- `module2/models/*_baseline.joblib` contain estimator bundles and the preprocessing components needed for inference.
- `product_demand_forecasters.joblib` contains the two forecast strategies and train-only product histories.
- `training_metadata.json` records estimator configuration, selected features, split sizes, class distributions/weights, package versions, and evaluation boundaries.
- `module2/reports/baseline_performance_comparison.csv` contains the validation/test metric comparison.
- Confusion matrix, classification report, feature importance, forecasts, and reload predictions are saved under `module2/reports/`.

## Limitations

- Customer retention has one snapshot date; its stratified split does not measure temporal generalization.
- Marketing lead outcomes can be right-censored because the source export has no fixed follow-up window.
- Product demand MAPE omits zero-actual observations; their counts are included in the comparison table.
- Demand forecasts are evaluated in rolling one-step mode, where each previous actual observation becomes available before the next date forecast.
