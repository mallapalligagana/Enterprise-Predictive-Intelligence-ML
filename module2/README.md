# Module 2: Advanced Feature Engineering & Baseline Modelling

This module performs dataset preprocessing, advanced feature engineering,
training-only feature analysis, and implementation of five baseline
prediction tasks. It does not include advanced or tuned models.

## Project layout

- `module2/src/` - executable Python scripts
- `module2/outputs/pipelines/` - saved preprocessing pipelines
- `module2/outputs/cleaned_datasets/` - cleaned train, validation, test, and
  unlabeled datasets
- `module2/outputs/engineered_datasets/` - engineered task datasets
- `module2/models/` - saved baseline model bundles
- `module2/reports/` - evaluation, feature analysis, split, leakage, and
  visualization reports
- `module2/MODULE2_FINAL_REPORT.md` - submission summary

## Environment

Use Python 3.10 or a compatible environment. The validated run used:

- Python 3.10.8
- NumPy 2.2.3
- Pandas 2.2.3
- SciPy 1.15.2
- scikit-learn 1.6.1
- joblib 1.4.2
- Matplotlib

Install the required packages before running:

```powershell
python -m pip install numpy pandas scipy scikit-learn joblib matplotlib
```

## Execute from the project root

Run Module 2 in this order:

```powershell
python -m compileall -q module2/src

python module2/src/run_preprocessing.py
python module2/src/run_feature_engineering.py
python module2/src/step4_feature_analysis.py
python module2/src/train_baseline_models.py
```

The scripts assume the project root contains the original Olist CSV folders
and the five supplementary root datasets.

## Generated pipelines

Five saved preprocessing pipelines are created in
`module2/outputs/pipelines/`:

- `customer_retention_pipeline.joblib`
- `delivery_delay_pipeline.joblib`
- `product_demand_pipeline.joblib`
- `review_sentiment_pipeline.joblib`
- `marketing_conversion_pipeline.joblib`

All preprocessing transformations are fitted on training data only.

## Saved baseline models

The validated baseline bundles are in `module2/models/`:

- `customer_retention_baseline.joblib`
- `delivery_delay_baseline.joblib`
- `marketing_conversion_baseline.joblib`
- `product_demand_forecasters.joblib`
- `review_sentiment_baseline.joblib`
- `training_metadata.json`

Reload and prediction verification is recorded in
`module2/reports/saved_model_reload_verification.json`.

## Key reports

- Dataset exploration: `module2/dataset_exploration_report.md`
- Preprocessing decisions: `module2/outputs/preprocessing_decisions.md`
- Feature engineering:
  `module2/outputs/feature_engineering_report.md`
- Correlation: `module2/reports/correlation_analysis_report.md`
- Multicollinearity: `module2/reports/multicollinearity_report.md`
- Feature selection: `module2/reports/feature_selection_report.md`
- Class imbalance: `module2/reports/class_imbalance_report.md`
- Split summary: `module2/reports/final_dataset_split_summary.md`
- Leakage verification: `module2/reports/leakage_verification_report.md`
- Baseline evaluation:
  `module2/reports/baseline_model_evaluation_report.md`
- Machine-readable metrics:
  `module2/reports/baseline_performance_comparison.csv`

## Reproducibility and safety

- Random state: `42`
- Customer retention, delivery delay, and sentiment use preserved stratified
  random splits.
- Product demand uses chronological date splits.
- Marketing conversion uses chronological first-contact-date splits.
- Validation data is used for baseline comparison.
- Test data is used only for final held-out evaluation; no test-based tuning
  is performed.
- Validation and test rows are not resampled or used to fit preprocessing,
  feature selection, or class-weight calculations.
- Original datasets are never written by the Module 2 scripts.
