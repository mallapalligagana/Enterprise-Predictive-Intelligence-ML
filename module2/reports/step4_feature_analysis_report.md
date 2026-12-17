# Module 2 Step 4: Feature Analysis and Selection

All statistics, imputers, encoders, SelectKBest scores, and mutual-information scores are calculated from each task's existing training partition only. Validation and test partitions are not resampled or used to fit selection.

## Correlation analysis

Training-only Pearson correlation matrices and heatmaps are saved per task. Pairs with absolute correlation at least 0.90 are flagged as redundant candidates, not automatically dropped.

## Multicollinearity

VIF is calculated on numerical model-input columns only. VIF > 10 is flagged severe; 5-10 moderate. High VIF is reported for review and does not automatically remove protected domain features.

## Feature selection

SelectKBest uses ANOVA F scores for classification and F-regression for demand, using the full training split. Mutual information uses classification or regression scoring as appropriate, with a reproducible maximum 5,000-row sample from the training split for runtime. Top 20 transformed features per method are selected where available, then domain-specific features are retained. Results are univariate screening, not proof of causal or predictive utility.

Categorical variables are imputed and one-hot encoded using training data only. TF-IDF features are from the existing train-fitted review text pipeline. `conversion_target_available` is deliberately excluded because it is a direct proxy for conversion.

## Class imbalance

Class counts and recommended training weights are reported in `class_imbalance_report.csv`. No SMOTE or other resampling was applied; no models are being trained. Any suggested class weights are intended for training only.

Recommended weights by task:

- **customer_retention:** None
- **delivery_delay:** None
- **product_demand:** None
- **marketing_conversion:** {'0': 0.5448791714614499, '1': 6.07051282051282}
- **review_sentiment:** {'positive': 0.5769864820309925, 'negative': 1.3310515307092603, 'neutral': 1.9395954558049322}

## Temporal and leakage controls

- Product demand remains split by the exact established date partitions; feature selection uses the training partition only.
- Marketing conversion remains split by the existing first-contact date partitions. Closed-deal fields and `conversion_target_available` are excluded from features.
- Customer retention retains the existing stratified split. Every record has snapshot date 2024-01-01, so a temporal holdout cannot be constructed from the supplied data.
- Demand lags and rolling averages use only preceding product observations; initial rows without a full 14-day history remain excluded.
- Review target labels are excluded from all input feature lists.
- For Olist delivery, `approval_to_carrier_hours` is known at carrier handoff, so this feature set's scoring point is carrier handoff. It must be removed if the intended scoring point is earlier (for example, order purchase). Actual customer-delivery timestamp is target-only.
- See `leakage_verification_report.csv` for column-level safeguards.

## Reports and artifacts

- `correlation_analysis_report.md`, `correlation_pair_analysis.csv`, and task-specific correlation matrices/heatmaps
- `multicollinearity_report.md` and `multicollinearity_vif.csv`
- `feature_selection_report.md`, `selected_feature_lists.md`, detailed scores, and `selected_features/`
- `class_imbalance_report.md` and `class_imbalance_report.csv`
- `final_dataset_split_summary.md` and `final_dataset_split_summary.csv`
- `leakage_verification_report.md` and `leakage_verification_report.csv`
- `step4_feature_analysis_manifest.json`
