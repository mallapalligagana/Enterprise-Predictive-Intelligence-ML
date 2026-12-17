# Baseline Model Evaluation Report

Models are fitted on training partitions. Validation metrics are used for comparison; test metrics are final held-out evaluation only. No test-based tuning was performed.

## Validation performance

| task | split | accuracy | precision_macro | recall_macro | f1_macro | precision_weighted | recall_weighted | f1_weighted | roc_auc | roc_auc_method | rows | model | mae | rmse | mape_percent_nonzero_actuals | mape_excluded_zero_actual_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| customer_retention | validation | 0.7051111111111111 | 0.6727780139228487 | 0.638982911407282 | 0.644900026408758 | 0.6916966097113615 | 0.7051111111111111 | 0.6893515989251201 | 0.7333029501306303 | binary; positive label=1 | 4500 | LogisticRegression | n/a | n/a | n/a | n/a |
| delivery_delay | validation | 0.688 | 0.676763530211806 | 0.6766265729166235 | 0.676694323809287 | 0.6878804630873596 | 0.688 | 0.6879395418385523 | 0.6766265729166235 | binary; positive label=1 | 6000 | DecisionTreeClassifier | n/a | n/a | n/a | n/a |
| marketing_conversion | validation | 0.45736816165598815 | 0.5362618423602117 | 0.5697092669920995 | 0.4222857883217851 | 0.7940527582214046 | 0.45736816165598815 | 0.5233931882709582 | 0.6170146444745045 | binary; positive label=1 | 2029 | LogisticRegression | n/a | n/a | n/a | n/a |
| review_sentiment | validation | 0.8473333333333334 | 0.8430969510106201 | 0.9119569396386006 | 0.8466816108789103 | 0.9191949297704692 | 0.8473333333333334 | 0.8592135655937794 | 1.0 | macro one-vs-rest | 3000 | TfidfVectorizer+MultinomialNB | n/a | n/a | n/a | n/a |
| product_demand | validation | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 16350 | naive | 5.836024464831804 | 8.64036823883984 | 36.18397426242549 | 1.0 |
| product_demand | validation | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 16350 | historical_average | 4.772289772385345 | 6.961754834090314 | 31.714814207901988 | 1.0 |

## Test performance

| task | split | accuracy | precision_macro | recall_macro | f1_macro | precision_weighted | recall_weighted | f1_weighted | roc_auc | roc_auc_method | rows | model | mae | rmse | mape_percent_nonzero_actuals | mape_excluded_zero_actual_rows |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| customer_retention | test | 0.7033333333333334 | 0.6710160933344197 | 0.6334331168937196 | 0.6388898690139496 | 0.6892211175114393 | 0.7033333333333334 | 0.6853325550305491 | 0.7307330826044598 | binary; positive label=1 | 4500 | LogisticRegression | n/a | n/a | n/a | n/a |
| delivery_delay | test | 0.6771666666666667 | 0.666187828236021 | 0.6671469067410563 | 0.6666237444498605 | 0.6781784419730202 | 0.6771666666666667 | 0.6776310690510995 | 0.6671469067410563 | binary; positive label=1 | 6000 | DecisionTreeClassifier | n/a | n/a | n/a | n/a |
| marketing_conversion | test | 0.7461044912923923 | 0.5615638336725766 | 0.6182604989673146 | 0.562292883296255 | 0.8446584625660574 | 0.7461044912923923 | 0.7848427226805457 | 0.6709525838988515 | binary; positive label=1 | 2182 | LogisticRegression | n/a | n/a | n/a | n/a |
| review_sentiment | test | 0.8456666666666667 | 0.8423561457269323 | 0.9109444123869975 | 0.8453739497217758 | 0.918655771195097 | 0.8456666666666667 | 0.8576676145110927 | 1.0 | macro one-vs-rest | 3000 | TfidfVectorizer+MultinomialNB | n/a | n/a | n/a | n/a |
| product_demand | test | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 16650 | naive | 5.997237237237237 | 8.947460927942466 | 36.072184524112735 | 2.0 |
| product_demand | test | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | n/a | 16650 | historical_average | 4.88858160595189 | 7.185113451977416 | 31.2960481355755 | 2.0 |

## Model notes and limitations

- Customer retention has one snapshot date (2024-01-01); its existing stratified split cannot establish temporal generalization.
- Delivery delay uses the synthetic dataset's dispatch-available features. Actual delivery duration and delay are excluded; no timestamp exists for a temporal split.
- Marketing conversion uses chronological partitions and balanced Logistic Regression class weights calculated from training labels. Positives depend on available closed-deal records; absent deals may be right-censored because no fixed conversion observation window is present.
- Product demand compares naive previous-observation and expanding per-product historical-average forecasts using validation MAE. Test results are reported after that comparison and did not influence the choice. Forecasts are rolling one-step: previous actual observations are available before each next-date prediction.
- Product demand MAPE excludes zero-actual rows; the excluded count is reported because percentage error is undefined at zero.
- Review sentiment uses the saved training-fitted TF-IDF pipeline plus selected text statistics. MultinomialNB has no `class_weight` argument; balanced sample weights are passed to `fit` using training class frequencies only.
- Feature selection is based on the prior training-only Step 4 analysis; domain-specific selected features are retained. The saved preprocessing pipelines are reused without fitting on validation or test.
- Logistic coefficient magnitudes and tree impurity importances are descriptive and not causal.

## Artifacts

- Trained estimators and forecast strategies: `module2/models/`
- Per-split classification reports and confusion matrices: `module2/reports/`
- Coefficients/tree importances/Naive Bayes top terms: `module2/reports/feature_importance/`
- Demand forecast files and plots: `module2/reports/forecast_comparison/`
- Training metadata/configuration: `module2/models/training_metadata.json`
