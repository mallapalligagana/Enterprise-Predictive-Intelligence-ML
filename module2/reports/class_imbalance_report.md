# Class Imbalance Report

Class distributions are shown separately for existing train, validation, and test splits. No samples were resampled. Recommended class weights are calculated from training labels only and are recommendations for a future model-training step.

| task | split | class | count | percentage | recommended_training_class_weight | handling_recommendation |
| --- | --- | --- | --- | --- | --- | --- |
| customer_retention | train | 0 | 13693 | 65.20476190476191 | n/a | no class weighting; imbalance does not justify it |
| customer_retention | train | 1 | 7307 | 34.7952380952381 | n/a | no class weighting; imbalance does not justify it |
| customer_retention | validation | 0 | 2934 | 65.2 | n/a | no class weighting; imbalance does not justify it |
| customer_retention | validation | 1 | 1566 | 34.8 | n/a | no class weighting; imbalance does not justify it |
| customer_retention | test | 0 | 2935 | 65.22222222222223 | n/a | no class weighting; imbalance does not justify it |
| customer_retention | test | 1 | 1565 | 34.77777777777778 | n/a | no class weighting; imbalance does not justify it |
| delivery_delay | train | 1 | 16602 | 59.292857142857144 | n/a | no class weighting; imbalance does not justify it |
| delivery_delay | train | 0 | 11398 | 40.707142857142856 | n/a | no class weighting; imbalance does not justify it |
| delivery_delay | validation | 1 | 3558 | 59.3 | n/a | no class weighting; imbalance does not justify it |
| delivery_delay | validation | 0 | 2442 | 40.699999999999996 | n/a | no class weighting; imbalance does not justify it |
| delivery_delay | test | 1 | 3557 | 59.28333333333333 | n/a | no class weighting; imbalance does not justify it |
| delivery_delay | test | 0 | 2443 | 40.71666666666667 | n/a | no class weighting; imbalance does not justify it |
| marketing_conversion | train | 0 | 3476 | 91.76346356916578 | 0.5448791714614499 | class_weight='balanced' for training only |
| marketing_conversion | train | 1 | 312 | 8.236536430834214 | 6.07051282051282 | class_weight='balanced' for training only |
| marketing_conversion | validation | 0 | 1735 | 85.51010349926071 | 0.5448791714614499 | class_weight='balanced' for training only |
| marketing_conversion | validation | 1 | 294 | 14.48989650073928 | 6.07051282051282 | class_weight='balanced' for training only |
| marketing_conversion | test | 0 | 1947 | 89.23006416131989 | 0.5448791714614499 | class_weight='balanced' for training only |
| marketing_conversion | test | 1 | 235 | 10.76993583868011 | 6.07051282051282 | class_weight='balanced' for training only |
| review_sentiment | train | positive | 8088 | 57.77142857142857 | 0.5769864820309925 | class_weight='balanced' for training only |
| review_sentiment | train | negative | 3506 | 25.042857142857144 | 1.3310515307092603 | class_weight='balanced' for training only |
| review_sentiment | train | neutral | 2406 | 17.185714285714283 | 1.9395954558049322 | class_weight='balanced' for training only |
| review_sentiment | validation | positive | 1734 | 57.8 | 0.5769864820309925 | class_weight='balanced' for training only |
| review_sentiment | validation | negative | 751 | 25.033333333333335 | 1.3310515307092603 | class_weight='balanced' for training only |
| review_sentiment | validation | neutral | 515 | 17.166666666666668 | 1.9395954558049322 | class_weight='balanced' for training only |
| review_sentiment | test | positive | 1733 | 57.766666666666666 | 0.5769864820309925 | class_weight='balanced' for training only |
| review_sentiment | test | negative | 751 | 25.033333333333335 | 1.3310515307092603 | class_weight='balanced' for training only |
| review_sentiment | test | neutral | 516 | 17.2 | 1.9395954558049322 | class_weight='balanced' for training only |
