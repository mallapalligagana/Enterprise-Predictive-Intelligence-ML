# Final Dataset Split Summary

Existing customer, delivery, and review random splits were reproduced and checked against the saved preprocessing outputs. Product demand uses its established chronological date boundaries; marketing uses its established first-contact date partitions.

| task | split | rows | target_counts | date_min | date_max | resampled | preprocessing_fit_on |
| --- | --- | --- | --- | --- | --- | --- | --- |
| customer_retention | train | 21000 | {'0': 13693, '1': 7307} |  |  | False | train only |
| customer_retention | validation | 4500 | {'0': 2934, '1': 1566} |  |  | False | train only |
| customer_retention | test | 4500 | {'0': 2935, '1': 1565} |  |  | False | train only |
| delivery_delay | train | 28000 | {'0': 11398, '1': 16602} |  |  | False | train only |
| delivery_delay | validation | 6000 | {'0': 2442, '1': 3558} |  |  | False | train only |
| delivery_delay | test | 6000 | {'0': 2443, '1': 3557} |  |  | False | train only |
| product_demand | train | 74400 | {} | 2023-01-15 00:00:00 | 2024-05-24 00:00:00 | False | train only |
| product_demand | validation | 16350 | {} | 2024-05-25 00:00:00 | 2024-09-10 00:00:00 | False | train only |
| product_demand | test | 16650 | {} | 2024-09-11 00:00:00 | 2024-12-30 00:00:00 | False | train only |
| marketing_conversion | train | 3788 | {'0': 3476, '1': 312} | 2017-06-14 00:00:00 | 2018-02-19 00:00:00 | False | train only |
| marketing_conversion | validation | 2029 | {'0': 1735, '1': 294} | 2018-02-20 00:00:00 | 2018-04-10 00:00:00 | False | train only |
| marketing_conversion | test | 2182 | {'0': 1947, '1': 235} | 2018-04-11 00:00:00 | 2018-05-31 00:00:00 | False | train only |
| review_sentiment | train | 14000 | {'negative': 3506, 'neutral': 2406, 'positive': 8088} |  |  | False | train only |
| review_sentiment | validation | 3000 | {'negative': 751, 'neutral': 515, 'positive': 1734} |  |  | False | train only |
| review_sentiment | test | 3000 | {'negative': 751, 'neutral': 516, 'positive': 1733} |  |  | False | train only |

No validation or test rows were resampled or used to fit imputers, encoders, or selectors.
