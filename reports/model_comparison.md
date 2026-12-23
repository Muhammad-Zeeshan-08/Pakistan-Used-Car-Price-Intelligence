# Model comparison and error analysis

All numbers come from `python train.py` and are saved in `reports/results/`. They are
**validation** results in PKR. The test set was not used for any of these decisions. Its
results are in [final_evaluation.md](final_evaluation.md).

## How the models were compared

- 46,185 training rows and 15,375 validation rows, the same rows for every model.
- The same preprocessing for every model, fitted on the training rows only.
- Every model learns `log1p(price)`, and its predictions are changed back to PKR before scoring.
- `GridSearchCV` used the training rows only, with 3-fold `GroupKFold` so matching ads stay in one fold.

| Model | Purpose | Main settings |
| --- | --- | --- |
| DummyRegressor | The minimum to beat. It gives every car the median price. | `strategy="median"` |
| LinearRegression | A simple model that adds a fixed effect for each feature. | defaults |
| RandomForestRegressor | Averages many decision trees, so a feature can matter differently for different cars. | 100 trees, `max_features=0.3`, depth and leaf size from the search |

## Tuning

Average MAE over the three folds, with 50 trees:

| max_depth | min_samples_leaf | MAE (PKR) |
| --- | --- | --- |
| None | 1 | 388,764 |
| 20 | 1 | 397,951 |
| None | 2 | 404,067 |
| 20 | 2 | 409,985 |
| 12 | 1 | 521,415 |
| 12 | 2 | 522,357 |

A first run searched leaf sizes 2 and 5. The best value was the smallest one in the grid,
so 5 was replaced by 1. Deep trees win because prices depend on details such as the exact
model, and shallow trees cannot separate them.

## Validation results

| Model | MAE | RMSE | R2 | Median error | Training MAE |
| --- | --- | --- | --- | --- | --- |
| DummyRegressor | 2,413,840 | 5,923,411 | -0.044 | 49.7% | 2,390,184 |
| LinearRegression | 835,455 | 3,261,848 | 0.683 | 12.5% | 802,863 |
| **RandomForest** | **377,277** | **1,788,168** | **0.905** | **6.0%** | 149,599 |

## Why Random Forest was chosen

1. It is best on all three metrics, so the choice does not depend on one of them.
   The code ranks the models on MAE, RMSE and R2 together.
2. It is also better on ordinary cars. Below 1 crore its MAE is 251,418, against 531,453
   for Linear Regression, so the win does not come from a few luxury cars.
3. It can use the missing-year column together with mileage. Linear Regression cannot.

The costs: the saved file is about 95 MB, and it is harder to explain than a linear
model. Its training MAE is also much lower than its validation MAE, so it partly memorizes
the training cars. More limited trees closed that gap but did worse in cross-validation.

## Where the model makes mistakes

| Group | Cars | MAE (PKR) | Median error | Predicted too low |
| --- | --- | --- | --- | --- |
| Year known | 14,456 | 361,758 | 6.0% | 49.5% |
| Year missing | 919 | 621,396 | 7.3% | 49.7% |
| Under 10 lakh | 2,347 | 115,267 | 12.1% | 36.6% |
| 10 to 25 lakh | 4,633 | 186,257 | 7.2% | 45.7% |
| 25 to 50 lakh | 5,185 | 269,786 | 5.0% | 52.7% |
| 50 lakh to 1 crore | 2,506 | 461,397 | 4.1% | 58.1% |
| 1 crore and above | 704 | 3,000,111 | 5.4% | 63.5% |
| Local | 10,550 | 226,719 | 5.2% | 49.1% |
| Imported | 4,825 | 706,478 | 8.3% | 50.4% |
| Electric | 25 | 11,670,234 | 20.8% | 60.0% |

- **Expensive cars** are 4.6% of the validation cars but cause 36% of the total error in
  PKR. The model usually predicts them too low.
- **Cheap cars** have small errors in PKR but the largest error in percent of any price group.
- **Ads without a year** are a little harder, but still usable.
- **Electric cars** are not reliable. There are only 62 in training, with a median price of
  PKR 33,000,000.

![Predicted and asking price](figures/validation_predictions.png)

## Two specific mistakes

These are the largest over-prediction and the largest under-prediction on validation.

**Too high: Nissan Note electric, 2021, 18,000 km, Lahore**
Asking PKR 7,600,000, predicted PKR 32,337,614.
Training has 88 Nissan Notes, but none are electric. The electric cars it did see are mostly
Audi, Tesla and BMW, so the model likely learned that "electric" means a luxury price.

**Too low: Toyota Land Cruiser, year missing, 3500 cc, 30,000 km, Islamabad**
Asking PKR 150,000,000, predicted PKR 42,117,938.
The training set has only 12 Land Cruisers with this engine and no year. Half cost
PKR 3,100,000 or less and a quarter cost PKR 96,225,000 or more. Without the year, the model
cannot tell an old one from a new one, so it answered with a price in between.

Some other large errors look like mistakes in the ad. A 2008 Land Cruiser is listed at
PKR 2,500,000, while others from 2008 in training cost at least PKR 17,800,000.
