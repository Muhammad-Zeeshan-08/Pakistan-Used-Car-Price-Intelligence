# Model Card: CarValue Pakistan v1

## Problem

- **Question:** what asking price is normal for this used car in Pakistan?
- **Type:** regression. **Target `y`:** `price`, the asking price in PKR.
- **Inputs `X`:** make, model, year, engine, mileage, transmission, fuel, body, assembly, registration and city.
- **When it predicts:** before the price is known, using only details a buyer or seller already has.
- **Rejected columns:** `addref`, because an ad ID says nothing about the car, and `color`, because
  it has 396 inconsistent spellings. The dataset has no name, phone or other personal column.

## Intended use

- Buyers and sellers who want a starting point before they negotiate.
- Checking a list of cars for prices that look unusual and need a closer look.

**Not intended for:** loan, insurance, tax or legal valuations, or setting a price automatically.

## Data

- [Pakistan Used Car Prices 2023](https://www.kaggle.com/datasets/talhabarkaatahmad/pakistan-used-car-prices-2023)
  by Talha Barkaat Ahmad, collected from PakWheels, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- 77,878 ads, and 76,955 after cleaning. The rules and the evidence are in [data/README.md](data/README.md).
- Split 60/20/20 with `random_state=42` before fitting anything: 46,185 training, 15,375 validation and 15,395 test ads.
- Matching ads always stay in the same part, so the same ad cannot be in both training and test.

## Model

A scikit-learn `Pipeline`: `SimpleImputer`, `StandardScaler` and `OneHotEncoder` in a
`ColumnTransformer`, then a Random Forest with 100 trees, `max_features=0.3`, no depth limit and
`min_samples_leaf=1`. It learns `log1p(price)` and returns PKR.

| Model (validation) | MAE | RMSE | R2 |
| --- | --- | --- | --- |
| DummyRegressor (median) | 2,413,840 | 5,923,411 | -0.044 |
| LinearRegression | 835,455 | 3,261,848 | 0.683 |
| **RandomForest (tuned)** | **377,277** | **1,788,168** | **0.905** |

**Why this model:** it is best on all three metrics and also on ordinary cars below PKR 1 crore.
Depth and leaf size came from `GridSearchCV` on the training rows only. Details are in
[reports/model_comparison.md](reports/model_comparison.md).

**Cutoff:** not needed. A cutoff turns a probability into yes or no, and this model predicts an amount.

## Final result on the sealed test set

| Metric | Validation | Test |
| --- | --- | --- |
| MAE (PKR) | 377,277 | **366,848** |
| RMSE (PKR) | 1,788,168 | **1,753,642** |
| R2 | 0.905 | **0.890** |
| Median error | 6.0% | 6.0% |

About 1 in 8 test cars was wrong by more than 20%. The error analysis and two specific mistakes
are in [reports/final_evaluation.md](reports/final_evaluation.md).

## Fairness: who gets a worse estimate?

The model has no personal data, but its errors are not equal for everyone. Test results:

| Group | Ads | Median error | What it means |
| --- | --- | --- | --- |
| Lahore, Karachi, Islamabad, Rawalpindi | 9,480 | 5.8% | |
| All other cities | 5,915 | 6.3% | Slightly worse outside the big cities |
| Under 10 lakh | 2,261 | 11.1% | People with the smallest budgets get the largest error in percent |
| 25 to 50 lakh | 5,200 | 5.0% | |
| Local | 10,604 | 5.3% | |
| Imported | 4,791 | 8.1% | |
| Models with 1,000 or more training ads | 8,716 | 5.5% | |
| Models with fewer than 20 training ads | 460 | 17.8% | Owners of rare cars should not rely on it |
| Electric | 27 | 22.8% | Not reliable |

City and registration place are inputs because prices differ between them. This also means the
model repeats any price gap between places that was already in the ads.

## Limitations

- **Asking prices, not sale prices.** The model never saw what buyers paid.
- **2023 prices.** It does not know about price changes since then.
- **Missing details.** Accidents, repaint, service history and trim level are not in the data.
- **Short names.** The dataset kept only the first word of most model names. All Mercedes cars are "Benz".
- **Missing years.** Cars from before 1990 and from 2023 have no year in the data, so their estimates are weaker.
- **Expensive cars** are usually predicted too low.
- **One website.** Cars sold through dealers or friends may be priced differently.
- **No confidence score.** The app shows warnings instead, because no method was tested to give a reliable probability.

## Drift: why it gets worse with time

Car prices in Pakistan depend on inflation, the exchange rate, import duty and new models. The
model stays in 2023 while the market moves. Before any real use:

1. Collect recent ads and compare the estimates with them, for example every month.
2. If the median error rises clearly above 6%, or most estimates are too low, retrain on new ads.
3. Watch for new makes and more electric cars, because the model rejects or misjudges them.

## When NOT to use ML

Do not use ML for a car's token tax or registration fee. The government sets those amounts with
fixed rules, so a simple lookup table is always right, while a model would only be close. ML
helps with the market price because no fixed formula exists for it.

## Safe use

- Inputs are checked before the model runs, and impossible values are rejected.
- Weak estimates come with a warning.
- A person should always inspect the car and make the final decision.
