# Final evaluation on the sealed test set

The model, its settings and the cleaning rules were frozen before `evaluate.py` was run.
The test set was scored with the saved model, without any training or tuning. The numbers
are in `results/final_scores.csv` and `results/final_errors_by_segment.csv`.

## Validation and test

| Metric (PKR) | Validation (15,375 ads) | Test (15,395 ads) |
| --- | --- | --- |
| MAE | 377,277 | **366,848** |
| RMSE | 1,788,168 | **1,753,642** |
| R2 | 0.905 | **0.890** |
| Median error | 6.0% | 6.0% |
| Within 10% of the asking price | 67.8% | 68.3% |
| Within 20% of the asking price | 87.2% | 87.4% |

The results are very close, so there is no sign that the model was fitted to the validation
rows. MAE and RMSE are slightly better on test while R2 is slightly lower. R2 compares the
errors with how much the prices vary, and the test prices vary less (standard deviation
PKR 5.28 million, against 5.80 million on validation).

## Errors by group

| Group | Test ads | MAE, validation | MAE, test | Median error, validation | Median error, test |
| --- | --- | --- | --- | --- | --- |
| Under 10 lakh | 2,261 | 115,267 | 112,626 | 12.1% | 11.1% |
| 10 to 25 lakh | 4,725 | 186,257 | 187,817 | 7.2% | 7.5% |
| 25 to 50 lakh | 5,200 | 269,786 | 263,123 | 5.0% | 5.0% |
| 50 lakh to 1 crore | 2,511 | 461,397 | 439,937 | 4.1% | 4.0% |
| 1 crore and above | 698 | 3,000,111 | 2,912,066 | 5.4% | 5.5% |
| Year known | 14,528 | 361,758 | 348,568 | 6.0% | 6.0% |
| Year missing | 867 | 621,396 | 673,155 | 7.3% | 6.4% |
| Local | 10,604 | 226,719 | 212,860 | 5.2% | 5.3% |
| Imported | 4,791 | 706,478 | 707,673 | 8.3% | 8.1% |
| Electric | 27 | 11,670,234 | 11,647,993 | 20.8% | 22.8% |

The weak groups found on validation are also weak on test. Cars of 1 crore and above are 4.5% of
the test ads and cause 36% of the total error. The model predicts 64% of them too low.

## Two mistakes on the test set

**Too high: Nissan Leaf, electric, 2020, 24,000 km**
Asking PKR 8,600,000, predicted PKR 34,455,987. Training has one Nissan Leaf, wrongly listed
as petrol at PKR 1,600,000. The electric cars in training are mostly luxury cars, so the
model likely gave this small electric car a luxury price.

**Too low: Toyota Land Cruiser, year missing, 3500 cc, 12 km**
Asking PKR 97,500,000, predicted PKR 3,462,226. Training has 13 Land Cruisers with no year and
less than 1,000 km. Half cost PKR 2,500,000 or less and a quarter cost PKR 94,900,000 or more.
The model could not tell that this one was new. The app warns when the year is missing.

A third case shows why the input checks matter. A BMW X7 was predicted PKR 84,558,220 too
low because training has no X7 at all. `predict.py` rejects this car instead of guessing.

## After the test

The model, the features and the cleaning rules were not changed. A look at rare models added
one warning to `predict.py`, for models with fewer than 20 training ads. Validation shows
the same weakness: a median error of 19.6% for these models and 5.9% for the common ones.
The warning does not change any estimate.

One rule could be better in a next version. An imported Alto with a 6,606 cc engine, likely 660,
passed the 8,000 cc limit. Changing the rule now would mean tuning on the test set.
