# Prediction notes

How `predict.py` checks a car before estimating its price, and how far the estimate can be trusted.

## What is rejected

A rejected car never reaches the model.

| Input | Accepted |
| --- | --- |
| year | blank, or a whole number from 1950 to 2023 |
| engine | 500 to 8,000 cc. It can only be blank for an electric car. |
| mileage | 0 to 999,998 km |
| transmission, fuel, assembly, body | names used in the training data. Fuel and body can be blank. |
| make and model | must be in the training data, because the model knows nothing about other cars |
| asking price (optional) | PKR 100,000 to 200,000,000 |

The engine, mileage and price limits are imported from `pipeline.py`, so training and
prediction use the same numbers. In training a bad engine or mileage became missing, because
the rest of the ad was still useful. A person typing a value can correct it, so here it is
rejected.

## What is accepted with a warning

- **Missing year:** filled the same way as in training.
- **Year before 1990 or 2023:** treated as missing, because training ads never have these
  years filled in. This was checked on 360 validation ads with no year, up to 5,000 km and above
  PKR 2,000,000, which are probably 2023 cars. The median error was 2.7% when the year
  was left missing and 6.2% when it was set to 2022 or 2023.
- **Electric cars:** only 62 were in training.
- **Estimate or asking price of PKR 1 crore or more:** these cars have the largest errors.
- **Rare models:** fewer than 20 training ads.
- **Mileage of 123,456 km, or below 1,000 km on a car from 2020 or earlier:** treated as missing.
- **Mercedes, Tesla, Land Rover and Range Rover:** the dataset has one model name for each
  of them, so a small and a large Mercedes look alike to the model.
- **Unknown city or registration place:** treated as a rare place.

The dataset kept only the first word of most names. `predict.py` accepts "Land Cruiser" and
"Wagon R" and matches them to "Land" and "Wagon".

## Same result as the training pipeline

All 15,375 validation ads were sent through `predict.py`. It accepted 15,306 and rejected
69, mostly for placeholder mileage, a bad engine size or an unknown model. Every accepted
estimate was equal to the training pipeline's own prediction, after rounding to one rupee.

That check sent all the ads as one table, so it missed a bug for single cars. A blank body or
fuel reached the model as `None` instead of `NaN`, and the imputer did not fill it. `predict_rows`
now turns `None` into `NaN`, and a test compares one car alone with the same car in a table.

`predict()` already returns PKR, because the saved pipeline undoes the log itself.
`predict.py` does not use `expm1`.

## Validation performance and real-world reliability

On the accepted validation ads, 68% of estimates were within 10% of the asking price and 87%
were within 20%. About 1 in 8 was wrong by more than 20%. This describes ads
from the same website and the same period. A real user can see larger errors:

1. **Asking price is not sale price.** The model was never shown what a buyer paid.
2. **Prices change.** The ads are from 2023. Inflation, taxes and the exchange rate have
   moved the market since then, and the model cannot know this.
3. **Condition is not in the data.** Accidents, repaint, service history and trim level
   change the price, but the model cannot see them.
4. **An average hides weak groups.** The median error is 6.0% overall but 20.8% for electric cars.
5. **Validation is slightly optimistic.** The value limits were chosen after looking at all
   the data, and the final model was chosen with these validation rows. The sealed test set
   gave a very similar result, but it is still 2023 PakWheels data.
6. **Reposts can remain.** The same car with a changed mileage or color cannot be detected,
   so a few validation cars may also be in training.

`predict.py` does not show a confidence score. The model gives one number, and the errors
above are averages over many cars, not the chance that one estimate is right.
