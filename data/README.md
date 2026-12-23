# Dataset notes

## Source

- Dataset: [Pakistan Used Car Prices 2023](https://www.kaggle.com/datasets/talhabarkaatahmad/pakistan-used-car-prices-2023) by Talha Barkaat Ahmad on Kaggle, version 4 (29 September 2023)
- Collected from: PakWheels ads
- License: [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)
- File used: `raw/pakwheels_used_car_data_v02.csv`, unchanged

The Kaggle download has two CSV files. In the older file, `pakwheels_used_cars.csv`,
every filled `year` is 1905, so it cannot be used. The `v02` file has real years.

## What `eda.py` found

| Check | Result |
| --- | --- |
| Size | 77,878 rows, 14 columns |
| Exact duplicate rows | 0, because every ad has its own `addref` |
| Same car and price under another `addref` | 388 |
| Same car, price ignored | 1,519 |
| Missing price | 583 (0.75%) |
| Missing year | 4,779 (6.14%) |
| Missing body / color / fuel | 8,904 / 1,480 / 906 |
| Assembly | only says "Imported" or is blank (68.94% blank) |
| Median price | PKR 2,700,000 |
| Price range | PKR 110,000 to 529,000,000 |
| Skew of price, before and after `log1p` | 17.51 and 0.03 |

![Price distribution](../reports/figures/price_distribution.png)

**Missing years are not random.** Known years run from 1990 to 2022. Ads without a
year are mostly either old, high mileage cars (median PKR 550,000 above 50,000 km) or
nearly new ones (median PKR 7,364,500 up to 5,000 km). They are probably cars from
before 1990 and from 2023.

![Prices of ads with no year](../reports/figures/missing_year_prices.png)

## Features

- Target `y`: `price`, the asking price in PKR.
- From the CSV: `make`, `engine`, `mileage`, `transmission`, `fuel`, `body`, `assembly`, `registered`, `city`
- Built in `pipeline.py`: `car_age` (2023 minus year), `km_per_year`, and `make_model`
- Rejected: `addref`. It only identifies the ad and says nothing about the car.
- Rejected: `color`. It has 396 spellings, such as "Super White" and "Super white".

The file has no seller name, phone, URL or price category column.

## Decisions and evidence

### Repeated ads

1,519 records match an earlier ad on everything except `addref` and price. To see how
many could be coincidences, `experiments/repeated_ads.py` shuffles the mileage between
cars of the same make, model and year, then counts the matches again (priced ads only):

| Mileage | Rule | Real repeats | Expected by coincidence |
| --- | --- | --- | --- |
| above 1,000 km | same details | 1,315 | 650 |
| above 1,000 km | same details and price | 339 | 34 |
| up to 1,000 km | same details | 171 | 106 |
| up to 1,000 km | same details and price | 39 | 14 |

About half of the used-car repeats could be different cars, because sellers round the
mileage. So:

1. A used car (above 1,000 km) with the same details **and** the same price is removed as
   a repost, and the newest ad is kept. This removes 339 rows. About 1 in 10 may be a real
   second car.
2. All other repeats stay, but matching ads get one group number and the split is made on
   groups. They can never be in both train and test.

A repost where the seller changed the mileage or color cannot be detected.

### Ads without a year

`experiments/missing_year.py` trains with and without these ads and scores both versions
on the same validation rows. Averages over three splits:

| Model | Scored on | No-year ads | MAE (PKR) | R2 | Median error |
| --- | --- | --- | --- | --- | --- |
| Random Forest | year known | removed | 369,270 | 0.905 | 6.0% |
| Random Forest | year known | kept | 373,523 | 0.899 | 6.0% |
| Random Forest | year missing | removed | 3,287,889 | 0.330 | 57.9% |
| Random Forest | year missing | kept | 636,196 | 0.826 | 7.6% |
| Linear Regression | year known | removed | 573,618 | 0.795 | 9.2% |
| Linear Regression | year known | kept | 716,530 | 0.746 | 11.7% |
| Linear Regression | year missing | removed | 3,864,777 | 0.273 | 60.6% |
| Linear Regression | year missing | kept | 2,592,833 | 0.392 | 47.9% |

The ads are **kept**. The year is filled with the training median and a missing-year
column is added. Random Forest can combine that column with mileage to tell old cars from
new ones, at a cost of about 1% in MAE on the other cars. Linear Regression cannot, so it
gets worse on cars with a known year.

### Validation limits

| Column | Rule | Reason |
| --- | --- | --- |
| price | keep PKR 100,000 to 200,000,000 | Removes one ad, a Corolla at PKR 529,000,000. The next highest, a Lexus LX at PKR 170,000,000, stays. |
| engine | outside 500 to 8,000 cc becomes missing | Values such as 3 or 15,000 are typing errors. Small and very large real engines stay. |
| engine | blank fuel and below 500 becomes `Electric` | These are mostly the Audi e-tron, Tesla and similar cars, with battery size in kWh. |
| mileage | 999,999 and above, or 123,456, becomes missing | These look like placeholders. 123,456 appears 904 times. |
| mileage | below 1,000 km for a car from 2020 or earlier becomes missing | A car that old is very unlikely to be almost unused. |

Only a wrong price removes a row. For the other columns the bad value becomes missing and
the rest of the ad is still used. Around 20 prices are still more than 5 times above or
below similar cars. They stay because a fixed rule cannot tell a typing error from a rare car.

## How leakage is prevented

1. The price is never an input, and neither is `addref` or the group number.
2. The cleaning limits are fixed numbers, not averages calculated from the data.
3. The split is made before any imputer, encoder or scaler is fitted, with `random_state=42`.
4. Medians, categories and scaling are inside the `Pipeline`, so `.fit()` sees training rows only.
5. Matching ads stay on the same side of the split.
6. The experiments above use validation rows. The test set stays sealed until the end.

The limits were chosen after looking at the full dataset, so they are not completely
independent of the test rows.

## Limitations

- These are **2023 asking prices**, not final sale prices, and prices have changed since then.
- A blank `assembly` is assumed to mean "Local".
