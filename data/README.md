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
before 1990 and from 2023. Filling them all with the median year would be wrong.

![Prices of ads with no year](../reports/figures/missing_year_prices.png)

**Some values are not believable.** One Toyota Corolla is listed at PKR 529,000,000.
Some engines are 3 cc or 15,000 cc, and 869 ads have a mileage of exactly 1 km.

## Plan for the features

- Target `y`: `price`, the asking price in PKR. It is not the final sale price.
- Planned inputs `X`: `make`, `model`, `year`, `engine`, `mileage`, `transmission`,
  `fuel`, `body`, `assembly`, `registered`, `city`
- Rejected: `addref`. It only identifies the ad and says nothing about the car.
- Rejected: `color`. It has 396 spellings, such as "Super White" and "Super white".

The file has no seller name, phone, URL or price category column.

## Cleaning rules to apply before the split

1. Remove rows without a price, because there is no answer to learn from.
2. Remove repeated ads, so the same car cannot be in both train and test.
3. Remove rows without a year, and limit the app to cars from 1990 to 2022.
4. Treat a blank `assembly` as "Local". This is an assumption, since the file only marks imported cars.
5. Set fixed limits for price, engine and mileage.
