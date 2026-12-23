# Pakistan Used Car Price Intelligence

Buyers and sellers of used cars in Pakistan often do not know if an asking price is
fair. This project estimates a car's market price from its details, using PakWheels ads.

Work in progress. The data checks, pipeline, model training and predictions are done.
The app comes next.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Inspect the data

```bash
python eda.py
```

This prints the data checks and saves three charts in `reports/figures/`.
The findings and the reason for each decision are in [data/README.md](data/README.md).

## Check the pipeline

```bash
python pipeline.py                      # cleaning report and split sizes
python -m pytest -q                     # tests
python experiments/repeated_ads.py      # are the repeated ads real duplicates?
python experiments/missing_year.py      # keep or remove ads without a year?
```

## Train the models

```bash
python train.py              # uses 2 CPU cores
python train.py --jobs 1     # slower, but lighter on a laptop
```

This compares a Dummy baseline, Linear Regression and a tuned Random Forest, then saves
the winner in `artifacts/carvalue_v1.joblib`. It takes about 5 minutes and 1 GB of RAM on two cores.
The model file is not in the repository, so run this once after cloning.

| Model (validation) | MAE (PKR) | RMSE (PKR) | R2 |
| --- | --- | --- | --- |
| DummyRegressor | 2,413,840 | 5,923,411 | -0.044 |
| LinearRegression | 835,455 | 3,261,848 | 0.683 |
| RandomForest | 377,277 | 1,788,168 | 0.905 |

The model choice and error analysis are in [reports/model_comparison.md](reports/model_comparison.md).

## Estimate a price

Run `python train.py` once first, then:

```bash
python predict.py --make Toyota --model Corolla --year 2018 --engine 1300 --mileage 70000 --transmission Manual --fuel Petrol --city Lahore --registered Lahore --asking-price 3900000
```

`--year`, `--body`, `--assembly` and `--asking-price` can be left out. Invalid values, such as
a negative mileage, are rejected before the model is used. The rules, the warnings and the
limits of the estimates are in [reports/prediction_notes.md](reports/prediction_notes.md).

## Dataset credit

[Pakistan Used Car Prices 2023](https://www.kaggle.com/datasets/talhabarkaatahmad/pakistan-used-car-prices-2023)
by Talha Barkaat Ahmad, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The prices are 2023 asking prices from PakWheels ads, not final sale prices.
