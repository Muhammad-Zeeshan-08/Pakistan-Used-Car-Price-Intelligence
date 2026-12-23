# Pakistan Used Car Price Intelligence

Buyers and sellers of used cars in Pakistan often do not know if an asking price is
fair. This project estimates a car's market price from its details, using PakWheels ads.

Work in progress. The data checks and the preprocessing pipeline are done. Model training
and the app come next.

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

## Dataset credit

[Pakistan Used Car Prices 2023](https://www.kaggle.com/datasets/talhabarkaatahmad/pakistan-used-car-prices-2023)
by Talha Barkaat Ahmad, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The prices are 2023 asking prices from PakWheels ads, not final sale prices.
