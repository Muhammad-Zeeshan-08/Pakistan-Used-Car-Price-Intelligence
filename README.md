# CarValue Pakistan

**Pakistan Used Car Price Intelligence.** Buyers and sellers of used cars in Pakistan often do not know if
an asking price is fair. This project estimates a normal asking price from a car's details,
using 77,878 PakWheels ads, and explains when the estimate is weak.

Week 3 assignment, Track B.

![CarValue Pakistan app](reports/figures/app.png)

> The prices are **2023 asking prices**, not actual sale prices. An estimate is a starting point,
> not a guaranteed market price.

## Results

| Model | MAE (PKR) | RMSE (PKR) | R2 |
| --- | --- | --- | --- |
| DummyRegressor, validation | 2,413,840 | 5,923,411 | -0.044 |
| LinearRegression, validation | 835,455 | 3,261,848 | 0.683 |
| RandomForest, validation | 377,277 | 1,788,168 | 0.905 |
| **RandomForest, sealed test set** | **366,848** | **1,753,642** | **0.890** |

The median error on the test set is 6.0%.

## Setup

You need Python 3.12 or newer. Open a terminal in the project folder.

**Windows PowerShell**

```powershell
py -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

If PowerShell blocks the second line, run `Set-ExecutionPolicy -Scope Process Bypass` and try again.

**macOS or Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

## Run

```bash
python train.py              # once: trains the models and saves the best one
streamlit run app.py         # opens the app in the browser
```

Training takes about 5 minutes and 1 GB of RAM on two cores. Use `python train.py --jobs 1` on a slow
laptop. The app needs about 1.5 GB of RAM. The model file is not in the repository, so train
once after cloning.

## Other commands

```bash
python -m pytest -q                     # all tests
python eda.py                           # data checks and charts
python pipeline.py                      # cleaning report and split sizes
python evaluate.py                      # final results on the test set
python experiments/repeated_ads.py      # are repeated ads real duplicates?
python experiments/missing_year.py      # keep or remove ads without a year?
```

Estimate one car without the app:

```bash
python predict.py --make Toyota --model Corolla --year 2018 --engine 1300 --mileage 70000 --transmission Manual --fuel Petrol --city Lahore --registered Lahore --asking-price 3900000
```

## How it works

```text
TRAINING (once)
raw CSV -> clean_listings -> add_features -> split_by_car -> Pipeline.fit -> carvalue_v1.joblib
           [------------- pipeline.py -------------]        [------- train.py -------]

PREDICTION (every car)
app.py -> CarInput -> match_names -> add_features -> Pipeline.predict -> price and warnings -> app.py
screen    [------ predict.py ----]   pipeline.py     saved model         predict.py           screen
```

| File | Job |
| --- | --- |
| `pipeline.py` | Cleaning rules, features, split and preprocessing |
| `train.py` | Compares the models, tunes the Random Forest, saves the winner |
| `predict.py` | Checks the inputs, estimates the price, adds warnings |
| `app.py` | The Streamlit screens. It contains no model logic. |
| `evaluate.py` | Final check on the sealed test set |
| `eda.py`, `experiments/` | Data inspection and the tests behind the cleaning decisions |
| `tests/` | Automated tests |

## Batch CSV

The app has a template to download. Required columns are `make`, `model`, `mileage`, `transmission`,
`city` and `registered`. `engine` is also needed unless the car is electric. A bad row gets a
rejection reason, and the other rows are still estimated.

## Documentation

- [MODEL_CARD.md](MODEL_CARD.md): intended use, fairness, drift and when not to use ML
- [data/README.md](data/README.md): dataset, cleaning decisions and leakage checks
- [reports/model_comparison.md](reports/model_comparison.md): why Random Forest was chosen
- [reports/final_evaluation.md](reports/final_evaluation.md): validation and test results
- [reports/prediction_notes.md](reports/prediction_notes.md): input rules and real-world reliability

## Dataset credit

[Pakistan Used Car Prices 2023](https://www.kaggle.com/datasets/talhabarkaatahmad/pakistan-used-car-prices-2023)
by Talha Barkaat Ahmad, licensed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
The CSV in `data/raw/` is an unchanged copy.
