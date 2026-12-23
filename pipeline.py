"""
Milestone 2: cleaning rules, features, split and the scikit-learn pipeline.

The order matters:
    raw CSV -> clean_listings -> add_features -> split_by_car -> build_pipeline().fit(train only)

Cleaning and features use fixed rules that look at one row at a time, so they learn
nothing from the data. Everything that has to be learned (medians, categories,
scaling) sits inside the Pipeline and is fitted on the training rows only.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "pakwheels_used_car_data_v02.csv"

RANDOM_STATE = 42
DATA_YEAR = 2023  # the ads were collected in 2023, so age is measured from here

TARGET_COL = "price"
ID_COL = "addref"
GROUP_COL = "car_group"  # used for the split only, never given to the model

NUMERIC_FEATURES = ["car_age", "engine", "mileage", "km_per_year"]
CATEGORICAL_FEATURES = [
    "make", "make_model", "transmission", "fuel", "body", "assembly", "registered", "city",
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Limits for values that can be real. See data/README.md for the evidence.
MIN_PRICE, MAX_PRICE = 100_000, 200_000_000
MIN_ENGINE_CC, MAX_ENGINE_CC = 500, 8_000
MILEAGE_FORM_LIMIT = 999_999    # the highest numbers in the data, 999,999 and 1,000,000
MILEAGE_PLACEHOLDER = 123_456   # typed in 904 ads
MIN_USED_MILEAGE = 1_000        # a car from 2020 or earlier should have at least this
LAST_YEAR_FOR_MILEAGE_CHECK = 2020


def load_raw(path: Path = DATA_PATH) -> pd.DataFrame:
    """Read the original CSV without changing it."""
    return pd.read_csv(path)


def add_car_group(df: pd.DataFrame) -> pd.DataFrame:
    """Give the same group number to ads that match on everything except ID and price."""
    out = df.copy()
    details = [col for col in out.columns if col not in (ID_COL, TARGET_COL)]
    out[GROUP_COL] = out.groupby(details, dropna=False).ngroup()
    return out


def clean_listings(df: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Remove unusable rows and return the clean table with a count for every step."""
    report = {"raw_rows": len(df)}
    clean = add_car_group(df)

    # 1. A row without a price has no answer to learn from.
    before = len(clean)
    clean = clean.dropna(subset=[TARGET_COL])
    report["missing_price_removed"] = before - len(clean)

    # 2. Only prices outside the possible range are removed, not expensive cars in general.
    before = len(clean)
    clean = clean[clean[TARGET_COL].between(MIN_PRICE, MAX_PRICE)]
    report["impossible_price_removed"] = before - len(clean)

    # 3. Reposted ads: same details, same price and a used car. Keep the newest ad.
    #    Repeats with a different price, or with almost no mileage, may be different cars.
    before = len(clean)
    clean = clean.sort_values(ID_COL)
    reposted = clean.duplicated([GROUP_COL, TARGET_COL], keep="last") & (clean["mileage"] > MIN_USED_MILEAGE)
    clean = clean[~reposted]
    report["reposted_ads_removed"] = before - len(clean)

    report["clean_rows"] = len(clean)
    return clean.reset_index(drop=True), report


def add_features(df: pd.DataFrame) -> pd.DataFrame:
    """Fix unbelievable values and add new columns. Also used for new cars at prediction time."""
    out = df.copy()

    # A column that is blank in every row is read as numbers, so set text columns to text first.
    text_cols = ["make", "model", "transmission", "fuel", "body", "assembly", "registered", "city"]
    out[text_cols] = out[text_cols].astype(object)

    # Blank assembly means local, because the website only marks imported cars.
    out["assembly"] = out["assembly"].fillna("Local")

    # Electric cars have a blank fuel and their battery size (kWh) in the engine column.
    electric = (out["fuel"].isna() & (out["engine"] < MIN_ENGINE_CC)) | (out["fuel"] == "Electric")
    out.loc[electric, "fuel"] = "Electric"

    # An engine size that cannot be real becomes missing. The rest of the ad is still useful.
    out["engine"] = out["engine"].where(out["engine"].between(MIN_ENGINE_CC, MAX_ENGINE_CC))
    out.loc[electric, "engine"] = np.nan

    # The same for mileage: placeholders, and older cars that claim to be almost unused.
    placeholder = (out["mileage"] >= MILEAGE_FORM_LIMIT) | (out["mileage"] == MILEAGE_PLACEHOLDER)
    too_low = (out["year"] <= LAST_YEAR_FOR_MILEAGE_CHECK) & (out["mileage"] < MIN_USED_MILEAGE)
    out["mileage"] = out["mileage"].where(~(placeholder | too_low))

    out["car_age"] = DATA_YEAR - out["year"]
    out["km_per_year"] = out["mileage"] / out["car_age"].clip(lower=1)
    out["make_model"] = out["make"] + " " + out["model"]
    return out


def split_by_car(df: pd.DataFrame, random_state: int = RANDOM_STATE):
    """Split 60/20/20 on car groups, so matching ads always stay on the same side."""
    groups = df[GROUP_COL].unique()
    pool, test = train_test_split(groups, test_size=0.20, random_state=random_state)
    train, val = train_test_split(pool, test_size=0.25, random_state=random_state)
    return tuple(df[df[GROUP_COL].isin(part)] for part in (train, val, test))


def build_pipeline(regressor=None) -> Pipeline:
    """Put preprocessing and the model in one object. Nothing is learned until .fit()."""
    if regressor is None:
        regressor = LinearRegression()

    numeric_pipe = Pipeline([
        # add_indicator adds a yes/no column that tells the model the value was missing
        ("impute", SimpleImputer(strategy="median", add_indicator=True)),
        ("scale", StandardScaler()),
    ])
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Unknown")),
        # categories seen under 20 times share one "infrequent" column, and so do new ones
        ("encode", OneHotEncoder(min_frequency=20, handle_unknown="infrequent_if_exist")),
    ])
    preprocessor = ColumnTransformer([
        ("num", numeric_pipe, NUMERIC_FEATURES),
        ("cat", categorical_pipe, CATEGORICAL_FEATURES),
    ])
    # Train on log1p(price). predict() applies expm1, so its answer is already in PKR.
    model = TransformedTargetRegressor(
        regressor=regressor, func=np.log1p, inverse_func=np.expm1
    )
    return Pipeline([("prep", preprocessor), ("model", model)])


def main() -> None:
    """Print what the cleaning and the split do. No model is trained here."""
    clean, report = clean_listings(load_raw())
    print("=== Cleaning report ===")
    for step, count in report.items():
        print(f"{step:<28}{count:>8,}")

    cars = add_features(clean)
    print("\n=== Missing values the pipeline will handle ===")
    print(cars[FEATURES].isna().sum().loc[lambda s: s > 0].to_string())

    train, val, test = split_by_car(cars)
    print("\n=== Split ===")
    for name, part in (("train", train), ("validation", val), ("test (sealed)", test)):
        print(f"{name:<15}{len(part):>7,} rows, median price {part[TARGET_COL].median():>10,.0f}")


if __name__ == "__main__":
    main()
