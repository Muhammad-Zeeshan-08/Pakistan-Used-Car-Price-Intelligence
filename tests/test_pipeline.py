"""Tests for pipeline.py. Run from the project folder: python -m pytest -q"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
from pipeline import (
    FEATURES, GROUP_COL, ID_COL, NUMERIC_FEATURES, TARGET_COL,
    add_features, build_pipeline, clean_listings, split_by_car,
)


def make_ad(**changes) -> dict:
    """Return one normal ad. Pass column=value to change it."""
    ad = {
        "addref": 1, "city": "Karachi", "assembly": np.nan, "body": "Sedan", "make": "Toyota",
        "model": "Corolla", "year": 2015.0, "engine": 1300.0, "transmission": "Manual",
        "fuel": "Petrol", "color": "White", "registered": "Sindh", "mileage": 80_000,
        "price": 3_000_000.0,
    }
    return {**ad, **changes}


@pytest.fixture
def ads() -> pd.DataFrame:
    """200 made-up ads where newer cars cost more. Every fifth ad has no year."""
    rows = []
    for i in range(200):
        year = 2000 + i % 20
        rows.append(make_ad(
            addref=i, year=np.nan if i % 5 == 0 else float(year),
            mileage=20_000 + i * 500, price=500_000.0 + (year - 2000) * 150_000,
        ))
    return pd.DataFrame(rows)


def test_target_and_id_are_not_features():
    assert not {TARGET_COL, ID_COL, GROUP_COL, "color"} & set(FEATURES)


def test_only_a_used_car_with_the_same_price_is_removed_as_a_repost():
    df = pd.DataFrame([
        make_ad(addref=1), make_ad(addref=2),                              # repost
        make_ad(addref=3, price=3_100_000.0),                              # other price
        make_ad(addref=4, mileage=10), make_ad(addref=5, mileage=10),      # new stock
    ])
    clean, report = clean_listings(df)
    assert report["reposted_ads_removed"] == 1
    assert sorted(clean[ID_COL]) == [2, 3, 4, 5]


def test_missing_and_impossible_prices_are_removed_but_luxury_cars_stay():
    df = pd.DataFrame([
        make_ad(addref=1, price=np.nan), make_ad(addref=2, price=529_000_000.0),
        make_ad(addref=3, make="Lexus", model="LX", price=170_000_000.0),
    ])
    clean, _ = clean_listings(df)
    assert clean[ID_COL].tolist() == [3]


@pytest.mark.parametrize("column, value", [
    ("engine", 3.0), ("engine", 15_000.0), ("mileage", 1), ("mileage", 123_456), ("mileage", 1_000_000),
])
def test_unbelievable_values_become_missing(column, value):
    row = add_features(pd.DataFrame([make_ad(**{column: value})])).iloc[0]
    assert pd.isna(row[column])


def test_low_mileage_is_kept_for_a_new_car():
    row = add_features(pd.DataFrame([make_ad(year=2022.0, mileage=50)])).iloc[0]
    assert row["mileage"] == 50


def test_electric_car_is_detected_from_blank_fuel_and_battery_size():
    row = add_features(pd.DataFrame([make_ad(fuel=np.nan, engine=85.0)])).iloc[0]
    assert row["fuel"] == "Electric"
    assert pd.isna(row["engine"])


def test_matching_ads_never_cross_the_split(ads):
    repeats = ads.assign(addref=ads["addref"] + 1000, price=ads["price"] + 50_000)
    clean, _ = clean_listings(pd.concat([ads, repeats], ignore_index=True))
    parts = split_by_car(clean)
    groups = [set(part[GROUP_COL]) for part in parts]
    assert not (groups[0] & groups[1] or groups[0] & groups[2] or groups[1] & groups[2])
    assert sum(len(part) for part in parts) == len(clean) == 400


def test_medians_are_learned_from_training_rows_only(ads):
    clean, _ = clean_listings(ads)
    train, _, _ = split_by_car(add_features(clean))
    pipe = build_pipeline().fit(train[FEATURES], train[TARGET_COL])
    learned = pipe.named_steps["prep"].named_transformers_["num"].named_steps["impute"].statistics_
    assert learned == pytest.approx(train[NUMERIC_FEATURES].median().to_numpy())


def test_predictions_are_in_pkr_and_handle_unknown_values(ads):
    clean, _ = clean_listings(ads)
    cars = add_features(clean)
    pipe = build_pipeline().fit(cars[FEATURES], cars[TARGET_COL])
    new_car = add_features(pd.DataFrame([make_ad(make="NewBrand", model="X", year=np.nan, fuel=np.nan, body=np.nan)]))
    prediction = pipe.predict(new_car[FEATURES])[0]
    assert 100_000 < prediction < 10_000_000  # a log value would be about 15
