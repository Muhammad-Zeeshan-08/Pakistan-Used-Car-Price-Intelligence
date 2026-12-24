"""Tests for predict.py. They train a small model on made-up ads, so train.py is not needed."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.append(str(Path(__file__).resolve().parent.parent))
import predict
from pipeline import FEATURES, TARGET_COL, add_features, build_pipeline
from test_pipeline import make_ad


@pytest.fixture(scope="module")
def pipe():
    """A model trained on 200 made-up ads with a few different cars."""
    cars = [
        {"make": "Toyota", "model": "Corolla"},
        {"make": "Toyota", "model": "Land", "price": 40_000_000.0},
        {"make": "Mercedes", "model": "Benz", "price": 9_000_000.0},
        {"make": "Audi", "model": "e-tron", "fuel": np.nan, "engine": 95.0, "price": 30_000_000.0},
        {"make": "Peugeot", "model": "2008", "body": np.nan},
    ]
    ads = add_features(pd.DataFrame([
        make_ad(addref=i, year=np.nan if i % 10 == 0 else 2000.0 + i % 20, **cars[i % 5]) for i in range(200)
    ]))
    return build_pipeline().fit(ads[FEATURES], ads[TARGET_COL])


def car(**changes) -> dict:
    """Return one valid input. Pass name=value to change it."""
    values = {
        "make": "Toyota", "model": "Corolla", "year": 2015, "engine": 1300, "mileage": 80_000,
        "transmission": "Manual", "fuel": "Petrol", "body": "Sedan", "assembly": "Local",
        "city": "Karachi", "registered": "Sindh",
    }
    return {**values, **changes}


def warnings_for(pipe, **changes) -> str:
    return " ".join(predict.predict_car(car(**changes), pipe)["warnings"])


def test_estimate_is_the_same_as_using_the_training_pipeline(pipe):
    ad = add_features(pd.DataFrame([make_ad()]))
    expected = pipe.predict(ad[FEATURES])[0]
    result = predict.predict_car(car(), pipe)
    assert result["estimated_price"] == round(expected)
    assert result["warnings"] == []
    assert "not a guaranteed" in result["note"]


def test_estimate_is_in_pkr(pipe):
    assert 1_000_000 < predict.predict_car(car(), pipe)["estimated_price"] < 9_000_000


@pytest.mark.parametrize("name, value", [
    ("mileage", -1), ("mileage", 1_000_000), ("mileage", float("nan")), ("mileage", "many"),
    ("engine", 0), ("engine", 3), ("engine", 15_000), ("engine", None), ("engine", float("inf")),
    ("year", 1800), ("year", 2024), ("year", 2015.5),
    ("fuel", "Water"), ("transmission", "Magic"), ("body", "Spaceship"), ("assembly", "Moon"),
    ("make", "Toyotaa"), ("model", "Civic"), ("make", "  "), ("asking_price", -5), ("colour", "White"),
])
def test_invalid_input_never_reaches_the_model(name, value):
    class ModelMustNotRun:
        named_steps = None

        def predict(self, rows):
            pytest.fail("predict() was called with an invalid input")

    known = {"make": ["Toyota"], "make_model": ["Toyota Corolla"], "body": ["Sedan"], "city": ["Karachi"], "registered": ["Sindh"], "rare_models": []}
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(predict, "get_known_names", lambda pipe: known)
        with pytest.raises(ValueError):
            predict.predict_car(car(**{name: value}), ModelMustNotRun())


@pytest.mark.parametrize("name", ["make", "model", "mileage", "transmission", "city", "registered"])
def test_required_values_cannot_be_left_out(pipe, name):
    values = car()
    del values[name]
    with pytest.raises(ValueError, match=name):
        predict.predict_car(values, pipe)


def test_missing_year_matches_training_and_gives_a_warning(pipe):
    ad = add_features(pd.DataFrame([make_ad(year=np.nan)]))
    result = predict.predict_car(car(year=None), pipe)
    assert result["estimated_price"] == round(pipe.predict(ad[FEATURES])[0])
    assert "year is missing" in " ".join(result["warnings"])


@pytest.mark.parametrize("year", [1985, 2023])
def test_year_outside_the_training_years_is_treated_as_missing(pipe, year):
    result = predict.predict_car(car(year=year), pipe)
    assert result["estimated_price"] == predict.predict_car(car(year=None), pipe)["estimated_price"]
    assert "treated as a missing year" in " ".join(result["warnings"])


def test_electric_car_needs_no_engine_and_gives_a_warning(pipe):
    electric = {"make": "Audi", "model": "e-tron", "fuel": "Electric"}
    assert "electric" in warnings_for(pipe, engine=None, **electric)
    without = predict.predict_car(car(engine=None, **electric), pipe)
    with_engine = predict.predict_car(car(engine=2000, **electric), pipe)
    assert without["estimated_price"] == with_engine["estimated_price"]


def test_one_crore_warning_uses_the_estimate_and_the_asking_price(pipe):
    assert "1 crore" not in warnings_for(pipe)
    assert "1 crore" in warnings_for(pipe, model="Land Cruiser")
    assert "1 crore" in warnings_for(pipe, asking_price=10_000_000)


def test_rare_model_gives_a_warning(pipe):
    known = predict.get_known_names(pipe)
    assert known["rare_models"] == []
    _, _, warnings = predict.check_car(car(), {**known, "rare_models": ["Toyota Corolla"]})
    assert "fewer than 20 ads" in " ".join(warnings)


def test_missing_optional_values_are_accepted(pipe):
    values = car()
    for name in ("fuel", "body", "assembly"):
        del values[name]
    result = predict.predict_car(values, pipe)
    assert result["estimated_price"] > 0
    assert "fuel type is missing" in " ".join(result["warnings"])


@pytest.mark.parametrize("name", ["body", "fuel"])
def test_blank_value_gives_the_same_estimate_alone_and_in_a_table(pipe, name):
    blank = car(**{name: None})
    ad = add_features(pd.DataFrame([make_ad(**{name: np.nan})]))
    alone = predict.predict_car(blank, pipe)["estimated_price"]
    table = predict.predict_table(pd.DataFrame([blank, car()]), pipe)
    assert alone == round(pipe.predict(ad[FEATURES])[0])
    assert alone == table.loc[0, "estimated_price"]


def test_unusual_values_give_warnings(pipe):
    assert "placeholder" in warnings_for(pipe, mileage=123_456)
    assert "placeholder" in warnings_for(pipe, mileage=5)
    assert "very high" in warnings_for(pipe, year=2022, mileage=400_000)
    assert "rare place" in warnings_for(pipe, city="Atlantis")
    assert "does not separate Mercedes" in warnings_for(pipe, make="Mercedes", model="C Class")


def test_letter_case_and_full_names_are_accepted(pipe):
    normal = predict.predict_car(car(), pipe)
    messy = predict.predict_car(car(make=" toyota", model="COROLLA Altis", fuel="petrol", city="karachi"), pipe)
    assert messy == normal


def test_exact_spelling_is_used_before_ignoring_letter_case():
    assert predict.find_name("Cj", ["CJ", "Cj"]) == "Cj"
    assert predict.find_name("cj", ["CJ", "Cj"]) == "CJ"


def test_asking_price_difference(pipe):
    estimate = predict.predict_car(car(), pipe)["estimated_price"]
    result = predict.predict_car(car(asking_price=estimate * 1.1), pipe)
    assert result["difference"] == pytest.approx(estimate * 0.1, abs=2)
    assert result["difference_%"] == pytest.approx(10, abs=0.1)


def test_table_keeps_order_and_rejects_only_the_bad_row(pipe):
    table = pd.DataFrame([car(), car(mileage=-5), car(year=np.nan)], index=[7, 8, 9])
    result = predict.predict_table(table, pipe)
    assert result["status"].tolist() == ["ok", "rejected", "ok"]
    assert result.index.tolist() == [7, 8, 9]
    assert "mileage" in result.loc[8, "details"]
    assert pd.isna(result.loc[8, "estimated_price"])
    assert result.loc[7, "estimated_price"] == predict.predict_car(car(), pipe)["estimated_price"]


def test_table_accepts_model_names_that_look_like_numbers(pipe):
    table = pd.DataFrame([car(make="Peugeot", model=2008)])
    assert predict.predict_table(table, pipe)["status"].tolist() == ["ok"]


def test_table_with_a_missing_column_or_no_rows(pipe):
    with pytest.raises(ValueError, match="mileage"):
        predict.predict_table(pd.DataFrame([car()]).drop(columns="mileage"), pipe)
    assert predict.predict_table(pd.DataFrame([car()]).iloc[:0], pipe).empty


def test_load_model(pipe, tmp_path):
    with pytest.raises(FileNotFoundError, match="train.py"):
        predict.load_model(tmp_path / "missing.joblib")
    joblib.dump(pipe, tmp_path / "model.joblib")
    loaded = predict.load_model(tmp_path / "model.joblib")
    assert predict.predict_car(car(), loaded) == predict.predict_car(car(), pipe)
