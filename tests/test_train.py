"""Tests for train.py. They use small made-up tables, so they run in seconds."""

import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import LinearRegression

sys.path.append(str(Path(__file__).resolve().parent.parent))
import train as training
from pipeline import FEATURES, GROUP_COL, add_features, clean_listings, split_by_car
from test_pipeline import make_ad


@pytest.fixture
def raw_ads() -> pd.DataFrame:
    """300 made-up ads where newer cars cost more."""
    return pd.DataFrame([
        make_ad(addref=i, year=2000.0 + i % 20, mileage=20_000 + i * 500, price=500_000.0 + (i % 20) * 150_000)
        for i in range(300)
    ])


@pytest.fixture
def train_val(raw_ads, monkeypatch):
    monkeypatch.setattr(training, "load_raw", lambda: raw_ads)
    return training.load_train_val()


def test_test_rows_are_never_returned(raw_ads, train_val):
    _, _, test = split_by_car(add_features(clean_listings(raw_ads)[0]))
    returned = set(pd.concat(train_val)["addref"])
    assert len(test) > 0
    assert not returned & set(test["addref"])


def test_score_is_correct_on_a_small_example():
    result = training.score(np.array([100.0, 200.0]), np.array([110.0, 170.0]))
    assert result["MAE"] == pytest.approx(20)
    assert result["RMSE"] == pytest.approx(np.sqrt(500))
    assert result["R2"] == pytest.approx(0.8)
    assert result["median_error_%"] == pytest.approx(12.5)


def test_real_model_beats_the_baseline_on_the_same_rows(train_val):
    models = {training.BASELINE: DummyRegressor(strategy="median"), "LinearRegression": LinearRegression()}
    scoreboard, fitted = training.compare_models(models, *train_val)
    mae = scoreboard.set_index("model")["MAE"]
    assert mae["LinearRegression"] < mae[training.BASELINE]
    assert set(fitted) == set(models)


def test_winner_uses_all_three_metrics_and_never_the_baseline():
    scoreboard = pd.DataFrame({
        "model": [training.BASELINE, "A", "B"],
        "MAE": [1, 10, 11], "RMSE": [1, 30, 20], "R2": [0.99, 0.7, 0.8],
    })
    assert training.choose_winner(scoreboard) == "B"  # A has the best MAE only


def test_grid_search_keeps_matching_ads_in_one_fold(train_val, monkeypatch):
    train, _ = train_val
    train = pd.concat([train, train], ignore_index=True)  # every ad now has a match
    monkeypatch.setattr(training, "PARAM_GRID", {"model__regressor__max_depth": [2, 5]})
    search = training.tune_forest(train, jobs=1, trees=3)
    assert search.best_params_["model__regressor__max_depth"] == 5
    for fit_rows, check_rows in search.cv.split(train, groups=train[GROUP_COL]):
        assert not set(train[GROUP_COL].iloc[fit_rows]) & set(train[GROUP_COL].iloc[check_rows])


def test_segments_count_cars_and_show_the_direction_of_errors(train_val):
    _, val = train_val
    checked = training.add_errors(val, val["price"] * 0.9)
    table = training.errors_by_segment(checked).set_index("group")
    assert table.loc["known", "cars"] == len(val)
    assert table.loc["known", "too_low_%"] == 100
    assert table.loc["known", "median_error_%"] == pytest.approx(10)


def test_saved_pipeline_gives_the_same_predictions(train_val, tmp_path):
    train, val = train_val
    _, fitted = training.compare_models({"LinearRegression": LinearRegression()}, train, val)
    path = tmp_path / "model.joblib"
    joblib.dump(fitted["LinearRegression"], path)
    before = fitted["LinearRegression"].predict(val[FEATURES])
    assert joblib.load(path).predict(val[FEATURES]) == pytest.approx(before)
