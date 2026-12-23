"""Tests for app.py. AppTest runs the page without a browser, using a small made-up model."""

import io
import sys
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(ROOT))
import app
import predict
from test_predict import car, pipe  # the same small model is used here


@pytest.fixture
def page(pipe, monkeypatch):
    """Open the app with the small model instead of the real one."""
    monkeypatch.setattr(predict, "load_model", lambda: pipe)
    st.cache_resource.clear()
    st.cache_data.clear()
    return AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()


def find(widgets, label: str):
    return next(widget for widget in widgets if widget.label == label)


def press_estimate(page):
    return find(page.button, "Estimate price").click().run()


# ---------- Helper functions ----------

@pytest.mark.parametrize("amount, text", [
    (95_000, "PKR 95,000"), (3_996_224, "PKR 39.96 lakh"), (9_999_900, "PKR 1.00 crore"),
    (10_000_000, "PKR 1.00 crore"), (32_337_614, "PKR 3.23 crore"),
])
def test_format_pkr(amount, text):
    assert app.format_pkr(amount) == text


def test_batch_keeps_original_columns_and_explains_rejected_rows(pipe):
    table = pd.DataFrame([car(note="first"), car(note="second", mileage=-5), car(note="third", year=None)])
    result = app.run_batch(table, pipe)
    assert result["note"].tolist() == ["first", "second", "third"]
    assert result["status"].tolist() == ["ok", "rejected", "ok"]
    assert result["rejection_reason"].tolist()[0] == "" and "mileage" in result.loc[1, "rejection_reason"]
    assert pd.isna(result.loc[1, "estimated_price"]) and result.loc[1, "warnings"] == ""
    assert "year is missing" in result.loc[2, "warnings"]
    assert result.loc[0, "estimated_price"] == predict.predict_car(car(), pipe)["estimated_price"]


def test_batch_accepts_friendly_headers_and_keeps_a_clashing_column(pipe):
    table = pd.DataFrame([car(asking_price=3_000_000, status="sold")])
    table = table.rename(columns={"make": " Make ", "asking_price": "Asking Price"})
    result = app.run_batch(table, pipe)
    assert result["status_original"].tolist() == ["sold"]
    assert result["status"].tolist() == ["ok"]
    assert pd.notna(result.loc[0, "difference"])


def test_batch_reports_missing_and_repeated_columns(pipe):
    with pytest.raises(ValueError, match="city"):
        app.run_batch(pd.DataFrame([car()]).drop(columns="city"), pipe)
    with pytest.raises(ValueError, match="same name"):
        app.run_batch(pd.DataFrame([car()]).assign(MAKE="Toyota"), pipe)


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_csv_encodings_used_by_excel(encoding):
    table = app.read_csv("make,year,note\nToyota,2018,café\nToyota,,ok\n".encode(encoding))
    assert table["note"].tolist() == ["café", "ok"]
    assert table["year"].tolist()[0] == 2018


@pytest.mark.parametrize("data", [b"", b"make,model\n", b'a,b\n"1,2\n3'])
def test_empty_or_broken_csv_gives_a_clear_error(data):
    with pytest.raises(ValueError, match="CSV"):
        app.read_csv(data)


def test_csv_with_too_many_rows_is_refused(monkeypatch):
    monkeypatch.setattr(app, "MAX_ROWS", 2)
    with pytest.raises(ValueError, match="limit"):
        app.read_csv(b"make\nA\nB\nC\n")


def test_template_rows_pass_the_input_checks():
    table = app.read_csv(app.to_csv(app.TEMPLATE))
    for row in table.to_dict("records"):
        predict.CarInput(**{name: value for name, value in row.items() if pd.notna(value)})


def test_downloaded_results_can_be_read_again(pipe):
    result = app.run_batch(pd.DataFrame([car(), car(engine=3)]), pipe)
    again = pd.read_csv(io.BytesIO(app.to_csv(result)))
    assert again["status"].tolist() == ["ok", "rejected"]


# ---------- The page itself ----------

def test_page_opens_without_errors(page):
    assert not page.exception
    assert page.title[0].value == "CarValue Pakistan"
    assert "not actual sale prices" in " ".join(item.value for item in page.caption)


def test_single_estimate_matches_predict(page, pipe):
    press_estimate(page)
    assert not page.exception
    shown = find(page.metric, "Estimated asking price (2023)").value
    expected = predict.predict_car(car(year=2018, engine=1300, mileage=70_000, body=None), pipe)
    assert shown == app.format_pkr(expected["estimated_price"])


def test_invalid_engine_shows_an_error_and_no_estimate(page):
    find(page.number_input, "Engine (cc)").set_value(3)
    press_estimate(page)
    assert "engine" in page.error[0].value
    assert "Estimated asking price (2023)" not in [metric.label for metric in page.metric]


def test_warnings_from_predict_are_shown(page):
    find(page.checkbox, "I don't know the year").check()
    find(page.selectbox, "Fuel").select("Electric")
    press_estimate(page)
    text = " ".join(item.value for item in page.warning)
    assert "year is missing" in text and "electric" in text


def test_missing_model_file_shows_what_to_do(monkeypatch):
    def not_found():
        raise FileNotFoundError
    monkeypatch.setattr(predict, "load_model", not_found)
    st.cache_resource.clear()
    page = AppTest.from_file(str(ROOT / "app.py"), default_timeout=60).run()
    assert not page.exception
    assert "python train.py" in page.error[0].value


def test_csv_upload_on_the_page(page):
    data = app.to_csv(pd.DataFrame([car(), car(mileage=-5)]))
    page.file_uploader[0].upload("cars.csv", data, "text/csv").run()
    assert not page.exception
    assert find(page.metric, "Estimated").value == "1"
    assert find(page.metric, "Rejected").value == "1"
