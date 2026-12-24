"""
Milestone 4: load the saved model, check the inputs and estimate prices.

Run from the project folder (after python train.py):
    python predict.py --make Toyota --model Corolla --year 2018 --engine 1300 \
        --mileage 70000 --transmission Manual --fuel Petrol --city Lahore \
        --registered Lahore --asking-price 3900000

Steps for every car:
    CarInput checks the values -> match_names checks the names -> add_features -> predict
A car that fails a check never reaches the model.
"""

import argparse
from pathlib import Path
from typing import Literal

import joblib
import numpy as np
import pandas as pd
from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

from pipeline import (
    CATEGORICAL_FEATURES, DATA_YEAR, FEATURES, LAST_YEAR_FOR_MILEAGE_CHECK, MAX_ENGINE_CC, MAX_PRICE,
    MILEAGE_FORM_LIMIT, MILEAGE_PLACEHOLDER, MIN_ENGINE_CC, MIN_PRICE, MIN_USED_MILEAGE, add_features,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "carvalue_v1.joblib"

ONE_CRORE = 10_000_000
OLDEST_YEAR = 1950            # anything older is treated as a typing mistake
FIRST_KNOWN_YEAR = 1990       # the training ads have no year outside 1990 to 2022
LAST_KNOWN_YEAR = 2022
UNUSUAL_KM_PER_YEAR = 100_000

# The dataset stores one general name for every model of these makes.
SHARED_MODEL_NAMES = {"Mercedes": "Benz", "Tesla": "Model", "Land": "Rover", "Range": "Rover"}

NOTE = (
    "This is an estimate of a 2023 asking price, not a guaranteed market price. "
    "The final sale price can be different."
)


class CarInput(BaseModel):
    """The values one car must have. Pydantic raises an error if a rule is broken."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    make: str = Field(min_length=1)
    model: str = Field(min_length=1)
    year: int | None = Field(default=None, ge=OLDEST_YEAR, le=DATA_YEAR)
    engine: float | None = Field(default=None, ge=MIN_ENGINE_CC, le=MAX_ENGINE_CC)
    mileage: float = Field(ge=0, lt=MILEAGE_FORM_LIMIT)
    transmission: Literal["Automatic", "Manual"]
    fuel: Literal["Petrol", "Diesel", "Hybrid", "Electric"] | None = None
    body: str | None = None
    assembly: Literal["Local", "Imported"] = "Local"
    city: str = Field(min_length=1)
    registered: str = Field(min_length=1)
    asking_price: float | None = Field(default=None, ge=MIN_PRICE, le=MAX_PRICE)

    @field_validator("transmission", "fuel", "assembly", mode="before")
    @classmethod
    def ignore_letter_case(cls, value):
        """Accept "petrol" and " PETROL " as "Petrol"."""
        return value.strip().capitalize() if isinstance(value, str) else value

    @model_validator(mode="after")
    def engine_needed_unless_electric(self):
        if self.fuel != "Electric" and self.engine is None:
            raise ValueError("engine (cc) is required unless fuel is Electric")
        return self


REQUIRED_COLUMNS = [name for name, field in CarInput.model_fields.items() if field.is_required()]


def load_model(path: Path = MODEL_PATH):
    """Load the trained pipeline. Only load a file you created, joblib files can run code."""
    if not path.exists():
        raise FileNotFoundError(f"{path.name} was not found. Run `python train.py` first.")
    return joblib.load(path)


def get_known_names(pipe) -> dict:
    """Read the category names the saved encoder learned from the training rows."""
    encoder = pipe.named_steps["prep"].named_transformers_["cat"].named_steps["encode"]
    known = {
        col: [name for name in names if name != "Unknown"]
        for col, names in zip(CATEGORICAL_FEATURES, encoder.categories_)
    }
    # The encoder puts models with fewer than 20 training ads into one shared column
    rare = encoder.infrequent_categories_[CATEGORICAL_FEATURES.index("make_model")]
    known["rare_models"] = [] if rare is None else list(rare)
    return known


def find_name(value: str, names: list) -> str | None:
    """Find a name without caring about capital letters. Try the full text, then its first word.

    The dataset kept only the first word of most names, so "Land Cruiser" is "Land".
    """
    if value in names:  # an exact match comes first, the data has both "Jeep CJ" and "Jeep Cj"
        return value
    for text in (value, value.split()[0]):
        for name in names:
            if name.casefold() == text.casefold():
                return name
    return None


def match_names(car: CarInput, known: dict) -> tuple[dict, list]:
    """Change the names to the spelling used in training. Return the row and any warnings."""
    row, warnings = car.model_dump(exclude={"asking_price"}), []

    make = find_name(car.make, known["make"])
    if make is None:
        raise ValueError(f"make: '{car.make}' is not in the training data")
    row["make"] = make

    if make in SHARED_MODEL_NAMES:
        row["model"] = SHARED_MODEL_NAMES[make]
        warnings.append(f"The dataset does not separate {car.make} models, so all of them get similar estimates.")
    else:
        models = [name.removeprefix(make + " ") for name in known["make_model"] if name.startswith(make + " ")]
        row["model"] = find_name(car.model, models)
        if row["model"] is None:
            raise ValueError(f"model: '{car.model}' is not in the training data for {make}")
        if f"{make} {row['model']}" in known["rare_models"]:
            warnings.append("The training data has fewer than 20 ads of this model, so this estimate is less reliable.")

    if car.body is not None:
        row["body"] = find_name(car.body, known["body"])
        if row["body"] is None:
            raise ValueError(f"body: '{car.body}' is not one of {', '.join(known['body'])}")

    for col in ("city", "registered"):
        match = find_name(getattr(car, col), known[col])
        if match is None:
            warnings.append(f"{col} '{getattr(car, col)}' is not in the training data, so it is treated as a rare place.")
        else:
            row[col] = match
    return row, warnings


def prepare_row(row: dict) -> tuple[dict, list]:
    """Treat unusual values the way they were treated in training, and say so."""
    row, warnings = dict(row), []
    year, mileage = row["year"], row["mileage"]

    if year is None:
        warnings.append("The manufacturing year is missing, so this estimate is less reliable.")
    elif not FIRST_KNOWN_YEAR <= year <= LAST_KNOWN_YEAR:
        row["year"] = None  # in the training data such cars have a blank year
        warnings.append(
            f"Training ads only have years {FIRST_KNOWN_YEAR} to {LAST_KNOWN_YEAR}, so {year} is treated as "
            "a missing year and this estimate is less reliable."
        )
    if row["fuel"] == "Electric":
        warnings.append("Very few electric cars were in the training data, so this estimate is not reliable.")
    elif row["fuel"] is None:
        warnings.append("The fuel type is missing.")
    if mileage == MILEAGE_PLACEHOLDER or (
        row["year"] is not None and row["year"] <= LAST_YEAR_FOR_MILEAGE_CHECK and mileage < MIN_USED_MILEAGE
    ):
        warnings.append(f"A mileage of {mileage:,.0f} km looks like a placeholder, so it is treated as missing.")
    elif row["year"] is not None and mileage / max(DATA_YEAR - row["year"], 1) > UNUSUAL_KM_PER_YEAR:
        warnings.append("The mileage is very high for the age of this car. Please check it.")
    return row, warnings


def check_car(raw: dict, known: dict) -> tuple[CarInput, dict, list]:
    """Run every check on one car. Raises ValueError if the car must be rejected."""
    car = CarInput(**raw)
    row, name_warnings = match_names(car, known)
    row, value_warnings = prepare_row(row)
    return car, row, value_warnings + name_warnings


def predict_rows(rows: list, pipe) -> list:
    """Build the same columns as in training and predict. The result is already in PKR."""
    raw = pd.DataFrame(rows).fillna(np.nan)  # the imputer fills NaN but does not recognise None
    raw[["year", "engine", "mileage"]] = raw[["year", "engine", "mileage"]].astype(float)
    return pipe.predict(add_features(raw)[FEATURES]).tolist()


def build_result(car: CarInput, price: float, warnings: list) -> dict:
    """Put the estimate, the comparison with the asking price and the warnings together."""
    warnings = list(warnings)
    if max(price, car.asking_price or 0) >= ONE_CRORE:
        warnings.append("Cars above PKR 1 crore have the largest errors, and the model often estimates them too low.")
    result = {"estimated_price": round(price), "asking_price": car.asking_price}
    if car.asking_price is not None:
        result["difference"] = round(car.asking_price - price)
        result["difference_%"] = round((car.asking_price - price) / price * 100, 1)
    return {**result, "warnings": warnings, "note": NOTE}


def predict_car(raw: dict, pipe) -> dict:
    """Check one car and estimate its price."""
    car, row, warnings = check_car(raw, get_known_names(pipe))
    return build_result(car, predict_rows([row], pipe)[0], warnings)


def explain_error(error: ValueError) -> str:
    """Turn a Pydantic error into one short line."""
    if not isinstance(error, ValidationError):
        return str(error)
    parts = []
    for item in error.errors():
        name = ".".join(str(part) for part in item["loc"])
        message = item["msg"].removeprefix("Value error, ")
        parts.append(f"{name}: {message}" if name else message)
    return "; ".join(parts)


def predict_table(table: pd.DataFrame, pipe) -> pd.DataFrame:
    """Estimate many cars. A bad row gets a reason and does not stop the other rows."""
    missing = [col for col in REQUIRED_COLUMNS if col not in table.columns]
    if missing:
        raise ValueError(f"Missing columns: {', '.join(missing)}")

    known = get_known_names(pipe)
    columns = [col for col in CarInput.model_fields if col in table.columns]
    accepted, results = {}, {}
    for position, values in enumerate(table[columns].to_dict("records")):
        # A blank cell is read as NaN. Leave it out, so CarInput sees a missing value.
        raw = {col: value for col, value in values.items() if not pd.isna(value)}
        # A model such as BMW 7 or Peugeot 2008 can be read from a CSV as a number.
        raw |= {col: str(raw[col]) for col in ("make", "model") if col in raw}
        try:
            accepted[position] = check_car(raw, known)
        except ValueError as error:
            results[position] = {"status": "rejected", "details": explain_error(error)}

    if accepted:
        prices = predict_rows([row for _, row, _ in accepted.values()], pipe)
        for (position, (car, _, warnings)), price in zip(accepted.items(), prices):
            result = build_result(car, price, warnings)
            results[position] = {
                "status": "ok", "estimated_price": result["estimated_price"],
                "difference": result.get("difference"), "difference_%": result.get("difference_%"),
                "details": " ".join(result["warnings"]),
            }

    output = pd.DataFrame(
        [results[position] for position in range(len(table))],
        columns=["status", "estimated_price", "difference", "difference_%", "details"], index=table.index,
    )
    return pd.concat([table.drop(columns=output.columns, errors="ignore"), output], axis=1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Estimate the asking price of one used car")
    for name, field in CarInput.model_fields.items():
        parser.add_argument(f"--{name.replace('_', '-')}", required=field.is_required())
    raw = {name: value for name, value in vars(parser.parse_args()).items() if value is not None}

    try:
        result = predict_car(raw, load_model())
    except (ValueError, FileNotFoundError) as error:
        raise SystemExit(f"No estimate: {explain_error(error)}")

    print(f"Estimated price: PKR {result['estimated_price']:,}")
    if result["asking_price"] is not None:
        side = "above" if result["difference"] >= 0 else "below"
        print(f"Asking price:    PKR {result['asking_price']:,.0f} ({abs(result['difference_%'])}% {side} the estimate)")
    for warning in result["warnings"]:
        print(f"Warning: {warning}")
    print(f"Note: {result['note']}")


if __name__ == "__main__":
    main()
