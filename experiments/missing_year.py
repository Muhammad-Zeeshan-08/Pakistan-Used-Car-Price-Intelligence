"""
Should ads without a year be kept or removed?

Run from the project folder (takes a few minutes):
    python experiments/missing_year.py

Both versions are scored on the same validation rows. The test set is not used.
Three different splits are tried to see if a difference is bigger than luck.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error

sys.path.append(str(Path(__file__).resolve().parent.parent))
from pipeline import (
    FEATURES, RANDOM_STATE, TARGET_COL, add_features, build_pipeline, clean_listings, load_raw, split_by_car,
)

SEEDS = [RANDOM_STATE, 1, 2]


def score(pipe, rows: pd.DataFrame) -> dict:
    """Return the error in PKR and the typical error in percent."""
    actual = rows[TARGET_COL]
    predicted = pipe.predict(rows[FEATURES])
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "R2": r2_score(actual, predicted),
        "median_error_%": np.median(np.abs(predicted - actual) / actual) * 100,
    }


def main() -> None:
    clean, _ = clean_listings(load_raw())
    cars = add_features(clean)
    rows = []
    for seed in SEEDS:
        train, val, _ = split_by_car(cars, random_state=seed)
        val_groups = {"year known": val[val["year"].notna()], "year missing": val[val["year"].isna()]}
        train_sets = {"removed": train[train["year"].notna()], "kept": train}
        models = {
            "LinearRegression": LinearRegression(),
            "RandomForest": RandomForestRegressor(
                n_estimators=50, min_samples_leaf=2, max_features=0.3, n_jobs=-1, random_state=RANDOM_STATE
            ),
        }
        for model_name, model in models.items():
            for choice, train_rows in train_sets.items():
                pipe = build_pipeline(model).fit(train_rows[FEATURES], train_rows[TARGET_COL])
                for group_name, val_rows in val_groups.items():
                    rows.append({
                        "model": model_name, "scored on": group_name, "no-year ads": choice,
                        "seed": seed, **score(pipe, val_rows),
                    })
    results = pd.DataFrame(rows)
    keys = ["model", "scored on", "no-year ads"]
    print("=== Validation MAE (PKR) for each split ===")
    print(results.pivot(index=keys, columns="seed", values="MAE").map("{:,.0f}".format).to_string())
    print("\n=== Average over the splits ===")
    average = results.groupby(keys)[["MAE", "RMSE", "R2", "median_error_%"]].mean()
    print(average.to_string(formatters={
        "MAE": "{:,.0f}".format, "RMSE": "{:,.0f}".format, "R2": "{:.3f}".format, "median_error_%": "{:.1f}".format,
    }))


if __name__ == "__main__":
    main()
