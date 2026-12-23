"""
Milestone 3: compare models, tune the Random Forest and save the winner.

Run from the project folder:
    python train.py              # uses 2 CPU cores
    python train.py --jobs 1     # slower, but lighter on the laptop

Every model is trained on the same training rows and scored on the same validation
rows. The test rows are thrown away in load_train_val(), so nothing here can use them.
"""

import argparse
import json
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")  # save charts as PNG files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold

from pipeline import (
    FEATURES, GROUP_COL, RANDOM_STATE, TARGET_COL,
    add_features, build_pipeline, clean_listings, load_raw, split_by_car,
)

ROOT = Path(__file__).resolve().parent
MODEL_PATH = ROOT / "artifacts" / "carvalue_v1.joblib"
RESULTS_DIR = ROOT / "reports" / "results"
FIGURE_DIR = ROOT / "reports" / "figures"

BASELINE = "DummyRegressor"
LAKH = 100_000
CV_FOLDS = 3
SEARCH_TREES = 50   # fewer trees while searching, to save time
FINAL_TREES = 100
PARAM_GRID = {
    "model__regressor__max_depth": [12, 20, None],
    "model__regressor__min_samples_leaf": [1, 2],
}

PRICE_BANDS = {
    "under 10 lakh": (0, 10 * LAKH),
    "10 to 25 lakh": (10 * LAKH, 25 * LAKH),
    "25 to 50 lakh": (25 * LAKH, 50 * LAKH),
    "50 lakh to 1 crore": (50 * LAKH, 100 * LAKH),
    "1 crore and above": (100 * LAKH, np.inf),
}


def load_train_val() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the training and validation rows. The sealed test rows are not returned."""
    clean, _ = clean_listings(load_raw())
    train, val, _ = split_by_car(add_features(clean))
    return train, val


def make_forest(trees: int, jobs: int, **params) -> RandomForestRegressor:
    """Create a forest. Each split looks at 30% of the columns, so the trees differ."""
    return RandomForestRegressor(
        n_estimators=trees, max_features=0.3, n_jobs=jobs, random_state=RANDOM_STATE, **params
    )


def score(actual, predicted) -> dict:
    """Calculate the metrics in PKR. predict() has already undone the log."""
    return {
        "MAE": mean_absolute_error(actual, predicted),
        "RMSE": root_mean_squared_error(actual, predicted),
        "R2": r2_score(actual, predicted),
        "median_error_%": float(np.median(np.abs(predicted - actual) / actual) * 100),
    }


def tune_forest(train: pd.DataFrame, jobs: int, trees: int = SEARCH_TREES) -> GridSearchCV:
    """Try every setting in PARAM_GRID with cross-validation on the training rows only.

    GroupKFold keeps matching ads in the same fold, the same rule as the main split.
    n_jobs=1 here because the forest already uses the CPU cores.
    """
    search = GridSearchCV(
        build_pipeline(make_forest(trees, jobs)),
        PARAM_GRID,
        scoring="neg_mean_absolute_error",
        cv=GroupKFold(n_splits=CV_FOLDS),
        n_jobs=1,
        refit=False,
    )
    return search.fit(train[FEATURES], train[TARGET_COL], groups=train[GROUP_COL])


def compare_models(models: dict, train: pd.DataFrame, val: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Fit every model on the same training rows and score it on the same validation rows."""
    rows, fitted = [], {}
    for name, regressor in models.items():
        start = time.perf_counter()
        pipe = build_pipeline(regressor).fit(train[FEATURES], train[TARGET_COL])
        seconds = time.perf_counter() - start
        scores = score(val[TARGET_COL], pipe.predict(val[FEATURES]))
        train_mae = mean_absolute_error(train[TARGET_COL], pipe.predict(train[FEATURES]))
        rows.append({"model": name, **scores, "train_MAE": train_mae, "fit_seconds": round(seconds, 1)})
        fitted[name] = pipe
    return pd.DataFrame(rows), fitted


def choose_winner(scoreboard: pd.DataFrame) -> str:
    """Rank the real models on MAE, RMSE and R2. The best average rank wins, MAE breaks a tie."""
    real = scoreboard[scoreboard["model"] != BASELINE].copy()
    real["average_rank"] = (
        real["MAE"].rank() + real["RMSE"].rank() + real["R2"].rank(ascending=False)
    ) / 3
    return real.sort_values(["average_rank", "MAE"])["model"].iloc[0]


def add_errors(val: pd.DataFrame, predicted) -> pd.DataFrame:
    """Add the prediction and its error. A positive error means the model guessed too high."""
    out = val.copy()
    out["predicted"] = predicted
    out["error"] = out["predicted"] - out[TARGET_COL]
    out["error_%"] = out["error"] / out[TARGET_COL] * 100
    return out


def errors_by_segment(checked: pd.DataFrame) -> pd.DataFrame:
    """Measure the errors separately for each kind of car."""
    segments = {
        ("year", "known"): checked["year"].notna(),
        ("year", "missing"): checked["year"].isna(),
        ("fuel", "Electric"): checked["fuel"] == "Electric",
        ("assembly", "Local"): checked["assembly"] == "Local",
        ("assembly", "Imported"): checked["assembly"] == "Imported",
    }
    for name, (low, high) in PRICE_BANDS.items():
        segments[("price", name)] = (checked[TARGET_COL] >= low) & (checked[TARGET_COL] < high)

    rows = []
    for (kind, name), mask in segments.items():
        part = checked[mask]
        if part.empty:
            continue
        rows.append({
            "segment": kind, "group": name, "cars": len(part),
            "MAE": part["error"].abs().mean(),
            "median_error_%": part["error_%"].abs().median(),
            "too_low_%": (part["error"] < 0).mean() * 100,
            "average_error": part["error"].mean(),
        })
    return pd.DataFrame(rows)


def save_error_chart(checked: pd.DataFrame) -> None:
    """Plot the predicted price against the asking price."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    limits = [1, 2000]
    ticks = [1, 3, 10, 30, 100, 300, 1000]
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(checked[TARGET_COL] / LAKH, checked["predicted"] / LAKH, s=8, alpha=0.2, color="#2a78d6", linewidths=0)
    ax.plot(limits, limits, color="#444444", linewidth=1.2)
    ax.text(300, 520, "perfect prediction", rotation=45, ha="center", va="center", color="#444444", fontsize=9)
    ax.set(xscale="log", yscale="log", xlim=limits, ylim=limits)
    ax.set_xticks(ticks, [str(t) for t in ticks])
    ax.set_yticks(ticks, [str(t) for t in ticks])
    ax.minorticks_off()
    ax.set(
        title="Validation cars: predicted and asking price",
        xlabel="Asking price (lakh PKR, log scale)", ylabel="Predicted price (lakh PKR, log scale)",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "validation_predictions.png", dpi=150)
    plt.close(fig)


def print_table(title: str, table: pd.DataFrame) -> None:
    """Print a table with whole rupees and short decimals."""
    formats = {col: "{:,.0f}".format for col in ("MAE", "RMSE", "train_MAE", "average_error", "price", "predicted", "error")}
    formats |= {"R2": "{:.3f}".format} | {col: "{:.1f}".format for col in ("median_error_%", "too_low_%", "error_%")}
    print(f"\n=== {title} ===")
    print(table.to_string(index=False, formatters={k: v for k, v in formats.items() if k in table}))


def main() -> None:
    parser = argparse.ArgumentParser(description="Train and compare the car price models")
    parser.add_argument("--jobs", type=int, default=2, help="CPU cores to use (default: 2)")
    jobs = parser.parse_args().jobs
    start = time.perf_counter()

    train, val = load_train_val()
    print(f"Training rows: {len(train):,} | Validation rows: {len(val):,} | Test rows: sealed")

    print(f"\nTuning the Random Forest: 6 settings x {CV_FOLDS} folds. This is the slow part...")
    search = tune_forest(train, jobs)
    grid = pd.DataFrame({
        "max_depth": [str(p["model__regressor__max_depth"]) for p in search.cv_results_["params"]],
        "min_samples_leaf": [p["model__regressor__min_samples_leaf"] for p in search.cv_results_["params"]],
        "cv_MAE": -search.cv_results_["mean_test_score"],
        "cv_MAE_std": search.cv_results_["std_test_score"],
    }).sort_values("cv_MAE").round(0)
    print("\n=== GridSearchCV (training rows only) ===")
    print(grid.to_string(index=False))
    best = {key.split("__")[-1]: value for key, value in search.best_params_.items()}

    models = {
        BASELINE: DummyRegressor(strategy="median"),
        "LinearRegression": LinearRegression(),
        "RandomForest": make_forest(FINAL_TREES, jobs, **best),
    }
    scoreboard, fitted = compare_models(models, train, val)
    winner = choose_winner(scoreboard)
    print_table("Validation scoreboard (PKR)", scoreboard)
    print(f"\nWinner: {winner} {best if winner == 'RandomForest' else ''}")

    checked = add_errors(val, fitted[winner].predict(val[FEATURES]))
    segments = errors_by_segment(checked)
    print_table("Errors by type of car", segments)

    details = ["addref", "make", "model", "year", "engine", "mileage", "fuel", "assembly", "city", "price", "predicted", "error", "error_%"]
    worst = pd.concat([checked.nlargest(10, "error"), checked.nsmallest(10, "error").iloc[::-1]])[details]
    print_table("10 largest over-predictions, then 10 largest under-predictions", worst)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    scoreboard.drop(columns="fit_seconds").round(3).to_csv(RESULTS_DIR / "validation_scores.csv", index=False)
    grid.to_csv(RESULTS_DIR / "grid_search.csv", index=False)
    segments.round(1).to_csv(RESULTS_DIR / "errors_by_segment.csv", index=False)
    worst.round(1).to_csv(RESULTS_DIR / "largest_errors.csv", index=False)
    save_error_chart(checked)

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(fitted[winner], MODEL_PATH, compress=3)
    summary = {
        "winner": winner, "best_params": best, "random_state": RANDOM_STATE,
        "train_rows": len(train), "validation_rows": len(val), "test_set_used": False,
        "scikit_learn": sklearn.__version__, "pandas": pd.__version__, "numpy": np.__version__,
    }
    (RESULTS_DIR / "training_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(f"\nSaved {MODEL_PATH.relative_to(ROOT)} ({MODEL_PATH.stat().st_size / 1e6:.0f} MB)")
    print(f"Total time: {(time.perf_counter() - start) / 60:.1f} minutes")


if __name__ == "__main__":
    main()
