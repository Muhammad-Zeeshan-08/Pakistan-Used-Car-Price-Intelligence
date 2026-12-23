"""
Final evaluation: score the frozen model once on the sealed test set.

Run from the project folder (after python train.py):
    python evaluate.py

The model was already chosen on the validation rows. Nothing is trained or tuned here.
If the model were changed after seeing these results, the test set would no longer
be a fair check.
"""

import pandas as pd

from pipeline import FEATURES, TARGET_COL, add_features, clean_listings, load_raw, split_by_car
from predict import load_model
from train import RESULTS_DIR, add_errors, errors_by_segment, print_table, score

DETAILS = ["addref", "make", "model", "year", "engine", "mileage", "fuel", "assembly", "price", "predicted", "error", "error_%"]


def compare_parts(pipe, parts: dict) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Score the same model on each part. Return the scores, the errors by group and the rows."""
    scores, segments, checked = [], [], {}
    for name, rows in parts.items():
        checked[name] = add_errors(rows, pipe.predict(rows[FEATURES]))
        errors = checked[name]["error_%"].abs()
        scores.append({
            "data": name, "cars": len(rows), **score(rows[TARGET_COL], checked[name]["predicted"]),
            "within_10%": (errors <= 10).mean() * 100, "within_20%": (errors <= 20).mean() * 100,
        })
        segments.append(errors_by_segment(checked[name]).assign(data=name))
    return pd.DataFrame(scores), pd.concat(segments, ignore_index=True), checked


def main() -> None:
    pipe = load_model()
    clean, _ = clean_listings(load_raw())
    _, val, test = split_by_car(add_features(clean))

    scores, segments, checked = compare_parts(pipe, {"validation": val, "test": test})
    print_table("Validation and test (PKR)", scores.round(3))

    side_by_side = segments.pivot(index=["segment", "group"], columns="data", values=["cars", "MAE", "median_error_%"])
    print("\n=== Errors by type of car ===")
    print(side_by_side.round(1).to_string())
    print_table("Test errors by type of car", segments[segments["data"] == "test"].drop(columns="data"))

    errors = checked["test"]
    worst = pd.concat([errors.nlargest(5, "error"), errors.nsmallest(5, "error").iloc[::-1]])[DETAILS]
    print_table("5 largest over-predictions, then 5 largest under-predictions on test", worst)

    scores.round(3).to_csv(RESULTS_DIR / "final_scores.csv", index=False)
    segments.round(1).to_csv(RESULTS_DIR / "final_errors_by_segment.csv", index=False)
    worst.round(1).to_csv(RESULTS_DIR / "final_largest_errors.csv", index=False)
    print(f"\nSaved the results in {RESULTS_DIR.name}/")


if __name__ == "__main__":
    main()
