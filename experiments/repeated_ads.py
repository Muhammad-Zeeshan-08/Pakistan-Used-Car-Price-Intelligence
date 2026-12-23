"""
Are the 1,519 repeated records really the same car advertised twice?

Run from the project folder:
    python experiments/repeated_ads.py

Idea: shuffle the mileage between cars of the same make, model and year. The shuffled
ads cannot be reposts, so any match that is left is a coincidence. If the real data has
many more matches than the shuffled data, the extra matches are likely to be reposts.
"""

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).resolve().parent.parent))
from pipeline import ID_COL, RANDOM_STATE, TARGET_COL, load_raw

ROUNDS = 20


def shuffle_mileage(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    """Return a copy where mileage is mixed inside each make, model and year."""
    car = ["make", "model", "year"]
    in_order = df.sort_values(car)
    mixed = df.assign(random=rng.random(len(df))).sort_values(car + ["random"])
    in_order["mileage"] = mixed["mileage"].to_numpy()
    return in_order


def main() -> None:
    ads = load_raw()
    details = [col for col in ads.columns if col not in (ID_COL, TARGET_COL)]
    rng = np.random.default_rng(RANDOM_STATE)

    parts = {
        "up to 1,000 km": ads[ads["mileage"] <= 1000],
        "above 1,000 km": ads[ads["mileage"] > 1000],
    }
    rows = []
    for name, part in parts.items():
        priced = part.dropna(subset=[TARGET_COL])
        shuffled = [shuffle_mileage(priced, rng) for _ in range(ROUNDS)]
        for rule, cols in (("same details", details), ("same details + price", details + [TARGET_COL])):
            rows.append({
                "mileage": name,
                "rule": rule,
                "real repeats": int(priced.duplicated(cols).sum()),
                "expected by coincidence": round(np.mean([s.duplicated(cols).sum() for s in shuffled])),
            })
    print("Repeated ads with a price")
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
