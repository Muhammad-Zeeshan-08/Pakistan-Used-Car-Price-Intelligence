"""
Milestone 1: inspect the raw PakWheels data before building any model.

Run from the project folder:
    python eda.py

Prints the checks to the terminal and saves three charts in reports/figures/.
This script only looks at the data. It does not clean or change the CSV.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save charts as PNG files without opening a window
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA_PATH = ROOT / "data" / "raw" / "pakwheels_used_car_data_v02.csv"
FIGURE_DIR = ROOT / "reports" / "figures"

ID_COL = "addref"
TARGET_COL = "price"
LAKH = 100_000
BLUE = "#2a78d6"


def show_overview(df: pd.DataFrame) -> None:
    """Print the size, column types, missing values and unique counts."""
    print("=== 1. Overview ===")
    print(f"Rows: {len(df):,} | Columns: {df.shape[1]}")
    summary = pd.DataFrame({
        "dtype": df.dtypes.astype(str),
        "missing": df.isna().sum(),
        "missing_%": (df.isna().mean() * 100).round(2),
        "unique": df.nunique(),
    })
    print(summary.to_string())


def show_duplicates(df: pd.DataFrame) -> None:
    """Count repeated ads. addref is always unique, so it has to be ignored."""
    print("\n=== 2. Duplicates ===")
    car_cols = [col for col in df.columns if col != ID_COL]
    car_cols_no_price = [col for col in car_cols if col != TARGET_COL]
    print(f"Exact duplicate rows:                 {df.duplicated().sum():,}")
    print(f"Same car and price, different addref: {df.duplicated(car_cols).sum():,}")
    print(f"Same car, price can be different:     {df.duplicated(car_cols_no_price).sum():,}")


def show_target(df: pd.DataFrame) -> None:
    """Describe the price and measure how much log1p reduces the skew."""
    print("\n=== 3. Target: price (PKR) ===")
    price = df[TARGET_COL].dropna()
    print(price.quantile([0, 0.01, 0.25, 0.5, 0.75, 0.99, 1]).map("{:,.0f}".format).to_string())
    print(f"Mean: {price.mean():,.0f}")
    print(f"Skew of price:        {price.skew():.2f}")
    print(f"Skew of log1p(price): {np.log1p(price).skew():.2f}")

    print("\nFive most expensive ads:")
    cols = ["make", "model", "year", "engine", "mileage", "price"]
    print(df.nlargest(5, TARGET_COL)[cols].to_string(index=False))


def show_suspicious_values(df: pd.DataFrame) -> None:
    """Count values that are possible to type in an ad but hard to believe."""
    print("\n=== 4. Suspicious values ===")
    checks = {
        "engine below 600 cc": df["engine"] < 600,
        "engine above 7000 cc": df["engine"] > 7000,
        "mileage of exactly 1 km": df["mileage"] == 1,
        "mileage above 500,000 km": df["mileage"] > 500_000,
        "made before 2015 but under 1,000 km": (df["year"] < 2015) & (df["mileage"] < 1000),
    }
    for name, mask in checks.items():
        print(f"{name:<38}{mask.sum():>6,}")


def show_missing_year(df: pd.DataFrame) -> None:
    """Check if the missing years are random by grouping those ads on mileage."""
    print("\n=== 5. Ads with a missing year ===")
    print(f"Known years run from {df['year'].min():.0f} to {df['year'].max():.0f}")
    no_year = df[df["year"].isna()]
    groups = pd.cut(
        no_year["mileage"],
        bins=[0, 5_000, 50_000, np.inf],
        labels=["up to 5,000 km", "5,001 to 50,000 km", "above 50,000 km"],
    )
    table = no_year.groupby(groups, observed=True)[TARGET_COL].agg(["count", "median"])
    print(table.to_string())
    print("Most common models:")
    print((no_year["make"] + " " + no_year["model"]).value_counts().head(8).to_string())


def show_categories(df: pd.DataFrame) -> None:
    """Show how many categories each text column has and how many are rare."""
    print("\n=== 6. Text columns ===")
    for col in ["city", "registered", "make", "model", "body", "color", "fuel", "transmission", "assembly"]:
        counts = df[col].value_counts()
        print(f"{col:<13}{len(counts):>4} values, {(counts < 10).sum():>3} seen under 10 times, top: {list(counts.index[:3])}")


def style_axis(ax) -> None:
    """Keep the charts simple: light grid behind the bars, no top/right border."""
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5", linewidth=0.8)
    ax.set_axisbelow(True)


def save_charts(df: pd.DataFrame) -> None:
    """Save the price, price by year and missing year charts."""
    FIGURE_DIR.mkdir(parents=True, exist_ok=True)
    price = df[TARGET_COL].dropna()

    # Chart 1: the target before and after log1p
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    limit = price.quantile(0.99)
    axes[0].hist(price[price <= limit] / LAKH, bins=50, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[0].set(title="Price (top 1% not shown)", xlabel="Price (lakh PKR)", ylabel="Number of ads")
    axes[1].hist(np.log1p(price), bins=50, color=BLUE, edgecolor="white", linewidth=0.5)
    axes[1].set(title="log1p(price), all ads", xlabel="log1p(price in PKR)", ylabel="Number of ads")
    for ax in axes:
        style_axis(ax)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "price_distribution.png", dpi=150)
    plt.close(fig)

    # Chart 2: median price for each model year
    by_year = df.groupby("year")[TARGET_COL].median() / LAKH
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot(by_year.index, by_year.values, color=BLUE, linewidth=2)
    ax.set(title="Median asking price by model year", xlabel="Model year", ylabel="Median price (lakh PKR)")
    ax.set_ylim(bottom=0)
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "price_by_year.png", dpi=150)
    plt.close(fig)

    # Chart 3: ads with a missing year form two separate price groups
    no_year_price = df.loc[df["year"].isna(), TARGET_COL].dropna()
    fig, ax = plt.subplots(figsize=(9, 4))
    ax.hist(no_year_price / LAKH, bins=np.geomspace(1, 1600, 45), color=BLUE, edgecolor="white", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_xticks([1, 3, 10, 30, 100, 300, 1000], ["1", "3", "10", "30", "100", "300", "1000"])
    ax.minorticks_off()
    ax.set(title="Prices of ads with no year: cheap old cars mixed with costly new ones", xlabel="Price (lakh PKR, log scale)", ylabel="Number of ads")
    style_axis(ax)
    fig.tight_layout()
    fig.savefig(FIGURE_DIR / "missing_year_prices.png", dpi=150)
    plt.close(fig)

    print(f"\nSaved 3 charts in {FIGURE_DIR.relative_to(ROOT)}")


def main() -> None:
    df = pd.read_csv(DATA_PATH)
    show_overview(df)
    show_duplicates(df)
    show_target(df)
    show_suspicious_values(df)
    show_missing_year(df)
    show_categories(df)
    save_charts(df)


if __name__ == "__main__":
    main()
