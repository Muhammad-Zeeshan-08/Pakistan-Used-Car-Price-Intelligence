"""
Milestone 5: CarValue Pakistan, the Streamlit app.

Run from the project folder (after python train.py):
    streamlit run app.py

This file only shows things on the screen. The checks and the estimates come from
predict.py, so the app and the command line always give the same answer.
"""

import io

import altair as alt
import pandas as pd
import streamlit as st

from pipeline import DATA_YEAR, TARGET_COL, clean_listings, load_raw
from predict import (
    FIRST_KNOWN_YEAR, LAST_KNOWN_YEAR, OLDEST_YEAR, REQUIRED_COLUMNS, CarInput,
    explain_error, get_known_names, load_model, predict_car, predict_table,
)

LAKH = 100_000
CRORE = 10_000_000
MAX_ROWS = 5_000          # keeps a batch quick on a laptop
MIN_ADS_FOR_MEDIAN = 5    # a median of fewer ads can be misleading
NOT_SURE = "Not sure"
RESULT_COLUMNS = ["status", "estimated_price", "estimated_price_text", "difference", "difference_%", "warnings", "rejection_reason"]

# The dataset kept only the first word of these names. Show people the full name.
FULL_MAKES = {"Land": "Land Rover", "Range": "Range Rover"}
FULL_MODELS = {("Toyota", "Land"): "Land Cruiser", ("Suzuki", "Wagon"): "Wagon R"}

TEMPLATE = pd.DataFrame([
    {"make": "Toyota", "model": "Corolla", "year": 2018, "engine": 1300, "mileage": 70000, "transmission": "Manual",
     "fuel": "Petrol", "body": "Sedan", "assembly": "Local", "city": "Lahore", "registered": "Lahore", "asking_price": 3900000},
    {"make": "Suzuki", "model": "Alto", "year": 2021, "engine": 660, "mileage": 25000, "transmission": "Automatic",
     "fuel": "Petrol", "body": "Hatchback", "assembly": "Local", "city": "Karachi", "registered": "Sindh", "asking_price": 2600000},
    {"make": "Honda", "model": "Civic", "year": None, "engine": 1800, "mileage": 90000, "transmission": "Automatic",
     "fuel": "Petrol", "body": "Sedan", "assembly": "Local", "city": "Islamabad", "registered": "Islamabad", "asking_price": None},
])
TEMPLATE["year"] = TEMPLATE["year"].astype("Int64")
TEMPLATE["asking_price"] = TEMPLATE["asking_price"].astype("Int64")


# ---------- Helper functions (tested in tests/test_app.py) ----------

def format_pkr(amount: float) -> str:
    """Write an amount the way people say it: PKR 39.96 lakh or PKR 1.25 crore."""
    if abs(amount) >= CRORE:
        return f"PKR {amount / CRORE:,.2f} crore"
    if round(abs(amount) / LAKH, 2) >= 100:  # 99.999 lakh would be shown as "100.00 lakh"
        return f"PKR {amount / CRORE:,.2f} crore"
    if abs(amount) >= LAKH:
        return f"PKR {amount / LAKH:,.2f} lakh"
    return f"PKR {amount:,.0f}"


def read_csv(data: bytes) -> pd.DataFrame:
    """Read an uploaded CSV. Excel on Windows may save it in the older cp1252 encoding."""
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("cp1252", errors="replace")
    try:
        # convert_dtypes keeps whole numbers whole, so 2018 does not become 2018.0
        table = pd.read_csv(io.StringIO(text)).convert_dtypes()
    except (pd.errors.EmptyDataError, pd.errors.ParserError):
        raise ValueError("This file could not be read as a CSV. Please use the template.") from None
    if table.empty:
        raise ValueError("This CSV has no cars in it.")
    if len(table) > MAX_ROWS:
        raise ValueError(f"This CSV has {len(table):,} rows. The limit is {MAX_ROWS:,}, so please split it.")
    return table


def run_batch(table: pd.DataFrame, pipe) -> pd.DataFrame:
    """Estimate every car and add the results next to the original columns."""
    names = [str(col).strip().lower().replace(" ", "_") for col in table.columns]
    if len(set(names)) < len(names):
        raise ValueError("Two columns have the same name. Please rename one of them.")

    checked = predict_table(table.set_axis(names, axis=1), pipe)
    accepted = checked["status"] == "ok"
    checked["warnings"] = checked["details"].where(accepted, "")
    checked["rejection_reason"] = checked["details"].where(~accepted, "")
    checked["estimated_price_text"] = [format_pkr(p) if pd.notna(p) else "" for p in checked["estimated_price"]]
    checked["estimated_price"] = checked["estimated_price"].astype("Int64")
    checked["difference"] = checked["difference"].astype("Int64")
    # An uploaded column with the same name as a result is kept as name_original
    original = table.rename(columns={col: f"{col}_original" for col in RESULT_COLUMNS})
    return pd.concat([original, checked[RESULT_COLUMNS]], axis=1)


def to_csv(table: pd.DataFrame) -> bytes:
    """utf-8-sig lets Excel on Windows open the file correctly."""
    return table.to_csv(index=False).encode("utf-8-sig")


# ---------- Cached loading: runs once, not after every click ----------

@st.cache_resource(show_spinner="Loading the model...")
def get_model():
    return load_model()


@st.cache_data(show_spinner="Loading the ads...")
def get_market() -> pd.DataFrame:
    clean, _ = clean_listings(load_raw())
    return clean[["make", "model", "year", TARGET_COL]]


@st.cache_data(show_spinner="Checking the cars...", max_entries=3)
def get_batch(data: bytes, _pipe) -> pd.DataFrame:
    return run_batch(read_csv(data), _pipe)


# ---------- Parts of the page ----------

def choose_car(known: dict, key: str) -> tuple[str, str]:
    """Show the make and model lists. The models change with the chosen make."""
    left, right = st.columns(2)
    makes = known["make"]
    make = left.selectbox(
        "Make", makes, index=makes.index("Toyota") if "Toyota" in makes else 0,
        format_func=lambda name: FULL_MAKES.get(name, name), key=f"{key}_make",
    )
    models = [name.removeprefix(make + " ") for name in known["make_model"] if name.startswith(make + " ")]
    model = right.selectbox(
        "Model", models, index=models.index("Corolla") if "Corolla" in models else 0,
        format_func=lambda name: FULL_MODELS.get((make, name), name), key=f"{key}_model",
        help="Only cars in the training data are listed. The model cannot estimate others.",
    )
    return make, model


def show_result(result: dict) -> None:
    """Show the estimate, the asking price comparison and every warning."""
    price = result["estimated_price"]
    with st.container(border=True):
        left, right = st.columns(2)
        left.metric("Estimated asking price (2023)", format_pkr(price))
        left.caption(f"PKR {price:,}")
        if result["asking_price"] is not None:
            difference = result["difference"]
            side = "above" if difference >= 0 else "below"
            right.metric("Asking price compared with the estimate", f"{abs(result['difference_%'])}% {side}")
            right.caption(f"The asking price is {format_pkr(abs(difference))} {side} the estimate.")
    for warning in result["warnings"]:
        st.warning(warning)
    st.info(result["note"])


def single_car_tab(pipe, known: dict) -> None:
    st.subheader("Estimate one car")
    make, model = choose_car(known, "single")

    left, middle, right = st.columns(3)
    fuel = left.selectbox("Fuel", ["Petrol", "Diesel", "Hybrid", "Electric", NOT_SURE])
    engine = middle.number_input(
        "Engine (cc)", min_value=0, value=1300, step=100, disabled=fuel == "Electric",
        help="For example 660, 1000, 1300 or 1800. Not needed for an electric car.",
    )
    transmission = right.selectbox("Transmission", ["Manual", "Automatic"])

    left, middle, right = st.columns(3)
    year = left.number_input(
        "Manufacturing year", min_value=OLDEST_YEAR, max_value=DATA_YEAR, value=2018,
        disabled=st.session_state.get("year_unknown", False), help=f"Most reliable from {FIRST_KNOWN_YEAR} to {LAST_KNOWN_YEAR}.",
    )
    year_unknown = left.checkbox(
        "I don't know the year", key="year_unknown", help="You still get an estimate, but it is less reliable.",
    )
    mileage = middle.number_input("Mileage (km)", min_value=0, value=70_000, step=5_000, help="The reading on the meter.")
    asking_price = right.number_input(
        "Asking price in PKR (optional)", min_value=0, value=None, step=50_000, placeholder="For example 3900000",
        help="Add it to compare the seller's price with the estimate.",
    )

    left, right = st.columns(2)
    cities, places = known["city"], known["registered"]
    city = left.selectbox("City of the ad", cities, index=cities.index("Lahore") if "Lahore" in cities else 0)
    registered = right.selectbox(
        "Registered in", places, index=places.index("Lahore") if "Lahore" in places else 0,
        help="The city or province on the registration. Choose Un-Registered for a new car.",
    )
    left, right = st.columns(2)
    body = left.selectbox("Body type", [NOT_SURE] + known["body"])
    assembly = right.radio("Assembly", ["Local", "Imported"], horizontal=True, help="Was the car built in Pakistan or imported?")

    # There is no form, so changing any input hides the old estimate.
    if st.button("Estimate price", type="primary"):
        car = {
            "make": make, "model": model, "year": None if year_unknown else year,
            "engine": None if fuel == "Electric" else engine, "mileage": mileage, "transmission": transmission,
            "fuel": None if fuel == NOT_SURE else fuel, "body": None if body == NOT_SURE else body,
            "assembly": assembly, "city": city, "registered": registered, "asking_price": asking_price,
        }
        try:
            show_result(predict_car(car, pipe))
        except ValueError as error:
            st.error(f"Please correct this first. {explain_error(error)}")


def batch_tab(pipe) -> None:
    st.subheader("Estimate many cars from a CSV")
    optional = [name for name in CarInput.model_fields if name not in REQUIRED_COLUMNS]
    st.markdown(
        f"**Required columns:** {', '.join(REQUIRED_COLUMNS)}  \n"
        f"**Optional columns:** {', '.join(optional)}. `engine` can only be blank for an electric car, "
        "and a blank `assembly` means Local.  \n"
        f"Other columns are kept but not used. A bad row gets a reason and does not stop the others. "
        f"The limit is {MAX_ROWS:,} cars."
    )
    st.download_button("Download the template", to_csv(TEMPLATE), "carvalue_template.csv", "text/csv")

    upload = st.file_uploader("Upload your CSV", type="csv")
    if upload is None:
        return
    try:
        results = get_batch(upload.getvalue(), pipe)
    except ValueError as error:
        st.error(str(error))
        return

    accepted = results["status"] == "ok"
    left, middle, right = st.columns(3)
    left.metric("Cars in the file", f"{len(results):,}")
    middle.metric("Estimated", f"{accepted.sum():,}")
    right.metric("Rejected", f"{(~accepted).sum():,}")
    if not accepted.all():
        st.markdown("**Rejected rows**")
        rejected = results.loc[~accepted, ["rejection_reason"]]
        rejected.insert(0, "row in file", rejected.index + 2)  # row 1 of the file is the header
        st.dataframe(rejected, hide_index=True)
    st.markdown("**All results**")
    car_columns = [col for col in results.columns if str(col).strip().lower() in ("make", "model", "year")]
    st.dataframe(results[car_columns + ["status", "estimated_price_text", "difference_%", "warnings"]], hide_index=True)
    st.caption("The download has every original column as well.")
    st.download_button("Download the results", to_csv(results), "carvalue_results.csv", "text/csv", type="primary")
    st.caption("These are estimates of 2023 asking prices, not guaranteed market prices.")


def market_tab(known: dict) -> None:
    st.subheader("Asking prices in the 2023 ads")
    st.write("These are real ads from the dataset, not estimates from the model.")
    make, model = choose_car(known, "market")
    market = get_market()
    ads = market[(market["make"] == make) & (market["model"] == model)]
    name = f"{FULL_MAKES.get(make, make)} {FULL_MODELS.get((make, model), model)}"

    left, right = st.columns(2)
    left.metric("Ads", f"{len(ads):,}")
    right.metric("Median asking price", format_pkr(ads[TARGET_COL].median()))
    low, high = ads[TARGET_COL].quantile([0.25, 0.75])
    st.write(f"Half of these ads ask between {format_pkr(low)} and {format_pkr(high)}.")

    by_year = ads.dropna(subset=["year"]).groupby("year")[TARGET_COL].agg(["median", "size"]).reset_index()
    by_year = by_year[by_year["size"] >= MIN_ADS_FOR_MEDIAN]
    if len(by_year) < 2:
        st.info("There are not enough ads of this car to show prices by year.")
        return
    by_year["lakh"] = by_year["median"] / LAKH
    chart = alt.Chart(by_year, title=f"{name}: median asking price by model year").mark_line(
        color="#0b6e4f", strokeWidth=2, point=alt.OverlayMarkDef(color="#0b6e4f", size=60)
    ).encode(
        x=alt.X("year:Q", title="Model year", axis=alt.Axis(format="d", tickMinStep=1, grid=False)).scale(zero=False),
        y=alt.Y("lakh:Q", title="Median price (lakh PKR)").scale(zero=True),
        tooltip=[
            alt.Tooltip("year:Q", title="Year", format="d"),
            alt.Tooltip("lakh:Q", title="Median (lakh PKR)", format=",.2f"),
            alt.Tooltip("size:Q", title="Ads", format=","),
        ],
    )
    st.altair_chart(chart)
    st.caption(f"Years with fewer than {MIN_ADS_FOR_MEDIAN} ads, and ads without a year, are not in the chart.")


def guide_tab() -> None:
    st.subheader("How to use it")
    st.markdown(
        "1. Open **One car**, fill in the details and press **Estimate price**.\n"
        "2. Add the asking price to see how far it is from the estimate.\n"
        "3. Read the warnings. They tell you when an estimate is weak.\n"
        "4. For many cars, open **Many cars (CSV)** and start with the template."
    )
    st.subheader("How the estimate is made")
    st.markdown(
        "A Random Forest learned from 46,185 PakWheels ads. It looks at the make, model, age, mileage, engine, "
        "fuel, transmission, body, assembly, registration and city. Your inputs are checked first, and an "
        "impossible value never reaches the model."
    )
    st.subheader("What it cannot do")
    st.markdown(
        "- **The prices are from 2023.** The market has changed since then, and the model does not know it.\n"
        "- **They are asking prices, not sale prices.** Buyers often negotiate, so the final price can be different.\n"
        "- **Condition is not included.** Accidents, repaint, service history and trim level are not in the data.\n"
        "- **Some cars are weak spots:** electric cars, rare models, cars above PKR 1 crore, and cars without a year.\n"
        "- **It is one opinion.** Do not use it alone for a loan, insurance or a legal valuation."
    )
    st.subheader("Data")
    st.markdown(
        "[Pakistan Used Car Prices 2023](https://www.kaggle.com/datasets/talhabarkaatahmad/pakistan-used-car-prices-2023) "
        "by Talha Barkaat Ahmad, [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). "
        "The app does not save the cars you enter or upload."
    )


def main() -> None:
    st.set_page_config(page_title="CarValue Pakistan", page_icon="🚗", layout="centered")
    st.title("CarValue Pakistan")
    st.write(
        "Is that used car fairly priced? Enter its details to get an estimate based on "
        "PakWheels ads, and compare it with the seller's price."
    )
    st.caption("Based on 2023 asking prices, not actual sale prices. Use it as a starting point, not a final answer.")

    try:
        pipe = get_model()
    except FileNotFoundError:
        st.error("The trained model was not found. Run `python train.py` in the project folder, then reload this page.")
        st.stop()
    known = get_known_names(pipe)

    one, many, market, guide = st.tabs(["One car", "Many cars (CSV)", "Market prices", "Guide and limits"])
    with one:
        single_car_tab(pipe, known)
    with many:
        batch_tab(pipe)
    with market:
        market_tab(known)
    with guide:
        guide_tab()


if __name__ == "__main__":
    main()
