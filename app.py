import html
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_MAE = 705197.29
MODEL_R2 = 0.8138
FAIR_BAND_PCT = 0.10

PRESETS = [
    {
        "label": "Good Deal",
        "make": "Suzuki",
        "model": "Alto 800",
        "yom": 2016,
        "mileage": 120000,
        "gear": "Manual",
        "fuel_type": "Petrol",
        "engine_cc": 800,
        "location": "Ragama",
        "asking_price": 3200000,
    },
    {
        "label": "Fair Price",
        "make": "Toyota",
        "model": "Vitz Safety Edition",
        "yom": 2016,
        "mileage": 180000,
        "gear": "Automatic",
        "fuel_type": "Petrol",
        "engine_cc": 1000,
        "location": "Colombo",
        "asking_price": 7250000,
    },
    {
        "label": "Overpriced",
        "make": "Nissan",
        "model": "Sunny Super Saloon",
        "yom": 2007,
        "mileage": 275000,
        "gear": "Manual",
        "fuel_type": "Petrol",
        "engine_cc": 1300,
        "location": "Anuradapura",
        "asking_price": 8500000,
    },
]

st.set_page_config(
    page_title="AutoWorth LK — Fair Vehicle Price Checker",
    page_icon="🚗",
    layout="wide",
)

st.markdown(
    """
    <style>
        .aw-hero {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            color: #f8fafc;
            padding: 1.5rem 1.75rem;
            border-radius: 14px;
            margin-bottom: 1.25rem;
        }
        .aw-hero h1 {
            margin: 0 0 0.35rem 0;
            font-size: 1.75rem;
        }
        .aw-hero p {
            margin: 0;
            color: #cbd5e1;
            font-size: 0.95rem;
        }
        .aw-card {
            border: 1px solid #e2e8f0;
            border-radius: 12px;
            padding: 1.25rem;
            background: #ffffff;
            margin-bottom: 1rem;
        }
        .aw-verdict {
            font-size: 1.35rem;
            font-weight: 700;
            margin-bottom: 0.35rem;
        }
        .aw-muted {
            color: #475569;
            font-size: 0.9rem;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_model(path: str = "autoworth_model.pkl"):
    return joblib.load(path)


@st.cache_data
def load_options(path: str = "vehicle_options.csv") -> pd.DataFrame:
    return pd.read_csv(path)


def format_lkr(amount: float) -> str:
    return f"Rs. {amount:,.0f}"


def classify_verdict(asking: float, predicted: float):
    low_fair = max(100000.0, predicted * (1.0 - FAIR_BAND_PCT))
    high_fair = predicted * (1.0 + FAIR_BAND_PCT)
    diff = asking - predicted
    pct_diff = (diff / predicted) * 100.0 if predicted else 0.0

    if asking < low_fair:
        return (
            "Good Deal",
            "#15803d",
            "Below the ±10% fair market band — inspect vehicle history carefully.",
            low_fair,
            high_fair,
            diff,
            pct_diff,
        )
    if asking <= high_fair:
        return (
            "Fair Price",
            "#0369a1",
            "Within the ±10% fair market band around the model estimate.",
            low_fair,
            high_fair,
            diff,
            pct_diff,
        )
    if pct_diff <= 25.0:
        return (
            "Slightly High",
            "#b45309",
            "Above the ±10% fair band — room for negotiation.",
            low_fair,
            high_fair,
            diff,
            pct_diff,
        )
    return (
        "Overpriced",
        "#b91c1c",
        "Significantly above the model estimate for this listing.",
        low_fair,
        high_fair,
        diff,
        pct_diff,
    )


def apply_preset(preset: dict):
    for k, v in preset.items():
        if k != "label":
            st.session_state[f"input_{k}"] = v
    st.session_state["auto_predict"] = True


def init_state(options_df: pd.DataFrame):
    defaults = {
        "make": "Toyota",
        "model": "Vitz Safety Edition",
        "yom": 2016,
        "mileage": 120000,
        "gear": "Automatic",
        "fuel_type": "Petrol",
        "engine_cc": 1000,
        "location": "Colombo",
        "asking_price": 5500000,
    }
    for key, val in defaults.items():
        state_key = f"input_{key}"
        if state_key not in st.session_state:
            if key in options_df.columns and key in {"make", "gear", "fuel_type", "location"}:
                vals = sorted(options_df[key].dropna().astype(str).unique())
                st.session_state[state_key] = val if val in vals else vals[0]
            else:
                st.session_state[state_key] = val
    if "auto_predict" not in st.session_state:
        st.session_state["auto_predict"] = False


st.markdown(
    """
    <div class="aw-hero">
        <h1>🚗 AutoWorth LK — Fair Vehicle Price Checker</h1>
        <p>Sri Lankan used vehicle valuation powered by a tuned Extra Trees Regressor (log1p target transform, Riyasewana Feb 2026 listings).</p>
    </div>
    """,
    unsafe_allow_html=True,
)

m1, m2, m3 = st.columns(3)
m1.metric("Test R²", f"{MODEL_R2:.4f}")
m2.metric("Test MAE", f"± Rs. {MODEL_MAE / 1000:,.0f}K")
m3.metric("Fair Band", f"±{int(FAIR_BAND_PCT * 100)}%")

try:
    model = load_model()
    options_df = load_options()
except Exception as exc:
    st.error(f"Could not load model or vehicle_options.csv: {exc}")
    st.stop()

init_state(options_df)

st.caption("Quick Presets")
p_cols = st.columns(len(PRESETS))
for col, preset in zip(p_cols, PRESETS):
    if col.button(preset["label"], use_container_width=True):
        apply_preset(preset)
        st.rerun()

makes = sorted(options_df["make"].dropna().astype(str).unique())
gears = sorted(options_df["gear"].dropna().astype(str).unique())
fuels = sorted(options_df["fuel_type"].dropna().astype(str).unique())
locations = sorted(options_df["location"].dropna().astype(str).unique())

if st.session_state["input_make"] not in makes:
    st.session_state["input_make"] = makes[0]
if st.session_state["input_gear"] not in gears:
    st.session_state["input_gear"] = gears[0]
if st.session_state["input_fuel_type"] not in fuels:
    st.session_state["input_fuel_type"] = fuels[0]
if st.session_state["input_location"] not in locations:
    st.session_state["input_location"] = locations[0]

left, right = st.columns([1.15, 1.0], gap="large")

with left:
    st.subheader("Vehicle Details")
    c1, c2 = st.columns(2)
    selected_make = c1.selectbox("Make", options=makes, key="input_make")

    filtered_models = sorted(
        options_df.loc[options_df["make"].astype(str) == selected_make, "model"]
        .dropna()
        .astype(str)
        .unique()
    )
    if not filtered_models:
        filtered_models = sorted(options_df["model"].dropna().astype(str).unique())

    if st.session_state["input_model"] not in filtered_models:
        st.session_state["input_model"] = filtered_models[0]

    selected_model = c2.selectbox("Model", options=filtered_models, key="input_model")

    c3, c4 = st.columns(2)
    yom = c3.number_input("Year of Manufacture (YOM)", min_value=1950, max_value=2026, step=1, key="input_yom")
    mileage = c4.number_input("Mileage (km)", min_value=0, max_value=1000000, step=1000, key="input_mileage")

    c5, c6 = st.columns(2)
    gear = c5.selectbox("Transmission", options=gears, key="input_gear")
    fuel_type = c6.selectbox("Fuel Type", options=fuels, key="input_fuel_type")

    c7, c8 = st.columns(2)
    if fuel_type == "Electric":
        st.session_state["input_engine_cc"] = 0
    engine_cc = c7.number_input(
        "Engine Capacity (cc)",
        min_value=0,
        max_value=8000,
        step=50,
        disabled=(fuel_type == "Electric"),
        key="input_engine_cc",
    )
    location = c8.selectbox("Location", options=locations, key="input_location")

    asking_price = st.number_input(
        "Seller Asking Price (LKR)",
        min_value=100000,
        max_value=100000000,
        step=50000,
        key="input_asking_price",
    )

    check_clicked = st.button("Check Fair Price", type="primary", use_container_width=True)

with right:
    st.subheader("Valuation Result")
    if check_clicked or st.session_state.get("auto_predict", False):
        st.session_state["auto_predict"] = False
        record = pd.DataFrame(
            [
                {
                    "make": selected_make,
                    "model": selected_model,
                    "yom": int(yom),
                    "mileage": float(mileage),
                    "gear": gear,
                    "fuel_type": fuel_type,
                    "engine_cc": 0.0 if fuel_type == "Electric" else float(engine_cc),
                    "location": location,
                }
            ]
        )
        predicted = float(model.predict(record)[0])
        verdict, color, note, low_fair, high_fair, diff, pct_diff = classify_verdict(float(asking_price), predicted)

        st.markdown(
            f"""
            <div class="aw-card" style="border-left: 6px solid {color};">
                <div class="aw-verdict" style="color: {color};">{html.escape(verdict)}</div>
                <div class="aw-muted">{html.escape(note)}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        r1, r2 = st.columns(2)
        r1.metric("Estimated Market Value", format_lkr(predicted))
        r2.metric("Asking Price Difference", f"{'+' if diff >= 0 else ''}{format_lkr(diff)}", f"{pct_diff:+.1f}%")

        st.info(
            f"Suggested Fair Price Range (±{int(FAIR_BAND_PCT * 100)}%): "
            f"**{format_lkr(low_fair)}** – **{format_lkr(high_fair)}**"
        )
        st.caption(
            "Disclaimer: Estimates are indicative based on Feb 2026 Riyasewana listings and do not account for physical condition, accident history, or ownership records."
        )
    else:
        st.markdown(
            """
            <div class="aw-card">
                <div class="aw-muted">Select a preset or enter vehicle details on the left and click <b>Check Fair Price</b>.</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
