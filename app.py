import html
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st

MODEL_MAE = 705197.29
MODEL_R2 = 0.8138
FAIR_BAND_PCT = 0.10

st.set_page_config(
    page_title="AutoWorth LK | Fair Price Checker",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="collapsed",
)

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp, [data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at top right, #0f2544 0%, #0b1120 45%, #070b14 100%) !important;
    color: #f1f5f9 !important;
}

[data-testid="stHeader"] {
    background: transparent !important;
}

.block-container {
    max-width: 1220px !important;
    padding-top: 1.4rem !important;
    padding-bottom: 2.2rem !important;
}

/* Hero Banner */
.aw-hero {
    background: linear-gradient(135deg, #101b33 0%, #0d2b49 55%, #0a3c5c 100%);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 18px;
    padding: 1.65rem 1.85rem 1.55rem 1.85rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 18px 40px rgba(2, 6, 23, 0.45);
}

.aw-badges {
    display: flex;
    flex-wrap: wrap;
    gap: 0.55rem;
    margin-bottom: 0.9rem;
}

.aw-badge {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    font-size: 0.78rem;
    font-weight: 600;
    padding: 0.3rem 0.85rem;
    border-radius: 999px;
    background: rgba(15, 23, 42, 0.65);
    border: 1px solid rgba(148, 163, 184, 0.28);
    color: #e2e8f0;
}

.aw-badge-accent {
    background: rgba(14, 165, 233, 0.16);
    border: 1px solid rgba(56, 189, 248, 0.42);
    color: #7dd3fc;
}

.aw-hero-title {
    margin: 0 0 0.45rem 0;
    font-size: 2.2rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
    line-height: 1.15;
}

.aw-hero-sub {
    margin: 0 0 1.25rem 0;
    font-size: 0.95rem;
    color: #cbd5e1;
    line-height: 1.5;
}

.aw-hero-sub strong {
    color: #ffffff;
}

.aw-stats-grid {
    display: grid;
    grid-template-columns: repeat(5, minmax(0, 1fr));
    gap: 0.75rem;
}

@media (max-width: 900px) {
    .aw-stats-grid {
        grid-template-columns: repeat(2, minmax(0, 1fr));
    }
}

.aw-stat-card {
    background: rgba(15, 23, 42, 0.52);
    border: 1px solid rgba(148, 163, 184, 0.16);
    border-radius: 12px;
    padding: 0.85rem 1rem;
}

.aw-stat-val {
    font-size: 1.18rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 0.18rem;
}

.aw-stat-lbl {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #94a3b8;
}

/* Panels */
[data-testid="stVerticalBlockBorderWrapper"] {
    background: rgba(17, 25, 44, 0.88) !important;
    border: 1px solid rgba(148, 163, 184, 0.18) !important;
    border-radius: 16px !important;
    padding: 0.45rem 0.6rem !important;
    box-shadow: 0 14px 32px rgba(2, 6, 23, 0.35);
}

.aw-section-title {
    font-size: 1.05rem;
    font-weight: 700;
    color: #f8fafc;
    margin: 0.15rem 0 0.85rem 0;
}

/* Pill-style Widget Labels matching Colab Gradio look */
.stSelectbox label p,
.stSlider label p,
.stRadio > label p,
.stTextInput label p,
.stNumberInput label p {
    display: inline-block;
    background: linear-gradient(90deg, #5b5ce6 0%, #6366f1 100%);
    color: #ffffff !important;
    font-size: 0.8rem !important;
    font-weight: 600 !important;
    padding: 0.22rem 0.65rem;
    border-radius: 6px;
    margin-bottom: 0.25rem;
}

/* Inputs & Selectboxes */
div[data-baseweb="select"] > div,
.stTextInput input {
    background-color: #1e293b !important;
    border: 1px solid rgba(148, 163, 184, 0.24) !important;
    border-radius: 10px !important;
    color: #f8fafc !important;
}

div[data-baseweb="select"] span,
div[data-baseweb="select"] svg {
    color: #f8fafc !important;
    fill: #cbd5e1 !important;
}

/* Radio pill buttons */
div[role="radiogroup"] {
    display: flex !important;
    flex-wrap: wrap !important;
    gap: 0.45rem !important;
    padding-top: 0.15rem;
}

div[role="radiogroup"] label {
    background: #1e293b !important;
    border: 1px solid rgba(148, 163, 184, 0.22) !important;
    border-radius: 8px !important;
    padding: 0.35rem 0.72rem !important;
    margin-right: 0 !important;
    transition: all 0.15s ease;
}

div[role="radiogroup"] label:has(input:checked) {
    background: linear-gradient(90deg, #5b5ce6 0%, #6366f1 100%) !important;
    border-color: #818cf8 !important;
}

div[role="radiogroup"] label p {
    background: transparent !important;
    padding: 0 !important;
    margin: 0 !important;
    font-size: 0.84rem !important;
    color: #f8fafc !important;
}

/* Sliders */
[data-testid="stSlider"] [data-baseweb="slider"] div[role="slider"] {
    background-color: #ffffff !important;
    border: 2px solid #6366f1 !important;
}

.aw-helper {
    font-size: 0.78rem;
    color: #94a3b8;
    margin: -0.35rem 0 0.45rem 0;
}

/* Buttons */
div.stButton > button[kind="primary"] {
    background: linear-gradient(90deg, #5b5ce6 0%, #0ea5e9 100%) !important;
    color: #ffffff !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 700 !important;
    padding: 0.62rem 1rem !important;
    box-shadow: 0 8px 20px rgba(14, 165, 233, 0.28);
    transition: transform 0.12s ease, filter 0.15s ease;
}

div.stButton > button[kind="primary"]:hover {
    filter: brightness(1.08);
    transform: translateY(-1px);
}

div.stButton > button[kind="secondary"] {
    background: #334155 !important;
    color: #f1f5f9 !important;
    border: 1px solid rgba(148, 163, 184, 0.25) !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    padding: 0.56rem 0.9rem !important;
    transition: all 0.15s ease;
}

div.stButton > button[kind="secondary"]:hover {
    background: #475569 !important;
    border-color: rgba(125, 211, 252, 0.45) !important;
}

/* Right Valuation Result Card */
.aw-result-card {
    background: linear-gradient(160deg, #0d1629 0%, #0f213d 100%);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 16px;
    padding: 1.5rem 1.55rem;
    box-shadow: 0 16px 36px rgba(2, 6, 23, 0.42);
}

.aw-empty-card {
    background: linear-gradient(160deg, #0d1629 0%, #0f213d 100%);
    border: 1px dashed rgba(148, 163, 184, 0.3);
    border-radius: 16px;
    padding: 3.2rem 1.8rem;
    text-align: center;
    color: #94a3b8;
}

.aw-empty-icon {
    font-size: 2.3rem;
    margin-bottom: 0.7rem;
}

.aw-empty-title {
    font-size: 1.15rem;
    font-weight: 700;
    color: #f1f5f9;
    margin-bottom: 0.45rem;
}

.aw-verdict-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.45rem;
    font-size: 0.78rem;
    font-weight: 700;
    letter-spacing: 0.05em;
    text-transform: uppercase;
    padding: 0.35rem 0.9rem;
    border-radius: 999px;
    margin-bottom: 1rem;
}

.aw-vehicle-kicker {
    font-size: 0.8rem;
    font-weight: 700;
    letter-spacing: 0.07em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 0.25rem;
}

.aw-big-number {
    font-size: 2.35rem;
    font-weight: 800;
    letter-spacing: -0.02em;
    color: #ffffff;
    line-height: 1.12;
    margin-bottom: 0.3rem;
}

.aw-pct-sub {
    font-size: 0.95rem;
    font-weight: 600;
    margin-bottom: 1.25rem;
}

.aw-compare-grid {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.75rem;
    margin-bottom: 1.25rem;
}

.aw-mini-card {
    background: rgba(15, 23, 42, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 0.9rem 1rem;
}

.aw-mini-lbl {
    font-size: 0.68rem;
    font-weight: 700;
    letter-spacing: 0.06em;
    text-transform: uppercase;
    color: #94a3b8;
    margin-bottom: 0.28rem;
}

.aw-mini-val {
    font-size: 1.22rem;
    font-weight: 800;
    color: #ffffff;
    margin-bottom: 0.15rem;
}

.aw-mini-sub {
    font-size: 0.76rem;
    color: #94a3b8;
}

/* Gauge Bar */
.aw-gauge-wrap {
    margin: 0.2rem 0 1.25rem 0;
}

.aw-gauge-track {
    position: relative;
    height: 10px;
    border-radius: 999px;
    background: linear-gradient(
        90deg,
        #10b981 0%,
        #10b981 33%,
        #38bdf8 33%,
        #38bdf8 67%,
        #f59e0b 67%,
        #f59e0b 84%,
        #ef4444 84%,
        #ef4444 100%
    );
    margin-bottom: 0.45rem;
}

.aw-gauge-dot {
    position: absolute;
    top: 50%;
    transform: translate(-50%, -50%);
    width: 18px;
    height: 18px;
    border-radius: 50%;
    background: #ffffff;
    border: 3px solid #0f172a;
    box-shadow: 0 0 0 2px rgba(255, 255, 255, 0.85), 0 4px 10px rgba(0, 0, 0, 0.55);
}

.aw-gauge-labels {
    display: flex;
    justify-content: space-between;
    font-size: 0.74rem;
    color: #94a3b8;
    font-weight: 500;
}

/* Advice Box */
.aw-advice-box {
    background: rgba(15, 23, 42, 0.55);
    border-radius: 12px;
    padding: 0.95rem 1.05rem;
    margin-bottom: 1rem;
    font-size: 0.87rem;
    line-height: 1.55;
    color: #cbd5e1;
}

.aw-advice-box strong {
    color: #ffffff;
}

/* Fair Range Card */
.aw-range-card {
    background: rgba(15, 23, 42, 0.58);
    border: 1px solid rgba(148, 163, 184, 0.18);
    border-radius: 12px;
    padding: 0.85rem 1rem;
    margin-bottom: 1rem;
}

.aw-range-val {
    font-size: 1.15rem;
    font-weight: 800;
    color: #f8fafc;
}

/* Spec Chips */
.aw-chips {
    display: flex;
    flex-wrap: wrap;
    gap: 0.45rem;
    margin-bottom: 1rem;
}

.aw-chip {
    display: inline-flex;
    align-items: center;
    gap: 0.35rem;
    background: rgba(30, 41, 59, 0.88);
    border: 1px solid rgba(148, 163, 184, 0.2);
    border-radius: 8px;
    padding: 0.32rem 0.65rem;
    font-size: 0.78rem;
    font-weight: 500;
    color: #e2e8f0;
}

.aw-footnote {
    font-size: 0.75rem;
    color: #94a3b8;
    line-height: 1.5;
    border-top: 1px solid rgba(148, 163, 184, 0.14);
    padding-top: 0.75rem;
}

.aw-footnote strong {
    color: #e2e8f0;
}

/* Footer */
.aw-footer {
    text-align: center;
    color: #64748b;
    font-size: 0.8rem;
    margin-top: 1.4rem;
}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


def render_html(raw: str):
    cleaned = "\n".join(line.strip() for line in raw.splitlines() if line.strip())
    st.markdown(cleaned, unsafe_allow_html=True)


@st.cache_resource
def load_model(path: str = "autoworth_model.pkl"):
    return joblib.load(path)


@st.cache_data
def load_options(path: str = "vehicle_options.csv") -> pd.DataFrame:
    df = pd.read_csv(path)
    for col in ["make", "model", "gear", "fuel_type", "location"]:
        if col in df.columns:
            df[col] = df[col].dropna().astype(str).str.strip()
    return df


@st.cache_data
def load_reference_dataset(path: str = "riyasewana_search_20260220_174117.csv"):
    if not os.path.exists(path):
        return None
    try:
        df = pd.read_csv(path)
        col_map = {c.lower().strip(): c for c in df.columns}
        make_col = col_map.get("make") or col_map.get("brand")
        model_col = col_map.get("model")
        if make_col and model_col:
            out = df[[make_col, model_col]].copy()
            out.columns = ["make", "model"]
            out["make"] = out["make"].astype(str).str.strip()
            out["model"] = out["model"].astype(str).str.strip()
            return out
    except Exception:
        return None
    return None


def find_best_match(options_df: pd.DataFrame, make_hint: str, model_hints: list):
    makes = sorted(options_df["make"].dropna().astype(str).unique())
    chosen_make = next((m for m in makes if m.lower() == make_hint.lower()), makes[0])
    models = sorted(
        options_df.loc[options_df["make"].astype(str) == chosen_make, "model"]
        .dropna()
        .astype(str)
        .unique()
    )
    chosen_model = models[0] if models else ""
    for hint in model_hints:
        exact = next((m for m in models if m.lower() == hint.lower()), None)
        if exact:
            chosen_model = exact
            break
        partial = next((m for m in models if hint.lower() in m.lower()), None)
        if partial:
            chosen_model = partial
            break
    return chosen_make, chosen_model


def round_50k(val: float) -> int:
    return max(100000, int(round(val / 50000.0) * 50000))


@st.cache_data
def build_presets(_model, options_df: pd.DataFrame):
    gears = sorted(options_df["gear"].dropna().astype(str).unique())
    fuels = sorted(options_df["fuel_type"].dropna().astype(str).unique())
    locations = sorted(options_df["location"].dropna().astype(str).unique())

    def pick(val, pool):
        return next((x for x in pool if x.lower() == val.lower()), pool[0])

    specs = [
        (
            "Suzuki Alto (Good Deal)",
            "Suzuki",
            ["Alto", "Alto 800", "Alto LXI"],
            2015,
            85000,
            "Manual",
            "Petrol",
            800,
            "Colombo",
            0.82,
        ),
        (
            "Toyota Vitz (Fair Price)",
            "Toyota",
            ["Vitz", "Vitz Safety Edition"],
            2018,
            60000,
            "Automatic",
            "Petrol",
            1000,
            "Colombo",
            0.98,
        ),
        (
            "Suzuki Maruti (Slightly High)",
            "Suzuki",
            ["Maruti", "Maruti 800", "Alto"],
            2008,
            135000,
            "Manual",
            "Petrol",
            800,
            "Gampaha",
            1.17,
        ),
        (
            "Toyota Aqua (Overpriced)",
            "Toyota",
            ["Aqua", "Aqua S", "Aqua G"],
            2014,
            125000,
            "Automatic",
            "Hybrid",
            1500,
            "Colombo",
            1.36,
        ),
    ]

    presets = []
    for label, mk_hint, md_hints, yom, mileage, gear, fuel, cc, loc, mult in specs:
        mk, md = find_best_match(options_df, mk_hint, md_hints)
        g = pick(gear, gears)
        f = pick(fuel, fuels)
        l = pick(loc, locations)
        rec = pd.DataFrame(
            [
                {
                    "make": mk,
                    "model": md,
                    "yom": int(yom),
                    "mileage": float(mileage),
                    "gear": g,
                    "fuel_type": f,
                    "engine_cc": 0.0 if f == "Electric" else float(cc),
                    "location": l,
                }
            ]
        )
        pred = float(_model.predict(rec)[0])
        asking = round_50k(pred * mult)
        presets.append(
            {
                "label": label,
                "make": mk,
                "model": md,
                "yom": yom,
                "mileage": mileage,
                "gear": g,
                "fuel_type": f,
                "engine_cc": 0 if f == "Electric" else cc,
                "location": l,
                "asking_price": str(asking),
            }
        )
    return presets


def format_lkr(amount: float) -> str:
    return f"Rs. {amount:,.0f}"


def format_lakhs(amount: float) -> str:
    return f"≈ {amount / 100000.0:,.2f} Lakhs"


def parse_asking_price(raw_text: str):
    if raw_text is None:
        return None, None
    cleaned = str(raw_text).strip().replace(",", "").replace("Rs.", "").replace("Rs", "").replace("LKR", "").strip()
    if not cleaned:
        return None, None
    try:
        val = float(cleaned)
        if val <= 0:
            return None, "Please enter a positive asking price in LKR, or leave blank to estimate only."
        return val, None
    except ValueError:
        return None, "Please enter a valid number for Asking Price (e.g., 6800000), or leave it blank."


def classify_verdict(asking: float, predicted: float):
    low_fair = max(100000.0, predicted * (1.0 - FAIR_BAND_PCT))
    high_fair = predicted * (1.0 + FAIR_BAND_PCT)
    diff = asking - predicted
    pct_diff = (diff / predicted) * 100.0 if predicted else 0.0

    if asking < low_fair:
        return {
            "badge": "✅ GOOD DEAL • BELOW MARKET",
            "pill_bg": "rgba(16, 185, 129, 0.16)",
            "pill_border": "rgba(16, 185, 129, 0.45)",
            "color": "#34d399",
            "sub_text": f"{pct_diff:+.1f}% below estimated fair value",
            "buyer_tip": "Looks attractively priced compared to similar listings. Inspect vehicle condition, service records, and ownership history carefully before finalizing.",
            "seller_tip": "You may be pricing below market value and could potentially ask a bit more.",
            "low_fair": low_fair,
            "high_fair": high_fair,
            "diff": diff,
            "pct_diff": pct_diff,
        }
    if asking <= high_fair:
        rel = "above" if pct_diff >= 0 else "below"
        return {
            "badge": "✅ FAIR PRICE • ON MARKET",
            "pill_bg": "rgba(56, 189, 248, 0.16)",
            "pill_border": "rgba(56, 189, 248, 0.45)",
            "color": "#38bdf8",
            "sub_text": f"{pct_diff:+.1f}% ({rel} midpoint, within ±10% fair band)",
            "buyer_tip": "Asking price aligns well with current Sri Lankan market listings. Standard physical inspection and minor negotiation apply.",
            "seller_tip": "Well-positioned price within the competitive market range for a timely sale.",
            "low_fair": low_fair,
            "high_fair": high_fair,
            "diff": diff,
            "pct_diff": pct_diff,
        }
    if pct_diff <= 25.0:
        return {
            "badge": "⚠️ SLIGHTLY HIGH • NEGOTIATE",
            "pill_bg": "rgba(245, 158, 11, 0.16)",
            "pill_border": "rgba(245, 158, 11, 0.45)",
            "color": "#fbbf24",
            "sub_text": f"{pct_diff:+.1f}% above estimated fair value",
            "buyer_tip": "Priced above the typical fair band. Use the suggested range below to negotiate unless the car has exceptionally low wear or rare trim.",
            "seller_tip": "Slightly above comparable listings — expect buyers to negotiate closer to the fair market band.",
            "low_fair": low_fair,
            "high_fair": high_fair,
            "diff": diff,
            "pct_diff": pct_diff,
        }
    return {
        "badge": "🚨 OVERPRICED • ABOVE MARKET",
        "pill_bg": "rgba(239, 68, 68, 0.16)",
        "pill_border": "rgba(239, 68, 68, 0.45)",
        "color": "#f87171",
        "sub_text": f"{pct_diff:+.1f}% above estimated fair value",
        "buyer_tip": "Significantly above similar listings in the market. Compare alternative ads or negotiate strongly before committing.",
        "seller_tip": "Asking price sits well above typical market comps and may attract fewer serious inquiries.",
        "low_fair": low_fair,
        "high_fair": high_fair,
        "diff": diff,
        "pct_diff": pct_diff,
    }


def get_default_state(options_df: pd.DataFrame):
    mk, md = find_best_match(options_df, "Toyota", ["Vitz", "Vitz Safety Edition"])
    gears = sorted(options_df["gear"].dropna().astype(str).unique())
    fuels = sorted(options_df["fuel_type"].dropna().astype(str).unique())
    locations = sorted(options_df["location"].dropna().astype(str).unique())
    return {
        "input_make": mk,
        "input_model": md,
        "input_yom": 2018,
        "input_mileage": 60000,
        "input_gear": next((g for g in gears if g.lower() == "automatic"), gears[0]),
        "input_fuel_type": next((f for f in fuels if f.lower() == "petrol"), fuels[0]),
        "input_engine_cc": 1000,
        "input_location": next((l for l in locations if l.lower() == "colombo"), locations[0]),
        "input_asking_price": "",
    }


def init_state(options_df: pd.DataFrame):
    defaults = get_default_state(options_df)
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v
    if "show_result" not in st.session_state:
        st.session_state["show_result"] = False


def apply_preset_cb(preset: dict):
    for key in ["make", "model", "yom", "mileage", "gear", "fuel_type", "engine_cc", "location", "asking_price"]:
        st.session_state[f"input_{key}"] = preset[key]
    st.session_state["show_result"] = True


def reset_form_cb(defaults: dict):
    for k, v in defaults.items():
        st.session_state[k] = v
    st.session_state["show_result"] = False


def check_fairness_cb():
    st.session_state["show_result"] = True


try:
    model = load_model()
    options_df = load_options()
except Exception as exc:
    st.error(f"Could not load model or vehicle_options.csv: {exc}")
    st.stop()

ref_df = load_reference_dataset()
init_state(options_df)
default_vals = get_default_state(options_df)
presets = build_presets(model, options_df)

makes = sorted(options_df["make"].dropna().astype(str).unique())
gears = sorted(options_df["gear"].dropna().astype(str).unique())
fuels = sorted(options_df["fuel_type"].dropna().astype(str).unique())
locations = sorted(options_df["location"].dropna().astype(str).unique())

n_brands = int(options_df["make"].nunique())
n_models = int(options_df["model"].nunique())

# Hero Header
render_html(
    f"""
    <div class="aw-hero">
        <div class="aw-badges">
            <span class="aw-badge">🚗 Sri Lanka Used Vehicle Market</span>
            <span class="aw-badge aw-badge-accent">Fair Price Checker • Extra Trees</span>
        </div>
        <div class="aw-hero-title">AutoWorth LK</div>
        <div class="aw-hero-sub">
            Check whether a seller's asking price is <strong>fair</strong> for buyers and sellers - or leave it blank to estimate a vehicle's market value.
        </div>
        <div class="aw-stats-grid">
            <div class="aw-stat-card">
                <div class="aw-stat-val">{MODEL_R2:.4f}</div>
                <div class="aw-stat-lbl">Test R² Score</div>
            </div>
            <div class="aw-stat-card">
                <div class="aw-stat-val">± Rs. {MODEL_MAE / 1000:,.0f}K</div>
                <div class="aw-stat-lbl">Avg Error (MAE)</div>
            </div>
            <div class="aw-stat-card">
                <div class="aw-stat-val">±{int(FAIR_BAND_PCT * 100)}%</div>
                <div class="aw-stat-lbl">Fair Price Band</div>
            </div>
            <div class="aw-stat-card">
                <div class="aw-stat-val">{n_brands:,}</div>
                <div class="aw-stat-lbl">Brands</div>
            </div>
            <div class="aw-stat-card">
                <div class="aw-stat-val">{n_models:,}</div>
                <div class="aw-stat-lbl">Models</div>
            </div>
        </div>
    </div>
    """
)

# Guard session state selections
if st.session_state["input_make"] not in makes:
    st.session_state["input_make"] = makes[0]
if st.session_state["input_gear"] not in gears:
    st.session_state["input_gear"] = gears[0]
if st.session_state["input_fuel_type"] not in fuels:
    st.session_state["input_fuel_type"] = fuels[0]
if st.session_state["input_location"] not in locations:
    st.session_state["input_location"] = locations[0]

left_col, right_col = st.columns([1.08, 1.0], gap="large")

with left_col:
    with st.container(border=True):
        render_html('<div class="aw-section-title">1. Vehicle Specifications</div>')

        r1c1, r1c2 = st.columns(2)
        selected_make = r1c1.selectbox("Make (Brand)", options=makes, key="input_make")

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

        selected_model = r1c2.selectbox("Model", options=filtered_models, key="input_model")

        yom = st.slider("Year of Manufacture (YOM)", min_value=1950, max_value=2026, step=1, key="input_yom")
        mileage = st.slider("Mileage (km)", min_value=0, max_value=1000000, step=1000, key="input_mileage")

        r2c1, r2c2 = st.columns(2)
        gear = r2c1.radio("Transmission", options=gears, horizontal=True, key="input_gear")
        fuel_type = r2c2.radio("Fuel Type", options=fuels, horizontal=True, key="input_fuel_type")

        r3c1, r3c2 = st.columns(2)
        if fuel_type == "Electric":
            st.session_state["input_engine_cc"] = 0
        engine_cc = r3c1.slider(
            "Engine Capacity (cc)",
            min_value=0,
            max_value=8000,
            step=50,
            disabled=(fuel_type == "Electric"),
            key="input_engine_cc",
        )
        location = r3c2.selectbox("Location", options=locations, key="input_location")

        asking_raw = st.text_input(
            "Seller's Asking Price in LKR (Optional)",
            placeholder="e.g., 6800000 (leave blank to estimate only)",
            key="input_asking_price",
        )
        render_html(
            '<div class="aw-helper">Leave blank to estimate only, or enter an ad price (e.g., 6800000) to check fairness.</div>'
        )

        b1, b2 = st.columns([2.2, 1.0])
        b1.button(
            "⚖️ Check Price Fairness",
            type="primary",
            use_container_width=True,
            on_click=check_fairness_cb,
        )
        b2.button(
            "↺ Reset",
            type="secondary",
            use_container_width=True,
            on_click=reset_form_cb,
            args=(default_vals,),
        )

with right_col:
    if st.session_state.get("show_result", False):
        asking_val, parse_err = parse_asking_price(asking_raw)
        if parse_err:
            st.warning(parse_err)
        else:
            effective_cc = 0.0 if fuel_type == "Electric" else float(engine_cc)
            record = pd.DataFrame(
                [
                    {
                        "make": selected_make,
                        "model": selected_model,
                        "yom": int(yom),
                        "mileage": float(mileage),
                        "gear": gear,
                        "fuel_type": fuel_type,
                        "engine_cc": effective_cc,
                        "location": location,
                    }
                ]
            )
            predicted = float(model.predict(record)[0])
            low_fair = max(100000.0, predicted * (1.0 - FAIR_BAND_PCT))
            high_fair = predicted * (1.0 + FAIR_BAND_PCT)

            # Reference dataset counts if available
            ref_line = f"Model Test MAE: ~Rs. {MODEL_MAE / 1000:,.0f}K."
            if ref_df is not None:
                make_cnt = int((ref_df["make"].str.lower() == selected_make.lower()).sum())
                model_cnt = int(
                    (
                        (ref_df["make"].str.lower() == selected_make.lower())
                        & (ref_df["model"].str.lower() == selected_model.lower())
                    ).sum()
                )
                if make_cnt > 0:
                    ref_line = (
                        f"📊 Reference listings in dataset: <strong>{make_cnt:,} {html.escape(selected_make)} ads</strong> "
                        f"(<strong>{model_cnt:,} exact {html.escape(selected_model)} matches</strong>) • "
                        f"Model Test MAE: ~Rs. {MODEL_MAE / 1000:,.0f}K."
                    )

            cc_label = "Electric" if fuel_type == "Electric" else f"{int(effective_cc):,} cc"
            chips_html = f"""
            <div class="aw-chips">
                <span class="aw-chip">📅 {int(yom)}</span>
                <span class="aw-chip">🛣️ {int(mileage):,} km</span>
                <span class="aw-chip">⚙️ {html.escape(gear)}</span>
                <span class="aw-chip">⛽ {html.escape(fuel_type)}</span>
                <span class="aw-chip">🔧 {html.escape(cc_label)}</span>
                <span class="aw-chip">📍 {html.escape(location)}</span>
            </div>
            """

            kicker = f"{html.escape(selected_make)} {html.escape(selected_model)} ({int(yom)})"

            if asking_val is not None:
                v = classify_verdict(asking_val, predicted)
                clamped_pct = max(-30.0, min(30.0, v["pct_diff"]))
                dot_left = ((clamped_pct + 30.0) / 60.0) * 100.0
                sign = "+" if v["diff"] >= 0 else "−"
                abs_diff_str = f"{sign} Rs. {abs(v['diff']):,.0f}"

                render_html(
                    f"""
                    <div class="aw-result-card">
                        <div class="aw-verdict-pill" style="background:{v['pill_bg']}; border:1px solid {v['pill_border']}; color:{v['color']};">
                            {html.escape(v['badge'])}
                        </div>
                        <div class="aw-vehicle-kicker">{kicker}</div>
                        <div class="aw-big-number">{abs_diff_str}</div>
                        <div class="aw-pct-sub" style="color:{v['color']};">{html.escape(v['sub_text'])}</div>

                        <div class="aw-compare-grid">
                            <div class="aw-mini-card">
                                <div class="aw-mini-lbl">Seller's Asking Price</div>
                                <div class="aw-mini-val">{format_lkr(asking_val)}</div>
                                <div class="aw-mini-sub">{format_lakhs(asking_val)}</div>
                            </div>
                            <div class="aw-mini-card">
                                <div class="aw-mini-lbl">Model Fair Estimate</div>
                                <div class="aw-mini-val">{format_lkr(predicted)}</div>
                                <div class="aw-mini-sub">{format_lakhs(predicted)}</div>
                            </div>
                        </div>

                        <div class="aw-gauge-wrap">
                            <div class="aw-gauge-track">
                                <div class="aw-gauge-dot" style="left:{dot_left:.1f}%;"></div>
                            </div>
                            <div class="aw-gauge-labels">
                                <span>-30% (Deal)</span>
                                <span>Fair (±{int(FAIR_BAND_PCT * 100)}%)</span>
                                <span>+30% (High)</span>
                            </div>
                        </div>

                        <div class="aw-advice-box" style="border-left: 4px solid {v['color']};">
                            <div><strong>For Buyer:</strong> {html.escape(v['buyer_tip'])}</div>
                            <div style="margin-top:0.35rem;"><strong>For Seller:</strong> {html.escape(v['seller_tip'])}</div>
                        </div>

                        <div class="aw-range-card">
                            <div class="aw-mini-lbl">Fair Market Range (±{int(FAIR_BAND_PCT * 100)}%)</div>
                            <div class="aw-range-val">{format_lkr(low_fair)} – {format_lkr(high_fair)}</div>
                        </div>

                        {chips_html}

                        <div class="aw-footnote">
                            {ref_line}<br>
                            Illustrative ±{int(FAIR_BAND_PCT * 100)}% fairness band; actual prices vary with condition, ownership &amp; negotiation.
                        </div>
                    </div>
                    """
                )
            else:
                render_html(
                    f"""
                    <div class="aw-result-card">
                        <div class="aw-verdict-pill" style="background:rgba(56,189,248,0.16); border:1px solid rgba(56,189,248,0.45); color:#38bdf8;">
                            💡 MARKET VALUE ESTIMATE
                        </div>
                        <div class="aw-vehicle-kicker">{kicker}</div>
                        <div class="aw-big-number">{format_lkr(predicted)}</div>
                        <div class="aw-pct-sub" style="color:#7dd3fc;">{format_lakhs(predicted)} • Estimated fair market value</div>

                        <div class="aw-range-card">
                            <div class="aw-mini-lbl">Suggested Fair Price Range (±{int(FAIR_BAND_PCT * 100)}%)</div>
                            <div class="aw-range-val">{format_lkr(low_fair)} – {format_lkr(high_fair)}</div>
                        </div>

                        <div class="aw-advice-box" style="border-left: 4px solid #38bdf8;">
                            <div><strong>Tip:</strong> Enter a seller's asking price on the left and click <strong>Check Price Fairness</strong> to compare an ad directly against this estimate.</div>
                        </div>

                        {chips_html}

                        <div class="aw-footnote">
                            {ref_line}<br>
                            Illustrative ±{int(FAIR_BAND_PCT * 100)}% fairness band; actual prices vary with condition, ownership &amp; negotiation.
                        </div>
                    </div>
                    """
                )
    else:
        render_html(
            """
            <div class="aw-empty-card">
                <div class="aw-empty-icon">⚖️</div>
                <div class="aw-empty-title">Ready to Check Vehicle Price Fairness</div>
                <div>
                    Enter vehicle details on the left and click <strong>Check Price Fairness</strong>,
                    or pick a sample listing under <strong>Quick Try</strong> below.
                </div>
            </div>
            """
        )

st.markdown("<div style='height:0.65rem;'></div>", unsafe_allow_html=True)

with st.container(border=True):
    render_html('<div class="aw-section-title">⚡ Quick Try - Sample Fairness Checks</div>')
    q_cols = st.columns(len(presets))
    for col, preset in zip(q_cols, presets):
        col.button(
            preset["label"],
            type="secondary",
            use_container_width=True,
            on_click=apply_preset_cb,
            args=(preset,),
        )

render_html(
    """
    <div class="aw-footer">
        AutoWorth LK • Tuned Extra Trees Regressor • Data Snapshot: Riyasewana Listings (Feb 2026)
    </div>
    """
)
