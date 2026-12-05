"""Pink Bag Price Estimator - Streamlit app.

Loads the already-trained scikit-learn pipeline (models/bag_price_best_model.joblib) ONCE and uses it to
estimate the price of a bag in MAD. Nothing is retrained and no training CSV is needed.

Run:  streamlit run app.py
"""
from __future__ import annotations

import html
import json
import math
import os
import warnings
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import streamlit as st

# --------------------------------------------------------------------------------------
# Settings
# --------------------------------------------------------------------------------------
APP_DIR = Path(__file__).parent
if os.environ.get("BAG_MODEL_PATH"):                      # optional override for deployment/tests
    MODEL_CANDIDATES = [Path(os.environ["BAG_MODEL_PATH"])]
else:
    MODEL_CANDIDATES = [APP_DIR / "models" / "bag_price_best_model.joblib",     # the file saved by the notebook
                        APP_DIR / "models" / "best_model.joblib",
                        APP_DIR / "bag_price_best_model.joblib",                # also accepted next to app.py
                        APP_DIR / "best_model.joblib"]
INFO_PATH = APP_DIR / "models" / "model_info.json"        # optional: ranges, rate, test metrics

# Friendly English labels for the exact column names the pipeline was trained with.
LABELS = {
    "Brand": "Brand",
    "Material": "Material",
    "Style": "Style",
    "Color": "Colour",
    "Size": "Size",
    "Laptop Compartment": "Laptop compartment",
    "Waterproof": "Waterproof",
    "Compartments": "Number of compartments",
    "Weight Capacity (kg)": "Weight capacity (kg)",
}
# Used ONLY if models/model_info.json is missing (these are the ranges seen in training).
FALLBACK_RANGES = {"Compartments": (1, 10), "Weight Capacity (kg)": (5.0, 30.0)}

EDU_NOTE = ("This is an educational estimate from a classroom machine-learning project. "
            "It is not an official appraisal, a quote, or a real market price.")

def configure_page() -> None:
    st.set_page_config(page_title="Pink Bag Price Estimator", page_icon="🎀",
                       layout="centered", initial_sidebar_state="collapsed")

# --------------------------------------------------------------------------------------
# Styling
# --------------------------------------------------------------------------------------
CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:ital,wght@0,600;0,700;1,500&family=Quicksand:wght@400;500;600;700&display=swap');

:root {
  color-scheme: light;
  --rose: #c2406a;  --rose-deep: #a8325a;  --rose-soft: #f7b6cb;  --blush: #ffe3ec;
  --cream: #fff8f3; --ink: #5a2a3c;        --muted: #8c5a6e;      --line: #f3c1d1;
}
html, body, [data-testid="stAppViewContainer"], .stApp {
  background: linear-gradient(160deg, #fff5f8 0%, #ffe3ec 48%, #fdeee4 100%) fixed;
}
[data-testid="stHeader"] { background: transparent; }
footer, #MainMenu { visibility: hidden; }
.block-container { max-width: 820px; padding-top: 2rem; padding-bottom: 3rem; }

.stMarkdown, .stMarkdown p, label, [data-testid="stWidgetLabel"] p, .stCaption,
[data-testid="stCaptionContainer"] { font-family: 'Quicksand', 'Segoe UI', system-ui, sans-serif; color: var(--ink); }

/* ---- hide Streamlit's own toolbar (the "Deploy" button overlaps content on phones) ---- */
[data-testid="stToolbar"], [data-testid="stAppDeployButton"], [data-testid="stDecoration"] { display: none !important; }

/* ---- hero (selectors are specific on purpose: Streamlit's own heading/paragraph styles are strong) ---- */
.hero { text-align: center; padding: 0.4rem 0 1.6rem; position: relative; }
.hero-ribbon { font-size: 2rem; letter-spacing: 0.4rem; }
.stMarkdown h1.hero-title { font-family: 'Playfair Display', Georgia, 'Times New Roman', serif !important;
  font-weight: 700; color: var(--rose-deep) !important; font-size: 2.7rem; line-height: 1.1;
  margin: 0.2rem 0 0.5rem; padding: 0; text-wrap: balance; }
.stMarkdown p.hero-sub { font-family: 'Playfair Display', Georgia, 'Times New Roman', serif !important;
  font-style: italic; color: var(--muted); font-size: 1.15rem; margin: 0 auto !important;
  max-width: 32rem; text-wrap: balance; }
.hero::after { content: ""; display: block; height: 3px; width: 60%; margin: 1.3rem auto 0;
  background: linear-gradient(90deg, transparent, var(--rose-soft), #f6c9a8, var(--rose-soft), transparent); }

/* ---- form card ---- */
[data-testid="stForm"] { background: rgba(255,255,255,0.74); border: 1px solid var(--line);
  border-radius: 26px; padding: 1.5rem 1.6rem 1.3rem;
  box-shadow: 0 14px 40px rgba(194,64,106,0.13), inset 0 0 0 5px rgba(255,255,255,0.65); }
.stMarkdown p.section-title { font-family: 'Playfair Display', Georgia, 'Times New Roman', serif !important;
  font-size: 1.35rem; font-weight: 600; color: var(--rose-deep); margin: 0.3rem 0 0.5rem; }
.section-title span { margin-right: 0.35rem; }

/* same soft look for dropdowns and the number box */
div[data-baseweb="select"] > div, [data-testid="stNumberInputContainer"], div[data-baseweb="input"] {
  background-color: var(--blush) !important; border: 1px solid var(--line) !important; border-radius: 14px !important; }
div[data-baseweb="input"] > div, div[data-baseweb="input"] input { background-color: transparent !important; border: none !important; }

/* ---- buttons ---- */
[data-testid="stFormSubmitButton"] button, [data-testid="stDownloadButton"] button {
  border-radius: 999px; font-family: 'Quicksand', 'Segoe UI', system-ui, sans-serif; font-weight: 700;
  letter-spacing: 0.03em; padding: 0.75rem 1.4rem; transition: transform .15s ease, box-shadow .15s ease; }
[data-testid="stFormSubmitButton"] button { background: linear-gradient(135deg, #d9577f, var(--rose-deep));
  color: #fff; border: none; font-size: 1.15rem; min-height: 3.3rem; box-shadow: 0 10px 22px rgba(194,64,106,0.35); }
[data-testid="stFormSubmitButton"] button:hover { transform: translateY(-2px); box-shadow: 0 14px 28px rgba(194,64,106,0.42); color: #fff; }
[data-testid="stDownloadButton"] button { background: #fff; color: var(--rose-deep); border: 1.5px solid var(--rose-soft); }
[data-testid="stDownloadButton"] button:hover { border-color: var(--rose); color: var(--rose-deep); transform: translateY(-1px); }

/* ---- result card ---- */
.result-card { margin: 1.6rem 0 0.8rem; text-align: center; padding: 1.8rem 1.4rem 1.5rem; border-radius: 28px;
  background: linear-gradient(160deg, #fffafb 0%, #ffe9f0 100%); border: 2px solid var(--rose-soft);
  box-shadow: 0 18px 44px rgba(194,64,106,0.18), inset 0 0 0 6px rgba(255,255,255,0.7); }
.result-label { font-family: 'Quicksand', system-ui, sans-serif; text-transform: uppercase; letter-spacing: .22em;
  font-size: .78rem; font-weight: 700; color: var(--muted); }
.result-price { font-family: 'Playfair Display', Georgia, serif; font-weight: 700; color: var(--rose-deep);
  font-size: 4.2rem; line-height: 1.05; margin: .3rem 0 .2rem; }
.result-price small { font-size: 1.5rem; font-weight: 600; margin-left: .35rem; color: var(--rose); }
.chips { display: flex; flex-wrap: wrap; justify-content: center; gap: .45rem; margin-top: .9rem; }
.chip { background: #fff; border: 1px solid var(--line); color: var(--ink); border-radius: 999px;
  padding: .22rem .75rem; font-family: 'Quicksand', system-ui, sans-serif; font-size: .85rem; font-weight: 500; }
.note { border-left: 4px solid var(--rose-soft); background: rgba(255,255,255,0.7); border-radius: 12px;
  padding: .7rem 1rem; margin: .8rem 0; font-size: .93rem; color: var(--ink); }
.stMarkdown p.disclaimer { text-align: center; color: var(--muted); font-size: .9rem; margin-top: 1.6rem;
  font-family: 'Quicksand', system-ui, sans-serif; }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; opacity: 1 !important; }

/* ---- phones ---- */
@media (max-width: 640px) {
  .block-container { padding-left: 1rem; padding-right: 1rem; padding-top: 1rem; }
  .hero-title { font-size: 2rem; }  .hero-sub { font-size: 1rem; }
  [data-testid="stForm"] { padding: 1rem 0.9rem; border-radius: 20px; }
  .result-price { font-size: 3.1rem; }  .result-price small { font-size: 1.15rem; }
}
</style>
"""


def inject_css() -> None:
    st.markdown(CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------------------
# Loading the saved pipeline (once) and reading what it expects
# --------------------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_info() -> dict:
    """Optional metadata saved by the notebook. The app still works without it."""
    try:
        return json.loads(INFO_PATH.read_text(encoding="utf-8"))
    except Exception:
        return {}


@st.cache_resource(show_spinner="Loading the model...")
def load_artifacts() -> dict:
    """Load the fitted pipeline once and read the exact columns / categories it was trained with."""
    path = next((p for p in MODEL_CANDIDATES if p.exists()), None)
    if path is None:
        raise FileNotFoundError("Model file not found. Expected: "
                                + " or ".join(str(p) for p in MODEL_CANDIDATES))
    model = joblib.load(path)

    feature_names = list(model.feature_names_in_)
    prep = model.named_steps["prep"]
    cat_options: dict[str, list[str]] = {}
    num_cols: list[str] = []
    for name, transformer, cols in prep.transformers_:
        if name == "cat":
            encoder = transformer.named_steps["onehot"]
            for col, cats in zip(cols, encoder.categories_):
                cat_options[col] = [str(c) for c in cats]    # exactly the values seen in training
        elif name == "num":
            num_cols = list(cols)
    if set(feature_names) != set(cat_options) | set(num_cols):
        raise ValueError("The model's input columns do not match what the app expects.")

    info = load_info()
    ranges = {
        "Compartments": tuple(info.get("compartments_range", FALLBACK_RANGES["Compartments"])),
        "Weight Capacity (kg)": tuple(info.get("weight_range_kg", FALLBACK_RANGES["Weight Capacity (kg)"])),
    }

    # Honest check: does the model's price actually change with the inputs?
    constant = False
    try:
        probes = []
        for pick in (0, -1):
            row = {c: opts[pick] for c, opts in cat_options.items()}
            for c in num_cols:
                row[c] = ranges[c][0] if pick == 0 else ranges[c][1]
            probes.append(row)
        preds = model.predict(pd.DataFrame(probes)[feature_names])
        constant = bool(np.ptp(preds) < 1e-6)
    except Exception:
        constant = False

    return {"model": model, "path": path, "feature_names": feature_names, "cat_options": cat_options,
            "num_cols": num_cols, "ranges": ranges, "constant": constant,
            "estimator": type(model.steps[-1][1]).__name__}


# --------------------------------------------------------------------------------------
# Validation and prediction
# --------------------------------------------------------------------------------------
def validate_inputs(values: dict, art: dict) -> list[str]:
    errors = []
    for name in art["feature_names"]:
        label = LABELS.get(name, name)
        if name not in values or values[name] is None:
            errors.append(f"Please fill in: {label}.")
            continue
        v = values[name]
        if name in art["cat_options"]:
            if v not in art["cat_options"][name]:
                errors.append(f"{label}: '{v}' is not an option the model knows.")
        else:
            lo, hi = art["ranges"][name]
            if isinstance(v, (bool, np.bool_)) or not isinstance(v, (int, float, np.integer, np.floating)) \
                    or not math.isfinite(float(v)):
                errors.append(f"{label} must be a number.")
            elif not lo <= float(v) <= hi:
                errors.append(f"{label} must be between {lo:g} and {hi:g}.")
            elif name == "Compartments" and float(v) != int(v):
                errors.append(f"{label} must be a whole number.")
    return errors


def run_prediction(art: dict, values: dict) -> dict:
    # One-row DataFrame with the exact column names and category values the pipeline was trained with.
    row = pd.DataFrame([{name: values[name] for name in art["feature_names"]}])
    row[art["num_cols"]] = row[art["num_cols"]].astype("float64")      # same dtype as the training columns
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        price = float(np.asarray(art["model"].predict(row)).ravel()[0])
    if any("unknown categories" in str(w.message).lower() for w in caught):
        raise ValueError("An input value was not recognised by the model.")
    if not math.isfinite(price) or price <= 0:
        raise ValueError(f"The model returned an unusable value ({price}).")
    return {"price": price, "inputs": dict(values), "time": datetime.now(timezone.utc),
            "estimator": art["estimator"], "constant": art["constant"]}


def result_csv(result: dict, art: dict) -> bytes:
    info = load_info()
    row = {name: result["inputs"][name] for name in art["feature_names"]}      # exact model column names
    row.update({
        "predicted_price_mad": round(result["price"], 2),
        "currency": "MAD",
        "model": result["estimator"],
        "usd_to_mad_rate_used_for_training_prices": info.get("usd_to_mad", ""),
        "generated_at_utc": result["time"].isoformat(timespec="seconds"),
        "note": EDU_NOTE,
    })
    return pd.DataFrame([row]).to_csv(index=False).encode("utf-8")


# --------------------------------------------------------------------------------------
# Page
# --------------------------------------------------------------------------------------
def show_hero() -> None:
    st.markdown(
        '<div class="hero"><div class="hero-ribbon">🎀 🌹 🎀</div>'
        '<h1 class="hero-title">Pink Bag Price Estimator</h1>'
        '<p class="hero-sub">Choose the details of a bag and get a soft, dreamy price estimate in dirhams.</p>'
        '</div>', unsafe_allow_html=True)


def section(title: str, symbol: str) -> None:
    st.markdown(f'<p class="section-title"><span>{symbol}</span>{html.escape(title)}</p>', unsafe_allow_html=True)


def show_load_error(exc: Exception) -> None:
    st.error("The model could not be loaded, so predictions are not available right now.")
    st.markdown("**What to check**\n\n"
                "- `models/bag_price_best_model.joblib` exists next to `app.py`.\n"
                "- scikit-learn is the same version that saved the model (see `requirements.txt`).")
    with st.expander("Technical details"):
        st.code(f"{type(exc).__name__}: {exc}")


def select_inputs(art: dict) -> dict:
    opts, (c_lo, c_hi), (w_lo, w_hi) = art["cat_options"], art["ranges"]["Compartments"], art["ranges"]["Weight Capacity (kg)"]
    values: dict = {}
    with st.form("bag_form"):
        section("The look", "🎀")
        a1, a2 = st.columns(2)
        values["Brand"] = a1.selectbox(LABELS["Brand"], opts["Brand"], key="in_brand")
        values["Material"] = a2.selectbox(LABELS["Material"], opts["Material"], key="in_material")
        b1, b2 = st.columns(2)
        values["Style"] = b1.selectbox(LABELS["Style"], opts["Style"], key="in_style")
        values["Color"] = b2.selectbox(LABELS["Color"], opts["Color"], key="in_color")

        section("The details", "🌹")
        d1, d2, d3 = st.columns(3)
        values["Size"] = d1.selectbox(LABELS["Size"], opts["Size"], key="in_size")
        values["Laptop Compartment"] = d2.radio(LABELS["Laptop Compartment"], opts["Laptop Compartment"],
                                                horizontal=True, key="in_laptop")
        values["Waterproof"] = d3.radio(LABELS["Waterproof"], opts["Waterproof"], horizontal=True, key="in_wp")
        e1, e2 = st.columns(2)
        values["Compartments"] = e1.slider(LABELS["Compartments"], int(c_lo), int(c_hi),
                                           int((c_lo + c_hi) // 2), step=1, key="in_comp",
                                           help=f"Whole number from {int(c_lo)} to {int(c_hi)}.")
        # A slider (not a typed number box): it cannot hold an out-of-range value. A typed number box showed e.g. "100"
        # while Streamlit silently kept the previous valid value, so the prediction did not match what the screen showed.
        values["Weight Capacity (kg)"] = e2.slider(LABELS["Weight Capacity (kg)"], float(w_lo), float(w_hi),
                                                   round((w_lo + w_hi) / 2, 1), step=0.5, format="%.1f", key="in_weight",
                                                   help=f"From {w_lo:g} to {w_hi:g} kg, in steps of 0.5.")
        submitted = st.form_submit_button("✨  Predict price", type="primary", use_container_width=True)
    return values if submitted else {}


def show_result(result: dict, art: dict) -> None:
    inp = result["inputs"]
    chips = "".join(f'<span class="chip">{html.escape(LABELS.get(n, n))}: {html.escape(str(inp[n]))}</span>'
                    for n in art["feature_names"])
    st.markdown(
        f'<div class="result-card"><div class="result-label">Estimated price</div>'
        f'<div class="result-price">{result["price"]:,.0f}<small>MAD</small></div>'
        f'<div class="result-label">for the bag below</div><div class="chips">{chips}</div></div>',
        unsafe_allow_html=True)
    if result["constant"]:
        st.markdown('<div class="note"><b>Please read:</b> this model gives the same price for every combination. '
                    'While testing, it found no feature that helped predict the price, so it estimates the average '
                    'price. Changing the inputs will not change the result.</div>', unsafe_allow_html=True)
    st.caption("A single point estimate. No confidence interval is shown because the model does not provide one.")
    st.download_button("⬇️  Download prediction details (CSV)", data=result_csv(result, art),
                       file_name="bag_price_prediction.csv", mime="text/csv", use_container_width=True)


def show_about(art: dict) -> None:
    info = load_info()
    with st.expander("About this model"):
        lines = [f"- Model type: **{art['estimator']}** (a scikit-learn pipeline: preprocessing + regression)."]
        if info.get("usd_to_mad"):
            lines.append(f"- The training prices were in US dollars, converted to MAD at a fixed rate of "
                         f"**1 USD = {info['usd_to_mad']} MAD**. They are not Moroccan market prices.")
        tm, bm = info.get("test_metrics"), info.get("baseline_test_metrics")
        if tm and bm:
            lines.append(f"- On a held-out test set, the average error (MAE) was **{tm['MAE_MAD']:.0f} MAD** and "
                         f"R² was **{tm['R2']:.3f}**. Always guessing the average price gave an MAE of "
                         f"**{bm['MAE_MAD']:.0f} MAD** and R² of **{bm['R2']:.3f}**.")
        lines.append("- Inputs are limited to the ranges seen in training "
                     f"({int(art['ranges']['Compartments'][0])} to {int(art['ranges']['Compartments'][1])} compartments, "
                     f"{art['ranges']['Weight Capacity (kg)'][0]:g} to {art['ranges']['Weight Capacity (kg)'][1]:g} kg).")
        st.markdown("\n".join(lines))


def main() -> None:
    configure_page()          # must be the first Streamlit call
    inject_css()
    show_hero()

    try:
        art = load_artifacts()
    except Exception as exc:                                    # missing file, corrupt file, version problem...
        show_load_error(exc)
        st.stop()

    saved_version = load_info().get("versions", {}).get("scikit_learn")
    if saved_version and saved_version != sklearn.__version__:
        st.warning(f"The model was saved with scikit-learn {saved_version}, but this app runs {sklearn.__version__}. "
                   "Results may be unreliable; install the version in requirements.txt.")

    values = select_inputs(art)
    if values:                                                   # the Predict button was pressed
        errors = validate_inputs(values, art)
        if errors:
            st.session_state.pop("result", None)
            for message in errors:
                st.error(message)
        else:
            try:
                st.session_state["result"] = run_prediction(art, values)
            except Exception as exc:
                st.session_state.pop("result", None)
                st.error("Sorry, the price could not be estimated. Please check the inputs and try again.")
                with st.expander("Technical details"):
                    st.code(f"{type(exc).__name__}: {exc}")

    if "result" in st.session_state:
        show_result(st.session_state["result"], art)

    show_about(art)
    st.markdown(f'<p class="disclaimer">🎀 {html.escape(EDU_NOTE)}</p>', unsafe_allow_html=True)


if __name__ == "__main__":      # Streamlit runs the script as __main__; importing the file (tests) runs nothing
    main()
