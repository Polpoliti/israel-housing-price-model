"""Streamlit demo: price an apartment, see why, and compare with similar recent deals.

The app calls the model in-process by default so it can run on Streamlit
Community Cloud as a single service. With ``HOUSING_USE_API=1`` it calls the
FastAPI service instead (this is how docker compose wires the two containers).
"""

from __future__ import annotations

import json
import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from housing_price.config import CITIES, settings
from housing_price.predict import predict_one

USE_API = os.getenv("HOUSING_USE_API") == "1"
REPO_URL = "https://github.com/Polpoliti/israel-housing-price-model"
TYPE_LABELS = {"apartment": "Apartment", "garden": "Garden apartment", "rooftop": "Rooftop"}

# Model features grouped into the factors a buyer thinks in. SHAP values are
# additive in log space, so a group's effect is the product of its members' effects.
FACTOR_GROUPS = {
    "Location": ["City", "Location (gush price level)", "Location data volume"],
    "Size and layout": ["Area", "Rooms", "m2 per room"],
    "Building age": ["Year built", "Building age"],
    "Property type": ["Property type"],
    "Market timing": ["Deal date (market trend)"],
}

INK = "#1f2937"
MUTED = "#6b7280"
ACCENT = "#1e4e79"
UP = "#2f855a"
DOWN = "#c05621"
FONT = "Inter, -apple-system, Segoe UI, sans-serif"

st.set_page_config(page_title="Israeli Apartment Price Estimator", page_icon="🏠", layout="wide")

st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown, .stText {{ font-family: {FONT}; }}
#MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1180px; }}
h1, h2, h3 {{ color: {INK}; letter-spacing: -0.01em; }}
.hero-title {{ font-size: 2.0rem; font-weight: 700; color: {INK}; margin: 0; }}
.hero-sub {{ color: {MUTED}; font-size: 1.0rem; margin: 0.3rem 0 0.9rem 0; }}
.chips {{ display: flex; gap: 0.5rem; flex-wrap: wrap; margin-bottom: 1.4rem; }}
.chip {{ background: #eef2f7; color: {ACCENT}; border-radius: 999px; padding: 0.25rem 0.75rem;
        font-size: 0.82rem; font-weight: 500; }}
.card {{ border: 1px solid #e5e7eb; border-radius: 14px; padding: 1.3rem 1.5rem;
        background: #ffffff; }}
.label {{ color: {MUTED}; font-size: 0.82rem; font-weight: 500; text-transform: uppercase;
         letter-spacing: 0.04em; }}
.price {{ font-size: 2.6rem; font-weight: 700; color: {INK}; line-height: 1.15; }}
.range-wrap {{ margin: 1.0rem 0 0.3rem 0; }}
.range-bar {{ position: relative; height: 10px; border-radius: 999px;
             background: linear-gradient(90deg, #dbe7f3, {ACCENT}, #dbe7f3); }}
.range-dot {{ position: absolute; top: -5px; left: calc(50% - 10px); width: 20px; height: 20px;
             border-radius: 50%; background: #fff; border: 4px solid {ACCENT}; }}
.range-ends {{ display: flex; justify-content: space-between; color: {MUTED}; font-size: 0.85rem;
              margin-top: 0.45rem; }}
.stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem; margin-top: 1.1rem; }}
.stat {{ background: #f8fafc; border-radius: 10px; padding: 0.75rem 0.9rem; }}
.stat-value {{ font-size: 1.15rem; font-weight: 600; color: {INK}; }}
.stat-note {{ color: {MUTED}; font-size: 0.78rem; }}
.note {{ color: {MUTED}; font-size: 0.82rem; margin-top: 0.8rem; }}
.footer {{ color: {MUTED}; font-size: 0.8rem; border-top: 1px solid #e5e7eb;
          padding-top: 0.9rem; margin-top: 2rem; }}
.footer a {{ color: {ACCENT}; text-decoration: none; }}
div[data-testid="stForm"] {{ border-radius: 14px; border-color: #e5e7eb; }}
</style>
""",
    unsafe_allow_html=True,
)


# --- Data and model ------------------------------------------------------------


@st.cache_data
def reference_deals() -> pd.DataFrame:
    """Recent clean deals used for comparisons."""
    return pd.read_parquet(settings.models_dir / "reference_deals.parquet")


@st.cache_data
def model_metrics() -> dict:
    """Test-set metrics written at training time."""
    return json.loads((settings.models_dir / "metrics.json").read_text())


def get_prediction(payload: dict) -> dict:
    """Call the API or the in-process model with the same payload."""
    if USE_API:
        import httpx

        resp = httpx.post(f"{settings.api_url}/predict", json=payload, timeout=10)
        resp.raise_for_status()
        return resp.json()
    return predict_one(**payload).__dict__


def group_effects(contributions: dict[str, float]) -> pd.Series:
    """Combine per-feature % effects into buyer-facing factors (multiplicatively)."""
    effects = {}
    for group, members in FACTOR_GROUPS.items():
        factor = np.prod([1 + contributions.get(m, 0.0) / 100 for m in members])
        effects[group] = 100 * (factor - 1)
    return pd.Series(effects).sort_values(key=abs, ascending=False)


def fmt_price(value: float) -> str:
    """₪1.23M for millions, ₪850K below."""
    return f"₪{value / 1e6:.2f}M" if value >= 1e6 else f"₪{value / 1e3:.0f}K"


def style(fig: go.Figure, height: int) -> go.Figure:
    """Apply the app's chart style."""
    fig.update_layout(
        height=height,
        margin={"l": 10, "r": 20, "t": 10, "b": 10},
        font={"family": FONT, "color": INK, "size": 13},
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
    )
    fig.update_xaxes(showgrid=True, gridcolor="#f0f2f5", zeroline=False)
    fig.update_yaxes(showgrid=False, zeroline=False)
    return fig


# --- Header ----------------------------------------------------------------------

metrics = model_metrics()
lgbm = metrics["test"]["lightgbm"]
st.markdown(
    f"""
<div class="hero-title">Israeli Apartment Price Estimator</div>
<div class="hero-sub">Estimate what an existing apartment would sell for, and see what drives the
price. Trained on official Tax Authority deal records.</div>
<div class="chips">
  <span class="chip">{metrics["split"]["train_rows"] + metrics["split"]["test_rows"]:,} deals</span>
  <span class="chip">10 largest cities</span>
  <span class="chip">Median error {lgbm["median_ape"]:.1f}% on unseen 2026 deals</span>
  <span class="chip">LightGBM + SHAP</span>
</div>
""",
    unsafe_allow_html=True,
)

form_col, result_col = st.columns([1, 2.1], gap="large")

# --- Input form ---------------------------------------------------------------------

with form_col, st.form("apartment"):
    st.markdown("**Apartment details**")
    city = st.selectbox("City", list(CITIES.values()))
    property_type = st.selectbox("Type", list(TYPE_LABELS), format_func=TYPE_LABELS.get)
    c1, c2 = st.columns(2)
    area = c1.number_input("Area (m²)", min_value=20, max_value=400, value=85, step=5)
    rooms = c2.number_input("Rooms", min_value=1.0, max_value=8.0, value=3.5, step=0.5)
    year_built = st.number_input(
        "Year built", min_value=1900, max_value=date.today().year, value=1995, step=1
    )
    gush_text = st.text_input(
        "Gush (block), optional",
        placeholder="e.g. 6900",
        help="The cadastral block pins down the neighbourhood. "
        "Find it by searching the address on govmap.gov.il.",
    )
    st.form_submit_button("Estimate price", type="primary", width="stretch")

gush = int(gush_text) if gush_text.strip().isdigit() else None
if gush_text.strip() and gush is None:
    form_col.warning("The gush should be a number; it was ignored.")

payload = {
    "city": city,
    "property_type": property_type,
    "area_sqm": float(area),
    "rooms": float(rooms),
    "year_built": int(year_built),
    "gush": gush,
}
try:
    result = get_prediction(payload)
except Exception as exc:  # shown to the user rather than crashing the page
    result_col.error(f"The estimate could not be computed: {exc}")
    st.stop()

# --- Result ---------------------------------------------------------------------------

ref = reference_deals()
recent = ref[ref["deal_date"] >= ref["deal_date"].max() - pd.DateOffset(months=12)]
city_ppsqm = (
    recent.loc[recent["city"] == city, "price"] / recent.loc[recent["city"] == city, "area_sqm"]
).median()
ppsqm = result["price"] / area
vs_city = 100 * (ppsqm / city_ppsqm - 1)

similar = ref[
    (ref["city"] == city)
    & ref["area_sqm"].between(area * 0.8, area * 1.2)
    & ref["rooms"].between(rooms - 1, rooms + 1)
]
scope = city
if gush is not None and (similar["gush"] == gush).sum() >= 10:
    similar, scope = similar[similar["gush"] == gush], f"gush {gush}"

with result_col:
    st.markdown(
        f"""
<div class="card">
  <div class="label">Estimated price</div>
  <div class="price">₪{result["price"]:,.0f}</div>
  <div class="range-wrap">
    <div class="range-bar"><div class="range-dot"></div></div>
    <div class="range-ends"><span>{fmt_price(result["price_low"])}</span>
      <span>Likely range (80% of past estimates fell inside)</span>
      <span>{fmt_price(result["price_high"])}</span></div>
  </div>
  <div class="stats">
    <div class="stat"><div class="label">Per m²</div>
      <div class="stat-value">₪{ppsqm:,.0f}</div>
      <div class="stat-note">{vs_city:+.0f}% vs. {city} median</div></div>
    <div class="stat"><div class="label">Comparable deals</div>
      <div class="stat-value">{len(similar):,}</div>
      <div class="stat-note">in {scope} since 2023</div></div>
    <div class="stat"><div class="label">Market level</div>
      <div class="stat-value">{pd.Timestamp(result["trained_until"]):%b %Y}</div>
      <div class="stat-note">latest data the model learned</div></div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )
    if gush is None:
        st.markdown(
            '<div class="note">Tip: add the gush to move from a city-level to a '
            "neighbourhood-level estimate.</div>",
            unsafe_allow_html=True,
        )

    tab_why, tab_deals, tab_model = st.tabs(
        ["Why this price", "Comparable deals", "About the model"]
    )

    with tab_why:
        effects = group_effects(result["contributions"])
        shown = effects[effects.abs() >= 0.5][::-1]
        fig = go.Figure(
            go.Bar(
                x=shown.values,
                y=shown.index,
                orientation="h",
                marker={"color": [UP if v > 0 else DOWN for v in shown.values]},
                text=[f"{v:+.0f}%" if abs(v) >= 10 else f"{v:+.1f}%" for v in shown.values],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="%{y}: %{x:+.1f}%<extra></extra>",
            )
        )
        span = max(shown.abs().max(), 1)
        fig.update_xaxes(
            range=[min(shown.min(), 0) - 0.3 * span, max(shown.max(), 0) + 0.3 * span],
            ticksuffix="%",
        )
        st.plotly_chart(style(fig, 60 + 48 * len(shown)), width="stretch")
        st.markdown(
            f'<div class="note">Each bar is how much a factor moves the price compared with the '
            f"average deal in the training data ({fmt_price(result['base_price'])}). "
            "Computed with SHAP values from the LightGBM model.</div>",
            unsafe_allow_html=True,
        )

    with tab_deals:
        if similar.empty:
            st.info("No comparable deals in the reference data.")
        else:
            prices = similar["price"] / 1e6
            fig = go.Figure(
                go.Histogram(
                    x=prices,
                    nbinsx=40,
                    marker={"color": "#c7d7e8", "line": {"color": "white", "width": 1}},
                    hovertemplate="₪%{x}M: %{y} deals<extra></extra>",
                )
            )
            fig.add_vline(x=result["price"] / 1e6, line={"color": ACCENT, "width": 3})
            fig.add_annotation(
                x=result["price"] / 1e6,
                y=1,
                yref="paper",
                text="This estimate",
                showarrow=False,
                xanchor="left",
                xshift=6,
                font={"color": ACCENT},
            )
            fig.update_xaxes(title="Sale price (₪M)", range=[0, prices.quantile(0.99) * 1.1])
            fig.update_yaxes(title="Deals")
            st.plotly_chart(style(fig, 320), width="stretch")
            st.markdown(
                f'<div class="note">{len(similar):,} deals in {scope} since 2023 '
                "with ±20% area and "
                f"±1 room. Median {fmt_price(similar['price'].median())}.</div>",
                unsafe_allow_html=True,
            )

    with tab_model:
        rows = {
            "Median price/m² of the block × area": "median_ppsqm",
            "Ridge regression": "ridge",
            "LightGBM (this model)": "lightgbm",
        }
        table = pd.DataFrame(
            {
                "Model": list(rows),
                "Median error": [f"{metrics['test'][k]['median_ape']:.1f}%" for k in rows.values()],
                "MAPE": [f"{metrics['test'][k]['mape']:.1f}%" for k in rows.values()],
                "Within 10%": [f"{metrics['test'][k]['within_10pct']:.0f}%" for k in rows.values()],
            }
        )
        st.dataframe(table, hide_index=True, width="stretch")
        split = metrics["split"]
        st.markdown(
            f"""
**How it was tested.** The model was trained on {split["train_rows"]:,} deals up to
{split["test_start"][:7]} and tested on the next {split["test_rows"]:,} deals
({split["test_start"]} to {split["test_end"]}), which it never saw. A time-based split
measures how well it prices *future* deals.

**Data.** Whole-apartment sales of existing apartments in Israel's 10 largest cities since 2019,
from the Israel Tax Authority register. Partial shares, bulk deals and pre-sales are excluded.

**Limitations.** The register has no address, floor or condition, so two apartments in the
same block can differ more than the model knows. Accuracy is best in mid-market cities
(about 8% MAPE in Holon and Petah Tikva) and weakest in Jerusalem (16%).
"""
        )

st.markdown(
    f"""
<div class="footer">Built by Ariel Politi ·
<a href="{REPO_URL}">Source code and methodology</a> ·
Data: Israel Tax Authority via over.org.il · Not financial advice.</div>
""",
    unsafe_allow_html=True,
)
