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
# additive in log space, so a group's effect is the product of its members' effects,
# and base price x all group effects = the estimate exactly.
FACTOR_GROUPS = {
    "Location": ["City", "Location (gush price level)", "Location data volume"],
    "Size and layout": ["Area", "Rooms", "m2 per room"],
    "Building age": ["Year built", "Building age"],
    "Property type": ["Property type"],
    "Market timing": ["Deal date (market trend)"],
}

NAVY = "#0f2a44"
INK, MUTED, ACCENT, SOFT = "#1f2937", "#6b7280", "#1e4e79", "#c7d7e8"
UP, DOWN, GRID = "#2f855a", "#c05621", "#eef1f5"
FONT = "Inter, -apple-system, Segoe UI, sans-serif"

st.set_page_config(page_title="Israeli Apartment Price Estimator", page_icon="🏠", layout="wide")
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');
html, body, [class*="css"], .stMarkdown, button, input {{ font-family: {FONT}; }}
#MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; height: 0; }}
.block-container {{ padding-top: 1.6rem; padding-bottom: 2rem; max-width: 1200px; }}

.hero {{ background: linear-gradient(135deg, {NAVY} 0%, #1e4e79 100%); border-radius: 18px;
        padding: 1.8rem 2.1rem 1.5rem 2.1rem; color: #fff; margin-bottom: 1.3rem; }}
.eyebrow {{ font-size: 0.78rem; letter-spacing: 0.12em; text-transform: uppercase;
           color: #9fc3e6; font-weight: 600; }}
.hero h1 {{ color: #fff; font-size: 2.1rem; font-weight: 800; margin: 0.25rem 0 0.4rem 0;
           padding: 0; letter-spacing: -0.02em; }}
.hero p {{ color: #d6e4f2; font-size: 1.0rem; margin: 0 0 1.2rem 0; max-width: 820px; }}
.hero-kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.7rem; }}
.hero-kpi {{ background: rgba(255,255,255,0.08); border: 1px solid rgba(255,255,255,0.14);
            border-radius: 12px; padding: 0.7rem 0.95rem; }}
.hero-kpi .k {{ font-size: 0.72rem; color: #9fc3e6; text-transform: uppercase;
               letter-spacing: 0.06em; font-weight: 600; }}
.hero-kpi .v {{ font-size: 1.45rem; font-weight: 700; color: #fff; line-height: 1.3; }}
.hero-kpi .s {{ font-size: 0.75rem; color: #b9cfe4; }}

.step {{ font-size: 0.74rem; font-weight: 700; letter-spacing: 0.08em; text-transform: uppercase;
        color: {ACCENT}; margin-bottom: 0.2rem; }}
.card-title {{ font-weight: 600; color: {INK}; font-size: 1.0rem; margin-bottom: 0.1rem; }}
.card-sub {{ color: {MUTED}; font-size: 0.82rem; margin-bottom: 0.4rem; }}
.price {{ font-size: 2.9rem; font-weight: 800; color: {INK}; line-height: 1.1;
         letter-spacing: -0.02em; margin: 0.2rem 0 0.1rem 0; }}
.price-sub {{ color: {MUTED}; font-size: 0.9rem; }}
.range-wrap {{ margin: 1.1rem 0 0.2rem 0; }}
.range-bar {{ position: relative; height: 10px; border-radius: 999px;
             background: linear-gradient(90deg, #dbe7f3, {ACCENT}, #dbe7f3); }}
.range-dot {{ position: absolute; top: -5px; left: calc(50% - 10px); width: 20px; height: 20px;
             border-radius: 50%; background: #fff; border: 4px solid {ACCENT};
             box-shadow: 0 1px 4px rgba(15,42,68,0.25); }}
.range-ends {{ display: flex; justify-content: space-between; color: {MUTED};
              font-size: 0.84rem; margin-top: 0.5rem; }}
.range-ends b {{ color: {INK}; font-weight: 600; }}
.stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.7rem;
          margin: 1.2rem 0 0.6rem 0; }}
.stat {{ background: #f6f9fc; border-radius: 12px; padding: 0.8rem 0.95rem; }}
.stat .k {{ color: {MUTED}; font-size: 0.72rem; font-weight: 600; text-transform: uppercase;
           letter-spacing: 0.05em; }}
.stat .v {{ font-size: 1.25rem; font-weight: 700; color: {INK}; }}
.stat .s {{ color: {MUTED}; font-size: 0.78rem; }}
.pill {{ display: inline-block; border-radius: 999px; padding: 0.1rem 0.55rem;
        font-size: 0.75rem; font-weight: 600; }}
.pill.up {{ background: #e6f4ec; color: {UP}; }}
.pill.down {{ background: #fbeee5; color: {DOWN}; }}
.tip {{ background: #f6f9fc; border-radius: 10px; padding: 0.6rem 0.85rem; color: {MUTED};
       font-size: 0.84rem; margin: 0.9rem 0 0.5rem 0; }}
.note {{ color: {MUTED}; font-size: 0.8rem; line-height: 1.45; }}
.metric-cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem;
                margin: 0.4rem 0 1rem 0; }}
.metric-card {{ border: 1px solid #e5e7eb; border-radius: 12px; padding: 0.9rem 1.05rem; }}
.metric-card .v {{ font-size: 1.8rem; font-weight: 800; color: {INK}; }}
.metric-card .k {{ font-size: 0.86rem; color: {INK}; font-weight: 600; }}
.metric-card .s {{ font-size: 0.78rem; color: {MUTED}; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ border-radius: 16px; border-color: #e5e7eb; }}
div[data-testid="stForm"] {{ border: none; padding: 0; }}
button[data-baseweb="tab"] p {{ font-size: 0.95rem; font-weight: 500; }}
.footer {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;
          color: {MUTED}; font-size: 0.8rem; border-top: 1px solid #e5e7eb;
          padding-top: 0.9rem; margin-top: 2rem; }}
.footer a {{ color: {ACCENT}; text-decoration: none; font-weight: 500; }}
</style>
""",
    unsafe_allow_html=True,
)


# --- Data, model and helpers ------------------------------------------------------


@st.cache_data
def reference_deals() -> pd.DataFrame:
    """Recent clean deals (since 2023) used for comparisons."""
    deals = pd.read_parquet(settings.models_dir / "reference_deals.parquet")
    deals["ppsqm"] = deals["price"] / deals["area_sqm"]
    return deals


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


def ordinal(n: int) -> str:
    """Return ``n`` with its English ordinal suffix, e.g. 1 -> "1st", 12 -> "12th"."""
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def fmt_price(value: float) -> str:
    """₪1.23M for millions, ₪850K below."""
    return f"₪{value / 1e6:.2f}M" if abs(value) >= 1e6 else f"₪{value / 1e3:.0f}K"


def style(fig: go.Figure, height: int) -> go.Figure:
    """Apply the app's chart style."""
    fig.update_layout(
        height=height,
        margin={"l": 8, "r": 16, "t": 8, "b": 8},
        font={"family": FONT, "color": INK, "size": 12.5},
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=False,
        hoverlabel={"font_family": FONT, "bgcolor": "white"},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#d1d5db", tickfont_color=MUTED)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, tickfont_color=MUTED)
    return fig


def chart(fig: go.Figure, height: int) -> None:
    """Render a styled chart without the mode bar."""
    st.plotly_chart(style(fig, height), width="stretch", config={"displayModeBar": False})


def card_header(title: str, subtitle: str = "") -> None:
    """Title (and optional subtitle) at the top of a card."""
    sub = f'<div class="card-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="card-title">{title}</div>{sub}', unsafe_allow_html=True)


def note(text: str) -> None:
    """Render a muted footnote."""
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


# --- Hero ---------------------------------------------------------------------------

metrics = model_metrics()
lgbm = metrics["test"]["lightgbm"]
split = metrics["split"]
st.markdown(
    f"""
<div class="hero">
  <div class="eyebrow">Machine learning · LightGBM + SHAP · Israel Tax Authority data</div>
  <h1>Israeli Apartment Price Estimator</h1>
  <p>Estimate what an existing apartment in one of Israel's 10 largest cities would sell for,
  see exactly what drives the price, and compare it with real recent deals.</p>
  <div class="hero-kpis">
    <div class="hero-kpi"><div class="k">Training data</div>
      <div class="v">{split["train_rows"] + split["test_rows"]:,}</div>
      <div class="s">real deals, 2019-2026</div></div>
    <div class="hero-kpi"><div class="k">Median error</div>
      <div class="v">{lgbm["median_ape"]:.1f}%</div>
      <div class="s">on {split["test_rows"]:,} unseen 2026 deals</div></div>
    <div class="hero-kpi"><div class="k">Within 10%</div>
      <div class="v">{lgbm["within_10pct"]:.0f}%</div>
      <div class="s">of test-set estimates</div></div>
    <div class="hero-kpi"><div class="k">vs. best baseline</div>
      <div class="v">{metrics["test"]["ridge"]["mape"] - lgbm["mape"]:.1f} pt</div>
      <div class="s">lower MAPE than regression</div></div>
  </div>
</div>
""",
    unsafe_allow_html=True,
)

form_col, result_col = st.columns([1, 2.05], gap="medium")

# --- Input form ----------------------------------------------------------------------

with form_col, st.container(border=True), st.form("apartment"):
    st.markdown('<div class="step">Step 1</div>', unsafe_allow_html=True)
    card_header("Describe the apartment")
    c1, c2 = st.columns(2)
    city = c1.selectbox("City", list(CITIES.values()))
    property_type = c2.selectbox("Type", list(TYPE_LABELS), format_func=TYPE_LABELS.get)
    c1, c2 = st.columns(2)
    area = c1.number_input("Area (m²)", min_value=20, max_value=400, value=85, step=5)
    rooms = c2.number_input("Rooms", min_value=1.0, max_value=8.0, value=3.5, step=0.5)
    c1, c2 = st.columns(2)
    year_built = c1.number_input(
        "Year built", min_value=1900, max_value=date.today().year, value=1995, step=1
    )
    gush_text = c2.text_input(
        "Gush (optional)",
        placeholder="e.g. 6900",
        help="The cadastral block pins down the neighbourhood. "
        "Find it by searching the address on govmap.gov.il.",
    )
    st.form_submit_button("Estimate price", type="primary", width="stretch")

with form_col, st.container(border=True):
    card_header("How it works")
    st.markdown(
        f"""
<div class="note" style="font-size:0.84rem; padding-bottom:0.6rem">
<b>1. Data.</b> {split["train_rows"] + split["test_rows"]:,} official sales of existing
apartments since 2019, cleaned of partial shares, bulk deals and pre-sales.<br><br>
<b>2. Model.</b> LightGBM, tuned with Optuna and tested on the most recent 6 months it never
saw, so the error reflects how it prices <i>future</i> deals.<br><br>
<b>3. Explanation.</b> SHAP splits every estimate into the contribution of each factor.
</div>
""",
        unsafe_allow_html=True,
    )

gush = int(gush_text) if gush_text.strip().isdigit() else None
if gush_text.strip() and gush is None:
    form_col.warning("The gush should be a number; it was ignored.")
if area / rooms < 8:
    form_col.warning("Under 8 m² per room is not realistic; please check area and rooms.")
    st.stop()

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

gush_used = result.get("location_level") == "gush"
for note in result.get("notes", []):
    form_col.warning(note)

# --- Numbers for the result card ------------------------------------------------------

ref = reference_deals()
recent = ref[ref["deal_date"] >= ref["deal_date"].max() - pd.DateOffset(months=12)]
city_recent = recent[recent["city"] == city]
ppsqm = result["price"] / area
vs_city = 100 * (ppsqm / city_recent["ppsqm"].median() - 1)
percentile = 100 * (city_recent["ppsqm"] < ppsqm).mean()

similar = ref[
    (ref["city"] == city)
    & ref["area_sqm"].between(area * 0.8, area * 1.2)
    & ref["rooms"].between(rooms - 1, rooms + 1)
]
scope = city
if gush_used and (similar["gush"] == gush).sum() >= 10:
    similar, scope = similar[similar["gush"] == gush], f"gush {gush}"

pill = "up" if vs_city >= 0 else "down"
tip = (
    ""
    if gush_used
    else '<div class="tip">💡 Add the <b>gush</b> to move from a city-level to a '
    "neighbourhood-level estimate. Location is the biggest driver of price.</div>"
)

with result_col, st.container(border=True):
    st.markdown(
        f"""
<div class="step">Step 2 · Your estimate</div>
<div class="price">₪{result["price"]:,.0f}</div>
<div class="price-sub">{TYPE_LABELS[property_type]} · {area} m² · {rooms:g} rooms · built
{year_built} · {scope}</div>
<div class="range-wrap">
  <div class="range-bar"><div class="range-dot"></div></div>
  <div class="range-ends"><span><b>{fmt_price(result["price_low"])}</b> low</span>
    <span>Likely range · 80% of past estimates fell inside</span>
    <span>high <b>{fmt_price(result["price_high"])}</b></span></div>
</div>
<div class="stats">
  <div class="stat"><div class="k">Price per m²</div><div class="v">₪{ppsqm:,.0f}</div>
    <div class="s"><span class="pill {pill}">{vs_city:+.0f}%</span> vs. {city} median</div></div>
  <div class="stat"><div class="k">Position in {city}</div>
    <div class="v">{ordinal(round(percentile))} percentile</div>
    <div class="s">pricier per m² than {percentile:.0f}% of deals</div></div>
  <div class="stat"><div class="k">Comparable deals</div><div class="v">{len(similar):,}</div>
    <div class="s">in {scope} since 2023</div></div>
</div>
{tip}
""",
        unsafe_allow_html=True,
    )

# --- Explanations ------------------------------------------------------------------------

with result_col, st.container(border=True):
    effects = group_effects(result["contributions"])
    base = result["base_price"]
    steps, running = [], base
    for name, pct in effects.items():
        delta = running * pct / 100
        steps.append((name, delta))
        running += delta
    card_header(
        "Why this price: from the average deal to this estimate",
        "Each step shows how much one factor adds or removes, in shekels "
        "(SHAP values from the LightGBM model)",
    )
    fig = go.Figure(
        go.Waterfall(
            orientation="v",
            x=[
                label.replace(" ", "<br>", 1)
                for label in ["Average deal", *[s[0] for s in steps], "This estimate"]
            ],
            measure=["absolute", *["relative"] * len(steps), "total"],
            y=[base, *[s[1] for s in steps], 0],
            text=[
                fmt_price(base),
                *[("+" if d >= 0 else "−") + fmt_price(abs(d)) for _, d in steps],
                fmt_price(result["price"]),
            ],
            textposition="outside",
            cliponaxis=False,
            connector={"line": {"color": "#d1d5db", "dash": "dot"}},
            increasing={"marker": {"color": UP}},
            decreasing={"marker": {"color": DOWN}},
            totals={"marker": {"color": ACCENT}},
            hovertemplate="%{x}: %{text}<extra></extra>",
        )
    )
    fig.update_yaxes(
        tickprefix="₪", tickformat="~s", range=[0, max(result["price"], running, base) * 1.18]
    )
    chart(fig, 300)
    largest = effects.index[0]
    note(
        f"The average deal in the training data is {fmt_price(base)}. For this apartment, "
        f"<b>{largest.lower()}</b> matters most ({effects.iloc[0]:+.0f}%). Effects multiply, "
        "so their order changes the shekel size of each step but not the final estimate."
    )

st.markdown("")
tab_deals, tab_market, tab_model = st.tabs(["Comparable deals", "City prices", "About the model"])

with tab_deals:
    if similar.empty:
        st.info("No comparable deals in the reference data.")
    else:
        left, right = st.columns([1.15, 1], gap="medium")
        with left, st.container(border=True):
            card_header(
                "Where this estimate sits",
                f"{len(similar):,} deals in {scope} since 2023 with ±20% area and ±1 room",
            )
            prices = similar["price"] / 1e6
            fig = go.Figure(
                go.Histogram(
                    x=prices,
                    nbinsx=35,
                    marker={"color": SOFT, "line": {"color": "white", "width": 1}},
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
            chart(fig, 330)
            note(f"Median of these deals: {fmt_price(similar['price'].median())}.")
        with right, st.container(border=True):
            card_header("Most recent comparable deals", "Official records, newest first")
            latest = similar.sort_values("deal_date", ascending=False).head(9)
            table = pd.DataFrame(
                {
                    "Date": latest["deal_date"].dt.strftime("%b %Y"),
                    "Gush": latest["gush"].astype(int).astype(str),
                    "Rooms": latest["rooms"].map("{:g}".format),
                    "m²": latest["area_sqm"].round().astype(int),
                    "Price": latest["price"].map(lambda v: f"₪{v:,.0f}"),
                    "₪/m²": latest["ppsqm"].map(lambda v: f"{v:,.0f}"),
                }
            )
            st.dataframe(table, hide_index=True, width="stretch", height=35 * (len(table) + 1) + 3)

with tab_market, st.container(border=True):
    card_header(
        "Median price per m² by city",
        f"Deals in the last 12 months of data, to {recent['deal_date'].max():%B %Y}",
    )
    by_city = recent.groupby("city")["ppsqm"].median().sort_values()
    fig = go.Figure(
        go.Bar(
            x=by_city.values,
            y=by_city.index,
            orientation="h",
            marker_color=[ACCENT if c == city else SOFT for c in by_city.index],
            text=[f"₪{v:,.0f}" for v in by_city.values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: ₪%{x:,.0f} per m²<extra></extra>",
        )
    )
    fig.add_vline(x=ppsqm, line={"color": INK, "width": 2, "dash": "dot"})
    fig.add_annotation(
        x=ppsqm,
        y=0.02,
        yref="paper",
        yanchor="bottom",
        xanchor="left",
        xshift=6,
        text=f"This estimate<br>₪{ppsqm:,.0f}/m²",
        align="left",
        showarrow=False,
        font={"color": INK},
    )
    fig.update_xaxes(
        tickprefix="₪",
        tickformat="~s",
        showgrid=True,
        gridcolor=GRID,
        range=[0, max(by_city.max(), ppsqm) * 1.18],
    )
    fig.update_yaxes(showgrid=False)
    chart(fig, 420)
    note(f"{city} is highlighted. The dotted line is this apartment's estimated price per m².")

with tab_model, st.container(border=True):
    test = metrics["test"]
    st.markdown(
        f"""
<div class="metric-cards">
  <div class="metric-card"><div class="k">Median price/m² of the block</div>
    <div class="v">{test["median_ppsqm"]["mape"]:.1f}%</div>
    <div class="s">MAPE · simple baseline</div></div>
  <div class="metric-card"><div class="k">Ridge regression</div>
    <div class="v">{test["ridge"]["mape"]:.1f}%</div>
    <div class="s">MAPE · linear baseline</div></div>
  <div class="metric-card" style="border-color:{ACCENT}; background:#f6f9fc">
    <div class="k">LightGBM (this model)</div>
    <div class="v" style="color:{ACCENT}">{lgbm["mape"]:.1f}%</div>
    <div class="s">MAPE · median error {lgbm["median_ape"]:.1f}%</div></div>
</div>
""",
        unsafe_allow_html=True,
    )
    st.markdown(
        f"""
**How it was tested.** The model was trained on {split["train_rows"]:,} deals up to
{split["test_start"][:7]} and tested on the next {split["test_rows"]:,} deals
({split["test_start"]} to {split["test_end"]}), which it never saw. A time-based split
measures how well it prices *future* deals, which is how it would be used.

**Data.** Whole-apartment sales of existing apartments in Israel's 10 largest cities since 2019,
from the Israel Tax Authority register. Partial shares, bulk deals and pre-sales are excluded.

**Limitations.** The register has no address, floor or condition, so two apartments in the
same block can differ more than the model knows. Accuracy is best in mid-market cities
(about 8% MAPE in Holon and Petah Tikva) and weakest in Jerusalem (16%).
"""
    )

st.markdown(
    f"""
<div class="footer">
  <span>Built by Ariel Politi · Python, LightGBM, SHAP, FastAPI, Streamlit</span>
  <span><a href="{REPO_URL}">Source code and methodology →</a></span>
</div>
<div class="note" style="margin-top:0.4rem">Data: Israel Tax Authority via over.org.il.
An estimate, not a valuation or financial advice.</div>
""",
    unsafe_allow_html=True,
)
