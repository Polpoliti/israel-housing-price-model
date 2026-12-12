"""Streamlit demo: price an apartment, see why, and compare with similar recent deals.

The app calls the model in-process by default so it can run on Streamlit
Community Cloud as a single service. With ``HOUSING_USE_API=1`` it calls the
FastAPI service instead (this is how docker compose wires the two containers).
"""

from __future__ import annotations

import os
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from module_refresh import drop_stale_modules, mark_imported  # noqa: E402

# After a redeploy, Streamlit Cloud re-runs this script in the old process; make sure
# the package (and the model loaded through it) is the new version.
if drop_stale_modules("housing_price", SRC_DIR):
    st.cache_data.clear()
    st.cache_resource.clear()

from housing_price.comps import comparable_deals, criteria_text  # noqa: E402
from housing_price.config import CITIES, settings  # noqa: E402
from housing_price.predict import load_bundle, load_evaluation, predict_one  # noqa: E402

mark_imported("housing_price")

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
.hero-foot {{ font-size: 0.78rem; color: #9fc3e6; margin-top: 0.9rem; }}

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
def evaluation() -> dict:
    """Frozen test-set evaluation (model trained before the test window, see train.py)."""
    return load_evaluation()


@st.cache_data
def deployed_until() -> str:
    """Date of the latest deal the deployed model was trained on."""
    return load_bundle()["trained_until"]


@st.cache_data
def gush_options(city: str) -> dict[int, str]:
    """Blocks the live model knows in ``city``, busiest first, labelled with recent prices."""
    known = load_bundle()["gush_by_city"].get(city, set())
    recent = reference_deals()
    recent = recent[(recent["city"] == city) & recent["gush"].isin(known)]
    stats = recent.groupby("gush").agg(n=("price", "size"), ppsqm=("ppsqm", "median"))
    stats = stats.sort_values("n", ascending=False)
    return {
        int(g): f"{int(g)} · {int(row.n):,} deals · ₪{row.ppsqm / 1000:,.0f}K/m²"
        for g, row in stats.iterrows()
    }


def city_eval(mode: str, city: str) -> dict:
    """Held-out metrics for one city and mode ('with_gush' or 'city_level')."""
    rows = [r for r in evaluation()["by_city"] if r["mode"] == mode and r["city"] == city]
    return rows[0]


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

ev = evaluation()
win = ev["windows"]
gush_m = ev["results"]["with_gush"]["lightgbm"]
city_m = ev["results"]["city_level"]["lightgbm"]
total_deals = win["train"]["rows"] + win["test"]["rows"]
test_n = win["test"]["rows"]
live_until = pd.Timestamp(deployed_until())
eval_until = pd.Timestamp(win["train"]["end"])
st.markdown(
    f"""
<div class="hero">
  <div class="eyebrow">Machine learning · LightGBM + SHAP · Israel Tax Authority data</div>
  <h1>Israeli Apartment Price Estimator</h1>
  <p>Estimate what an existing apartment in one of Israel's 10 largest cities would sell for,
  see exactly what drives the price, and compare it with real recent deals.</p>
  <div class="hero-kpis">
    <div class="hero-kpi"><div class="k">Data</div>
      <div class="v">{total_deals:,}</div>
      <div class="s">real deals, 2019 to {live_until:%b %Y}</div></div>
    <div class="hero-kpi"><div class="k">Median error · with gush</div>
      <div class="v">{gush_m["median_ape"]:.1f}%</div>
      <div class="s">on {test_n:,} unseen deals</div></div>
    <div class="hero-kpi"><div class="k">Median error · city only</div>
      <div class="v">{city_m["median_ape"]:.1f}%</div>
      <div class="s">same deals, no gush entered</div></div>
    <div class="hero-kpi"><div class="k">80% range coverage</div>
      <div class="v">{gush_m["interval_coverage"]:.0f}% · {city_m["interval_coverage"]:.0f}%</div>
      <div class="s">with gush · city only</div></div>
  </div>
  <div class="hero-foot">Tested on deals from {win["test"]["start"]} to {win["test"]["end"]}
  with a model trained only on earlier deals (up to {eval_until:%b %Y}). The live model was
  then retrained on all deals through {live_until:%d %b %Y}.</div>
</div>
""",
    unsafe_allow_html=True,
)

form_col, result_col = st.columns([1, 2.05], gap="medium")

# --- Input form ----------------------------------------------------------------------

with form_col, st.container(border=True):
    st.markdown('<div class="step">Step 1</div>', unsafe_allow_html=True)
    card_header("Describe the apartment")
    c1, c2 = st.columns(2)
    city = c1.selectbox("City", list(CITIES.values()))
    property_type = c2.selectbox("Type", list(TYPE_LABELS), format_func=TYPE_LABELS.get)
    c1, c2 = st.columns(2)
    area = c1.number_input("Area (m²)", min_value=20, max_value=400, value=85, step=5)
    rooms = c2.number_input("Rooms", min_value=1.0, max_value=8.0, value=3.5, step=0.5)
    year_built = st.number_input(
        "Year built", min_value=1900, max_value=date.today().year, value=1995, step=1
    )
    options = gush_options(city)
    gush = st.selectbox(
        "Block (gush), optional",
        list(options),
        index=None,
        format_func=options.get,
        placeholder="Not sure: city-level estimate",
        help="The cadastral block pins down the neighbourhood and makes the estimate much "
        "more precise. Type to search. To find yours, search the address on "
        "govmap.gov.il and read the gush (גוש) number.",
    )
    st.markdown(
        '<div class="note">Find your gush: search the address on '
        '<a href="https://www.govmap.gov.il" target="_blank">govmap.gov.il</a>. '
        f"Listed: {len(options):,} blocks in {city} with deals since 2023.</div>",
        unsafe_allow_html=True,
    )

with form_col, st.container(border=True):
    card_header("How it works")
    st.markdown(
        f"""
<div class="note" style="font-size:0.84rem; padding-bottom:0.6rem">
<b>1. Data.</b> {total_deals:,} official whole-apartment
sales since 2019, including new buildings sold at completion; partial shares, bulk deals and
pre-sales are excluded.<br><br>
<b>2. Model.</b> LightGBM, tuned with Optuna and tested on the most recent 6 months it never
saw, so the error reflects how it prices <i>future</i> deals.<br><br>
<b>3. Explanation.</b> SHAP splits every estimate into the contribution of each factor.
</div>
""",
        unsafe_allow_html=True,
    )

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

similar, scope = comparable_deals(
    ref, city, property_type, area, rooms, int(year_built), gush if gush_used else None
)

mode_key = "with_gush" if gush_used else "city_level"
held_out = city_eval(mode_key, city)
range_cov = held_out["interval_coverage"]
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
<div class="price-sub" style="font-size:0.8rem">Typical error for {
            "gush-level" if gush_used else "city-level"
        } estimates in {city}: {held_out["median_ape"]:.1f}% (median, held-out deals)</div>
<div class="range-wrap">
  <div class="range-bar"><div class="range-dot"></div></div>
  <div class="range-ends"><span><b>{fmt_price(result["price_low"])}</b> low</span>
    <span>80% range · {range_cov:.0f}% of held-out {city} deals fell inside</span>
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
                f"{len(similar):,} deals in {scope} since 2023: {criteria_text(int(year_built))}",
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
    res = ev["results"]

    def model_card(key: str, title: str, sub: str, highlight: bool = False) -> str:
        g, c = res["with_gush"][key], res["city_level"][key]
        style = f' style="border-color:{ACCENT}; background:#f6f9fc"' if highlight else ""
        color = f' style="color:{ACCENT}"' if highlight else ""
        return (
            f'<div class="metric-card"{style}><div class="k">{title}</div>'
            f'<div class="v"{color}>{g["mape"]:.1f}%</div>'
            f'<div class="s">MAPE with gush · {c["mape"]:.1f}% city-level · {sub}</div></div>'
        )

    st.markdown(
        '<div class="metric-cards">'
        + model_card("median_ppsqm", "Block median, trend-adjusted", "baseline")
        + model_card("ridge", "Ridge regression", "baseline")
        + model_card("lightgbm", "LightGBM (this model)", "main model", highlight=True)
        + "</div>",
        unsafe_allow_html=True,
    )
    gush_cities = sorted(
        (r for r in ev["by_city"] if r["mode"] == "with_gush"), key=lambda r: r["mape"]
    )
    best, worst = gush_cities[0], gush_cities[-1]
    st.markdown(
        f"""
**How it was tested.** Every number on this page comes from one frozen evaluation: a model
trained only on the {win["train"]["rows"]:,} deals up to {win["train"]["end"]}, scored on the
next {test_n:,} deals ({win["test"]["start"]} to {win["test"]["end"]}), which it never saw.
Each deal is scored twice: with its gush, and with the gush hidden, as when a user leaves it
empty. The live model uses the same settings, retrained afterwards on all deals through
{live_until:%d %b %Y}; it is not re-scored, because it has seen the test months.

**Likely range.** Split-conformal: a model trained before {win["calibration"]["start"]} was
scored on {win["calibration"]["start"]} to {win["calibration"]["end"]}, and its errors (in log
space, so the range can be asymmetric) give the 80% range per city and per mode. On the test
deals the range held {gush_m["interval_coverage"]:.0f}% of prices with the gush and
{city_m["interval_coverage"]:.0f}% at city level.

**Data.** Whole-apartment sales in Israel's 10 largest cities since 2019, from the Israel Tax
Authority register, including new buildings sold at completion. Partial shares, bulk deals and
pre-sales are excluded. Years of construction before 1990 are mostly recorded by decade.

**Limitations.** The register has no address, floor or condition, so two apartments in the
same block can differ more than the model knows. Accuracy with the gush is best in
{best["city"]} ({best["mape"]:.1f}% MAPE) and weakest in {worst["city"]}
({worst["mape"]:.1f}%). Tree models cannot extrapolate the market trend: every date after
{live_until:%b %Y} is priced at the {live_until:%b %Y} market level.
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
