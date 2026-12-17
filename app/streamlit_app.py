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

SRC_DIR = Path(__file__).resolve().parents[1] / "src"
sys.path.insert(0, str(SRC_DIR))
APP_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(APP_DIR))

# The guard itself must never be a stale copy from a previous deploy: import it fresh.
sys.modules.pop("module_refresh", None)
from module_refresh import drop_stale_modules, mark_imported  # noqa: E402

# After a redeploy, Streamlit Cloud re-runs this script in the old process; make sure
# the package (and the model loaded through it) and the app's text are the new version.
stale = [drop_stale_modules("housing_price", SRC_DIR), drop_stale_modules("i18n", APP_DIR)]
if any(stale):
    st.cache_data.clear()
    st.cache_resource.clear()

from i18n import LANGUAGES, city_name, t  # noqa: E402

from housing_price.comps import (  # noqa: E402
    AGE_TOLERANCE,
    AREA_TOLERANCE,
    ROOMS_TOLERANCE,
    comparable_deals,
)
from housing_price.config import CITIES, settings  # noqa: E402
from housing_price.model_store import previous_model_in_use  # noqa: E402
from housing_price.predict import load_bundle, load_evaluation, predict_one  # noqa: E402

mark_imported("housing_price")
mark_imported("i18n")

USE_API = os.getenv("HOUSING_USE_API") == "1"
REPO_URL = "https://github.com/Polpoliti/israel-housing-price-model"
# Series colours for the evaluation charts (validated for colour-vision deficiency).
MODE_LABELS = {"with_gush": "With gush", "city_level": "City-level"}
MODE_COLORS = {"with_gush": "#257de0", "city_level": "#f47230", "baseline": "#00b894"}
PROPERTY_TYPES = ["apartment", "garden", "rooftop"]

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

# Design tokens: Swiss-minimal analytics palette (blue for data, amber for "this
# apartment"), IBM Plex Sans + Plex Sans Hebrew, tabular figures for numbers.
NAVY = "#0F172A"  # hero background, brand
INK, MUTED, ACCENT, SOFT = "#0F172A", "#475569", "#1E40AF", "#BFDBFE"
HIGHLIGHT = "#B45309"  # marks this apartment's estimate; 5:1 on white, so text can use it
LINE, SURFACE, PAGE = "#E2E8F0", "#FFFFFF", "#F8FAFC"
# Polarity colours for the explanation chart: the blue/red pair passes the colour-blind
# and contrast checks; totals are a neutral slate so they do not read as a direction.
UP, DOWN, TOTAL, GRID = "#257de0", "#ec4647", "#475569", "#eef1f5"
FONT = "'IBM Plex Sans', 'IBM Plex Sans Hebrew', -apple-system, 'Segoe UI', sans-serif"

# Lucide icons (ISC licence), inlined so the page needs no icon font.
ICONS = {
    "home": '<path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/>'
    '<polyline points="9 22 9 12 15 12 15 22"/>',
    "bulb": '<path d="M15 14c.2-1 .7-1.7 1.5-2.5 1-.9 1.5-2.2 1.5-3.5A6 6 0 0 0 6 8c0 1 .2 '
    '2.2 1.5 3.5.7.7 1.3 1.5 1.5 2.5"/><path d="M9 18h6"/><path d="M10 22h4"/>',
    "data": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M3 5V19A9 3 0 0 0 21 19V5"/>'
    '<path d="M3 12A9 3 0 0 0 21 12"/>',
    "model": '<path d="M22 12h-4l-3 9L9 3l-3 9H2"/>',
    "explain": '<path d="M3 3v18h18"/><path d="M18 17V9"/><path d="M13 17V5"/><path d="M8 17v-3"/>',
}


def icon(name: str, size: int = 18) -> str:
    """Return an inline, decorative (aria-hidden) SVG icon."""
    return (
        f'<svg class="icon" width="{size}" height="{size}" viewBox="0 0 24 24" fill="none" '
        'stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{ICONS[name]}</svg>'
    )


# Precision label thresholds on the held-out median error (%) for the city and mode.
PRECISION_HIGH, PRECISION_MEDIUM = 8.0, 12.0

st.set_page_config(page_title="Israeli Apartment Price Estimator", page_icon="🏠", layout="wide")
st.markdown(
    f"""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Sans+Hebrew:wght@400;500;600;700&display=swap');
html, body, .stApp div, .stApp p, .stApp label, .stApp li, .stApp a, .stApp h1, .stApp h2,
.stApp h3, .stApp h4, .stApp button, .stApp input, .stApp textarea {{ font-family: {FONT}; }}
#MainMenu, footer, header[data-testid="stHeader"] {{ visibility: hidden; height: 0; }}
.stApp {{ background: {PAGE}; }}
.block-container {{ padding-top: 1.4rem; padding-bottom: 2rem; max-width: 1200px; }}
.icon {{ display: inline-block; vertical-align: -0.2em; flex-shrink: 0; }}
a:focus-visible, button:focus-visible, [tabindex]:focus-visible {{
  outline: 2px solid {ACCENT}; outline-offset: 2px; border-radius: 6px; }}

.hero {{ position: relative; overflow: hidden; border-radius: 20px; color: #fff;
        padding: 2rem 2.2rem 1.6rem 2.2rem; margin-bottom: 1.3rem;
        background:
          linear-gradient(rgba(255,255,255,0.045) 1px, transparent 1px) 0 0 / 32px 32px,
          linear-gradient(90deg, rgba(255,255,255,0.045) 1px, transparent 1px) 0 0 / 32px 32px,
          radial-gradient(120% 140% at 100% 0%, #1E40AF 0%, {NAVY} 60%); }}
.eyebrow {{ font-size: 0.75rem; letter-spacing: 0.12em; text-transform: uppercase;
           color: #BFDBFE; font-weight: 600; }}
.hero h1 {{ color: #fff; font-size: 2.3rem; font-weight: 700; margin: 0.35rem 0 0.45rem 0;
           padding: 0; letter-spacing: -0.02em; line-height: 1.15; }}
.hero p {{ color: #CBD5E1; font-size: 1.02rem; line-height: 1.6; margin: 0 0 1.3rem 0;
          max-width: 820px; }}
.hero-kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 0.75rem; }}
.hero-kpi {{ background: rgba(255,255,255,0.06); border: 1px solid rgba(255,255,255,0.12);
            border-radius: 14px; padding: 0.8rem 1rem; backdrop-filter: blur(4px); }}
.hero-kpi .k {{ font-size: 0.75rem; color: #BFDBFE; text-transform: uppercase;
               letter-spacing: 0.06em; font-weight: 600; }}
.hero-kpi .v {{ font-size: 1.5rem; font-weight: 600; color: #fff;
               line-height: 1.35; font-variant-numeric: tabular-nums; }}
.hero-kpi .s {{ font-size: 0.78rem; color: #CBD5E1; }}
.hero-badge {{ display: inline-flex; align-items: center; gap: 0.4rem; font-size: 0.75rem;
  font-weight: 500; color: #E2E8F0; border: 1px solid rgba(226,232,240,0.3);
  border-radius: 999px; padding: 0.15rem 0.65rem; margin-left: 0.6rem; letter-spacing: 0;
  text-transform: none; }}
.hero-badge::before {{ content: ""; width: 7px; height: 7px; border-radius: 50%;
  background: #34D399; box-shadow: 0 0 0 3px rgba(52,211,153,0.2); }}
.hero-foot {{ font-size: 0.8rem; color: #94A3B8; margin-top: 1rem; }}

.step {{ font-size: 0.75rem; font-weight: 600; letter-spacing: 0.08em; text-transform: uppercase;
        color: {ACCENT}; margin-bottom: 0.25rem; }}
.card-title {{ font-weight: 600; color: {INK}; font-size: 1.05rem; margin-bottom: 0.15rem; }}
.card-sub {{ color: {MUTED}; font-size: 0.85rem; margin-bottom: 0.4rem; line-height: 1.5; }}
.result {{ animation: rise 320ms ease-out both; }}
@keyframes rise {{ from {{ opacity: 0; transform: translateY(6px); }} to {{ opacity: 1; }} }}
.price {{ font-size: 3rem; font-weight: 700; color: {INK}; line-height: 1.1;
         letter-spacing: -0.025em; margin: 0.25rem 0 0.15rem 0;
         font-variant-numeric: tabular-nums; }}
.price-sub {{ color: {MUTED}; font-size: 0.92rem; }}
.range-wrap {{ margin: 1.2rem 0 0.2rem 0; }}
.range-bar {{ position: relative; height: 8px; border-radius: 999px;
             background: linear-gradient(90deg, #DBEAFE, {ACCENT} 50%, #DBEAFE); }}
.range-dot {{ position: absolute; top: -6px; left: calc(50% - 10px); width: 20px; height: 20px;
             border-radius: 50%; background: #fff; border: 4px solid {HIGHLIGHT};
             box-shadow: 0 1px 6px rgba(15,23,42,0.25); }}
.range-ends {{ display: flex; justify-content: space-between; color: {MUTED};
              font-size: 0.85rem; margin-top: 0.55rem; }}
.range-ends b {{ color: {INK}; font-weight: 600; }}
.stats {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.75rem;
          margin: 1.25rem 0 0.6rem 0; }}
.stat {{ background: {PAGE}; border: 1px solid {LINE}; border-radius: 12px;
        padding: 0.85rem 1rem; transition: border-color 200ms ease; }}
.stat:hover {{ border-color: #93C5FD; }}
.stat .k {{ color: {MUTED}; font-size: 0.75rem; font-weight: 600; text-transform: uppercase;
           letter-spacing: 0.05em; }}
.stat .v {{ font-size: 1.3rem; font-weight: 600; color: {INK};
           font-variant-numeric: tabular-nums; }}
.stat .s {{ color: {MUTED}; font-size: 0.8rem; }}
.pill {{ display: inline-block; border-radius: 999px; padding: 0.1rem 0.55rem;
        font-size: 0.75rem; font-weight: 600; }}
.pill.up {{ background: #DBEAFE; color: #1E40AF; }}
.pill.down {{ background: #FEE2E2; color: #B91C1C; }}
.tip {{ display: flex; gap: 0.6rem; align-items: flex-start; background: #FFFBEB;
       border: 1px solid #FDE68A; border-radius: 12px; padding: 0.7rem 0.9rem;
       color: #78350F; font-size: 0.86rem; line-height: 1.5; margin: 0.9rem 0 0.5rem 0; }}
.tip .icon {{ color: {HIGHLIGHT}; margin-top: 0.1rem; }}
.note {{ color: {MUTED}; font-size: 0.82rem; line-height: 1.5; }}
.metric-cards {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 0.8rem;
                margin: 0.4rem 0 1rem 0; }}
.metric-card {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 12px;
               padding: 0.9rem 1.05rem; }}
.metric-card .v {{ font-size: 1.8rem; font-weight: 600; color: {INK};
                  font-variant-numeric: tabular-nums; }}
.metric-card .k {{ font-size: 0.86rem; color: {INK}; font-weight: 600; }}
.metric-card .s {{ font-size: 0.8rem; color: {MUTED}; }}
div[data-testid="stVerticalBlockBorderWrapper"] {{ background: {SURFACE}; border-radius: 16px;
  border-color: {LINE}; box-shadow: 0 1px 2px rgba(15,23,42,0.04),
  0 8px 24px -12px rgba(15,23,42,0.08); }}
div[data-testid="stForm"] {{ border: none; padding: 0; }}
button[data-baseweb="tab"] p {{ font-size: 0.95rem; font-weight: 500; }}
.footer {{ display: flex; justify-content: space-between; flex-wrap: wrap; gap: 0.5rem;
          color: {MUTED}; font-size: 0.82rem; border-top: 1px solid {LINE};
          padding-top: 0.9rem; margin-top: 2rem; }}
.footer a {{ color: {ACCENT}; text-decoration: none; font-weight: 500; }}
.nav {{ display: flex; align-items: center; gap: 1.5rem; flex-wrap: wrap; }}
.nav .brand {{ display: inline-flex; align-items: center; gap: 0.5rem; font-weight: 700;
              color: {NAVY}; font-size: 1.02rem; }}
.nav .brand .mark {{ display: inline-grid; place-items: center; width: 30px; height: 30px;
                    border-radius: 8px; background: {NAVY}; color: #fff; }}
.nav .links {{ display: flex; gap: 0.3rem; }}
.nav .links a {{ color: {MUTED}; text-decoration: none; font-size: 0.9rem; font-weight: 500;
                padding: 0.35rem 0.6rem; border-radius: 8px; transition: all 180ms ease; }}
.nav .links a:hover {{ color: {ACCENT}; background: #EFF6FF; }}
.chip-row {{ display: flex; align-items: center; gap: 0.6rem; flex-wrap: wrap;
            margin-top: 0.45rem; }}
.chip {{ border-radius: 999px; padding: 0.15rem 0.65rem; font-size: 0.78rem; font-weight: 600;
        cursor: help; white-space: nowrap; }}
.chip.high {{ background: #DBEAFE; color: #1E40AF; }}
.chip.medium {{ background: #FEF3C7; color: #92400E; }}
.chip.low {{ background: #FEE2E2; color: #B91C1C; }}
.chip-text {{ color: {MUTED}; font-size: 0.8rem; }}
.how {{ background: {SURFACE}; border: 1px solid {LINE}; border-radius: 16px;
       padding: 1.2rem 1.4rem; margin: 0.4rem 0 1.3rem 0; }}
.how-grid {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 1.4rem;
            margin-top: 0.7rem; }}
.how-step {{ color: {MUTED}; font-size: 0.86rem; line-height: 1.55; }}
.how-step b {{ color: {INK}; }}
.how-step .badge {{ display: inline-grid; place-items: center; width: 34px; height: 34px;
                   border-radius: 10px; background: #EFF6FF; color: {ACCENT};
                   margin-bottom: 0.5rem; }}
@media (max-width: 640px) {{
  .block-container {{ padding-left: 0.8rem; padding-right: 0.8rem; padding-top: 1rem; }}
  .hero {{ padding: 1.3rem 1.15rem; border-radius: 16px; }}
  .hero h1 {{ font-size: 1.6rem; }}
  .hero p {{ font-size: 0.95rem; }}
  .hero-kpis {{ grid-template-columns: repeat(2, 1fr); gap: 0.5rem; }}
  .hero-kpi {{ padding: 0.6rem 0.75rem; }}
  .hero-kpi .v {{ font-size: 1.2rem; }}
  .hero-badge {{ display: flex; margin: 0.5rem 0 0 0; width: fit-content; }}
  .price {{ font-size: 2.3rem; }}
  .stats {{ grid-template-columns: 1fr; gap: 0.5rem; }}
  .range-ends {{ flex-direction: column; align-items: center; gap: 0.2rem; text-align: center; }}
  .metric-cards {{ grid-template-columns: 1fr; }}
  .how-grid {{ grid-template-columns: 1fr; gap: 0.9rem; }}
  .nav {{ gap: 0.6rem; }}
  .nav .links a {{ padding: 0.5rem 0.55rem; }}
  .nav .links a {{ min-height: 44px; display: inline-flex; align-items: center; }}
  [data-testid="stButtonGroup"] button {{ min-height: 44px; }}
}}
@media (prefers-reduced-motion: reduce) {{
  *, *::before, *::after {{ animation: none !important; transition: none !important; }}
}}
</style>
""",
    unsafe_allow_html=True,
)


nav_col, lang_col = st.columns([5, 1], vertical_alignment="center")
lang = lang_col.segmented_control(
    "Language",
    list(LANGUAGES),
    default=st.query_params.get("lang", "en") if st.query_params.get("lang") in LANGUAGES else "en",
    format_func=LANGUAGES.get,
    label_visibility="collapsed",
    key="lang",
)
lang = lang or "en"
st.query_params["lang"] = lang
REPO = "https://github.com/Polpoliti/israel-housing-price-model"
nav_col.markdown(
    f"""<div class="nav"><span class="brand"><span class="mark">{icon("home", 17)}</span>
{t("nav_brand", lang)}</span>
<span class="links"><a href="{REPO}" target="_blank">{t("nav_code", lang)}</a>
<a href="https://polpoliti.github.io/israel-housing-price-model/" target="_blank">API</a>
<a href="{REPO}/blob/main/MODEL_CARD.md" target="_blank">{t("nav_card", lang)}</a></span></div>""",
    unsafe_allow_html=True,
)
if lang == "he":
    st.markdown(
        """
<style>
.hero, .stMarkdown, .stSelectbox, .stNumberInput, div[data-testid="stAlert"],
button[data-baseweb="tab"] { direction: rtl; text-align: right;
  font-family: 'IBM Plex Sans Hebrew', 'IBM Plex Sans', sans-serif; }
div[data-baseweb="tab-list"] { direction: rtl; }
.hero-badge { margin-left: 0; margin-right: 0.6rem; }
.nav, .how { direction: rtl; font-family: 'IBM Plex Sans Hebrew', 'IBM Plex Sans', sans-serif; }
.range-wrap, .js-plotly-plot, div[data-testid="stDataFrame"] { direction: ltr; }
</style>
""",
        unsafe_allow_html=True,
    )


def tr(key: str, **values: object) -> str:
    """Text for ``key`` in the selected language."""
    return t(key, lang, **values)


def cname(city: str) -> str:
    """City name in the selected language."""
    return city_name(city, lang)


def fdate(value: pd.Timestamp) -> str:
    """A date in the selected language (day month year)."""
    return f"{value:%d.%m.%Y}" if lang == "he" else f"{value:%d %b %Y}"


def fmonth(value: pd.Timestamp) -> str:
    """A month in the selected language."""
    return f"{value:%m/%Y}" if lang == "he" else f"{value:%b %Y}"


# --- Data, model and helpers ------------------------------------------------------


@st.cache_data
def reference_deals() -> pd.DataFrame:
    """Recent clean deals (since 2023) used for comparisons."""
    deals = pd.read_parquet(settings.models_dir / "reference_deals.parquet")
    deals["ppsqm"] = deals["price"] / deals["area_sqm"]
    return deals


def model_key() -> str:
    """Identify the bundle in use; the cached data below is keyed on it, so it is
    recomputed when a retried release download replaces the fallback model."""
    bundle = load_bundle()
    return f"{bundle['evaluation_file']}|{bundle['trained_until']}"


@st.cache_data
def evaluation(key: str) -> dict:
    """Frozen test-set evaluation (model trained before the test window, see train.py)."""
    return load_evaluation()


@st.cache_data
def deployed_until(key: str) -> str:
    """Date of the latest deal the deployed model was trained on."""
    return load_bundle()["trained_until"]


@st.cache_data
def evaluation_details(key: str) -> dict | None:
    """Deciles, worst misses and outlier sensitivity of the frozen evaluation."""
    path = settings.models_dir / "evaluation" / f"{evaluation(key)['version']}_details.json"
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def backtest_results() -> dict | None:
    """Rolling-origin backtest, if it has been run."""
    path = settings.models_dir / "evaluation" / "backtest.json"
    return json.loads(path.read_text()) if path.exists() else None


@st.cache_data
def gush_options(city: str, lang: str, key: str) -> dict[int, str]:
    """Blocks the live model knows in ``city``, busiest first, labelled with recent prices."""
    known = load_bundle()["gush_by_city"].get(city, set())
    recent = reference_deals()
    recent = recent[(recent["city"] == city) & recent["gush"].isin(known)]
    stats = recent.groupby("gush").agg(n=("price", "size"), ppsqm=("ppsqm", "median"))
    stats = stats.sort_values("n", ascending=False)
    return {
        int(g): t(
            "gush_option", lang, gush=int(g), n=f"{int(row.n):,}", k=f"{row.ppsqm / 1000:,.0f}"
        )
        for g, row in stats.iterrows()
    }


def city_eval(mode: str, city: str) -> dict:
    """Held-out metrics for one city and mode ('with_gush' or 'city_level')."""
    by_city = evaluation(model_key())["by_city"]
    rows = [r for r in by_city if r["mode"] == mode and r["city"] == city]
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
        margin={"l": 8, "r": 16, "t": 36 if fig.layout.showlegend else 8, "b": 8},
        font={"family": FONT, "color": INK, "size": 12.5},
        plot_bgcolor="white",
        paper_bgcolor="white",
        showlegend=bool(fig.layout.showlegend),
        legend={"orientation": "h", "x": 0, "y": 1.0, "yanchor": "bottom", "title_text": ""},
        hoverlabel={"font_family": FONT, "bgcolor": "white"},
    )
    fig.update_xaxes(showgrid=False, zeroline=False, linecolor="#d1d5db", tickfont_color=MUTED)
    fig.update_yaxes(showgrid=True, gridcolor=GRID, zeroline=False, tickfont_color=MUTED)
    return fig


def chart(fig: go.Figure, height: int) -> None:
    """Render a styled chart without the mode bar."""
    st.plotly_chart(style(fig, height), width="stretch", config={"displayModeBar": False})


def half_year(end: str) -> str:
    """'2026-06-30' -> 'H1 2026'."""
    return f"H{1 if int(end[5:7]) <= 6 else 2} {end[:4]}"


def card_header(title: str, subtitle: str = "") -> None:
    """Title (and optional subtitle) at the top of a card."""
    sub = f'<div class="card-sub">{subtitle}</div>' if subtitle else ""
    st.markdown(f'<div class="card-title">{title}</div>{sub}', unsafe_allow_html=True)


def note(text: str) -> None:
    """Render a muted footnote."""
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


# --- Hero ---------------------------------------------------------------------------

ev = evaluation(model_key())
win = ev["windows"]
gush_m = ev["results"]["with_gush"]["lightgbm"]
city_m = ev["results"]["city_level"]["lightgbm"]
total_deals = win["train"]["rows"] + win["test"]["rows"]
test_n = win["test"]["rows"]
live_until = pd.Timestamp(deployed_until(model_key()))
eval_until = pd.Timestamp(win["train"]["end"])
hero_foot = tr(
    "hero_foot",
    start=win["test"]["start"],
    end=win["test"]["end"],
    eval_until=fmonth(eval_until),
    live_until=fdate(live_until),
)
st.markdown(
    f"""
<div class="hero">
  <div class="eyebrow">{tr("eyebrow")}
    <span class="hero-badge" title="{tr("badge_tip")}">
      {tr("badge", date=fdate(live_until))}</span>
  </div>
  <h1>{tr("title")}</h1>
  <p>{tr("lede")}</p>
  <div class="hero-kpis">
    <div class="hero-kpi"><div class="k">{tr("kpi_data")}</div>
      <div class="v">{total_deals:,}</div>
      <div class="s">{tr("kpi_data_sub", date=fmonth(live_until))}</div></div>
    <div class="hero-kpi"><div class="k">{tr("kpi_gush")}</div>
      <div class="v">{gush_m["median_ape"]:.1f}%</div>
      <div class="s">{tr("kpi_gush_sub", n=f"{test_n:,}")}</div></div>
    <div class="hero-kpi"><div class="k">{tr("kpi_city")}</div>
      <div class="v">{city_m["median_ape"]:.1f}%</div>
      <div class="s">{tr("kpi_city_sub")}</div></div>
    <div class="hero-kpi"><div class="k">{tr("kpi_cov")}</div>
      <div class="v">{gush_m["interval_coverage"]:.0f}% · {city_m["interval_coverage"]:.0f}%</div>
      <div class="s">{tr("kpi_cov_sub")}</div></div>
  </div>
  <div class="hero-foot">{hero_foot}</div>
</div>
""",
    unsafe_allow_html=True,
)

newer = previous_model_in_use(load_bundle(), settings.models_dir)
if newer:  # the documented release could not be fetched; say so instead of mixing models
    new_start, new_end = newer.split("_")[1:3]
    st.warning(
        tr(
            "fallback_notice",
            new_start=new_start,
            new_end=new_end,
            start=win["test"]["start"],
            end=win["test"]["end"],
        )
    )

form_col, result_col = st.columns([1, 2.05], gap="medium")

# --- Input form ----------------------------------------------------------------------

with form_col, st.container(border=True):
    st.markdown(f'<div class="step">{tr("step1")}</div>', unsafe_allow_html=True)
    card_header(tr("describe"))
    c1, c2 = st.columns(2)
    city = c1.selectbox(tr("city"), list(CITIES.values()), format_func=cname)
    property_type = c2.selectbox(tr("type"), PROPERTY_TYPES, format_func=lambda v: tr(f"type_{v}"))
    c1, c2 = st.columns(2)
    area = c1.number_input(tr("area"), min_value=20, max_value=400, value=85, step=5)
    rooms = c2.number_input(tr("rooms"), min_value=1.0, max_value=8.0, value=3.5, step=0.5)
    year_built = st.number_input(
        tr("year_built"), min_value=1900, max_value=date.today().year, value=1995, step=1
    )
    options = gush_options(city, lang, model_key())
    gush = st.selectbox(
        tr("gush"),
        list(options),
        index=None,
        format_func=options.get,
        placeholder=tr("gush_placeholder"),
        help=tr("gush_help"),
    )
    govmap = '<a href="https://www.govmap.gov.il" target="_blank">govmap.gov.il</a>'
    note(tr("gush_find", link=govmap, n=f"{len(options):,}", city=cname(city)))

if area / rooms < 8:
    form_col.warning(tr("bad_rooms"))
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
    with result_col, st.spinner(tr("loading")):
        result = get_prediction(payload)
except Exception as exc:  # shown to the user rather than crashing the page
    result_col.error(tr("error", error=exc))
    st.stop()

gush_used = result.get("location_level") == "gush"
status = result.get("gush_status")
if lang == "he" and status in ("unknown", "other_city"):
    other = next(
        (c for c, gs in load_bundle()["gush_by_city"].items() if gush in gs and c != city), ""
    )
    form_col.warning(tr(f"note_{status}", gush=gush, city=cname(city), other=cname(other)))
else:
    for message in result.get("notes", []):
        form_col.warning(message)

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
scope = tr("scope_gush", gush=scope.split()[-1]) if scope.startswith("gush") else cname(city)

mode_key = "with_gush" if gush_used else "city_level"
held_out = city_eval(mode_key, city)
range_cov = held_out["interval_coverage"]
pill = "up" if vs_city >= 0 else "down"
tip = "" if gush_used else f'<div class="tip">{icon("bulb")}<span>{tr("tip")}</span></div>'

summary = tr(
    "summary",
    type=tr(f"type_{property_type}"),
    area=area,
    rooms=f"{rooms:g}",
    year=year_built,
    scope=scope,
)
typical = tr(
    "typical_gush" if gush_used else "typical_city",
    city=cname(city),
    err=f"{held_out['median_ape']:.1f}",
)
err = held_out["median_ape"]
level = "high" if err < PRECISION_HIGH else "medium" if err < PRECISION_MEDIUM else "low"
chip = f'<span class="chip {level}" title="{tr("precision_tip")}">{tr(f"precision_{level}")}</span>'
rank = ordinal(round(percentile)) if lang == "en" else round(percentile)
criteria = tr("criteria", area=round(AREA_TOLERANCE * 100), rooms=f"{ROOMS_TOLERANCE:g}") + tr(
    "criteria_year", lo=int(year_built) - AGE_TOLERANCE, hi=int(year_built) + AGE_TOLERANCE
)

with result_col, st.container(border=True):
    st.markdown(
        f"""
<div class="result">
<div class="step">{tr("step2")}</div>
<div class="price">₪{result["price"]:,.0f}</div>
<div class="price-sub">{summary}</div>
<div class="chip-row">{chip}<span class="chip-text">{typical}</span></div>
<div class="range-wrap">
  <div class="range-bar"><div class="range-dot"></div></div>
  <div class="range-ends">
    <span dir="auto"><b dir="ltr">{fmt_price(result["price_low"])}</b> {tr("low")}</span>
    <span dir="auto">{tr("range", cov=f"{range_cov:.0f}", city=cname(city))}</span>
    <span dir="auto">{tr("high")} <b dir="ltr">{fmt_price(result["price_high"])}</b></span>
  </div>
</div>
<div class="stats">
  <div class="stat"><div class="k">{tr("ppsqm")}</div><div class="v">₪{ppsqm:,.0f}</div>
    <div class="s"><span class="pill {pill}" dir="ltr">{vs_city:+.0f}%</span>
      {tr("vs_median", city=cname(city))}</div></div>
  <div class="stat"><div class="k">{tr("position", city=cname(city))}</div>
    <div class="v">{tr("percentile", rank=rank)}</div>
    <div class="s">{tr("pricier", pct=f"{percentile:.0f}")}</div></div>
  <div class="stat"><div class="k">{tr("comparables")}</div><div class="v">{len(similar):,}</div>
    <div class="s">{tr("comparables_sub", scope=scope)}</div></div>
</div>
{tip}
</div>
""",
        unsafe_allow_html=True,
    )

# --- Explanations ------------------------------------------------------------------------

with st.container(border=True):
    effects = group_effects(result["contributions"])
    base = result["base_price"]
    steps, running = [], base
    for name, pct in effects.items():
        delta = running * pct / 100
        steps.append((name, delta))
        running += delta
    card_header(tr("why_title"), tr("why_sub"))
    labels = [tr("average_deal"), *[tr(f"factor_{s[0]}") for s in steps], tr("this_estimate")]
    fig = go.Figure(
        go.Waterfall(
            orientation="h",
            y=labels,
            measure=["absolute", *["relative"] * len(steps), "total"],
            x=[base, *[s[1] for s in steps], 0],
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
            totals={"marker": {"color": TOTAL}},
            hovertemplate="%{y}: %{text}<extra></extra>",
        )
    )
    fig.update_yaxes(autorange="reversed", showgrid=False, tickfont_color=INK)
    fig.update_xaxes(
        tickprefix="₪",
        tickformat="~s",
        showgrid=True,
        gridcolor=GRID,
        range=[0, max(result["price"], running, base) * 1.32],
    )
    chart(fig, 50 + 44 * len(labels))
    largest = effects.index[0]
    factor = tr(f"factor_{largest}")
    note(
        tr(
            "why_note",
            base=fmt_price(base),
            factor=factor.lower() if lang == "en" else factor,
            pct=f'<span dir="ltr">{effects.iloc[0]:+.0f}%</span>',
        )
    )

st.markdown("")
steps_html = "".join(
    f'<div class="how-step"><span class="badge">{icon(name, 18)}</span><br>{part}</div>'
    for name, part in zip(
        ("data", "model", "explain"),
        tr("how_body", n=f"{total_deals:,}").split("<br><br>"),
        strict=True,
    )
)
st.markdown(
    f'<div class="how"><div class="card-title">{tr("how_title")}</div>'
    f'<div class="how-grid">{steps_html}</div></div>',
    unsafe_allow_html=True,
)

tab_deals, tab_market, tab_eval, tab_model = st.tabs(
    [tr("tab_deals"), tr("tab_market"), tr("tab_eval"), tr("tab_model")]
)

with tab_deals:
    if similar.empty:
        st.info(tr("no_comps"))
    else:
        left, right = st.columns([1.15, 1], gap="medium")
        with left, st.container(border=True):
            card_header(
                tr("where_title"),
                tr("where_sub", n=f"{len(similar):,}", scope=scope, criteria=criteria),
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
            fig.add_vline(x=result["price"] / 1e6, line={"color": HIGHLIGHT, "width": 3})
            label_left = result["price"] / 1e6 > prices.quantile(0.99) * 0.6  # keep it inside
            fig.add_annotation(
                x=result["price"] / 1e6,
                y=1,
                yref="paper",
                text=tr("this_estimate"),
                yanchor="top",
                showarrow=False,
                xanchor="right" if label_left else "left",
                xshift=-6 if label_left else 6,
                bgcolor="rgba(255,255,255,0.9)",
                font={"color": HIGHLIGHT, "size": 12.5},
            )
            fig.update_xaxes(title=tr("sale_price_axis"), range=[0, prices.quantile(0.99) * 1.1])
            fig.update_yaxes(title=tr("deals_axis"))
            chart(fig, 330)
            note(tr("comps_median", price=fmt_price(similar["price"].median())))
        with right, st.container(border=True):
            card_header(tr("recent_title"), tr("recent_sub"))
            latest = similar.sort_values("deal_date", ascending=False).head(9)
            table = pd.DataFrame(
                {
                    tr("col_date"): latest["deal_date"].map(fmonth),
                    tr("col_gush"): latest["gush"].astype(int).astype(str),
                    tr("col_rooms"): latest["rooms"].map("{:g}".format),
                    tr("col_area"): latest["area_sqm"].round().astype(int),
                    tr("col_price"): latest["price"].map(lambda v: f"₪{v:,.0f}"),
                    tr("col_ppsqm"): latest["ppsqm"].map(lambda v: f"{v:,.0f}"),
                }
            )
            st.dataframe(table, hide_index=True, width="stretch", height=35 * (len(table) + 1) + 3)

with tab_market, st.container(border=True):
    card_header(tr("city_title"), tr("city_sub", month=fmonth(recent["deal_date"].max())))
    by_city = recent.groupby("city")["ppsqm"].median().sort_values()
    fig = go.Figure(
        go.Bar(
            x=by_city.values,
            y=[cname(c) for c in by_city.index],
            orientation="h",
            marker_color=[ACCENT if c == city else SOFT for c in by_city.index],
            text=[f"₪{v:,.0f}" for v in by_city.values],
            textposition="outside",
            cliponaxis=False,
            hovertemplate="%{y}: ₪%{x:,.0f} per m²<extra></extra>",
        )
    )
    fig.add_vline(x=ppsqm, line={"color": HIGHLIGHT, "width": 2, "dash": "dot"})
    fig.add_annotation(
        x=ppsqm,
        y=0.02,
        yref="paper",
        yanchor="bottom",
        xanchor="left",
        xshift=6,
        text=tr("city_annotation", value=f"₪{ppsqm:,.0f}"),
        align="left",
        showarrow=False,
        font={"color": HIGHLIGHT},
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
    note(tr("city_note", city=cname(city)))

with tab_eval:
    if lang == "he":
        st.caption(tr("english_only"))
    details, backtest = evaluation_details(model_key()), backtest_results()
    note(
        f"All figures: frozen evaluation on {test_n:,} deals from {win['test']['start']} to "
        f"{win['test']['end']}, scored by models trained only on earlier deals. Blue: with the "
        "gush. Orange: city-level (gush hidden). Hover for exact values."
    )
    rows = pd.DataFrame(ev["by_city"])
    order = (
        rows[rows["mode"] == "with_gush"]
        .sort_values("median_ape", ascending=False)["city"]
        .tolist()
    )
    c1, c2 = st.columns(2, gap="medium")
    with c1, st.container(border=True):
        card_header("Median error by city", "Half of estimates are closer than this")
        fig = go.Figure()
        for mode, label in MODE_LABELS.items():
            part = rows[rows["mode"] == mode].set_index("city").loc[order]
            fig.add_bar(
                y=order,
                x=part["median_ape"],
                orientation="h",
                name=label,
                marker={"color": MODE_COLORS[mode], "cornerradius": 4},
                customdata=np.c_[part["mape"], part["n"]],
                hovertemplate=f"<b>%{{y}}</b> · {label}<br>median error %{{x:.1f}}%<br>"
                "MAPE %{customdata[0]:.1f}% · %{customdata[1]:,} deals<extra></extra>",
            )
        fig.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, showlegend=True)
        fig.update_xaxes(ticksuffix="%", showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
        chart(fig, 420)
    with c2, st.container(border=True):
        card_header(
            "80% range coverage by city",
            "Share of real prices inside the range · dotted line: the 80% target",
        )
        fig = go.Figure()
        fig.add_vline(x=80, line={"color": MUTED, "dash": "dot", "width": 1})
        for mode, label in MODE_LABELS.items():
            part = rows[rows["mode"] == mode].set_index("city").loc[order]
            fig.add_scatter(
                y=order,
                x=part["interval_coverage"],
                mode="markers",
                name=label,
                marker={
                    "color": MODE_COLORS[mode],
                    "size": 11,
                    "line": {"color": "white", "width": 2},
                },
                customdata=part["median_interval_width_pct"],
                hovertemplate=f"<b>%{{y}}</b> · {label}<br>coverage %{{x:.1f}}%<br>"
                "median width %{customdata:.0f}% of the estimate<extra></extra>",
            )
        fig.update_layout(showlegend=True)
        fig.update_xaxes(ticksuffix="%", range=[60, 100], showgrid=True, gridcolor=GRID)
        fig.update_yaxes(showgrid=False)
        chart(fig, 420)

    with st.expander("Show the numbers by city"):
        table = rows.pivot(index="city", columns="mode")
        st.dataframe(
            pd.DataFrame(
                {
                    "Median error, gush": table[("median_ape", "with_gush")].map("{:.1f}%".format),
                    "Median error, city": table[("median_ape", "city_level")].map("{:.1f}%".format),
                    "MAPE, gush": table[("mape", "with_gush")].map("{:.1f}%".format),
                    "MAPE, city": table[("mape", "city_level")].map("{:.1f}%".format),
                    "Coverage, gush": table[("interval_coverage", "with_gush")].map(
                        "{:.1f}%".format
                    ),
                    "Coverage, city": table[("interval_coverage", "city_level")].map(
                        "{:.1f}%".format
                    ),
                    "Deals": table[("n", "with_gush")].astype(int),
                }
            ).loc[order[::-1]],
            width="stretch",
        )

    if details:
        c1, c2 = st.columns(2, gap="medium")
        with c1, st.container(border=True):
            card_header("Error by price decile", "Deciles of the real sale price")
            fig = go.Figure()
            for mode, label in MODE_LABELS.items():
                dec = pd.DataFrame(details["by_true_price_decile"][mode])
                fig.add_scatter(
                    x=dec["decile"],
                    y=dec["median_ape"],
                    mode="lines+markers",
                    name=label,
                    line={"color": MODE_COLORS[mode], "width": 2},
                    marker={"size": 8},
                    customdata=np.c_[dec["price_from"] / 1e6, dec["price_to"] / 1e6, dec["mape"]],
                    hovertemplate=f"{label} · decile %{{x}}<br>"
                    "₪%{customdata[0]:.2f}M to ₪%{customdata[1]:.2f}M<br>"
                    "median error %{y:.1f}% · MAPE %{customdata[2]:.1f}%<extra></extra>",
                )
            fig.update_layout(showlegend=True)
            fig.update_xaxes(title="price decile (1 = cheapest)", dtick=1)
            fig.update_yaxes(ticksuffix="%", rangemode="tozero")
            chart(fig, 320)
            note(
                "Cheap deals have the largest relative error: a fixed error in shekels is a "
                "large share of a small price."
            )
        with c2, st.container(border=True):
            card_header("Bias by predicted price", "Median of estimate ÷ price − 1, with gush")
            dec = pd.DataFrame(details["by_predicted_decile"]["with_gush"])
            fig = go.Figure()
            fig.add_hline(y=0, line={"color": "#9ca3af", "width": 1})
            fig.add_bar(
                x=dec["decile"],
                y=dec["median_bias_pct"],
                marker={"color": ACCENT, "cornerradius": 4},
                customdata=np.c_[dec["price_from"] / 1e6, dec["price_to"] / 1e6],
                hovertemplate="estimates ₪%{customdata[0]:.2f}M to ₪%{customdata[1]:.2f}M"
                "<br>median bias %{y:+.1f}%<extra></extra>",
            )
            fig.update_xaxes(title="predicted price decile", dtick=1)
            fig.update_yaxes(ticksuffix="%", range=[-6, 6], zeroline=False)
            chart(fig, 320)
            note(
                "Grouped by the estimate, which is what a user sees, the median bias stays "
                "within a few percent: no systematic under- or over-pricing."
            )

    if backtest:
        with st.container(border=True):
            card_header(
                "Stability over time: rolling-origin backtest",
                "Each point: trained on all earlier deals, scored on the next half-year",
            )
            bt = pd.DataFrame(
                [
                    {
                        "window": half_year(w["test_end"]),
                        "with_gush": w["with_gush"]["median_ape"],
                        "city_level": w["city_level"]["median_ape"],
                        "baseline": w["baseline_with_gush"]["median_ape"],
                        "n": w["test_rows"],
                        "start": w["test_start"],
                        "end": w["test_end"],
                    }
                    for w in backtest["windows"]
                ]
            )
            fig = go.Figure()
            series = {**MODE_LABELS, "baseline": "Block-median baseline, with gush"}
            for key, label in series.items():
                fig.add_scatter(
                    x=bt["window"],
                    y=bt[key],
                    mode="lines+markers",
                    name=label,
                    line={"color": MODE_COLORS[key], "width": 2},
                    marker={"size": 8},
                    customdata=np.c_[bt["n"], bt["start"], bt["end"]],
                    hovertemplate=f"{label}<br>%{{customdata[1]}} to %{{customdata[2]}}: "
                    "median error %{y:.1f}% (%{customdata[0]:,} deals)<extra></extra>",
                )
            fig.update_layout(showlegend=True)
            fig.update_yaxes(ticksuffix="%", rangemode="tozero")
            chart(fig, 330)
            lo, hi = backtest["summary"]["with_gush_median_ape_range"]
            note(
                f"With the gush, the median error stayed between {lo:.1f}% and {hi:.1f}% across "
                "the windows. Settings were tuned on Jan to Jun 2025, so earlier windows may "
                "look slightly better than truly out-of-sample results."
            )

    if details:
        with st.container(border=True):
            sus = details["suspected_non_market_deals"]
            card_header(
                "The 15 largest misses, with the gush",
                "Likely causes are rule-based flags from the recorded fields, not ground truth",
            )
            misses = pd.DataFrame(details["worst_misses_with_gush"])
            st.dataframe(
                pd.DataFrame(
                    {
                        "Date": misses["date"],
                        "City": misses["city"],
                        "Gush": misses["gush"].astype(str),
                        "m²": misses["area_sqm"].round(0).astype(int),
                        "Rooms": misses["rooms"],
                        "Price": misses["price"].map(fmt_price),
                        "Estimate": misses["pred"].map(fmt_price),
                        "Error": misses["error_pct"].map(lambda v: f"{v:+.0f}%"),
                        "Likely causes": misses["likely_causes"].map("; ".join),
                    }
                ),
                hide_index=True,
                width="stretch",
                height=35 * (len(misses) + 1) + 3,
                column_config={
                    "Date": st.column_config.TextColumn(width=90),
                    "City": st.column_config.TextColumn(width=95),
                    "Gush": st.column_config.TextColumn(width=55),
                    "m²": st.column_config.NumberColumn(width=45),
                    "Rooms": st.column_config.NumberColumn(width=55),
                    "Price": st.column_config.TextColumn(width=70),
                    "Estimate": st.column_config.TextColumn(width=75),
                    "Error": st.column_config.TextColumn(width=65),
                    "Likely causes": st.column_config.TextColumn(
                        width="large", help="Hover a cell to read the full text"
                    ),
                },
            )
            note(
                f"Most large misses are deals priced far below their block. {sus['n_suspect']} "
                f"test deals ({sus['share_pct']:.2f}%) sold for under "
                f"{sus['threshold_of_block_median']:.0%} of their block's median price per m², "
                "most likely non-market sales that the register does not flag. They stay in the "
                f"test set; they add {sus['mape_points_from_suspect']:.1f} points to MAPE "
                f"({sus['mape_without_suspect']:.1f}% without them) and do not change the median "
                f"error ({sus['median_ape_without_suspect']:.1f}% without them)."
            )

with tab_model, st.container(border=True):
    if lang == "he":
        st.caption(tr("english_only"))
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
  <span>{tr("footer_built")}</span>
  <span><a href="{REPO_URL}">{tr("footer_source")}</a></span>
</div>
<div class="note" style="margin-top:0.4rem">{tr("footer_note")}</div>
""",
    unsafe_allow_html=True,
)
