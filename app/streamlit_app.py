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

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from housing_price.config import CITIES, settings
from housing_price.predict import predict_one

USE_API = os.getenv("HOUSING_USE_API") == "1"
TYPE_LABELS = {"apartment": "Apartment", "garden": "Garden apartment", "rooftop": "Rooftop"}

st.set_page_config(page_title="Israeli Apartment Price Estimator", page_icon="🏠", layout="wide")


@st.cache_data
def reference_deals() -> pd.DataFrame:
    """Recent clean deals used for the comparison chart."""
    return pd.read_parquet(settings.models_dir / "reference_deals.parquet")


def get_prediction(payload: dict) -> dict:
    """Call the API or the in-process model with the same payload."""
    if USE_API:
        import httpx

        resp = httpx.post(f"{settings.api_url}/predict", json=payload, timeout=10)
        resp.raise_for_status()
        return resp.json()
    return predict_one(**payload).__dict__


st.title("Israeli Apartment Price Estimator")
st.caption(
    "LightGBM model trained on Israel Tax Authority deal records for 10 large cities. "
    "[Source code](https://github.com/polpoliti/israel-housing-price-model) · Not financial advice."
)

with st.sidebar:
    st.header("Apartment")
    city = st.selectbox("City", list(CITIES.values()))
    property_type = st.selectbox("Type", list(TYPE_LABELS), format_func=TYPE_LABELS.get)
    area = st.number_input("Area (m²)", min_value=20, max_value=400, value=85, step=5)
    rooms = st.number_input("Rooms", min_value=1.0, max_value=8.0, value=3.5, step=0.5)
    year_known = st.checkbox("I know the year built", value=True)
    year_built = (
        st.number_input("Year built", 1900, date.today().year, 1995) if year_known else None
    )
    gush_text = st.text_input(
        "Gush (block) number, optional",
        help="The cadastral block sharpens the location. Find it on govmap.gov.il "
        "by searching the address.",
    )
    gush = int(gush_text) if gush_text.strip().isdigit() else None
    go_btn = st.button("Estimate price", type="primary", use_container_width=True)

if not go_btn:
    st.info("Describe an apartment in the sidebar and press **Estimate price**.")
    st.stop()

payload = {
    "city": city,
    "property_type": property_type,
    "area_sqm": float(area),
    "rooms": float(rooms),
    "year_built": int(year_built) if year_built else None,
    "gush": gush,
}
try:
    result = get_prediction(payload)
except Exception as exc:  # shown to the user rather than crashing the page
    st.error(f"Prediction failed: {exc}")
    st.stop()

col1, col2, col3 = st.columns(3)
col1.metric("Estimated price", f"₪{result['price']:,.0f}")
col2.metric(
    "Likely range (80%)", f"₪{result['price_low'] / 1e6:.2f}M – {result['price_high'] / 1e6:.2f}M"
)
col3.metric("Price per m²", f"₪{result['price'] / area:,.0f}")
st.caption(
    f"Market level as of {result['trained_until']} (the model's training cutoff). "
    "The range is where 80% of test-set deals fell relative to their prediction."
)
if gush is None:
    st.warning("No gush given: location is estimated at the city level, so the range is wider.")

left, right = st.columns(2)

with left:
    st.subheader("Why this price")
    contrib = pd.Series(result["contributions"]).head(8)[::-1]
    fig = go.Figure(
        go.Bar(
            x=contrib.values,
            y=contrib.index,
            orientation="h",
            marker_color=["#c0392b" if v < 0 else "#2e7d32" for v in contrib.values],
            text=[f"{v:+.1f}%" for v in contrib.values],
            textposition="outside",
            cliponaxis=False,
        )
    )
    span = max(abs(contrib.min()), abs(contrib.max()), 1)
    fig.update_xaxes(
        range=[min(contrib.min(), 0) - 0.35 * span, max(contrib.max(), 0) + 0.35 * span]
    )
    fig.update_layout(
        xaxis_title=f"Effect on price in % vs. average deal (₪{result['base_price']:,.0f})",
        height=380,
        margin={"l": 10, "r": 30, "t": 10, "b": 40},
    )
    st.plotly_chart(fig, use_container_width=True)
    st.caption("SHAP values: how much each feature moved the estimate up or down.")

with right:
    st.subheader("Similar recent deals")
    ref = reference_deals()
    similar = ref[
        (ref["city"] == city)
        & ref["area_sqm"].between(area * 0.8, area * 1.2)
        & ref["rooms"].between(rooms - 1, rooms + 1)
    ]
    if gush is not None and (similar["gush"] == gush).sum() >= 10:
        similar = similar[similar["gush"] == gush]
        scope = f"gush {gush}"
    else:
        scope = city
    if similar.empty:
        st.write("No similar deals in the reference data.")
    else:
        fig = px.scatter(
            similar,
            x="deal_date",
            y="price",
            opacity=0.4,
            labels={"deal_date": "Deal date", "price": "Price (₪)"},
            hover_data=["area_sqm", "rooms", "year_built"],
        )
        fig.add_hline(
            y=result["price"], line_dash="dash", line_color="#c0392b", annotation_text="Estimate"
        )
        fig.update_layout(height=380, margin={"l": 10, "r": 10, "t": 10, "b": 40})
        st.plotly_chart(fig, use_container_width=True)
        st.caption(
            f"{len(similar):,} deals in {scope} since 2023 with ±20% area and ±1 room. "
            f"Median ₪{similar['price'].median():,.0f}."
        )
