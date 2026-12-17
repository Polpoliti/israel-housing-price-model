"""Load the trained bundle and turn one apartment description into a price + explanation.

Explanations use LightGBM's built-in SHAP values (``pred_contrib=True``), which
are exact for tree models and fast enough to compute per request. The model
predicts log price, so a contribution ``c`` multiplies the price by ``exp(c)``.
"""

from __future__ import annotations

import json
import math
import threading
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from housing_price.config import BUNDLE_NAME, settings
from housing_price.features import CATEGORICAL, FEATURES, build_matrix
from housing_price.model_store import read_pointer, resolve_bundle_path

FEATURE_LABELS = {
    "city": "City",
    "property_type": "Property type",
    "area_sqm": "Area",
    "rooms": "Rooms",
    "year_built": "Year built",
    "building_age": "Building age",
    "sqm_per_room": "m2 per room",
    "months_since_2019": "Deal date (market trend)",
    "gush_log_ppsqm": "Location (gush price level)",
    "gush_deal_count": "Location data volume",
}


@dataclass
class Prediction:
    """Model output for one apartment."""

    price: float
    price_low: float
    price_high: float
    base_price: float
    contributions: dict[str, float]  # feature -> multiplicative effect in percent
    trained_until: str
    gush_status: str = "not_provided"  # not_provided | used | unknown | other_city
    location_level: str = "city"  # "gush" when the gush was used, otherwise "city"
    notes: list[str] = field(default_factory=list)


def resolve_gush(city: str, gush: int | None, bundle: dict) -> tuple[int | None, str, str | None]:
    """Check a user-supplied gush against the gushim seen in training for ``city``.

    Returns ``(gush_to_use, status, note)``. A gush the model has never seen in this
    city is dropped (``gush_to_use`` is None), so the estimate is explicitly city-level
    instead of silently looking like a gush-level one. Gush numbers are national, so a
    gush from another city would otherwise pull in that city's price level.
    """
    if gush is None:
        return None, "not_provided", None
    by_city: dict[str, set[int]] = bundle["gush_by_city"]
    if gush in by_city.get(city, set()):
        return gush, "used", None
    owners = sorted(c for c, gushim in by_city.items() if c != city and gush in gushim)
    if owners:
        note = (
            f"Gush {gush} is in {', '.join(owners)}, not {city}; "
            "it was ignored and the estimate is city-level."
        )
        return None, "other_city", note
    note = f"Gush {gush} was not found in {city}; the estimate is city-level."
    return None, "unknown", note


# When the release model could not be fetched, the committed model is served and the
# download is retried after this many seconds, instead of for the life of the process.
FALLBACK_RETRY_SECONDS = 600
_bundles: dict[Path | None, tuple[dict, float]] = {}
_bundles_lock = threading.Lock()


def load_bundle(path: Path | None = None) -> dict:
    """Load the deployed bundle once: the committed one, or the release a pointer names.

    A fallback to the committed model (release download failed) is kept only for
    ``FALLBACK_RETRY_SECONDS``; then the release is tried again.
    """
    with _bundles_lock:
        cached = _bundles.get(path)
        if cached is not None and time.monotonic() < cached[1]:
            return cached[0]
        resolved = path or resolve_bundle_path(settings.models_dir)
        if not resolved.exists():
            raise FileNotFoundError(f"{resolved} is missing, run `make train` first")
        bundle = joblib.load(resolved)
        fallback = (
            path is None
            and resolved == settings.models_dir / BUNDLE_NAME
            and read_pointer(settings.models_dir) is not None
        )
        expires = time.monotonic() + FALLBACK_RETRY_SECONDS if fallback else math.inf
        _bundles[path] = (bundle, expires)
        return bundle


load_bundle.cache_clear = _bundles.clear  # type: ignore[attr-defined]


def load_evaluation(bundle: dict | None = None) -> dict:
    """Read the frozen test-set evaluation that the bundle points to.

    These metrics come from a model trained only on deals before the test window;
    the deployed model in the bundle was refit afterwards on all data.
    """
    bundle = bundle or load_bundle()
    path = settings.models_dir / "evaluation" / bundle["evaluation_file"]
    return json.loads(path.read_text())


def to_frame(
    city: str,
    property_type: str,
    area_sqm: float,
    rooms: float,
    year_built: int | None,
    gush: int | None,
    deal_date: date | None,
    bundle: dict,
) -> pd.DataFrame:
    """Build a one-row frame shaped like the clean training data."""
    # The model knows the market only up to its training cutoff; later dates are clamped.
    cutoff = pd.Timestamp(bundle["trained_until"])
    when = min(pd.Timestamp(deal_date) if deal_date else cutoff, cutoff)
    row = pd.DataFrame(
        {
            "deal_date": [when],
            "city": [city],
            "gush": [gush if gush is not None else -1],
            "property_type": [property_type],
            "area_sqm": [float(area_sqm)],
            "rooms": [float(rooms)],
            "year_built": [float(year_built) if year_built else np.nan],
        }
    )
    return row


def predict_one(
    city: str,
    property_type: str,
    area_sqm: float,
    rooms: float,
    year_built: int | None = None,
    gush: int | None = None,
    deal_date: date | None = None,
    bundle: dict | None = None,
) -> Prediction:
    """Estimate the price of one apartment and explain the estimate."""
    bundle = bundle or load_bundle()
    gush, gush_status, note = resolve_gush(city, gush, bundle)
    frame = to_frame(city, property_type, area_sqm, rooms, year_built, gush, deal_date, bundle)
    x = build_matrix(frame, bundle["encoder"])
    for col in CATEGORICAL:  # same category codes as in training
        x[col] = pd.Categorical(x[col].astype(str), categories=bundle["categories"][col])

    # City-level inputs use the model trained with every gush hidden (decision 19).
    model = bundle["model"] if gush_status == "used" else bundle["city_model"]
    contrib = model.predict(x, pred_contrib=True)[0]  # one value per feature + bias
    log_price = float(contrib.sum())
    price = float(np.exp(log_price))
    # Split-conformal range for this city and mode (calibrated on held-out months).
    lo, hi = bundle["intervals"].bounds(city, "gush" if gush_status == "used" else "city")
    contributions = {
        FEATURE_LABELS[f]: float(100 * (np.exp(c) - 1))
        for f, c in zip(FEATURES, contrib[:-1], strict=True)
    }
    return Prediction(
        price=price,
        price_low=price * float(np.exp(lo)),
        price_high=price * float(np.exp(hi)),
        base_price=float(np.exp(contrib[-1])),
        contributions=dict(sorted(contributions.items(), key=lambda kv: -abs(kv[1]))),
        trained_until=bundle["trained_until"],
        gush_status=gush_status,
        location_level="gush" if gush_status == "used" else "city",
        notes=[note] if note else [],
    )
