"""Comparable recent deals shown next to an estimate.

Comparables are a sanity check for the user, not an input to the model. They are
matched on what the register records: city (or gush), property type, area, rooms
and building age. Without the age filter, a 1995 building was compared mostly with
new buildings sold at completion, which sell at a premium.
"""

from __future__ import annotations

import pandas as pd

AREA_TOLERANCE = 0.2  # +-20% area
ROOMS_TOLERANCE = 1.0  # +-1 room
AGE_TOLERANCE = 15  # +-15 years of construction
MIN_GUSH_DEALS = 10  # narrow to the gush only when it has this many comparables


def comparable_deals(
    ref: pd.DataFrame,
    city: str,
    property_type: str,
    area_sqm: float,
    rooms: float,
    year_built: int | None = None,
    gush: int | None = None,
) -> tuple[pd.DataFrame, str]:
    """Return matching deals and the scope they cover (the city or the gush)."""
    mask = (
        (ref["city"] == city)
        & (ref["property_type"] == property_type)
        & ref["area_sqm"].between(area_sqm * (1 - AREA_TOLERANCE), area_sqm * (1 + AREA_TOLERANCE))
        & ref["rooms"].between(rooms - ROOMS_TOLERANCE, rooms + ROOMS_TOLERANCE)
    )
    if year_built is not None:
        mask &= ref["year_built"].between(year_built - AGE_TOLERANCE, year_built + AGE_TOLERANCE)
    similar = ref[mask]
    if gush is not None and (similar["gush"] == gush).sum() >= MIN_GUSH_DEALS:
        return similar[similar["gush"] == gush], f"gush {gush}"
    return similar, city


def criteria_text(year_built: int | None) -> str:
    """Human-readable matching rule, shown under the comparables."""
    parts = ["same type", f"±{AREA_TOLERANCE:.0%} area", f"±{ROOMS_TOLERANCE:g} room"]
    if year_built is not None:
        parts.append(f"built {year_built - AGE_TOLERANCE}-{year_built + AGE_TOLERANCE}")
    return ", ".join(parts)
