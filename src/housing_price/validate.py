"""Schema checks for raw and clean data with pandera.

``RAW_SCHEMA`` checks that the source still has the columns and formats the
pipeline expects (it fails loudly if the publisher changes the file).
``CLEAN_SCHEMA`` checks the business rules applied by ``clean``.
"""

from __future__ import annotations

import pandera.pandas as pa

RAW_COLUMNS = [
    "settlement_code",
    "settlement",
    "gush",
    "chelka",
    "sub_chelka",
    "deal_date",
    "deal_amount",
    "deal_nature",
    "portion",
    "year_built",
    "asset_area",
    "room_num",
]

RAW_SCHEMA = pa.DataFrameSchema(
    {
        "settlement_code": pa.Column(str, pa.Check.str_matches(r"^\d+$")),
        "gush": pa.Column(str, nullable=True),
        "deal_date": pa.Column(str, pa.Check.str_matches(r"^\d{2}/\d{2}/\d{4}$")),
        "deal_amount": pa.Column(str, pa.Check.str_matches(r"^\d+(\.\d+)?$"), nullable=True),
        "deal_nature": pa.Column(str, nullable=True),
        "portion": pa.Column(str, nullable=True),
        "year_built": pa.Column(str, nullable=True),
        "asset_area": pa.Column(str, nullable=True),
        "room_num": pa.Column(str, nullable=True),
    },
    strict=False,  # extra source columns (scrape metadata) are allowed and ignored
    coerce=False,
)

CLEAN_SCHEMA = pa.DataFrameSchema(
    {
        "deal_date": pa.Column("datetime64[ns]"),
        "city_code": pa.Column(int),
        "gush": pa.Column(int, pa.Check.gt(0)),
        "property_type": pa.Column(str, pa.Check.isin(["apartment", "garden", "rooftop"])),
        "area_sqm": pa.Column(float, pa.Check.in_range(20, 400)),
        "rooms": pa.Column(float, pa.Check.in_range(1, 8)),
        "year_built": pa.Column(float, pa.Check.in_range(1900, 2035), nullable=True),
        "price": pa.Column(float, pa.Check.in_range(200_000, 40_000_000)),
        "price_per_sqm": pa.Column(float, pa.Check.in_range(3_000, 200_000)),
    },
    unique=["gush", "chelka", "sub_chelka", "deal_date", "price"],
    strict=False,
    coerce=True,
)
