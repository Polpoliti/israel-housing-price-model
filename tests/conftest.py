import numpy as np
import pandas as pd
import pytest


def make_raw_row(**overrides) -> dict:
    """One valid raw row in the source's string format."""
    row = {
        "settlement_code": "5000",
        "settlement": "תל אביב -יפו",
        "gush": "6900",
        "chelka": "10",
        "sub_chelka": "001",
        "deal_date": "15/03/2024",
        "deal_amount": "3000000",
        "deal_nature": "דירה בבית קומות",
        "portion": "1.000",
        "year_built": "1990",
        "asset_area": "80",
        "room_num": "3",
    }
    row.update(overrides)
    return row


@pytest.fixture
def raw_factory():
    """Build a raw frame from row overrides; each row gets a distinct sub_chelka."""

    def _make(rows: list[dict]) -> pd.DataFrame:
        out = []
        for i, overrides in enumerate(rows):
            out.append(make_raw_row(**{"sub_chelka": f"{i:03d}", **overrides}))
        return pd.DataFrame(out)

    return _make


@pytest.fixture
def clean_deals() -> pd.DataFrame:
    """A synthetic clean deals table: 2 cities, 24 months, prices driven by area and gush."""
    rng = np.random.default_rng(0)
    n = 2000
    gush = rng.choice([100, 101, 102, 200, 201], size=n)
    city = np.where(gush < 200, "Tel Aviv-Yafo", "Haifa")
    base = np.where(gush < 200, 45_000, 17_000) * (1 + (gush % 100) * 0.1)
    area = rng.uniform(40, 150, size=n)
    dates = pd.Timestamp("2023-01-01") + pd.to_timedelta(rng.integers(0, 730, size=n), unit="D")
    price = base * area * rng.lognormal(0, 0.1, size=n)
    return pd.DataFrame(
        {
            "deal_date": dates,
            "city_code": np.where(city == "Haifa", 4000, 5000),
            "city": city,
            "gush": gush,
            "chelka": 1,
            "sub_chelka": np.arange(n),
            "property_type": "apartment",
            "area_sqm": area,
            "rooms": np.clip(np.round(area / 25), 1, 8),
            "year_built": rng.integers(1960, 2024, size=n).astype(float),
            "price": price,
            "price_per_sqm": price / area,
        }
    ).sort_values("deal_date", ignore_index=True)
