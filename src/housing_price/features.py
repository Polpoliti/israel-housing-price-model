"""Feature engineering shared by training and serving.

Location matters most for price, but the data has no street address. The
``gush`` (cadastral block, typically a few streets) is used as a fine-grained
location. It has thousands of values, so it is target-encoded: each gush gets
the smoothed mean log price per m2 of its *training* deals. The encoder is fit
on the training split only, so test prices never leak into features.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

REFERENCE_DATE = pd.Timestamp("2019-01-01")

CATEGORICAL = ["city", "property_type"]
NUMERIC = [
    "area_sqm",
    "rooms",
    "year_built",
    "building_age",
    "sqm_per_room",
    "months_since_2019",
    "gush_log_ppsqm",
    "gush_deal_count",
]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "log_price"


def add_basic_features(df: pd.DataFrame) -> pd.DataFrame:
    """Add features computed row by row (no fitting required)."""
    out = df.copy()
    deal_date = pd.to_datetime(out["deal_date"])
    out["months_since_2019"] = (deal_date.dt.year - REFERENCE_DATE.year) * 12 + (
        deal_date.dt.month - REFERENCE_DATE.month
    )
    out["building_age"] = (deal_date.dt.year - out["year_built"]).clip(lower=0)
    out["sqm_per_room"] = out["area_sqm"] / out["rooms"]
    for col in CATEGORICAL:
        out[col] = out[col].astype("category")
    if "price" in out:
        out[TARGET] = np.log(out["price"])
    return out


@dataclass
class GushEncoder:
    """Smoothed target encoding of the gush, backing off to the city mean.

    encoded = (n * gush_mean + m * city_mean) / (n + m), on log price per m2,
    where ``n`` is the gush's training deal count and ``m`` the smoothing weight.
    A gush unseen in training gets its city's mean.
    """

    smoothing: float = 20.0
    gush_stats_: pd.DataFrame = field(default_factory=pd.DataFrame)
    city_mean_: pd.Series = field(default_factory=pd.Series)
    global_mean_: float = 0.0

    def fit(self, df: pd.DataFrame) -> GushEncoder:
        """Learn per-gush and per-city means from training rows."""
        y = np.log(df["price"] / df["area_sqm"])
        frame = pd.DataFrame({"gush": df["gush"], "city": df["city"].astype(str), "y": y})
        self.global_mean_ = float(y.mean())
        self.city_mean_ = frame.groupby("city")["y"].mean()
        stats = frame.groupby("gush").agg(
            n=("y", "size"), mean=("y", "mean"), city=("city", "first")
        )
        prior = stats["city"].map(self.city_mean_)
        stats["encoded"] = (stats["n"] * stats["mean"] + self.smoothing * prior) / (
            stats["n"] + self.smoothing
        )
        self.gush_stats_ = stats[["n", "encoded"]]
        return self

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Add ``gush_log_ppsqm`` and ``gush_deal_count`` columns."""
        out = df.copy()
        stats = self.gush_stats_.reindex(out["gush"].to_numpy())
        city_prior = out["city"].astype(str).map(self.city_mean_).fillna(self.global_mean_)
        out["gush_log_ppsqm"] = np.where(
            stats["encoded"].isna(), city_prior, stats["encoded"].to_numpy()
        )
        out["gush_deal_count"] = stats["n"].fillna(0).to_numpy()
        return out


def gush_by_city(df: pd.DataFrame) -> dict[str, set[int]]:
    """Map each city to the set of gushim that appear in its deals."""
    return {
        str(city): set(part["gush"].astype(int))
        for city, part in df.groupby(df["city"].astype(str))
    }


def build_matrix(df: pd.DataFrame, encoder: GushEncoder) -> pd.DataFrame:
    """Return the model feature matrix for ``df`` using a fitted encoder."""
    out = encoder.transform(add_basic_features(df))
    return out[FEATURES]


def time_split(
    df: pd.DataFrame, test_months: int, date_col: str = "deal_date"
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split by time: the last ``test_months`` months of data become the test set.

    A random split would let the model see deals from the same building in the
    same month as the test deal, which overstates accuracy on future deals.
    """
    cutoff = pd.to_datetime(df[date_col]).max() - pd.DateOffset(months=test_months)
    is_test = pd.to_datetime(df[date_col]) > cutoff
    return df.loc[~is_test].copy(), df.loc[is_test].copy()
