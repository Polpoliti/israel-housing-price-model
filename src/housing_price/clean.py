"""Turn raw Tax Authority records into a clean table of whole-apartment sales.

The register mixes many deal types (offices, parking, land, partial shares).
The rules below keep only deals where the reported amount is the market price
of one whole apartment. Every rule is logged with the number of rows it drops,
so the filtering is auditable.
"""

from __future__ import annotations

import argparse
import logging
from pathlib import Path

import pandas as pd

from housing_price.config import CITIES, settings
from housing_price.ingest import raw_path
from housing_price.validate import CLEAN_SCHEMA, RAW_COLUMNS, RAW_SCHEMA

logger = logging.getLogger(__name__)

PROPERTY_TYPES = {
    "דירה בבית קומות": "apartment",
    "דירת גן": "garden",
    "דירת גג": "rooftop",
}

AREA_RANGE = (20, 400)
ROOMS_RANGE = (1, 8)
PRICE_RANGE = (200_000, 40_000_000)
PPSQM_RANGE = (3_000, 200_000)


def load_raw(cities: dict[int, str] | None = None) -> pd.DataFrame:
    """Read and schema-check the cached raw CSV of every configured city."""
    frames = []
    for code in cities or CITIES:
        path = raw_path(code)
        if not path.exists():
            raise FileNotFoundError(f"{path} is missing, run `make data` first")
        df = pd.read_csv(path, dtype=str, usecols=RAW_COLUMNS, encoding="utf-8-sig")
        RAW_SCHEMA.validate(df)
        # The source filter matches substrings (code 70 also returns 7000, 8700, ...),
        # so keep only the exact settlement code.
        frames.append(df.loc[df["settlement_code"] == str(code)])
    return pd.concat(frames, ignore_index=True)


def _drop(df: pd.DataFrame, mask: pd.Series, reason: str) -> pd.DataFrame:
    """Drop rows where ``mask`` is True and log how many went."""
    logger.info("%-45s -%7d rows (%d left)", reason, int(mask.sum()), int((~mask).sum()))
    return df.loc[~mask]


def drop_incomplete_months(df: pd.DataFrame, min_share: float = 0.5) -> pd.DataFrame:
    """Drop trailing months whose deal count is below ``min_share`` of the typical month.

    Deals reach the register weeks or months after signing, so the last months
    of any snapshot are incomplete and skewed toward deals that were reported fast.
    """
    months = df["deal_date"].dt.to_period("M")
    counts = months.value_counts().sort_index()
    typical = counts.iloc[-13:-1].median() if len(counts) > 1 else counts.iloc[0]
    last_complete = counts.index[-1]
    while counts.get(last_complete, 0) < min_share * typical:
        last_complete -= 1
    return _drop(df, months > last_complete, f"reporting lag (after {last_complete})")


def clean(raw: pd.DataFrame, min_year: int | None = None) -> pd.DataFrame:
    """Apply the cleaning rules and return a typed, validated frame."""
    min_year = min_year if min_year is not None else settings.min_deal_year
    df = pd.DataFrame(
        {
            "deal_date": pd.to_datetime(raw["deal_date"], format="%d/%m/%Y", errors="coerce"),
            "city_code": pd.to_numeric(raw["settlement_code"], errors="coerce"),
            "gush": pd.to_numeric(raw["gush"], errors="coerce"),
            "chelka": pd.to_numeric(raw["chelka"], errors="coerce"),
            "sub_chelka": pd.to_numeric(raw["sub_chelka"], errors="coerce"),
            "property_type": raw["deal_nature"].map(PROPERTY_TYPES),
            "portion": pd.to_numeric(raw["portion"], errors="coerce"),
            "area_sqm": pd.to_numeric(raw["asset_area"], errors="coerce"),
            "rooms": pd.to_numeric(raw["room_num"], errors="coerce"),
            "year_built": pd.to_numeric(raw["year_built"], errors="coerce"),
            "price": pd.to_numeric(raw["deal_amount"], errors="coerce"),
        }
    )
    logger.info("raw rows: %d", len(df))

    too_old = df["deal_date"].isna() | (df["deal_date"].dt.year < min_year)
    df = _drop(df, too_old, f"before {min_year}")
    df = _drop(df, df["property_type"].isna(), "not an apartment type")
    df = _drop(df, df["portion"].ne(1.0), "partial share of the unit")
    df = _drop(df, df["gush"].isna() | df["gush"].le(0), "missing gush (parcel block)")

    # Bulk deals: one contract covering several units reports the same total amount
    # on every unit, so the per-unit price is unknown.
    bulk = df.duplicated(["gush", "chelka", "deal_date", "price"], keep=False)
    df = _drop(df, bulk, "bulk deal (several units, one amount)")

    df = _drop(df, ~df["area_sqm"].between(*AREA_RANGE), f"area outside {AREA_RANGE} m2")
    # Half rooms are common in Israel (3.5 rooms); 0 means "not reported".
    df = _drop(df, ~df["rooms"].between(*ROOMS_RANGE), f"rooms outside {ROOMS_RANGE}")
    df = _drop(df, ~df["price"].between(*PRICE_RANGE), f"price outside {PRICE_RANGE}")

    df = df.assign(price_per_sqm=df["price"] / df["area_sqm"])
    df = _drop(df, ~df["price_per_sqm"].between(*PPSQM_RANGE), "price per m2 implausible")

    # Pre-sales ("on paper"): the building is completed after the deal. They include
    # subsidised programmes (e.g. Dira Behanacha) priced below market, which cannot be
    # told apart in the data, so the model is scoped to existing apartments.
    presale = df["year_built"].between(df["deal_date"].dt.year + 1, df["deal_date"].dt.year + 5)
    df = _drop(df, presale, "pre-sale (built after the deal year)")

    # year_built = 0 or far in the future means unknown; keep the row, blank the value.
    bad_year = ~df["year_built"].between(1900, df["deal_date"].dt.year + 5)
    df.loc[bad_year, "year_built"] = float("nan")
    logger.info("year_built unknown on %d rows (kept, set to NaN)", int(bad_year.sum()))

    df = drop_incomplete_months(df)
    df = df.drop(columns="portion").sort_values("deal_date").reset_index(drop=True)
    df[["area_sqm", "rooms", "price", "year_built"]] = df[
        ["area_sqm", "rooms", "price", "year_built"]
    ].astype(float)
    df[["city_code", "gush"]] = df[["city_code", "gush"]].astype(int)
    df["city"] = df["city_code"].map(CITIES)
    return CLEAN_SCHEMA.validate(df)


def run(out: Path | None = None) -> Path:
    """Load raw data, clean it and write ``data/processed/deals.parquet``."""
    out = out or settings.processed_dir / "deals.parquet"
    out.parent.mkdir(parents=True, exist_ok=True)
    df = clean(load_raw())
    df.to_parquet(out, index=False)
    logger.info("wrote %d clean deals to %s", len(df), out)
    return out


def main() -> None:
    """CLI entry point: ``python -m housing_price.clean``."""
    argparse.ArgumentParser(description=__doc__).parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run()


if __name__ == "__main__":
    main()
