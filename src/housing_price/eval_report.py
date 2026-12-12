"""Detailed breakdown of the frozen evaluation, for the app's "Model evaluation" tab.

Reads the frozen test predictions (models trained before the test window) and
writes ``models/evaluation/<version>_details.json`` with:

- error, bias and interval coverage by true-price decile, in both modes,
- bias by predicted-price decile (the view that matters to a user),
- the worst misses with the gush, each with rule-based likely causes.

Likely causes are heuristics computed from the training deals, not ground truth:
the register has no floor, condition or deal notes, so they flag what the data
can show. Parcel numbers (chelka) are left out; the block (gush) is enough.
Run with ``make evaluate``.
"""

from __future__ import annotations

import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from housing_price.config import settings
from housing_price.features import time_split
from housing_price.predict import load_bundle, load_evaluation
from housing_price.train import load_clean

logger = logging.getLogger(__name__)
N_WORST = 15
MODES = {"with_gush": "", "city_level": "_city"}


def decile_table(t: pd.DataFrame, by: pd.Series, suffix: str) -> list[dict[str, Any]]:
    """Error, bias and coverage per decile of ``by``."""
    pred = t[f"pred{suffix}"]
    ape = (pred - t["price"]).abs() / t["price"]
    signed = pred / t["price"] - 1
    inside = t["price"].between(t[f"pred_low{suffix}"], t[f"pred_high{suffix}"])
    bins = pd.qcut(by, 10, labels=False)
    rows = []
    for d, idx in t.groupby(bins).groups.items():
        rows.append(
            {
                "decile": int(d) + 1,
                "price_from": float(by[idx].min()),
                "price_to": float(by[idx].max()),
                "n": len(idx),
                "mape": float(100 * ape[idx].mean()),
                "median_ape": float(100 * ape[idx].median()),
                "median_bias_pct": float(100 * signed[idx].median()),
                "interval_coverage": float(100 * inside[idx].mean()),
            }
        )
    return rows


def likely_causes(row: pd.Series, gush_stats: pd.DataFrame) -> list[str]:
    """Rule-based explanations of a large miss, from what the register records."""
    causes = []
    stats = gush_stats.loc[row["gush"]] if row["gush"] in gush_stats.index else None
    if stats is None or stats["n"] < 20:
        n = 0 if stats is None else int(stats["n"])
        causes.append(f"few past deals in this block ({n})")
    if stats is not None:
        ratio = row["price_per_sqm"] / stats["median_ppsqm"]
        if ratio < 0.6:
            causes.append(
                f"price/m² is {ratio:.0%} of the block median: possible non-market deal, "
                "poor condition, or a data-entry error"
            )
        elif ratio > 1.6:
            causes.append(
                f"price/m² is {ratio:.0%} of the block median: possible new or luxury unit, "
                "high floor or view, not recorded in the register"
            )
    per_room = row["area_sqm"] / row["rooms"]
    if per_room < 15 or per_room > 45:
        causes.append(f"{per_room:.0f} m² per room is unusual: area or rooms may be misrecorded")
    if pd.isna(row["year_built"]):
        causes.append("year built is missing")
    elif (
        row["deal_date"].year - row["year_built"] <= 1
        and stats is not None
        and stats["median_year"] < row["year_built"] - 20
    ):
        causes.append("new building in a much older block")
    return causes or ["no flag in the recorded fields: likely floor, condition or view"]


def worst_misses(t: pd.DataFrame, train: pd.DataFrame, n: int = N_WORST) -> list[dict[str, Any]]:
    """Return the ``n`` largest relative errors with the gush, with likely causes."""
    gush_stats = train.groupby("gush").agg(
        n=("price", "size"),
        median_ppsqm=("price_per_sqm", "median"),
        median_year=("year_built", "median"),
    )
    t = t.assign(ape=(t["pred"] - t["price"]).abs() / t["price"])
    rows = []
    for _, row in t.nlargest(n, "ape").iterrows():
        rows.append(
            {
                "date": str(row["deal_date"].date()),
                "city": str(row["city"]),
                "gush": int(row["gush"]),
                "type": str(row["property_type"]),
                "area_sqm": float(row["area_sqm"]),
                "rooms": float(row["rooms"]),
                "year_built": None if pd.isna(row["year_built"]) else int(row["year_built"]),
                "price": float(row["price"]),
                "pred": float(row["pred"]),
                "error_pct": float(100 * (row["pred"] / row["price"] - 1)),
                "likely_causes": likely_causes(row, gush_stats),
            }
        )
    return rows


def sensitivity(t: pd.DataFrame, train: pd.DataFrame, threshold: float = 0.4) -> dict:
    """How much of the error comes from deals priced far below their block.

    Deals under ``threshold`` x the block's training median price/m2 are most likely
    not market sales (partial rights, family transfers, subsidised units) that the
    register does not flag. They stay in the test set; this only shows their weight.
    """
    block = t["gush"].map(train.groupby("gush")["price_per_sqm"].median())
    suspect = (t["price_per_sqm"] / block < threshold).to_numpy()
    ape = ((t["pred"] - t["price"]).abs() / t["price"]).to_numpy()
    return {
        "threshold_of_block_median": threshold,
        "n_suspect": int(suspect.sum()),
        "share_pct": float(100 * suspect.mean()),
        "mape_points_from_suspect": float(100 * ape[suspect].sum() / len(t)),
        "mape_without_suspect": float(100 * ape[~suspect].mean()),
        "median_ape_without_suspect": float(100 * np.median(ape[~suspect])),
    }


def build(t: pd.DataFrame, train: pd.DataFrame, version: str) -> dict[str, Any]:
    """Assemble the details document from test predictions and training deals."""
    return {
        "version": version,
        "by_true_price_decile": {m: decile_table(t, t["price"], s) for m, s in MODES.items()},
        "by_predicted_decile": {m: decile_table(t, t[f"pred{s}"], s) for m, s in MODES.items()},
        "worst_misses_with_gush": worst_misses(t, train),
        "suspected_non_market_deals": sensitivity(t, train),
    }


def run() -> dict[str, Any]:
    """Write the details file for the bundle's frozen evaluation."""
    evaluation = load_evaluation(load_bundle())
    t = pd.read_parquet(settings.models_dir / "test_predictions.parquet")
    df = load_clean()
    train, test = time_split(df, settings.test_months)
    if str(train["deal_date"].max().date()) != evaluation["windows"]["train"]["end"]:
        raise ValueError("clean data does not match the frozen evaluation; rerun make train")
    if len(test) != len(t):
        raise ValueError("test predictions do not match the clean data")
    details = build(t, train, evaluation["version"])
    path = settings.models_dir / "evaluation" / f"{evaluation['version']}_details.json"
    path.write_text(json.dumps(details, indent=2))
    logger.info("wrote %s", path)
    return details


def main() -> None:
    """CLI entry point: ``python -m housing_price.eval_report``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    np.random.seed(settings.seed)
    run()


if __name__ == "__main__":
    main()
