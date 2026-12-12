"""Rolling-origin backtest: measure how stable the error is over time, not on one split.

For each of the last ``n_windows`` six-month windows, the gush-level and city-level
models are trained on every deal before the window and scored on it, alongside
the trend-adjusted block-median baseline. The LightGBM settings are the ones
written by the frozen evaluation, kept fixed for every window, so differences
between windows come from the data, not from re-tuning.

Caveat: the settings were tuned on Jan to Jun 2025, so windows that end before
that date reused deals the tuning had seen as training data. This can only make
those windows look slightly better; the last two windows are fully out of sample.

Run with ``make backtest``; results go to ``models/evaluation/backtest.json``.
"""

from __future__ import annotations

import argparse
import json
import logging
from typing import Any

import numpy as np
import pandas as pd

from housing_price.config import settings
from housing_price.features import GushEncoder
from housing_price.predict import load_bundle, load_evaluation
from housing_price.train import (
    fit_models,
    load_clean,
    median_ppsqm_baseline,
    predict_modes,
    summarize,
)

logger = logging.getLogger(__name__)
OUTPUT = "backtest.json"


def rolling_windows(
    df: pd.DataFrame, months: int, n_windows: int
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """``(train, test)`` pairs, oldest first; each test window is ``months`` long."""
    dates = pd.to_datetime(df["deal_date"])
    end = dates.max()
    pairs = []
    for k in range(n_windows):
        hi = end - pd.DateOffset(months=months * k)
        lo = hi - pd.DateOffset(months=months)
        test = df[(dates > lo) & (dates <= hi)]
        train = df[dates <= lo]
        if len(test) and len(train):
            pairs.append((train, test))
    return pairs[::-1]


def score_window(train: pd.DataFrame, test: pd.DataFrame, params: dict[str, Any]) -> dict:
    """Train on ``train`` and score ``test`` in both modes, plus the baseline."""
    encoder = GushEncoder().fit(train)
    p_gush, p_city, _ = predict_modes(fit_models(train, encoder, params), encoder, test)
    return {
        "train_end": str(train["deal_date"].max().date()),
        "test_start": str(test["deal_date"].min().date()),
        "test_end": str(test["deal_date"].max().date()),
        "train_rows": len(train),
        "test_rows": len(test),
        "with_gush": summarize(test["price"], p_gush),
        "city_level": summarize(test["price"], p_city),
        "baseline_with_gush": summarize(test["price"], median_ppsqm_baseline(train, test)),
    }


def run(n_windows: int = 5, df: pd.DataFrame | None = None, params: dict | None = None) -> dict:
    """Score every window and write the backtest file next to the frozen evaluation."""
    evaluation = load_evaluation(load_bundle())
    params = params or evaluation["params"]
    df = load_clean() if df is None else df
    windows = []
    for train, test in rolling_windows(df, settings.test_months, n_windows):
        result = score_window(train, test, params)
        logger.info(
            "%s..%s  with gush MAPE %.2f%% median %.2f%%  city-level median %.2f%%",
            result["test_start"],
            result["test_end"],
            result["with_gush"]["mape"],
            result["with_gush"]["median_ape"],
            result["city_level"]["median_ape"],
        )
        windows.append(result)
    medians = np.array([w["with_gush"]["median_ape"] for w in windows])
    out = {
        "evaluation_version": evaluation["version"],
        "params": params,
        "windows": windows,
        "summary": {
            "with_gush_median_ape_mean": float(medians.mean()),
            "with_gush_median_ape_range": [float(medians.min()), float(medians.max())],
        },
    }
    path = settings.models_dir / "evaluation" / OUTPUT
    path.write_text(json.dumps(out, indent=2))
    logger.info("wrote %s", path)
    return out


def main() -> None:
    """CLI entry point: ``python -m housing_price.backtest [--windows N]``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows", type=int, default=5, help="number of 6-month windows")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.windows)


if __name__ == "__main__":
    main()
