"""Error metrics and segment breakdowns, in shekels and percent."""

from __future__ import annotations

import numpy as np
import pandas as pd

PRICE_BANDS = [0, 1_500_000, 2_500_000, 4_000_000, np.inf]
PRICE_BAND_LABELS = ["<1.5M", "1.5-2.5M", "2.5-4M", ">4M"]


def metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """MAE (NIS), MAPE (%), median APE (%) and share of predictions within 10%."""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    ape = np.abs(y_pred - y_true) / y_true
    return {
        "mae": float(np.mean(np.abs(y_pred - y_true))),
        "mape": float(100 * ape.mean()),
        "median_ape": float(100 * np.median(ape)),
        "within_10pct": float(100 * (ape <= 0.10).mean()),
        "n": len(y_true),
    }


def segment_report(df: pd.DataFrame, pred_col: str = "pred") -> pd.DataFrame:
    """Metrics per city and per true-price band, sorted by MAPE."""
    rows = []
    bands = pd.cut(df["price"], PRICE_BANDS, labels=PRICE_BAND_LABELS)
    for dim, keys in (("city", df["city"].astype(str)), ("price_band", bands.astype(str))):
        for key, part in df.groupby(keys, observed=True):
            rows.append({"segment": dim, "value": key, **metrics(part["price"], part[pred_col])})
    return pd.DataFrame(rows).sort_values(["segment", "mape"]).reset_index(drop=True)
