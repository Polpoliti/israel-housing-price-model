"""Split-conformal prediction intervals, stratified by city and input mode.

The model predicts log price, so residuals are taken in log space,
``r = log(price) - log(prediction)``. For a target coverage ``1 - alpha`` the
interval is ``[prediction * exp(q_lo), prediction * exp(q_hi)]``, where ``q_lo``
and ``q_hi`` are the ``alpha/2`` and ``1 - alpha/2`` conformal quantiles of the
calibration residuals. Taking the two tails separately lets the band be
asymmetric (in shekels it always is, because of the exp).

Residuals come from a calibration window that the calibration model did not
train on (split conformal), so the quantiles are honest out-of-sample errors.
Each stratum (city x mode, mode = "gush" or "city") needs ``min_samples``
residuals; smaller strata use the quantiles pooled over all cities for that mode.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MODES = ("gush", "city")


def conformal_bounds(residuals: np.ndarray, coverage: float) -> tuple[float, float]:
    """Lower and upper conformal quantiles of log residuals for a two-sided interval.

    Uses the finite-sample correction of split conformal prediction: each tail
    takes the ``ceil((n + 1) * (1 - alpha / 2)) / n`` empirical quantile.
    """
    r = np.sort(np.asarray(residuals, dtype=float))
    n = len(r)
    if n == 0:
        raise ValueError("no residuals to calibrate on")
    alpha = 1 - coverage
    level = min(1.0, math.ceil((n + 1) * (1 - alpha / 2)) / n)
    upper = float(np.quantile(r, level, method="higher"))
    lower = -float(np.quantile(-r, level, method="higher"))
    return lower, upper


@dataclass
class ConformalIntervals:
    """Per-(city, mode) log-residual quantiles with a pooled fallback per mode."""

    coverage: float = 0.8
    min_samples: int = 200
    bounds_: dict[tuple[str, str], tuple[float, float]] = field(default_factory=dict)
    pooled_: dict[str, tuple[float, float]] = field(default_factory=dict)
    counts_: dict[tuple[str, str], int] = field(default_factory=dict)
    fallback_: list[tuple[str, str]] = field(default_factory=list)

    def fit(
        self, residuals: np.ndarray, city: pd.Series | np.ndarray, mode: pd.Series | np.ndarray
    ) -> ConformalIntervals:
        """Learn the quantiles from calibration residuals ``log(price) - log(pred)``."""
        frame = pd.DataFrame(
            {"r": np.asarray(residuals, dtype=float), "city": np.asarray(city).astype(str)}
        )
        frame["mode"] = np.asarray(mode).astype(str)
        unknown = set(frame["mode"]) - set(MODES)
        if unknown:
            raise ValueError(f"unknown modes {unknown}")
        for m, part in frame.groupby("mode"):
            self.pooled_[m] = conformal_bounds(part["r"].to_numpy(), self.coverage)
            for c, cell in part.groupby("city"):
                key = (str(c), str(m))
                self.counts_[key] = len(cell)
                if len(cell) >= self.min_samples:
                    self.bounds_[key] = conformal_bounds(cell["r"].to_numpy(), self.coverage)
                else:
                    self.fallback_.append(key)
        return self

    def bounds(self, city: str, mode: str) -> tuple[float, float]:
        """Log-space ``(lower, upper)`` offsets for one city and mode."""
        return self.bounds_.get((city, mode), self.pooled_[mode])

    def apply(
        self, pred: np.ndarray, city: pd.Series | np.ndarray, mode: pd.Series | np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Low and high ends of the interval for each prediction."""
        pairs = [
            self.bounds(c, m)
            for c, m in zip(np.asarray(city).astype(str), np.asarray(mode).astype(str), strict=True)
        ]
        lo, hi = np.array(pairs).T if pairs else (np.array([]), np.array([]))
        pred = np.asarray(pred, dtype=float)
        return pred * np.exp(lo), pred * np.exp(hi)


def coverage_report(
    price: np.ndarray, low: np.ndarray, high: np.ndarray, groups: pd.Series
) -> pd.DataFrame:
    """Share of true prices inside ``[low, high]`` per group, plus the median width."""
    frame = pd.DataFrame(
        {
            "covered": (np.asarray(price) >= low) & (np.asarray(price) <= high),
            "width": (np.asarray(high) - np.asarray(low)) / np.sqrt(np.asarray(high) * low),
            "group": np.asarray(groups).astype(str),
        }
    )
    out = frame.groupby("group").agg(
        n=("covered", "size"), coverage=("covered", "mean"), median_width=("width", "median")
    )
    return out.reset_index()
