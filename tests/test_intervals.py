import numpy as np
import pandas as pd
import pytest

from housing_price.intervals import ConformalIntervals, conformal_bounds, coverage_report


def test_bounds_reach_target_coverage_on_new_data():
    rng = np.random.default_rng(0)
    lo, hi = conformal_bounds(rng.normal(0, 0.2, 5000), 0.8)
    fresh = rng.normal(0, 0.2, 20000)
    assert ((fresh >= lo) & (fresh <= hi)).mean() == pytest.approx(0.8, abs=0.02)


def test_bounds_are_asymmetric_for_skewed_residuals():
    rng = np.random.default_rng(1)
    residuals = rng.gamma(2.0, 0.1, 5000) - 0.2  # long right tail
    lo, hi = conformal_bounds(residuals, 0.8)
    assert hi > -lo


def test_small_strata_fall_back_to_the_pooled_quantiles():
    rng = np.random.default_rng(2)
    r = np.concatenate([rng.normal(0, 0.1, 500), rng.normal(0, 0.5, 50)])
    city = ["Holon"] * 500 + ["Haifa"] * 50
    intervals = ConformalIntervals(coverage=0.8, min_samples=200).fit(r, city, ["gush"] * 550)
    assert intervals.fallback_ == [("Haifa", "gush")]
    assert intervals.bounds("Haifa", "gush") == intervals.pooled_["gush"]
    assert intervals.bounds("Holon", "gush") != intervals.pooled_["gush"]


def test_strata_get_their_own_width():
    rng = np.random.default_rng(3)
    r = np.concatenate([rng.normal(0, 0.05, 1000), rng.normal(0, 0.3, 1000)])
    city = ["Holon"] * 1000 + ["Haifa"] * 1000
    intervals = ConformalIntervals(coverage=0.8).fit(r, city, ["gush"] * 2000)
    narrow = np.diff(intervals.bounds("Holon", "gush"))[0]
    wide = np.diff(intervals.bounds("Haifa", "gush"))[0]
    assert wide > 3 * narrow


def test_apply_and_coverage_report():
    intervals = ConformalIntervals(coverage=0.8, min_samples=1)
    intervals.fit(np.array([-0.1, 0.0, 0.1] * 100), ["Holon"] * 300, ["city"] * 300)
    low, high = intervals.apply(np.array([100.0, 200.0]), ["Holon", "Holon"], ["city", "city"])
    assert np.all(low < [100, 200]) and np.all(high > [100, 200])
    report = coverage_report(np.array([100.0, 500.0]), low, high, pd.Series(["a", "a"]))
    assert report.loc[0, "coverage"] == 0.5


def test_unknown_mode_is_rejected():
    with pytest.raises(ValueError):
        ConformalIntervals().fit(np.zeros(3), ["Holon"] * 3, ["street"] * 3)
