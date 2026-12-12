import numpy as np
import pandas as pd

from housing_price.backtest import rolling_windows
from housing_price.eval_report import decile_table, likely_causes, sensitivity


def test_rolling_windows_are_ordered_disjoint_and_never_train_on_the_future(clean_deals):
    pairs = rolling_windows(clean_deals, months=4, n_windows=3)
    assert len(pairs) == 3
    for train, test in pairs:
        assert train["deal_date"].max() < test["deal_date"].min()
    ends = [test["deal_date"].max() for _, test in pairs]
    assert ends == sorted(ends)
    assert pairs[-1][1]["deal_date"].max() == clean_deals["deal_date"].max()


def predictions(n: int = 100) -> pd.DataFrame:
    rng = np.random.default_rng(0)
    price = rng.uniform(1e6, 3e6, n)
    pred = price * rng.uniform(0.9, 1.1, n)
    return pd.DataFrame(
        {
            "price": price,
            "pred": pred,
            "pred_low": pred * 0.9,
            "pred_high": pred * 1.1,
            "gush": 1,
            "area_sqm": 100.0,
            "price_per_sqm": price / 100,
        }
    )


def test_decile_table_covers_every_row():
    t = predictions()
    rows = decile_table(t, t["price"], "")
    assert [r["decile"] for r in rows] == list(range(1, 11))
    assert sum(r["n"] for r in rows) == len(t)


def test_sensitivity_flags_deals_far_below_their_block():
    t = predictions()
    t.loc[0, ["price", "price_per_sqm"]] = [100_000, 1_000]  # 5% of the block median
    train = pd.DataFrame({"gush": [1] * 50, "price_per_sqm": [20_000.0] * 50})
    result = sensitivity(t, train)
    assert result["n_suspect"] == 1
    assert result["mape_without_suspect"] < 10


def test_likely_causes_explain_a_cheap_deal_and_a_thin_block():
    stats = pd.DataFrame(
        {"n": [100, 3], "median_ppsqm": [20_000.0, 20_000.0], "median_year": [1990.0, 1990.0]},
        index=[1, 2],
    )
    row = pd.Series(
        {
            "gush": 1,
            "price_per_sqm": 4_000.0,
            "area_sqm": 80.0,
            "rooms": 3.0,
            "year_built": np.nan,
            "deal_date": pd.Timestamp("2026-01-01"),
        }
    )
    causes = likely_causes(row, stats)
    assert any("block median" in c for c in causes)
    assert "year built is missing" in causes
    thin_row = row.copy()
    thin_row[["gush", "price_per_sqm", "year_built"]] = [2, 20_000.0, 1990.0]
    thin = likely_causes(thin_row, stats)
    assert thin == ["few past deals in this block (3)"]
