"""Audit of the external review findings (Phase 1), reproducible from the repo.

Checks, against the saved model bundle and the time-based test split:
1. how an unknown or other-city gush is handled,
2. the coverage of the "likely range" overall, per city and per mode,
3. signed error (bias) overall, per city and per price decile,
4. how the median price/m2 baseline behaves and why,
5. test metrics with the gush vs city-level only,
6. which date "market timing" uses at inference.

Run with ``uv run python scripts/audit.py`` after ``make data && make train``.
Note: it audits the bundle that was trained up to the start of the test period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from housing_price.config import settings
from housing_price.evaluate import metrics
from housing_price.features import CATEGORICAL, build_matrix, time_split
from housing_price.predict import load_bundle, predict_one
from housing_price.train import load_clean, median_ppsqm_baseline

pd.set_option("display.width", 200)
EXAMPLE = {
    "city": "Tel Aviv-Yafo",
    "property_type": "apartment",
    "area_sqm": 85,
    "rooms": 3.5,
    "year_built": 1995,
}


def section(title: str) -> None:
    """Print a section header."""
    print(f"\n=== {title}")


def rounded(values: dict[str, float]) -> dict[str, float]:
    """Round a metrics dict for printing."""
    return {k: round(v, 2) for k, v in values.items()}


def main() -> None:
    """Run every check and print the evidence."""
    bundle = load_bundle()
    enc, model = bundle["encoder"], bundle["model"]
    df = load_clean()
    train, test = time_split(df, settings.test_months)
    print(f"rows {len(df)}  train {len(train)}  test {len(test)}")
    print(f"bundle trained_until {bundle['trained_until']}")

    def predict_frame(frame: pd.DataFrame) -> np.ndarray:
        x = build_matrix(frame, enc)
        for col in CATEGORICAL:
            x[col] = pd.Categorical(x[col].astype(str), categories=bundle["categories"][col])
        return np.exp(model.predict(x))

    section("1. Gush handling")
    other_city = int(
        train.loc[train["city"].astype(str) == "Haifa", "gush"].value_counts().index[0]
    )
    for gush in [None, 30000, 6970, other_city]:
        result = predict_one(**EXAMPLE, gush=gush)
        known = gush in enc.gush_stats_.index
        print(f"gush={gush}: price {result.price:,.0f}  known to encoder: {known}")
    print(f"(gush {other_city} is a Haifa gush, entered with city Tel Aviv-Yafo)")
    per_gush = df.groupby("gush")["city"].nunique()
    print(f"gushim that appear in more than one city: {(per_gush > 1).sum()} / {len(per_gush)}")

    section("2. Likely range")
    t = test.copy()
    t["pred"] = predict_frame(t)
    t["ape"] = (t["pred"] - t["price"]).abs() / t["price"]
    rel = bundle.get("interval_rel_error")
    if rel is not None:
        print(f"interval_rel_error = {rel:.4f}: one global constant for every estimate")
        t["covered"] = t["price"].between(t["pred"] * (1 - rel), t["pred"] * (1 + rel))
        print(f"coverage overall {t['covered'].mean():.3f}")
        by_city = t.groupby(t["city"].astype(str)).agg(
            n=("covered", "size"),
            coverage=("covered", "mean"),
            ape_p80=("ape", lambda s: s.quantile(0.8)),
        )
        print(by_city.round(3).sort_values("coverage"))

    section("3. Bias: signed error = pred / price - 1")
    t["signed"] = t["pred"] / t["price"] - 1
    print(
        f"mean {100 * t['signed'].mean():.2f}%  median {100 * t['signed'].median():.2f}%  "
        f"share under-predicted {100 * (t['signed'] < 0).mean():.1f}%"
    )
    city_bias = 100 * t.groupby(t["city"].astype(str))["signed"].agg(["mean", "median"])
    print(city_bias.round(1).sort_values("median"))
    deciles = pd.DataFrame(
        {
            "by_true_price_decile": t.groupby(pd.qcut(t["price"], 10, labels=False))["signed"]
            .median()
            .mul(100),
            "by_predicted_decile": t.groupby(pd.qcut(t["pred"], 10, labels=False))["signed"]
            .median()
            .mul(100),
        }
    )
    print(deciles.round(1).T)
    by_month = t.groupby(t["deal_date"].dt.to_period("M"))["signed"].median().mul(100)
    print("median signed % by month:", by_month.round(1).to_dict())

    section("4. Median price/m2 baseline")
    base = median_ppsqm_baseline(train, test)
    past = test["gush"].map(train.groupby("gush").size()).fillna(0)
    print(f"baseline MAPE {metrics(test['price'], base)['mape']:.2f}")
    print(f"falls back to the city median on {100 * (past < 5).mean():.1f}% of test deals")
    print(f"baseline median signed error {100 * np.median(base / test['price'] - 1):.1f}%")
    for k in [5, 20, 50]:
        mask = (past >= k).to_numpy()
        b_mape = metrics(test["price"][mask], base[mask])["mape"]
        m_mape = metrics(test["price"][mask], t["pred"][mask])["mape"]
        print(f"gush with >= {k} past deals: share {mask.mean():.2f}  ", end="")
        print(f"baseline MAPE {b_mape:.1f}  LightGBM MAPE {m_mape:.1f}")
    yearly = df.groupby(df["deal_date"].dt.year)["price_per_sqm"].median().round(0)
    print("median price/m2 by year:", yearly.to_dict())

    section("5. With gush vs city-level only")
    city_level = t.assign(gush=-1)
    city_level["pred_city"] = predict_frame(city_level)
    print("with gush ", rounded(metrics(t["price"], t["pred"])))
    print("city-level", rounded(metrics(t["price"], city_level["pred_city"])))

    section("6. Market timing at inference")
    result = predict_one(**EXAMPLE)
    timing = result.contributions.get("Deal date (market trend)", float("nan"))
    print(f"default deal date = {bundle['trained_until']}; market timing effect {timing:+.1f}%")
    print(f"last deal in the data: {df['deal_date'].max().date()}")


if __name__ == "__main__":
    main()
