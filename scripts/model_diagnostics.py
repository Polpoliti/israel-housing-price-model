"""Model diagnostics: how inputs are handled and how the model behaves on held-out deals.

Checks:
1. how an unknown or other-city gush is handled,
2. the coverage of the 80% range on the test set, overall, per city and per mode,
3. signed error (bias) overall, per city and per price decile,
4. how the median price/m2 baseline behaves,
5. test metrics with the gush vs city-level only,
6. which date "market timing" uses at inference, and which data the live model saw.

Test-set numbers (2-5) are read from the frozen evaluation (``models/evaluation/``
and ``models/test_predictions.parquet``), which come from models trained only before
the test window. The deployed model has seen the test window, so it is only used
here for input-handling checks (1, 6), never for metrics.

Run with ``uv run python scripts/model_diagnostics.py`` after ``make data && make train``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from housing_price.config import settings
from housing_price.evaluate import metrics
from housing_price.features import time_split
from housing_price.predict import load_bundle, load_evaluation, predict_one
from housing_price.train import load_clean, median_ppsqm_baseline

pd.set_option("display.width", 200)
EXAMPLE = {
    "city": "Tel Aviv-Yafo",
    "property_type": "apartment",
    "area_sqm": 85,
    "rooms": 3.5,
    "year_built": 1995,
}
MODES = {"with_gush": "", "city_level": "_city"}


def section(title: str) -> None:
    """Print a section header."""
    print(f"\n=== {title}")


def main() -> None:
    """Run every check and print the evidence."""
    bundle = load_bundle()
    evaluation = load_evaluation(bundle)
    windows = evaluation["windows"]
    assert windows["train"]["end"] < windows["test"]["start"], "evaluation saw the test window"
    df = load_clean()
    train, test = time_split(df, settings.test_months)
    t = pd.read_parquet(settings.models_dir / "test_predictions.parquet")
    print(f"evaluation {evaluation['version']}: trained to {windows['train']['end']}, ")
    print(f"tested {windows['test']['start']}..{windows['test']['end']} ({len(t)} deals)")
    print(f"live model trained until {bundle['trained_until']}")

    section("1. Gush handling (live model)")
    other_city = int(
        train.loc[train["city"].astype(str) == "Haifa", "gush"].value_counts().index[0]
    )
    for gush in [None, 30000, 6970, other_city]:
        r = predict_one(**EXAMPLE, gush=gush)
        print(
            f"gush={gush}: price {r.price:,.0f}  status {r.gush_status}  level {r.location_level}"
        )
        for note in r.notes:
            print(f"    note: {note}")
    print(f"(gush {other_city} is a Haifa gush, entered with city Tel Aviv-Yafo)")

    section("2. 80% range coverage on the test set")
    city = t["city"].astype(str)
    print("fallback strata:", evaluation["intervals"]["fallback_strata"] or "none")
    table = {}
    for mode, suffix in MODES.items():
        inside = t["price"].between(t[f"pred_low{suffix}"], t[f"pred_high{suffix}"])
        print(f"{mode}: overall {100 * inside.mean():.1f}%")
        table[mode] = (100 * inside.groupby(city).mean()).round(1)
    print(pd.DataFrame(table).sort_values("with_gush"))

    section("3. Bias: signed error = pred / price - 1")
    for mode, suffix in MODES.items():
        signed = t[f"pred{suffix}"] / t["price"] - 1
        print(
            f"{mode}: mean {100 * signed.mean():+.2f}%  median {100 * signed.median():+.2f}%  "
            f"under-predicted {100 * (signed < 0).mean():.1f}%"
        )
    signed = t["pred"] / t["price"] - 1
    print((100 * signed.groupby(city).median()).round(1).sort_values().to_dict())
    deciles = pd.DataFrame(
        {
            "by_true_price_decile": signed.groupby(pd.qcut(t["price"], 10, labels=False))
            .median()
            .mul(100),
            "by_predicted_decile": signed.groupby(pd.qcut(t["pred"], 10, labels=False))
            .median()
            .mul(100),
        }
    )
    print(deciles.round(1).T)

    section("4. Trend-adjusted median price/m2 baseline")
    base = median_ppsqm_baseline(train, test)
    past = test["gush"].map(train.groupby("gush").size()).fillna(0)
    print(f"MAPE {metrics(test['price'], base)['mape']:.2f}")
    print(f"falls back to the city level on {100 * (past < 5).mean():.1f}% of test deals")
    print(f"median signed error {100 * np.median(base / test['price'] - 1):+.1f}%")
    for k in [5, 20, 50]:
        mask = (past >= k).to_numpy()
        print(
            f"gush with >= {k} past deals: share {mask.mean():.2f}  "
            f"MAPE {metrics(test['price'][mask], base[mask])['mape']:.1f}"
        )

    section("5. With gush vs city-level only (frozen evaluation)")
    for mode, res in evaluation["results"].items():
        if isinstance(res, dict):
            for name, m in res.items():
                print(
                    f"{mode:10s} {name:13s} MAPE {m['mape']:5.2f}  median {m['median_ape']:5.2f}  "
                    f"within10 {m['within_10pct']:5.1f}"
                )

    section("6. Market timing at inference")
    r = predict_one(**EXAMPLE)
    timing = r.contributions.get("Deal date (market trend)", float("nan"))
    print(f"default deal date = {bundle['trained_until']}; market timing effect {timing:+.1f}%")
    print(f"last deal in the data: {df['deal_date'].max().date()}")


if __name__ == "__main__":
    main()
