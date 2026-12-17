"""Write the metrics in README.md and MODEL_CARD.md from the evaluation files.

The monthly refresh replaces the evaluation, so numbers typed by hand into the docs
would drift from the app. Every metric in the docs sits between markers::

    <!-- metrics:NAME:start -->...<!-- metrics:NAME:end -->

and is rendered here from ``models/evaluation``. Text outside the markers is
commentary that names its own test window, so it stays true after a refresh.
``make docs`` updates both files; ``tests/test_docs_metrics.py`` fails when they are
out of date.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path

import pandas as pd

from housing_price.config import PROJECT_ROOT, settings
from housing_price.model_store import deployed_evaluation_file

logger = logging.getLogger(__name__)

DOCS = [PROJECT_ROOT / "README.md", PROJECT_ROOT / "MODEL_CARD.md"]
MARKER = re.compile(
    r"<!-- metrics:(?P<name>[a-z0-9-]+):start -->(?P<body>.*?)<!-- metrics:(?P=name):end -->",
    re.DOTALL,
)
MODEL_NAMES = {
    "median_ppsqm": "Block median price/m², trend-adjusted",
    "ridge": "Ridge regression",
    "lightgbm": "LightGBM (Optuna-tuned)",
}


def pct(value: float, digits: int = 1) -> str:
    """12.345 -> '12.3%'."""
    return f"{value:.{digits}f}%"


def signed(value: float, digits: int = 1) -> str:
    """Signed percent with a typographic minus: -0.2 -> '−0.2%'."""
    return f"{value:+.{digits}f}%".replace("-", "−")


def month(date: str) -> str:
    """'2025-12-30' -> 'Dec 2025'."""
    return f"{pd.Timestamp(date):%b %Y}"


def day(date: str) -> str:
    """'2026-06-30' -> '30 Jun 2026'."""
    return f"{pd.Timestamp(date):%-d %b %Y}"


def half_year(end: str) -> str:
    """'2026-06-30' -> 'H1 2026'."""
    return f"H{1 if int(end[5:7]) <= 6 else 2} {end[:4]}"


def by_city(evaluation: dict, mode: str) -> pd.DataFrame:
    """Per-city rows of one mode, sorted by MAPE."""
    rows = pd.DataFrame(evaluation["by_city"])
    return rows[rows["mode"] == mode].sort_values("mape").reset_index(drop=True)


def render_blocks(evaluation: dict, backtest: dict | None, details: dict | None) -> dict[str, str]:
    """Return the text of every generated block, keyed by marker name."""
    w, r = evaluation["windows"], evaluation["results"]
    g, c = r["with_gush"]["lightgbm"], r["city_level"]["lightgbm"]
    blocks: dict[str, str] = {}

    total = w["train"]["rows"] + w["test"]["rows"]
    blocks["deal-count"] = f"{total:,}"
    blocks["version"] = (
        f"Current evaluation: `{evaluation['version']}` (models trained to "
        f"{w['train']['end']}, tested on {w['test']['start']} to {w['test']['end']}); "
        f"hyper-parameters from {evaluation['optuna_trials']} Optuna trials on "
        f"{w['tune_val']['start']} to {w['tune_val']['end']}; the deployed model was "
        f"retrained on all deals through {day(w['test']['end'])}."
    )

    # README: headline section
    best_baseline = min(r["with_gush"][k]["mape"] for k in r["with_gush"] if k != "lightgbm")
    table = [
        "| Model | MAPE, with gush | Median error, with gush | Within 10%, with gush "
        "| MAPE, city-level | Median error, city-level |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key in ("median_ppsqm", "ridge", "lightgbm"):
        rg, rc = r["with_gush"][key], r["city_level"][key]
        cells = [
            pct(rg["mape"]),
            pct(rg["median_ape"]),
            pct(rg["within_10pct"]),
            pct(rc["mape"]),
            pct(rc["median_ape"]),
        ]
        name = MODEL_NAMES[key]
        if key == "lightgbm":
            name, cells = f"**{name}**", [f"**{v}**" for v in cells]
        table.append(f"| {name} | " + " | ".join(cells) + " |")
    gush_cities, city_cities = by_city(evaluation, "with_gush"), by_city(evaluation, "city_level")
    cov = gush_cities["interval_coverage"]
    worst_city_level = city_cities.sort_values("median_ape").iloc[-1]
    strong = ", ".join(f"{row.city} ({pct(row.mape)})" for row in gush_cities.head(3).itertuples())
    weak = ", ".join(
        f"{row.city} ({pct(row.mape)})" for row in gush_cities.tail(3)[::-1].itertuples()
    )
    lines = [
        f"All numbers come from one **frozen evaluation** ([`models/evaluation/"
        f"{evaluation['version']}.json`](models/evaluation/{evaluation['version']}.json)): "
        f"models trained only on the {w['train']['rows']:,} deals up to "
        f"{month(w['train']['end'])}, scored on the **next 6 months ({w['test']['start']} to "
        f"{w['test']['end']}, {w['test']['rows']:,} deals)**, which they never saw. Each test "
        "deal is scored twice: **with its gush** (cadastral block), and **city-level**, with "
        "the gush hidden, as when a user leaves it empty. The live model was then retrained "
        f"on all deals through {day(w['test']['end'])} and is not re-scored, because it has "
        "seen the test months ([DECISIONS #13](DECISIONS.md#13-frozen-evaluation-then-a-refit-"
        "for-serving)).",
        "",
        *table,
        "",
        f"- With the gush, the typical estimate is within **{pct(g['median_ape'])}** of the "
        f"real price, and LightGBM cuts MAPE by {best_baseline - g['mape']:.1f} points against "
        f"the strongest baseline. Without the gush it is within **{pct(c['median_ape'])}**, "
        "using a separate city-level model ([DECISIONS #19](DECISIONS.md#19-city-level-"
        "estimates-a-separate-model-not-gush-masking)).",
        "- **80% price range:** split-conformal, calibrated per city and mode on the 6 months "
        f"before the test window. On the test deals it held **{pct(g['interval_coverage'])}** "
        f"of prices with the gush and **{pct(c['interval_coverage'])}** city-level "
        f"({pct(cov.min())} to {pct(cov.max())} by city with the gush), with a median width "
        f"of {g['median_interval_width_pct']:.0f}% of the estimate with the gush and "
        f"{c['median_interval_width_pct']:.0f}% city-level ([DECISIONS #10](DECISIONS.md#10-"
        "price-range-split-conformal-per-city-and-per-mode)).",
    ]
    if details:
        true_dec = details["by_true_price_decile"]["with_gush"]
        pred_bias = [d["median_bias_pct"] for d in details["by_predicted_decile"]["with_gush"]]
        first, last = true_dec[0]["median_bias_pct"], true_dec[-1]["median_bias_pct"]
        why = ", which is regression to the mean" if first > 0 > last else ""
        lines.append(
            f"- **Bias:** median signed error {signed(g['median_bias_pct'], 2)} with the gush, "
            f"{signed(c['median_bias_pct'], 2)} city-level. Errors by true-price decile run "
            f"from {signed(first)} (cheapest) to {signed(last)} (most expensive){why}; by "
            f"predicted-price decile they stay within ±{max(map(abs, pred_bias)):.1f}%."
        )
    lines += [
        "",
        "**Where the model is strong and where it is weak** (MAPE with the gush): "
        f"strongest in {strong}; weakest in {weak}. Without the gush the weakest city is "
        f"{worst_city_level.city} ({pct(worst_city_level.median_ape)} median error), where "
        "location inside the city matters most.",
    ]
    blocks["readme-results"] = "\n".join(lines)

    # Model card: results table and coverage
    mc = [
        "| Model | Mode | MAPE | Median error | Within 10% | Median bias |",
        "| --- | --- | ---: | ---: | ---: | ---: |",
    ]
    names = {
        ("lightgbm", "with_gush"): "**LightGBM**",
        ("median_ppsqm", "with_gush"): "Block median price/m², trend-adjusted",
        ("ridge", "with_gush"): "Ridge regression",
        ("lightgbm", "city_level"): "**LightGBM**",
        ("median_ppsqm", "city_level"): "Block median (falls back to city)",
        ("ridge", "city_level"): "Ridge regression",
    }
    for (key, mode), name in names.items():
        m = r[mode][key]
        label = "with gush" if mode == "with_gush" else "city-level"
        cells = [pct(m["mape"]), pct(m["median_ape"]), pct(m["within_10pct"])]
        if key == "lightgbm":
            cells = [f"**{v}**" for v in cells]
        mc.append(
            f"| {name} | {label} | " + " | ".join(cells) + f" | {signed(m['median_bias_pct'])} |"
        )
    blocks["card-results"] = "\n".join(mc)

    iv = evaluation["intervals"]
    counts = iv["calibration_counts"]
    low, high = gush_cities.loc[cov.idxmin()], gush_cities.loc[cov.idxmax()]
    fallback = (
        "No stratum fell back to the pooled quantile"
        if not iv["fallback_strata"]
        else f"{len(iv['fallback_strata'])} strata fell back to the pooled quantile "
        f"({', '.join(iv['fallback_strata'])})"
    )
    blocks["card-coverage"] = (
        f"**80% range:** {pct(g['interval_coverage'])} of real prices fell inside it with "
        f"the gush and {pct(c['interval_coverage'])} city-level. Median width: "
        f"{g['median_interval_width_pct']:.0f}% of the estimate with the gush, "
        f"{c['median_interval_width_pct']:.0f}% city-level. Per city, with the gush, coverage "
        f"runs from {pct(low.interval_coverage)} ({low.city}) to {pct(high.interval_coverage)} "
        f"({high.city}). {fallback} (the smallest stratum had {min(counts.values()):,} "
        f"calibration deals; the minimum is {iv['min_samples']})."
    )

    windows = [
        "| Window | Dates | Deals | Used for |",
        "| --- | --- | --- | --- |",
    ]
    for key, label, use in (
        ("tune_fit", "tune fit", "fitting during tuning"),
        ("tune_val", "tune validation", "choosing hyper-parameters"),
        ("calibration", "calibration", "conformal interval quantiles"),
    ):
        win = w[key]
        windows.append(f"| {label} | {win['start']} to {win['end']} | {win['rows']:,} | {use} |")
    t = w["test"]
    windows.append(
        f"| **test** | **{t['start']} to {t['end']}** | **{t['rows']:,}** "
        "| **reported metrics, scored once** |"
    )
    blocks["card-windows"] = "\n".join(windows)

    if backtest:
        rows = backtest["windows"]
        lo, hi = backtest["summary"]["with_gush_median_ape_range"]
        always = all(
            x["with_gush"]["median_ape"] < x["baseline_with_gush"]["median_ape"] for x in rows
        )
        table = [
            "| Test half-year | Deals | LightGBM, with gush | LightGBM, city-level "
            "| Block-median baseline |",
            "| --- | ---: | ---: | ---: | ---: |",
        ]
        for x in rows:
            table.append(
                f"| {half_year(x['test_end'])} | {x['test_rows']:,} | "
                f"{pct(x['with_gush']['median_ape'])} | {pct(x['city_level']['median_ape'])} | "
                f"{pct(x['baseline_with_gush']['median_ape'])} |"
            )
        verdict = ", always well below the baseline" if always else ""
        blocks["backtest"] = "\n".join(
            [
                f"The median error with the gush stays between {pct(lo)} and {pct(hi)}{verdict}:",
                "",
                *table,
                "",
                "The values are median errors. Hyper-parameters were tuned on "
                f"{half_year(w['tune_val']['end'])}, so earlier rows are not fully "
                "out-of-sample.",
            ]
        )

    if details:
        d1 = details["by_true_price_decile"]["with_gush"][0]
        sus = details["suspected_non_market_deals"]
        top3 = city_cities.sort_values("median_ape").tail(3)[::-1]
        blocks["card-weaker"] = "\n".join(
            [
                f"- **Cheap deals.** In the lowest price decile (under "
                f"₪{d1['price_to'] / 1e6:.1f}M) the median error with the gush is "
                f"{pct(d1['median_ape'])}, the median bias is {signed(d1['median_bias_pct'])} "
                f"and the 80% range covers {pct(d1['interval_coverage'], 0)}: a fixed error "
                "in shekels is a larger share of a small price.",
                "- **City-level in "
                + ", ".join(top3["city"])
                + f".** Without the gush the median error there is "
                f"{pct(top3['median_ape'].min())} to {pct(top3['median_ape'].max())}.",
                f"- **Non-market deals.** {sus['n_suspect']} test deals "
                f"({sus['share_pct']:.2f}%) sold for under "
                f"{sus['threshold_of_block_median']:.0%} of their block's median price/m². "
                f"They add {sus['mape_points_from_suspect']:.1f} points to MAPE "
                f"({pct(sus['mape_without_suspect'])} without them; median error "
                f"{pct(sus['median_ape_without_suspect'])} without them). They stay in the "
                "test set.",
                f"- **Unseen blocks.** {r['unseen_gush_share_pct']:.2f}% of test deals were in "
                "a block with no training deals; the city-level model prices them.",
            ]
        )
        blocks["readme-misses"] = (
            f"The {sus['n_suspect']} test deals ({sus['share_pct']:.2f}%) under "
            f"{sus['threshold_of_block_median']:.0%} of their block median are likely "
            f"non-market sales; they stay in the test set, add "
            f"{sus['mape_points_from_suspect']:.1f} points to MAPE "
            f"({pct(sus['mape_without_suspect'])} without them) and leave the median error at "
            f"{pct(sus['median_ape_without_suspect'])}."
        )
        blocks["readme-cheap"] = (
            f"In the lowest price decile the median bias is {signed(d1['median_bias_pct'])} "
            f"and the 80% range covers {pct(d1['interval_coverage'], 0)} instead of 80%."
        )
    blocks["readme-gap"] = (
        f"its median error is {pct(c['median_ape'])} instead of {pct(g['median_ape'])}"
    )
    blocks["trained-through"] = month(w["test"]["end"])
    return blocks


def update_text(text: str, blocks: dict[str, str]) -> str:
    """Replace every marker region in ``text`` with its rendered block."""
    starts = re.findall(r"<!-- metrics:([a-z0-9-]+):start -->", text)
    found = {m.group("name") for m in MARKER.finditer(text)}
    if missing := set(starts) - found:
        raise ValueError(f"no end marker for {sorted(missing)}")
    if unknown := found - set(blocks):
        raise ValueError(f"no rendered block for {sorted(unknown)}")
    return MARKER.sub(
        lambda m: (
            f"<!-- metrics:{m['name']}:start -->{_wrap(blocks[m['name']], m['body'])}"
            f"<!-- metrics:{m['name']}:end -->"
        ),
        text,
    )


def _wrap(block: str, old_body: str) -> str:
    """Keep a block on its own lines when the marker region spans lines."""
    return f"\n{block}\n" if old_body.startswith("\n") else block


def update_file(path: Path, blocks: dict[str, str]) -> bool:
    """Rewrite ``path`` with fresh blocks; return True if it changed."""
    old = path.read_text()
    new = update_text(old, blocks)
    if new != old:
        path.write_text(new)
    return new != old


def load_inputs(models_dir: Path | None = None) -> tuple[dict, dict | None, dict | None]:
    """Read the evaluation the deployed model points to, its details and the backtest.

    The deployed evaluation is named by the release pointer (or the committed bundle),
    so this works offline and never downloads the model.
    """
    models_dir = models_dir or settings.models_dir
    eval_dir = models_dir / "evaluation"
    evaluation = json.loads((eval_dir / deployed_evaluation_file(models_dir)).read_text())

    def optional(name: str) -> dict | None:
        path = eval_dir / name
        return json.loads(path.read_text()) if path.exists() else None

    return evaluation, optional("backtest.json"), optional(f"{evaluation['version']}_details.json")


def main() -> None:
    """CLI entry point: ``python -m housing_price.docs_metrics``."""
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    blocks = render_blocks(*load_inputs())
    for path in DOCS:
        logger.info("%s: %s", path.name, "updated" if update_file(path, blocks) else "current")


if __name__ == "__main__":
    main()
