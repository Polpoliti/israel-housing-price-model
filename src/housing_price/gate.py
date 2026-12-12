"""Metric gate for the monthly refresh: deploy a retrained model only if it holds up.

Compares a new frozen evaluation with the one that is currently deployed. Each new
month moves the test window forward, so the comparison is between consecutive
windows: the thresholds allow normal month-to-month noise and catch real
degradation (a broken data pull, a cleaning change gone wrong, a market shift the
model does not handle).

Usage: ``python -m housing_price.gate PREVIOUS.json CURRENT.json`` exits with 1
when a check fails, and prints a Markdown report (for the GitHub job summary).
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Thresholds:
    """Limits a new evaluation must respect."""

    max_median_ape_increase_gush: float = 1.0  # percentage points
    max_median_ape_increase_city: float = 1.5
    min_interval_coverage: float = 75.0  # percent, each mode
    min_test_rows: int = 3000
    min_lead_over_baseline: float = 2.0  # MAPE points, with gush


def lgbm(evaluation: dict, mode: str) -> dict:
    """LightGBM metrics for one mode."""
    return evaluation["results"][mode]["lightgbm"]


def check(
    previous: dict, current: dict, t: Thresholds | None = None
) -> list[tuple[str, bool, str]]:
    """Return ``(check, passed, detail)`` for every rule."""
    t = t or Thresholds()
    results = []
    for mode, limit in (
        ("with_gush", t.max_median_ape_increase_gush),
        ("city_level", t.max_median_ape_increase_city),
    ):
        before, after = lgbm(previous, mode)["median_ape"], lgbm(current, mode)["median_ape"]
        results.append(
            (
                f"median error {mode}",
                after - before <= limit,
                f"{before:.2f}% -> {after:.2f}% (max +{limit:g} pt)",
            )
        )
        coverage = lgbm(current, mode)["interval_coverage"]
        results.append(
            (
                f"80% range coverage {mode}",
                coverage >= t.min_interval_coverage,
                f"{coverage:.1f}% (min {t.min_interval_coverage:g}%)",
            )
        )
    rows = current["windows"]["test"]["rows"]
    results.append(("test rows", rows >= t.min_test_rows, f"{rows:,} (min {t.min_test_rows:,})"))
    lead = (
        current["results"]["with_gush"]["median_ppsqm"]["mape"] - lgbm(current, "with_gush")["mape"]
    )
    results.append(
        (
            "lead over block-median baseline",
            lead >= t.min_lead_over_baseline,
            f"{lead:.2f} MAPE pt (min {t.min_lead_over_baseline:g})",
        )
    )
    results.append(
        (
            "evaluation never saw its test window",
            current["windows"]["train"]["end"] < current["windows"]["test"]["start"],
            f"train to {current['windows']['train']['end']}, "
            f"test from {current['windows']['test']['start']}",
        )
    )
    return results


def report(previous: dict, current: dict, results: list[tuple[str, bool, str]]) -> str:
    """Markdown summary of the gate."""
    passed = all(ok for _, ok, _ in results)
    lines = [
        f"## Metric gate: {'PASSED' if passed else 'FAILED'}",
        "",
        f"Previous: `{previous['version']}` · new: `{current['version']}`",
        "",
        "| Check | Result | Detail |",
        "| --- | --- | --- |",
    ]
    lines += [f"| {name} | {'pass' if ok else 'FAIL'} | {detail} |" for name, ok, detail in results]
    return "\n".join(lines)


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("previous", type=Path)
    parser.add_argument("current", type=Path)
    args = parser.parse_args()
    previous = json.loads(args.previous.read_text())
    current = json.loads(args.current.read_text())
    results = check(previous, current)
    print(report(previous, current, results))
    sys.exit(0 if all(ok for _, ok, _ in results) else 1)


if __name__ == "__main__":
    main()
