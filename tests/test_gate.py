import copy
import json

import pytest

from housing_price.gate import check, main


def evaluation(median_gush=7.3, median_city=10.4, coverage=82.0, rows=7000, version="v1"):
    def model(median, mape):
        return {"median_ape": median, "mape": mape, "interval_coverage": coverage}

    return {
        "version": version,
        "windows": {
            "train": {"end": "2025-12-30"},
            "test": {"start": "2025-12-31", "rows": rows},
        },
        "results": {
            "with_gush": {"lightgbm": model(median_gush, 11.8), "median_ppsqm": {"mape": 16.6}},
            "city_level": {"lightgbm": model(median_city, 16.0)},
        },
    }


def failed(results):
    return [name for name, ok, _ in results if not ok]


def test_similar_metrics_pass():
    assert failed(check(evaluation(), evaluation(median_gush=7.9, median_city=11.2))) == []


def test_degraded_error_fails():
    assert failed(check(evaluation(), evaluation(median_gush=9.0))) == ["median error with_gush"]


def test_low_coverage_and_small_test_set_fail():
    names = failed(check(evaluation(), evaluation(coverage=70.0, rows=1000)))
    assert "80% range coverage with_gush" in names and "test rows" in names


def test_leaky_evaluation_fails():
    current = copy.deepcopy(evaluation())
    current["windows"]["train"]["end"] = "2026-01-15"
    assert failed(check(evaluation(), current)) == ["evaluation never saw its test window"]


def test_cli_exit_code(tmp_path, capsys):
    prev, cur = tmp_path / "prev.json", tmp_path / "cur.json"
    prev.write_text(json.dumps(evaluation()))
    cur.write_text(json.dumps(evaluation(median_gush=12.0, version="v2")))
    import sys

    sys.argv = ["gate", str(prev), str(cur)]
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
    assert "FAILED" in capsys.readouterr().out
