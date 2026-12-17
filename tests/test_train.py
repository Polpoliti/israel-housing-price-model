import json

import joblib
import pandas as pd
import pytest

from housing_price import train as train_module
from housing_price.config import BUNDLE_NAME, settings
from housing_price.model_store import POINTER_NAME


@pytest.fixture
def trained(clean_deals, tmp_path, monkeypatch):
    """Run the full training flow on synthetic deals into a temporary models dir."""
    monkeypatch.setattr(settings, "models_dir", tmp_path)
    monkeypatch.setattr(settings, "mlflow_uri", f"sqlite:///{tmp_path / 'mlflow.db'}")
    monkeypatch.setattr(settings, "test_months", 4)
    (tmp_path / POINTER_NAME).write_text("{}")  # a pointer from an earlier refresh
    evaluation = train_module.run(df=clean_deals, n_trials=2)
    bundle = joblib.load(tmp_path / BUNDLE_NAME)
    return clean_deals, evaluation, bundle, tmp_path


def test_windows_are_ordered_and_disjoint(trained):
    _, evaluation, _, _ = trained
    w = evaluation["windows"]
    assert w["tune_val"]["end"] < w["calibration"]["start"]
    assert w["calibration"]["end"] < w["test"]["start"]
    assert w["train"]["end"] < w["test"]["start"]


def test_reported_metrics_come_from_a_model_that_never_saw_the_test_period(trained):
    df, _, bundle, tmp_path = trained
    saved = json.loads((tmp_path / "evaluation" / bundle["evaluation_file"]).read_text())
    assert saved["windows"]["train"]["end"] < saved["windows"]["test"]["start"]
    test_rows = (df["deal_date"] >= pd.Timestamp(saved["windows"]["test"]["start"])).sum()
    assert saved["results"]["with_gush"]["lightgbm"]["n"] == test_rows


def test_deployed_model_is_refit_on_all_data(trained):
    df, evaluation, bundle, _ = trained
    assert bundle["trained_until"] == str(df["deal_date"].max().date())
    assert bundle["trained_until"] > evaluation["windows"]["train"]["end"]


def test_both_modes_are_reported_with_coverage(trained):
    _, evaluation, _, _ = trained
    for mode in ("with_gush", "city_level"):
        lgbm = evaluation["results"][mode]["lightgbm"]
        assert 0 <= lgbm["interval_coverage"] <= 100
        assert {"median_ppsqm", "ridge"} <= set(evaluation["results"][mode])
    modes = {row["mode"] for row in evaluation["by_city"]}
    assert modes == {"with_gush", "city_level"}


def test_bundle_has_a_separate_city_level_model(trained):
    _, _, bundle, _ = trained
    assert bundle["city_model"] is not bundle["model"]


def test_a_new_bundle_replaces_an_older_release_pointer(trained):
    *_, models_dir = trained
    assert not (models_dir / POINTER_NAME).exists()
