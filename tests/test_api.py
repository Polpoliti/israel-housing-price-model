import lightgbm as lgb
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from housing_price import predict as predict_module
from housing_price.api import app
from housing_price.features import (
    CATEGORICAL,
    GushEncoder,
    add_basic_features,
    build_matrix,
    gush_by_city,
)
from housing_price.intervals import ConformalIntervals


@pytest.fixture
def client(clean_deals, monkeypatch):
    """API client backed by a tiny model trained on synthetic data."""
    enc = GushEncoder().fit(clean_deals)
    x = build_matrix(clean_deals, enc)
    model = lgb.LGBMRegressor(n_estimators=30, verbose=-1).fit(x, np.log(clean_deals["price"]))
    x_city = build_matrix(clean_deals.assign(gush=-1), enc)
    city_model = lgb.LGBMRegressor(n_estimators=30, verbose=-1).fit(
        x_city, np.log(clean_deals["price"])
    )
    bundle = {
        "model": model,
        "city_model": city_model,
        "encoder": enc,
        "categories": {
            c: list(add_basic_features(clean_deals)[c].cat.categories) for c in CATEGORICAL
        },
        "trained_until": "2024-12-31",
        "intervals": ConformalIntervals(min_samples=1).fit(
            np.r_[np.linspace(-0.1, 0.1, 50), np.linspace(-0.3, 0.3, 50)],
            ["Tel Aviv-Yafo"] * 100,
            ["gush"] * 50 + ["city"] * 50,
        ),
        "gush_by_city": gush_by_city(clean_deals),
    }
    monkeypatch.setattr(predict_module, "load_bundle", lambda: bundle)
    monkeypatch.setattr("housing_price.api.load_bundle", lambda: bundle)
    return TestClient(app)


VALID = {"city": "Tel Aviv-Yafo", "area_sqm": 85, "rooms": 3.5, "year_built": 1995, "gush": 100}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    assert r.json()["trained_until"] == "2024-12-31"


def test_predict_returns_price_and_range(client):
    r = client.post("/predict", json=VALID)
    assert r.status_code == 200
    body = r.json()
    assert body["price_low"] < body["price"] < body["price_high"]
    # gush mode uses the gush stratum fitted in the fixture (residuals within +-0.1)
    assert 1 < body["price_high"] / body["price"] <= np.exp(0.1)
    assert "Area" in body["contributions"]


def test_contributions_reconstruct_the_price(client):
    body = client.post("/predict", json=VALID).json()
    factor = np.prod([1 + v / 100 for v in body["contributions"].values()])
    assert np.isclose(body["base_price"] * factor, body["price"], rtol=1e-6)


def test_bigger_apartment_costs_more(client):
    small = client.post("/predict", json={**VALID, "area_sqm": 50, "rooms": 2}).json()
    big = client.post("/predict", json={**VALID, "area_sqm": 140, "rooms": 5}).json()
    assert big["price"] > small["price"]


def test_optional_fields_can_be_omitted(client):
    r = client.post("/predict", json={"city": "Haifa", "area_sqm": 70, "rooms": 3})
    assert r.status_code == 200


@pytest.mark.parametrize(
    "bad",
    [
        {"city": "Atlantis"},
        {"area_sqm": 5},
        {"rooms": 3.3},
        {"rooms": 8, "area_sqm": 40},
        {"property_type": "office"},
    ],
)
def test_invalid_input_is_rejected(client, bad):
    assert client.post("/predict", json={**VALID, **bad}).status_code == 422


def test_known_gush_is_used(client):
    body = client.post("/predict", json=VALID).json()
    assert body["gush_status"] == "used"
    assert body["location_level"] == "gush"
    assert body["notes"] == []


@pytest.mark.parametrize(
    ("gush", "status"),
    [(99999, "unknown"), (200, "other_city")],  # 200 is a Haifa gush in the fixture
)
def test_invalid_gush_falls_back_to_city_level(client, gush, status):
    no_gush = {k: v for k, v in VALID.items() if k != "gush"}
    expected = client.post("/predict", json=no_gush).json()
    body = client.post("/predict", json={**VALID, "gush": gush}).json()
    assert body["gush_status"] == status
    assert body["location_level"] == "city"
    assert body["price"] == pytest.approx(expected["price"])
    assert len(body["notes"]) == 1 and str(gush) in body["notes"][0]


def test_no_gush_is_city_level_without_notes(client):
    no_gush = {k: v for k, v in VALID.items() if k != "gush"}
    body = client.post("/predict", json=no_gush).json()
    assert (body["gush_status"], body["location_level"], body["notes"]) == (
        "not_provided",
        "city",
        [],
    )


def test_range_is_wider_at_city_level(client):
    with_gush = client.post("/predict", json=VALID).json()
    no_gush = client.post("/predict", json={**VALID, "gush": None}).json()

    def width(b):
        return (b["price_high"] - b["price_low"]) / b["price"]

    assert width(no_gush) > width(with_gush)


def test_city_level_inputs_use_the_city_model(client):
    bundle = predict_module.load_bundle()
    no_gush = {k: v for k, v in VALID.items() if k != "gush"}
    body = client.post("/predict", json=no_gush).json()
    frame = predict_module.to_frame("Tel Aviv-Yafo", "apartment", 85, 3.5, 1995, None, None, bundle)
    x = build_matrix(frame, bundle["encoder"])
    for col in CATEGORICAL:
        x[col] = pd.Categorical(x[col].astype(str), categories=bundle["categories"][col])
    assert body["price"] == pytest.approx(float(np.exp(bundle["city_model"].predict(x)[0])))


def test_published_openapi_schema_is_current():
    import importlib.util
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    spec = importlib.util.spec_from_file_location("export", root / "scripts" / "export_openapi.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    committed = (root / "docs" / "api" / "openapi.json").read_text()
    assert committed == module.schema_text(), "run: uv run python scripts/export_openapi.py"
