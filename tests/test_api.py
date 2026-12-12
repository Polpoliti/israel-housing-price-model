import lightgbm as lgb
import numpy as np
import pytest
from fastapi.testclient import TestClient

from housing_price import predict as predict_module
from housing_price.api import app
from housing_price.features import CATEGORICAL, GushEncoder, add_basic_features, build_matrix


@pytest.fixture
def client(clean_deals, monkeypatch):
    """API client backed by a tiny model trained on synthetic data."""
    enc = GushEncoder().fit(clean_deals)
    x = build_matrix(clean_deals, enc)
    model = lgb.LGBMRegressor(n_estimators=30, verbose=-1).fit(x, np.log(clean_deals["price"]))
    bundle = {
        "model": model,
        "encoder": enc,
        "categories": {
            c: list(add_basic_features(clean_deals)[c].cat.categories) for c in CATEGORICAL
        },
        "trained_until": "2024-12-31",
        "interval_rel_error": 0.12,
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
    assert np.isclose(body["price_high"] / body["price"], 1.12)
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
