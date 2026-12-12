import numpy as np
import pytest

from housing_price.evaluate import metrics
from housing_price.features import time_split
from housing_price.train import city_price_index, lookup_index, median_ppsqm_baseline


@pytest.fixture
def trending(clean_deals):
    """Synthetic deals whose prices rise 1.5% a month, like the real market."""
    months = (clean_deals["deal_date"] - clean_deals["deal_date"].min()).dt.days / 30.4
    factor = 1.015**months
    out = clean_deals.assign(price=clean_deals["price"] * factor)
    return out.assign(price_per_sqm=out["price"] / out["area_sqm"])


def test_baseline_uses_no_test_information(trending):
    train, test = time_split(trending, 6)
    pred = median_ppsqm_baseline(train, test)
    shuffled = test.assign(price=test["price"].sample(frac=1, random_state=0).to_numpy())
    shuffled = shuffled.assign(price_per_sqm=shuffled["price"] / shuffled["area_sqm"])
    assert np.allclose(pred, median_ppsqm_baseline(train, shuffled))


def test_index_after_training_is_the_last_known_value(trending):
    train, test = time_split(trending, 6)
    index = city_price_index(train)
    values = lookup_index(index, test)
    last = index.sort_values("month").groupby("city")["index"].last()
    assert np.allclose(values, test["city"].astype(str).map(last).to_numpy())


def test_time_adjustment_removes_the_trend_bias(trending):
    train, test = time_split(trending, 6)
    pred = median_ppsqm_baseline(train, test)
    static = (
        test["gush"].map(train.groupby("gush")["price_per_sqm"].median()) * test["area_sqm"]
    ).to_numpy()
    assert metrics(test["price"], pred)["mape"] < metrics(test["price"], static)["mape"]
    assert abs(np.median(pred / test["price"] - 1)) < 0.06
