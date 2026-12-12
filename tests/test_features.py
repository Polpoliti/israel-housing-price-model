import numpy as np
import pandas as pd

from housing_price.evaluate import metrics
from housing_price.features import FEATURES, GushEncoder, build_matrix, time_split


def test_time_split_has_no_overlap(clean_deals):
    train, test = time_split(clean_deals, test_months=6)
    assert train["deal_date"].max() < test["deal_date"].min()
    assert len(train) + len(test) == len(clean_deals)


def test_encoder_uses_only_training_rows(clean_deals):
    train, test = time_split(clean_deals, test_months=6)
    enc = GushEncoder().fit(train)
    before = enc.gush_stats_.copy()
    # Transforming test data must not change what the encoder learned.
    enc.transform(test)
    pd.testing.assert_frame_equal(before, enc.gush_stats_)
    assert enc.gush_stats_["n"].sum() == len(train)


def test_unseen_gush_falls_back_to_city_mean(clean_deals):
    enc = GushEncoder().fit(clean_deals)
    new = clean_deals.head(1).assign(gush=999_999)
    out = enc.transform(new)
    city = new["city"].iloc[0]
    assert np.isclose(out["gush_log_ppsqm"].iloc[0], enc.city_mean_[city])
    assert out["gush_deal_count"].iloc[0] == 0


def test_smoothing_pulls_small_gush_toward_city(clean_deals):
    small = clean_deals.head(3).assign(gush=555, price=clean_deals["price"].head(3) * 10)
    enc = GushEncoder(smoothing=20).fit(pd.concat([clean_deals, small]))
    raw_mean = np.log(small["price"] / small["area_sqm"]).mean()
    city = small["city"].iloc[0]
    encoded = enc.gush_stats_.loc[555, "encoded"]
    assert enc.city_mean_[city] < encoded < raw_mean


def test_build_matrix_columns_and_order(clean_deals):
    enc = GushEncoder().fit(clean_deals)
    x = build_matrix(clean_deals, enc)
    assert list(x.columns) == FEATURES
    assert x["city"].dtype == "category"


def test_metrics_values():
    m = metrics(np.array([100.0, 200.0]), np.array([110.0, 180.0]))
    assert m["mae"] == 15
    assert np.isclose(m["mape"], 10)
    assert m["within_10pct"] == 100
