import pandas as pd

from housing_price.clean import clean, drop_incomplete_months


def test_valid_row_is_kept_and_typed(raw_factory):
    df = clean(raw_factory([{}]), min_year=2019)
    assert len(df) == 1
    row = df.iloc[0]
    assert row["price"] == 3_000_000
    assert row["price_per_sqm"] == 37_500
    assert row["property_type"] == "apartment"
    assert row["city"] == "Tel Aviv-Yafo"


def test_non_apartment_and_partial_share_are_dropped(raw_factory):
    df = clean(
        raw_factory([{}, {"deal_nature": "משרד"}, {"portion": "0.500"}]),
        min_year=2019,
    )
    assert len(df) == 1


def test_bulk_deal_is_dropped(raw_factory):
    # Two units in one contract: same parcel, date and amount.
    df = clean(raw_factory([{}, {}, {"chelka": "11"}]), min_year=2019)
    assert len(df) == 1
    assert df.iloc[0]["chelka"] == 11


def test_out_of_range_values_are_dropped(raw_factory):
    rows = [
        {},
        {"asset_area": "5", "chelka": "2"},
        {"room_num": "0", "chelka": "3"},
        {"deal_amount": "1000", "chelka": "4"},
        {"deal_date": "01/01/2015", "chelka": "5"},
    ]
    assert len(clean(raw_factory(rows), min_year=2019)) == 1


def test_unknown_year_built_becomes_nan(raw_factory):
    df = clean(raw_factory([{"year_built": "0"}]), min_year=2019)
    assert len(df) == 1
    assert pd.isna(df.iloc[0]["year_built"])


def test_incomplete_trailing_months_are_dropped():
    dates = (
        [pd.Timestamp("2024-01-15")] * 100
        + [pd.Timestamp("2024-02-15")] * 100
        + [pd.Timestamp("2024-03-15")] * 100
        + [pd.Timestamp("2024-04-15")] * 10  # reporting lag
    )
    df = pd.DataFrame({"deal_date": dates})
    out = drop_incomplete_months(df)
    assert out["deal_date"].max() == pd.Timestamp("2024-03-15")
    assert len(out) == 300


def test_presale_is_dropped(raw_factory):
    rows = [{}, {"year_built": "2027", "chelka": "2"}, {"year_built": "2024", "chelka": "3"}]
    df = clean(raw_factory(rows), min_year=2019)
    # Deal year is 2024: built 2027 is a pre-sale, built 2024 is a new existing apartment.
    assert sorted(df["chelka"]) == [3, 10]
