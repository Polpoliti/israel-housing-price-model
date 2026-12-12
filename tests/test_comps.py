import pandas as pd

from housing_price.comps import comparable_deals, criteria_text


def make_ref(**columns) -> pd.DataFrame:
    base = {
        "city": "Tel Aviv-Yafo",
        "property_type": "apartment",
        "area_sqm": 85.0,
        "rooms": 3.5,
        "year_built": 1995.0,
        "gush": 6970,
        "price": 3_000_000,
    }
    n = max(len(v) for v in columns.values()) if columns else 1
    return pd.DataFrame({k: columns.get(k, [v] * n) for k, v in base.items()})


def test_new_buildings_are_not_compared_with_an_old_one():
    ref = make_ref(year_built=[1990.0, 2000.0, 2022.0, 2024.0])
    similar, _ = comparable_deals(ref, "Tel Aviv-Yafo", "apartment", 85, 3.5, year_built=1995)
    assert sorted(similar["year_built"]) == [1990.0, 2000.0]


def test_property_type_must_match():
    ref = make_ref(property_type=["apartment", "rooftop"])
    similar, _ = comparable_deals(ref, "Tel Aviv-Yafo", "apartment", 85, 3.5)
    assert list(similar["property_type"]) == ["apartment"]


def test_scope_narrows_to_the_gush_only_with_enough_deals():
    ref = make_ref(gush=[6970] * 10 + [6900] * 5)
    similar, scope = comparable_deals(ref, "Tel Aviv-Yafo", "apartment", 85, 3.5, gush=6970)
    assert scope == "gush 6970" and len(similar) == 10
    similar, scope = comparable_deals(ref, "Tel Aviv-Yafo", "apartment", 85, 3.5, gush=6900)
    assert scope == "Tel Aviv-Yafo" and len(similar) == 15


def test_criteria_text_names_every_filter():
    assert criteria_text(1995) == "same type, ±20% area, ±1 room, built 1980-2010"
    assert "built" not in criteria_text(None)
