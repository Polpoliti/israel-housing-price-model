import string
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from i18n import CITY_NAMES_HE, LANGUAGES, STRINGS, city_name, t

from housing_price.config import CITIES


def fields(text: str) -> set[str]:
    return {name for _, name, _, _ in string.Formatter().parse(text) if name}


def test_every_string_has_both_languages_with_the_same_placeholders():
    for key, texts in STRINGS.items():
        assert set(texts) == set(LANGUAGES), key
        assert fields(texts["en"]) == fields(texts["he"]), key


def test_every_city_has_a_hebrew_name():
    assert set(CITY_NAMES_HE) == set(CITIES.values())
    assert city_name("Haifa", "he") == "חיפה"
    assert city_name("Haifa", "en") == "Haifa"


def test_t_fills_placeholders():
    assert t("scope_gush", "he", gush=6970) == "גוש 6970"
    assert t("scope_gush", "en", gush=6970) == "gush 6970"


def test_how_it_works_has_three_steps_in_both_languages():
    # The app lays "How it works" out as three columns by splitting on <br><br>.
    for lang in LANGUAGES:
        assert len(STRINGS["how_body"][lang].split("<br><br>")) == 3
