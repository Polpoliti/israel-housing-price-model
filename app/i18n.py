"""English and Hebrew text for the Streamlit app.

The user-facing flow (header, form, estimate, explanation, comparable deals, city
prices) is translated; the technical evaluation tabs stay in English. Every string has
both languages with the same ``{placeholders}``, which ``tests/test_i18n.py`` checks.
"""

from __future__ import annotations

LANGUAGES = {"en": "English", "he": "עברית"}

CITY_NAMES_HE = {
    "Tel Aviv-Yafo": "תל אביב-יפו",
    "Jerusalem": "ירושלים",
    "Haifa": "חיפה",
    "Rishon LeZion": "ראשון לציון",
    "Petah Tikva": "פתח תקווה",
    "Ashdod": "אשדוד",
    "Netanya": "נתניה",
    "Beer Sheva": "באר שבע",
    "Holon": "חולון",
    "Ramat Gan": "רמת גן",
}

STRINGS: dict[str, dict[str, str]] = {
    # Navigation and status
    "nav_brand": {"en": "Israel Apartment Prices", "he": "מחירי דירות בישראל"},
    "nav_code": {"en": "Code", "he": "קוד"},
    "nav_card": {"en": "Model card", "he": "כרטיס מודל"},
    "fallback_notice": {
        "en": "The newest model (tested on {new_start} to {new_end}) could not be loaded "
        "right now, so the previous model is serving. Every figure on this page (estimates, "
        "errors, ranges) belongs to the model that is serving, tested on {start} to {end}. "
        "The project README describes the newest model.",
        "he": "המודל החדש ביותר (נבדק על {new_start} עד {new_end}) לא נטען כרגע, ולכן "
        "המודל הקודם פועל. כל המספרים בעמוד (הערכות, טעויות, טווחים) שייכים למודל שפועל, "
        "שנבדק על {start} עד {end}. ה־README של הפרויקט מתאר את המודל החדש ביותר.",
    },
    "loading": {"en": "Estimating…", "he": "מחשב הערכה…"},
    "precision_high": {"en": "High precision", "he": "דיוק גבוה"},
    "precision_medium": {"en": "Medium precision", "he": "דיוק בינוני"},
    "precision_low": {"en": "Lower precision", "he": "דיוק נמוך יותר"},
    "precision_tip": {
        "en": "Median error on held-out deals for this city and location level: under 8% is "
        "high, 8-12% medium, above 12% lower.",
        "he": "חציון הטעות על עסקאות שלא שימשו לאימון, לעיר ולרמת המיקום האלה: מתחת ל־8% "
        "גבוה, 8-12% בינוני, מעל 12% נמוך יותר.",
    },
    # Header
    "eyebrow": {
        "en": "Machine learning · LightGBM + SHAP · Israel Tax Authority data",
        "he": "למידת מכונה · LightGBM + SHAP · נתוני רשות המסים",
    },
    "badge": {
        "en": "Data updated through {date} · checked monthly",
        "he": "הנתונים מעודכנים עד {date} · נבדק מדי חודש",
    },
    "badge_tip": {
        "en": "Deals reach the register weeks to months after signing; months that are "
        "still incomplete are left out.",
        "he": "עסקאות מגיעות למאגר שבועות עד חודשים אחרי החתימה; חודשים שעדיין לא הושלמו "
        "לא נכללים.",
    },
    "title": {"en": "Israeli Apartment Price Estimator", "he": "הערכת מחירי דירות בישראל"},
    "lede": {
        "en": "Estimate what an apartment in one of Israel's 10 largest cities would sell for "
        "(resales and new buildings sold at completion), see exactly what drives the price, "
        "and compare it with real recent deals.",
        "he": "הערכה של מחיר המכירה של דירה באחת מ־10 הערים הגדולות בישראל (יד שנייה ודירות "
        "חדשות שנמכרו עם סיום הבנייה), הסבר מה קובע את המחיר, והשוואה לעסקאות אמיתיות "
        "מהתקופה האחרונה.",
    },
    "kpi_data": {"en": "Data", "he": "נתונים"},
    "kpi_data_sub": {"en": "real deals, 2019 to {date}", "he": "עסקאות אמיתיות, 2019 עד {date}"},
    "kpi_gush": {"en": "Median error · with gush", "he": "חציון הטעות · עם גוש"},
    "kpi_gush_sub": {"en": "on {n} unseen deals", "he": "על {n} עסקאות שהמודל לא ראה"},
    "kpi_city": {"en": "Median error · city only", "he": "חציון הטעות · עיר בלבד"},
    "kpi_city_sub": {"en": "same deals, no gush entered", "he": "אותן עסקאות, בלי גוש"},
    "kpi_cov": {"en": "80% range coverage", "he": "כיסוי טווח 80%"},
    "kpi_cov_sub": {"en": "with gush · city only", "he": "עם גוש · עיר בלבד"},
    "hero_foot": {
        "en": "Tested on deals from {start} to {end} with a model trained only on earlier "
        "deals (up to {eval_until}). The live model was then retrained on all deals through "
        "{live_until}.",
        "he": "נבדק על עסקאות מ־{start} עד {end} עם מודל שאומן רק על עסקאות קודמות (עד "
        "{eval_until}). המודל באתר אומן אחר כך מחדש על כל העסקאות עד {live_until}.",
    },
    # Form
    "step1": {"en": "Step 1", "he": "שלב 1"},
    "describe": {"en": "Describe the apartment", "he": "פרטי הדירה"},
    "city": {"en": "City", "he": "עיר"},
    "type": {"en": "Type", "he": "סוג"},
    "type_apartment": {"en": "Apartment", "he": "דירה"},
    "type_garden": {"en": "Garden apartment", "he": "דירת גן"},
    "type_rooftop": {"en": "Rooftop", "he": "דירת גג"},
    "area": {"en": "Area (m²)", "he": "שטח (מ״ר)"},
    "rooms": {"en": "Rooms", "he": "חדרים"},
    "year_built": {"en": "Year built", "he": "שנת בנייה"},
    "gush": {"en": "Block (gush), optional", "he": "גוש (לא חובה)"},
    "gush_placeholder": {
        "en": "Not sure: city-level estimate",
        "he": "לא יודעים: הערכה ברמת העיר",
    },
    "gush_help": {
        "en": "The cadastral block pins down the neighbourhood and makes the estimate much "
        "more precise. Type to search. To find yours, search the address on govmap.gov.il and "
        "read the gush (גוש) number.",
        "he": "הגוש מזהה את השכונה ומדייק את ההערכה מאוד. אפשר להקליד כדי לחפש. כדי למצוא "
        "את הגוש, חפשו את הכתובת ב־govmap.gov.il.",
    },
    "gush_option": {
        "en": "{gush} · {n} deals · ₪{k}K/m²",
        "he": "{gush} · {n} עסקאות · ₪{k}K למ״ר",
    },
    "gush_find": {
        "en": "Find your gush: search the address on {link}. Listed: {n} blocks in {city} with "
        "deals since 2023.",
        "he": "איך מוצאים את הגוש: מחפשים את הכתובת ב־{link}. ברשימה: {n} גושים ב{city} עם "
        "עסקאות מאז 2023.",
    },
    "how_title": {"en": "How it works", "he": "איך זה עובד"},
    "how_body": {
        "en": "<b>1. Data.</b> {n} official whole-apartment sales since 2019, including new "
        "buildings sold at completion; partial shares, bulk deals and pre-sales are excluded."
        "<br><br><b>2. Model.</b> LightGBM, tuned with Optuna and tested on the most recent 6 "
        "months it never saw, so the error reflects how it prices <i>future</i> deals.<br><br>"
        "<b>3. Explanation.</b> SHAP splits every estimate into the contribution of each "
        "factor.",
        "he": "<b>1. נתונים.</b> {n} מכירות רשמיות של דירות שלמות מאז 2019, כולל בניינים "
        "חדשים שנמכרו עם סיום הבנייה; חלקי דירות, עסקאות מרובות ומכירות על הנייר לא נכללו."
        "<br><br><b>2. מודל.</b> LightGBM, מכוונן עם Optuna ונבדק על 6 החודשים האחרונים "
        "שהוא לא ראה, כך שהטעות משקפת איך הוא מתמחר עסקאות <i>עתידיות</i>.<br><br>"
        "<b>3. הסבר.</b> SHAP מפרק כל הערכה לתרומה של כל גורם.",
    },
    "bad_rooms": {
        "en": "Under 8 m² per room is not realistic; please check area and rooms.",
        "he": "פחות מ־8 מ״ר לחדר זה לא מציאותי; בדקו את השטח ואת מספר החדרים.",
    },
    "error": {
        "en": "The estimate could not be computed: {error}",
        "he": "לא ניתן היה לחשב הערכה: {error}",
    },
    "note_unknown": {
        "en": "Gush {gush} was not found in {city}; the estimate is city-level.",
        "he": "גוש {gush} לא נמצא ב{city}; ההערכה היא ברמת העיר.",
    },
    "note_other_city": {
        "en": "Gush {gush} is in {other}, not {city}; it was ignored and the estimate is "
        "city-level.",
        "he": "גוש {gush} נמצא ב{other} ולא ב{city}; הוא לא נלקח בחשבון וההערכה היא ברמת העיר.",
    },
    # Result card
    "step2": {"en": "Step 2 · Your estimate", "he": "שלב 2 · ההערכה"},
    "summary": {
        "en": "{type} · {area} m² · {rooms} rooms · built {year} · {scope}",
        "he": "{type} · {area} מ״ר · {rooms} חדרים · נבנתה ב־{year} · {scope}",
    },
    "scope_gush": {"en": "gush {gush}", "he": "גוש {gush}"},
    "typical_gush": {
        "en": "Typical error for gush-level estimates in {city}: {err}% (median, held-out deals)",
        "he": "טעות אופיינית להערכה ברמת גוש ב{city}: {err}% (חציון, עסקאות שלא שימשו לאימון)",
    },
    "typical_city": {
        "en": "Typical error for city-level estimates in {city}: {err}% (median, held-out deals)",
        "he": "טעות אופיינית להערכה ברמת עיר ב{city}: {err}% (חציון, עסקאות שלא שימשו לאימון)",
    },
    "low": {"en": "low", "he": "נמוך"},
    "high": {"en": "high", "he": "גבוה"},
    "range": {
        "en": "80% range · {cov}% of held-out {city} deals fell inside",
        "he": "טווח 80% · {cov}% מהעסקאות שנבדקו ב{city} נפלו בתוכו",
    },
    "ppsqm": {"en": "Price per m²", "he": "מחיר למ״ר"},
    "vs_median": {"en": "vs. {city} median", "he": "לעומת החציון ב{city}"},
    "position": {"en": "Position in {city}", "he": "מיקום ב{city}"},
    "percentile": {"en": "{rank} percentile", "he": "אחוזון {rank}"},
    "pricier": {
        "en": "pricier per m² than {pct}% of deals",
        "he": "יקרה למ״ר יותר מ־{pct}% מהעסקאות",
    },
    "comparables": {"en": "Comparable deals", "he": "עסקאות דומות"},
    "comparables_sub": {"en": "in {scope} since 2023", "he": "ב{scope} מאז 2023"},
    "tip": {
        "en": "💡 Add the <b>gush</b> to move from a city-level to a neighbourhood-level "
        "estimate. Location is the biggest driver of price.",
        "he": "💡 הוסיפו את <b>הגוש</b> כדי לעבור מהערכה ברמת העיר להערכה ברמת השכונה. "
        "המיקום הוא הגורם החשוב ביותר במחיר.",
    },
    # Explanation
    "why_title": {
        "en": "Why this price: from the average deal to this estimate",
        "he": "למה המחיר הזה: מהעסקה הממוצעת להערכה",
    },
    "why_sub": {
        "en": "Each step shows how much one factor adds or removes, in shekels (SHAP values "
        "from the LightGBM model)",
        "he": "כל שלב מראה כמה גורם אחד מוסיף או מוריד, בשקלים (ערכי SHAP ממודל LightGBM)",
    },
    "average_deal": {"en": "Average deal", "he": "עסקה ממוצעת"},
    "this_estimate": {"en": "This estimate", "he": "ההערכה"},
    "factor_Location": {"en": "Location", "he": "מיקום"},
    "factor_Size and layout": {"en": "Size and layout", "he": "גודל וחלוקה"},
    "factor_Building age": {"en": "Building age", "he": "גיל הבניין"},
    "factor_Property type": {"en": "Property type", "he": "סוג הנכס"},
    "factor_Market timing": {"en": "Market timing", "he": "עיתוי השוק"},
    "why_note": {
        "en": "The average deal in the training data is {base}. For this apartment, "
        "<b>{factor}</b> matters most ({pct}). Effects multiply, so their order changes the "
        "shekel size of each step but not the final estimate.",
        "he": "העסקה הממוצעת בנתוני האימון היא {base}. בדירה הזו <b>{factor}</b> משפיע הכי "
        "הרבה ({pct}). ההשפעות מוכפלות זו בזו, ולכן הסדר משנה את גודל כל שלב בשקלים אבל "
        "לא את ההערכה הסופית.",
    },
    # Tabs
    "tab_deals": {"en": "Comparable deals", "he": "עסקאות דומות"},
    "tab_market": {"en": "City prices", "he": "מחירים לפי עיר"},
    "tab_eval": {"en": "Model evaluation", "he": "הערכת המודל"},
    "tab_model": {"en": "About the model", "he": "על המודל"},
    "english_only": {
        "en": "",
        "he": "הפירוט הטכני בלשונית הזו מוצג באנגלית.",
    },
    "no_comps": {
        "en": "No comparable deals in the reference data.",
        "he": "לא נמצאו עסקאות דומות בנתונים.",
    },
    "where_title": {"en": "Where this estimate sits", "he": "איפה ההערכה ביחס לעסקאות"},
    "where_sub": {
        "en": "{n} deals in {scope} since 2023: {criteria}",
        "he": "{n} עסקאות ב{scope} מאז 2023: {criteria}",
    },
    "criteria": {
        "en": "same type, ±{area}% area, ±{rooms} room",
        "he": "אותו סוג, שטח ±{area}%, ±{rooms} חדר",
    },
    "criteria_year": {"en": ", built {lo}-{hi}", "he": ", נבנו בשנים {lo}-{hi}"},
    "sale_price_axis": {"en": "Sale price (₪M)", "he": "מחיר מכירה (מיליוני ₪)"},
    "deals_axis": {"en": "Deals", "he": "עסקאות"},
    "comps_median": {
        "en": "Median of these deals: {price}.",
        "he": "החציון של העסקאות האלה: {price}.",
    },
    "recent_title": {"en": "Most recent comparable deals", "he": "העסקאות הדומות האחרונות"},
    "recent_sub": {"en": "Official records, newest first", "he": "רשומות רשמיות, מהחדשה לישנה"},
    "col_date": {"en": "Date", "he": "תאריך"},
    "col_gush": {"en": "Gush", "he": "גוש"},
    "col_rooms": {"en": "Rooms", "he": "חדרים"},
    "col_area": {"en": "m²", "he": "מ״ר"},
    "col_price": {"en": "Price", "he": "מחיר"},
    "col_ppsqm": {"en": "₪/m²", "he": "₪ למ״ר"},
    "city_title": {"en": "Median price per m² by city", "he": "חציון המחיר למ״ר לפי עיר"},
    "city_sub": {
        "en": "Deals in the last 12 months of data, to {month}",
        "he": "עסקאות ב־12 החודשים האחרונים בנתונים, עד {month}",
    },
    "city_annotation": {"en": "This estimate<br>{value}/m²", "he": "ההערכה<br>{value} למ״ר"},
    "city_note": {
        "en": "{city} is highlighted. The dotted line is this apartment's estimated price per m².",
        "he": "{city} מודגשת. הקו המקווקו הוא המחיר המוערך למ״ר של הדירה.",
    },
    # Footer
    "footer_built": {
        "en": "Built by Ariel Politi · Python, LightGBM, SHAP, FastAPI, Streamlit",
        "he": "נבנה על ידי אריאל פוליטי · Python, LightGBM, SHAP, FastAPI, Streamlit",
    },
    "footer_source": {"en": "Source code and methodology →", "he": "קוד המקור והמתודולוגיה ←"},
    "footer_note": {
        "en": "Data: Israel Tax Authority via over.org.il. An estimate, not a valuation or "
        "financial advice.",
        "he": "נתונים: רשות המסים דרך over.org.il. הערכה בלבד, לא שומה ולא ייעוץ פיננסי.",
    },
}


def t(key: str, lang: str, **values: object) -> str:
    """Return the text for ``key`` in ``lang``, filled with ``values``."""
    return STRINGS[key][lang].format(**values)


def city_name(city: str, lang: str) -> str:
    """Display name of a city in ``lang``."""
    return CITY_NAMES_HE.get(city, city) if lang == "he" else city
