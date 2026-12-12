"""Experiment: test whether hiding the gush on some training rows helps city-level estimates.

At serving time an input without a gush gets the city mean encoding and a deal
count of 0, a combination the model never saw in training (every training deal
has a gush). Variants, all with the same fixed LightGBM settings:

- ``none``: no masking (the current model),
- ``mask_15`` / ``mask_25``: the gush hidden on 15% / 25% of training rows,
- ``separate``: the unmasked model for gush inputs plus a second model trained
  with every gush hidden, used only for city-level inputs.

The decision is made on the validation window (calibration window, before the test
period). Test metrics are printed for the record, not used to choose.
Run: ``uv run python scripts/experiment_gush_masking.py``.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from housing_price.config import settings
from housing_price.features import GushEncoder, build_matrix
from housing_price.train import fit_lgbm, load_clean, make_windows, summarize

# Settings tuned by Optuna in the previous training run (kept fixed so that only
# the masking changes between variants).
PARAMS = {
    "objective": "regression_l1",
    "learning_rate": 0.05149370644728838,
    "num_leaves": 198,
    "min_child_samples": 70,
    "subsample": 0.6874063969827854,
    "subsample_freq": 1,
    "colsample_bytree": 0.528759355235922,
    "reg_lambda": 0.02284989835470887,
    "n_estimators": 1356,
    "random_state": settings.seed,
    "verbose": -1,
}
KEYS = ["mape", "median_ape", "within_10pct", "median_bias_pct"]


def score(train: pd.DataFrame, test: pd.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Fit every variant on ``train`` and score it on ``test`` in both modes."""
    enc = GushEncoder().fit(train)
    x_gush = build_matrix(test, enc)
    x_city = build_matrix(test.assign(gush=-1), enc)
    models = {rate: fit_lgbm(train, enc, PARAMS, mask_rate=rate) for rate in (0.0, 0.15, 0.25, 1.0)}
    variants = {
        "none": (models[0.0], models[0.0]),
        "mask_15": (models[0.15], models[0.15]),
        "mask_25": (models[0.25], models[0.25]),
        "separate": (models[0.0], models[1.0]),
    }
    out = {}
    for name, (gush_model, city_model) in variants.items():
        out[name] = {
            "with_gush": summarize(test["price"], np.exp(gush_model.predict(x_gush))),
            "city_level": summarize(test["price"], np.exp(city_model.predict(x_city))),
        }
    return out


def table(results: dict) -> pd.DataFrame:
    """Flatten results into one row per variant."""
    rows = []
    for name, modes in results.items():
        row = {"variant": name}
        for mode, m in modes.items():
            row.update({f"{mode}.{k}": round(m[k], 2) for k in KEYS})
        rows.append(row)
    return pd.DataFrame(rows).set_index("variant")


def main() -> None:
    """Score all variants on the validation and test windows."""
    w = make_windows(load_clean(), settings.test_months)
    pd.set_option("display.width", 250)
    results = {}
    for label, (fit, evaluate) in {
        "validation": (w["calibration_fit"], w["calibration"]),
        "test": (w["train"], w["test"]),
    }.items():
        results[label] = score(fit, evaluate)
        print(
            f"\n=== {label}: {evaluate.deal_date.min().date()}..{evaluate.deal_date.max().date()}"
        )
        print(table(results[label]).T)
    out = settings.models_dir / "evaluation" / "experiment_gush_masking.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2))
    print(f"\nsaved {out}")


if __name__ == "__main__":
    main()
