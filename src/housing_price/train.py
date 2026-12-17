"""Train, evaluate once on a frozen test window, then refit the deployed model.

Time windows, each ``test_months`` long, walking back from the latest deal::

    ... tune_fit | tune_val | calibration | test |
                 ^ Optuna   ^ conformal   ^ frozen evaluation

1. Optuna tunes LightGBM on ``tune_fit -> tune_val``.
2. A model trained before the calibration window scores it; its log residuals give
   split-conformal intervals per city and mode (with gush / city-level).
3. Frozen evaluation: models trained on everything before the test window are scored
   on it, with and without the gush, and written to ``models/evaluation/<version>.json``.
   These are the only metrics that are ever reported.
4. The deployed model uses the same settings, refit on all deals up to the latest
   one. It reuses the calibration quantiles; it is never scored on the test window,
   because it has seen it.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
from datetime import UTC, datetime
from typing import Any

import joblib
import lightgbm as lgb
import mlflow
import numpy as np
import optuna
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from housing_price.config import BUNDLE_NAME, PROJECT_ROOT, settings
from housing_price.evaluate import metrics
from housing_price.features import (
    CATEGORICAL,
    NUMERIC,
    GushEncoder,
    add_basic_features,
    build_matrix,
    gush_by_city,
    time_split,
)
from housing_price.intervals import ConformalIntervals
from housing_price.model_store import POINTER_NAME

logger = logging.getLogger(__name__)


def load_clean() -> pd.DataFrame:
    """Read the processed deals table."""
    path = settings.processed_dir / "deals.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing, run `make data` first")
    return pd.read_parquet(path)


# --- Baselines --------------------------------------------------------------


def city_price_index(train: pd.DataFrame, window: int = 3) -> pd.DataFrame:
    """Monthly price level per city: trailing ``window``-month median price per m2.

    Built from training rows only. Returns one row per (city, month) with ``index``.
    """
    month = train["deal_date"].dt.to_period("M")
    frame = train.assign(month=month, city=train["city"].astype(str))
    out = []
    for city, part in frame.groupby("city"):
        months = pd.period_range(part["month"].min(), part["month"].max(), freq="M")
        values = []
        for m in months:
            recent = part.loc[part["month"].between(m - (window - 1), m), "price_per_sqm"]
            values.append(recent.median() if len(recent) else np.nan)
        series = pd.Series(values, index=months).ffill()
        out.append(pd.DataFrame({"city": city, "month": months, "index": series.to_numpy()}))
    return pd.concat(out, ignore_index=True)


def lookup_index(index: pd.DataFrame, frame: pd.DataFrame) -> np.ndarray:
    """Index value for each row's city and month; months after the index use its last value."""
    last = index.sort_values("month").groupby("city")["index"].last()
    keyed = index.set_index(["city", "month"])["index"]
    city = frame["city"].astype(str)
    month = frame["deal_date"].dt.to_period("M")
    values = keyed.reindex(list(zip(city, month, strict=True))).to_numpy()
    return np.where(np.isnan(values), city.map(last).to_numpy(), values)


def median_ppsqm_baseline(
    train: pd.DataFrame, test: pd.DataFrame, min_deals: int = 5
) -> np.ndarray:
    """Time-adjusted block median: area x gush price level x the city's latest price index.

    Each training deal's price per m2 is divided by its city's index for that month,
    so deals from 2019 and 2025 are comparable. The gush's median of that ratio (or
    the city's, for gushim with fewer than ``min_deals`` deals) is then multiplied by
    the last index value known at training time: no information from the test period
    is used.
    """
    index = city_price_index(train)
    relative = train["price_per_sqm"] / lookup_index(index, train)
    gush_rel = relative.groupby(train["gush"]).median()
    gush_n = train.groupby("gush").size()
    city_rel = relative.groupby(train["city"].astype(str)).median()
    reliable = gush_rel[gush_n >= min_deals]
    rel = test["gush"].map(reliable).fillna(test["city"].astype(str).map(city_rel))
    last = index.sort_values("month").groupby("city")["index"].last()
    level = test["city"].astype(str).map(last)
    return (rel * level * test["area_sqm"]).to_numpy()


def linear_baseline(x_train: pd.DataFrame, y_train: pd.Series):
    """Ridge regression on log price with one-hot categories and scaled numerics."""
    pre = ColumnTransformer(
        [
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), NUMERIC),
        ]
    )
    model = make_pipeline(pre, Ridge(alpha=1.0))
    return model.fit(x_train, y_train)


# --- LightGBM ---------------------------------------------------------------


def lgbm_params(trial: optuna.Trial | None = None, **fixed: Any) -> dict[str, Any]:
    """Search space for Optuna, or the fixed params when ``trial`` is None."""
    base = {
        "objective": "regression_l1",  # L1 on log price ~ minimises relative error
        "n_estimators": 2000,
        "random_state": settings.seed,
        "verbose": -1,
    }
    if trial is None:
        return {**base, **fixed}
    return {
        **base,
        "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 31, 255, log=True),
        "min_child_samples": trial.suggest_int("min_child_samples", 10, 200, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "subsample_freq": 1,
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-3, 10.0, log=True),
    }


def tune(x_tr, y_tr, x_val, y_val, n_trials: int) -> tuple[dict[str, Any], int]:
    """Optuna search on the validation window; returns best params and tree count."""

    def objective(trial: optuna.Trial) -> float:
        model = lgb.LGBMRegressor(**lgbm_params(trial))
        model.fit(
            x_tr,
            y_tr,
            eval_set=[(x_val, y_val)],
            callbacks=[lgb.early_stopping(100, verbose=False)],
        )
        trial.set_user_attr("best_iteration", model.best_iteration_)
        pred = np.exp(model.predict(x_val))
        return metrics(np.exp(y_val), pred)["mape"]

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(
        direction="minimize", sampler=optuna.samplers.TPESampler(seed=settings.seed)
    )
    study.optimize(objective, n_trials=n_trials)
    logger.info("best validation MAPE %.2f%% with %s", study.best_value, study.best_params)
    return study.best_params, study.best_trial.user_attrs["best_iteration"]


# --- Prediction intervals ----------------------------------------------------


def calibrate_intervals(
    fit_part: pd.DataFrame, cal_part: pd.DataFrame, params: dict[str, Any]
) -> ConformalIntervals:
    """Split-conformal calibration on a window the calibration model never trained on.

    The calibration model uses the tuned hyper-parameters but is fit on ``fit_part``
    only; its log residuals on ``cal_part`` are computed twice, with the gush and
    with the gush hidden (city-level), and stratified by city.
    """
    encoder = GushEncoder().fit(fit_part)
    p_gush, p_city, seen = predict_modes(fit_models(fit_part, encoder, params), encoder, cal_part)
    log_price = np.log(cal_part["price"].to_numpy())
    city = cal_part["city"].astype(str).to_numpy()
    residuals = [log_price[seen] - np.log(p_gush[seen]), log_price - np.log(p_city)]
    cities = [city[seen], city]
    modes = [np.full(seen.sum(), "gush"), np.full(len(city), "city")]
    intervals = ConformalIntervals(coverage=settings.interval_coverage).fit(
        np.concatenate(residuals), np.concatenate(cities), np.concatenate(modes)
    )
    logger.info(
        "calibrated %d strata on %d deals; pooled fallback for %s",
        len(intervals.bounds_),
        len(cal_part),
        intervals.fallback_ or "none",
    )
    return intervals


# --- Orchestration ----------------------------------------------------------


def make_windows(df: pd.DataFrame, months: int) -> dict[str, pd.DataFrame]:
    """Nested time windows, each ``months`` long, walking back from the latest deal.

    ``test``: the last window, used only for the frozen evaluation.
    ``calibration``: the window before it, for conformal intervals.
    ``tune_val``: the window before that, for Optuna.
    """
    train, test = time_split(df, months)
    calib_fit, calibration = time_split(train, months)
    tune_fit, tune_val = time_split(calib_fit, months)
    return {
        "tune_fit": tune_fit,
        "tune_val": tune_val,
        "calibration_fit": calib_fit,
        "calibration": calibration,
        "train": train,
        "test": test,
    }


def mask_gush(frame: pd.DataFrame, rate: float, seed: int) -> pd.DataFrame:
    """Hide the gush on a random ``rate`` share of rows (they get the city-level encoding).

    Training on some city-level rows teaches the model what an input without a gush
    looks like, instead of treating it as an out-of-distribution "gush with 0 deals".
    """
    if rate <= 0:
        return frame
    hidden = np.random.default_rng(seed).random(len(frame)) < rate
    return frame.assign(gush=np.where(hidden, -1, frame["gush"]))


def fit_lgbm(
    frame: pd.DataFrame,
    encoder: GushEncoder,
    params: dict[str, Any],
    mask_rate: float = 0.0,
):
    """Fit LightGBM on log price, optionally with gush masking (see ``mask_gush``)."""
    masked = mask_gush(frame, mask_rate, settings.seed)
    return lgb.LGBMRegressor(**params).fit(build_matrix(masked, encoder), np.log(frame["price"]))


def fit_models(frame: pd.DataFrame, encoder: GushEncoder, params: dict[str, Any]):
    """Fit the gush-level model and the city-level model (every gush hidden).

    Chosen over gush masking in one model, which made gush-level estimates worse
    (DECISIONS.md, decision 19). Both use the same tuned hyper-parameters.
    """
    return fit_lgbm(frame, encoder, params), fit_lgbm(frame, encoder, params, mask_rate=1.0)


def predict_modes(
    models: tuple, encoder: GushEncoder, frame: pd.DataFrame
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Prices with the gush and city-level, plus which rows have a gush seen in training.

    Rows whose gush the encoder has never seen are priced by the city-level model in
    both modes, exactly as the app does after ``resolve_gush`` drops an unknown gush.
    """
    gush_model, city_model = models
    p_city = np.exp(city_model.predict(build_matrix(frame.assign(gush=-1), encoder)))
    seen = frame["gush"].isin(encoder.gush_stats_.index).to_numpy()
    p_gush = np.where(seen, np.exp(gush_model.predict(build_matrix(frame, encoder))), p_city)
    return p_gush, p_city, seen


def summarize(
    price: pd.Series, pred: np.ndarray, low: np.ndarray | None = None, high=None
) -> dict[str, float]:
    """Error metrics plus median signed error and, if given, interval coverage."""
    out = metrics(price, pred)
    out["median_bias_pct"] = float(100 * np.median(np.asarray(pred) / np.asarray(price) - 1))
    if low is not None:
        inside = (np.asarray(price) >= low) & (np.asarray(price) <= high)
        out["interval_coverage"] = float(100 * inside.mean())
        out["median_interval_width_pct"] = float(
            100 * np.median((np.asarray(high) - low) / np.asarray(pred))
        )
    return out


def evaluate_frozen(
    train: pd.DataFrame,
    test: pd.DataFrame,
    params: dict[str, Any],
    intervals: ConformalIntervals,
) -> tuple[dict[str, Any], pd.DataFrame]:
    """Score models trained on ``train`` only, on ``test``, with and without the gush.

    These are the only numbers the README and the app report. The model scored here
    never sees the test period; the deployed model is a separate refit.
    """
    encoder = GushEncoder().fit(train)
    p_gush, p_city, seen = predict_modes(fit_models(train, encoder, params), encoder, test)
    ridge = linear_baseline(build_matrix(train, encoder), np.log(train["price"]))
    city = test["city"].astype(str)

    out = test.copy()
    modes = {
        "with_gush": (test, p_gush, np.where(seen, "gush", "city")),
        "city_level": (test.assign(gush=-1), p_city, np.full(len(test), "city")),
    }
    results: dict[str, Any] = {}
    by_city = []
    for name, (frame, pred, mode) in modes.items():
        x = build_matrix(frame, encoder)
        low, high = intervals.apply(pred, city, mode)
        suffix = "" if name == "with_gush" else "_city"
        out[f"pred{suffix}"], out[f"pred_low{suffix}"], out[f"pred_high{suffix}"] = pred, low, high
        results[name] = {
            "lightgbm": summarize(test["price"], pred, low, high),
            "median_ppsqm": summarize(test["price"], median_ppsqm_baseline(train, frame)),
            "ridge": summarize(test["price"], np.exp(ridge.predict(x))),
        }
        for c in sorted(city.unique()):
            m = (city == c).to_numpy()
            row = summarize(test["price"][m], pred[m], low[m], high[m])
            by_city.append({"mode": name, "city": c, **row})
    results["unseen_gush_share_pct"] = float(100 * (~seen).mean())
    out["gush_seen"] = seen
    return {"results": results, "by_city": by_city}, out


def git_commit() -> str | None:
    """Return the current git commit, recorded with the evaluation for traceability."""
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
            cwd=PROJECT_ROOT,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run(df: pd.DataFrame | None = None, n_trials: int | None = None) -> dict[str, Any]:
    """Tune, calibrate, run the frozen evaluation, then refit and save the deployed model."""
    n_trials = n_trials if n_trials is not None else settings.optuna_trials
    df = load_clean() if df is None else df
    w = make_windows(df, settings.test_months)
    span = {
        k: {
            "start": str(v.deal_date.min().date()),
            "end": str(v.deal_date.max().date()),
            "rows": len(v),
        }
        for k, v in w.items()
    }
    for k, v in span.items():
        logger.info("%-16s %6d rows  %s .. %s", k, v["rows"], v["start"], v["end"])

    # 1. Hyper-parameters, tuned on a window before calibration and test
    tune_enc = GushEncoder().fit(w["tune_fit"])
    best_params, best_iter = tune(
        build_matrix(w["tune_fit"], tune_enc),
        np.log(w["tune_fit"]["price"]),
        build_matrix(w["tune_val"], tune_enc),
        np.log(w["tune_val"]["price"]),
        n_trials,
    )
    params = lgbm_params(None, **best_params, subsample_freq=1)
    # Slightly more trees than the tuning optimum, since every refit sees more data.
    params["n_estimators"] = int(best_iter * 1.1)

    # 2. Conformal intervals from a model that never trained on the calibration window
    intervals = calibrate_intervals(w["calibration_fit"], w["calibration"], params)

    # 3. Frozen evaluation: trained up to the test period, scored on it, then never redone
    evaluation, test_pred = evaluate_frozen(w["train"], w["test"], params, intervals)
    version = f"test_{span['test']['start']}_{span['test']['end']}"
    evaluation = {
        "version": version,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "git_commit": git_commit(),
        "windows": span,
        "params": params,
        "optuna_trials": n_trials,
        "intervals": {
            "target_coverage": intervals.coverage,
            "min_samples": intervals.min_samples,
            "fallback_strata": [list(k) for k in intervals.fallback_],
            "calibration_counts": {f"{c}|{m}": n for (c, m), n in intervals.counts_.items()},
        },
        **evaluation,
    }
    for mode, res in evaluation["results"].items():
        if isinstance(res, dict):
            for name, m in res.items():
                logger.info(
                    "%-10s %-13s MAPE %5.1f%%  median %5.1f%%  within10 %5.1f%%",
                    mode,
                    name,
                    m["mape"],
                    m["median_ape"],
                    m["within_10pct"],
                )

    # 4. Deployed model: same settings, refit on every deal up to the latest one
    encoder = GushEncoder().fit(df)
    model, city_model = fit_models(df, encoder, params)
    bundle = {
        "model": model,
        "city_model": city_model,
        "encoder": encoder,
        "categories": {c: list(add_basic_features(df)[c].cat.categories) for c in CATEGORICAL},
        "gush_by_city": gush_by_city(df),
        "trained_until": str(df.deal_date.max().date()),
        "intervals": intervals,
        "evaluation_file": f"{version}.json",
    }
    _save(bundle, evaluation, test_pred, df)
    _log_mlflow(evaluation, bundle)
    return evaluation


def _save(bundle: dict, evaluation: dict, test_pred: pd.DataFrame, df: pd.DataFrame) -> None:
    """Persist the deployed bundle, the frozen evaluation and the UI reference deals."""
    eval_dir = settings.models_dir / "evaluation"
    eval_dir.mkdir(parents=True, exist_ok=True)
    with (eval_dir / bundle["evaluation_file"]).open("w") as fh:
        json.dump(evaluation, fh, indent=2)
    joblib.dump(bundle, settings.models_dir / BUNDLE_NAME, compress=3)
    # The new local bundle is now the deployed one: drop any pointer to an older release.
    (settings.models_dir / POINTER_NAME).unlink(missing_ok=True)
    test_pred.to_parquet(settings.models_dir / "test_predictions.parquet", index=False)
    # Comparable deals for the UI: recent deals only, small enough to ship.
    reference = df[df["deal_date"] >= pd.Timestamp("2023-01-01")]
    reference[
        ["deal_date", "city", "gush", "property_type", "area_sqm", "rooms", "year_built", "price"]
    ].to_parquet(settings.models_dir / "reference_deals.parquet", index=False)
    logger.info("saved model bundle and %s to %s", bundle["evaluation_file"], settings.models_dir)


def _log_mlflow(evaluation: dict, bundle: dict) -> None:
    """Log the frozen evaluation and the deployed model's metadata to MLflow."""
    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment("israel-housing-price")
    with mlflow.start_run(run_name=f"evaluation_{evaluation['version']}"):
        mlflow.log_params({**evaluation["params"], "optuna_trials": evaluation["optuna_trials"]})
        for mode, res in evaluation["results"].items():
            if isinstance(res, dict):
                for name, m in res.items():
                    mlflow.log_metrics({f"{mode}.{name}.{k}": v for k, v in m.items()})
        mlflow.log_dict(evaluation, "evaluation.json")
        mlflow.set_tag("deployed_trained_until", bundle["trained_until"])


def main() -> None:
    """CLI entry point: ``python -m housing_price.train [--trials N]``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=None, help="Optuna trials")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(n_trials=args.trials)


if __name__ == "__main__":
    main()
