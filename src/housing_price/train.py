"""Train baselines and the LightGBM model, log everything to MLflow, save the best.

Flow:
1. Time split: train = everything before the last ``test_months`` months.
2. Inside train, a second time split gives a validation window for Optuna.
3. Fit two baselines and the tuned LightGBM, compare all three on the test set.
4. Refit LightGBM on the full training period and save it with its encoder.
"""

from __future__ import annotations

import argparse
import json
import logging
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

from housing_price.config import BUNDLE_NAME, settings
from housing_price.evaluate import metrics, segment_report
from housing_price.features import (
    CATEGORICAL,
    NUMERIC,
    GushEncoder,
    add_basic_features,
    build_matrix,
    gush_by_city,
    time_split,
)
from housing_price.intervals import ConformalIntervals, coverage_report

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
    model = lgb.LGBMRegressor(**params).fit(
        build_matrix(fit_part, encoder), np.log(fit_part["price"])
    )
    residuals, cities, modes = [], [], []
    for mode, frame in (("gush", cal_part), ("city", cal_part.assign(gush=-1))):
        pred = model.predict(build_matrix(frame, encoder))
        residuals.append(np.log(frame["price"].to_numpy()) - pred)
        cities.append(frame["city"].astype(str).to_numpy())
        modes.append(np.full(len(frame), mode))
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


def run(n_trials: int | None = None) -> dict[str, dict[str, float]]:
    """Train, evaluate and save. Returns the test metrics of every model."""
    n_trials = n_trials if n_trials is not None else settings.optuna_trials
    df = load_clean()
    train, test = time_split(df, settings.test_months)
    fit_part, val_part = time_split(train, settings.test_months)
    logger.info(
        "train %d (%s..%s), test %d (%s..%s)",
        len(train),
        train.deal_date.min().date(),
        train.deal_date.max().date(),
        len(test),
        test.deal_date.min().date(),
        test.deal_date.max().date(),
    )

    mlflow.set_tracking_uri(settings.mlflow_uri)
    mlflow.set_experiment("israel-housing-price")
    results: dict[str, dict[str, float]] = {}
    split_info = {
        "train_rows": len(train),
        "test_rows": len(test),
        "test_start": str(test.deal_date.min().date()),
        "test_end": str(test.deal_date.max().date()),
    }

    # Baseline 1: median price per m2
    with mlflow.start_run(run_name="baseline_median_ppsqm"):
        pred = median_ppsqm_baseline(train, test)
        results["median_ppsqm"] = metrics(test["price"], pred)
        mlflow.log_params(split_info)
        mlflow.log_metrics({f"test_{k}": v for k, v in results["median_ppsqm"].items()})

    # Encoder fit on the full training period for the final comparison
    encoder = GushEncoder().fit(train)
    x_train, y_train = build_matrix(train, encoder), np.log(train["price"])
    x_test = build_matrix(test, encoder)

    # Baseline 2: linear regression
    with mlflow.start_run(run_name="baseline_ridge"):
        ridge = linear_baseline(x_train, y_train)
        results["ridge"] = metrics(test["price"], np.exp(ridge.predict(x_test)))
        mlflow.log_params(split_info)
        mlflow.log_metrics({f"test_{k}": v for k, v in results["ridge"].items()})

    # Main model: tune on (fit_part -> val_part) with an encoder that never sees val
    val_encoder = GushEncoder().fit(fit_part)
    best_params, best_iter = tune(
        build_matrix(fit_part, val_encoder),
        np.log(fit_part["price"]),
        build_matrix(val_part, val_encoder),
        np.log(val_part["price"]),
        n_trials,
    )
    params = lgbm_params(None, **best_params, subsample_freq=1)
    intervals = calibrate_intervals(fit_part, val_part, {**params, "n_estimators": best_iter})
    # Slightly more trees than the validation optimum, since the refit sees more data.
    params["n_estimators"] = int(best_iter * 1.1)
    with mlflow.start_run(run_name="lightgbm"):
        model = lgb.LGBMRegressor(**params).fit(x_train, y_train)
        test = test.assign(pred=np.exp(model.predict(x_test)))
        results["lightgbm"] = metrics(test["price"], test["pred"])
        segments = segment_report(test)
        test = test.assign(
            mode=np.where(test["gush"].isin(encoder.gush_stats_.index), "gush", "city")
        )
        low, high = intervals.apply(test["pred"], test["city"], test["mode"])
        test = test.assign(pred_low=low, pred_high=high)
        coverage = coverage_report(test["price"], low, high, test["city"])
        results["lightgbm"]["interval_coverage"] = float(
            ((test["price"] >= low) & (test["price"] <= high)).mean() * 100
        )
        mlflow.log_params({**split_info, **params, "optuna_trials": n_trials})
        mlflow.log_metrics({f"test_{k}": v for k, v in results["lightgbm"].items()})
        mlflow.log_text(segments.to_csv(index=False), "segments.csv")

    for name, m in results.items():
        logger.info(
            "%-14s MAE %9.0f  MAPE %5.1f%%  within10 %5.1f%%",
            name,
            m["mae"],
            m["mape"],
            m["within_10pct"],
        )

    _save(model, encoder, intervals, train, test, segments, coverage, results, split_info)
    return results


def _save(model, encoder, intervals, train, test, segments, coverage, results, split_info) -> None:
    """Persist the model bundle, a reference sample for the UI, and metrics."""
    settings.models_dir.mkdir(parents=True, exist_ok=True)
    # Comparable deals for the UI: recent deals only, small enough to ship.
    reference = pd.concat([train, test.drop(columns="pred")]).query(
        "deal_date >= @pd.Timestamp('2023-01-01')"
    )
    bundle = {
        "model": model,
        "encoder": encoder,
        "categories": {c: list(add_basic_features(train)[c].cat.categories) for c in CATEGORICAL},
        "gush_by_city": gush_by_city(train),
        "trained_until": str(train.deal_date.max().date()),
        "intervals": intervals,
    }
    joblib.dump(bundle, settings.models_dir / BUNDLE_NAME, compress=3)
    reference[
        ["deal_date", "city", "gush", "property_type", "area_sqm", "rooms", "year_built", "price"]
    ].to_parquet(settings.models_dir / "reference_deals.parquet", index=False)
    test.to_parquet(settings.models_dir / "test_predictions.parquet", index=False)
    segments.to_csv(settings.models_dir / "segments.csv", index=False)
    with (settings.models_dir / "metrics.json").open("w") as fh:
        json.dump(
            {
                "split": split_info,
                "test": results,
                "interval_coverage_by_city": coverage.to_dict(orient="records"),
                "interval_fallback_strata": [list(k) for k in intervals.fallback_],
            },
            fh,
            indent=2,
        )
    logger.info("saved model bundle to %s", settings.models_dir)


def main() -> None:
    """CLI entry point: ``python -m housing_price.train [--trials N]``."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trials", type=int, default=None, help="Optuna trials")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    run(args.trials)


if __name__ == "__main__":
    main()
