"""Write the figures used in the README: global SHAP importance and error by segment."""

from __future__ import annotations

import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from housing_price.config import PROJECT_ROOT, settings
from housing_price.features import build_matrix
from housing_price.predict import FEATURE_LABELS, load_bundle, load_evaluation

logger = logging.getLogger(__name__)
FIG_DIR = PROJECT_ROOT / "reports" / "figures"


def shap_summary(sample_size: int = 3000) -> None:
    """Beeswarm of SHAP values on a sample of test deals."""
    bundle = load_bundle()
    test = pd.read_parquet(settings.models_dir / "test_predictions.parquet")
    sample = test.sample(min(sample_size, len(test)), random_state=settings.seed)
    x = build_matrix(sample, bundle["encoder"]).rename(columns=FEATURE_LABELS)
    values = shap.TreeExplainer(bundle["model"]).shap_values(x)
    plt.figure()
    shap.summary_plot(values, x, show=False, max_display=10)
    plt.title("SHAP values of the live model on recent deals (effect on log price)")
    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_summary.png", dpi=150)
    plt.close("all")


def error_by_city() -> None:
    """Horizontal bars of MAPE per city on the test set."""
    rows = load_evaluation()["by_city"]
    city = pd.DataFrame([r for r in rows if r["mode"] == "with_gush"]).sort_values("mape")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.barh(city["city"], city["mape"], color="#3b6ea8")
    for y, v in enumerate(city["mape"]):
        ax.text(v + 0.2, y, f"{v:.1f}%", va="center", fontsize=9)
    ax.set_xlabel("MAPE on held-out test deals, with gush (%)")
    ax.set_title("Where the model is strong and weak")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "mape_by_city.png", dpi=150)
    plt.close(fig)


def predicted_vs_actual() -> None:
    """Scatter of predicted vs actual price on a log scale."""
    test = pd.read_parquet(settings.models_dir / "test_predictions.parquet")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.scatter(test["price"] / 1e6, test["pred"] / 1e6, s=3, alpha=0.2, color="#3b6ea8")
    lim = [0.3, 20]
    ax.plot(lim, lim, color="#888", lw=1)
    ax.set(xscale="log", yscale="log", xlim=lim, ylim=lim)
    ax.set_xlabel("Actual price (M NIS)")
    ax.set_ylabel("Predicted price (M NIS)")
    ax.set_title(f"Test set, n={len(test):,}")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "predicted_vs_actual.png", dpi=150)
    plt.close(fig)


def main() -> None:
    """CLI entry point: ``python -m housing_price.report``."""
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    np.random.seed(settings.seed)
    shap_summary()
    error_by_city()
    predicted_vs_actual()
    logger.info("figures written to %s", FIG_DIR)


if __name__ == "__main__":
    main()
