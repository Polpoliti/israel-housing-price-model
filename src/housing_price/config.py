"""Central configuration: paths, data source, and modelling constants.

Values can be overridden with environment variables prefixed ``HOUSING_``
(for example ``HOUSING_API_URL``), see ``.env.example``.
"""

from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Settlement codes (CBS "semel yishuv") of the cities included in the project.
# Chosen as the ten largest cities by population with high deal volume.
CITIES: dict[int, str] = {
    5000: "Tel Aviv-Yafo",
    3000: "Jerusalem",
    4000: "Haifa",
    8300: "Rishon LeZion",
    7900: "Petah Tikva",
    70: "Ashdod",
    7400: "Netanya",
    9000: "Beer Sheva",
    6600: "Holon",
    8600: "Ramat Gan",
}


BUNDLE_NAME = "model.joblib"


class Settings(BaseSettings):
    """Runtime settings, overridable through environment variables."""

    model_config = SettingsConfigDict(env_prefix="HOUSING_", env_file=".env", extra="ignore")

    # Data source: the open Tax Authority deals register mirrored by over.org.il.
    source_url: str = (
        "https://www.over.org.il/api/append/fd06f5ae-8a4f-4120-b275-8a514ad23499/download.csv"
    )
    request_delay_s: float = 5.0  # matches the Crawl-delay most Israeli open-data sites ask for
    request_timeout_s: float = 300.0

    raw_dir: Path = PROJECT_ROOT / "data" / "raw"
    processed_dir: Path = PROJECT_ROOT / "data" / "processed"
    models_dir: Path = PROJECT_ROOT / "models"
    mlflow_uri: str = f"sqlite:///{PROJECT_ROOT / 'mlflow.db'}"

    # Modelling window and split
    min_deal_year: int = 2019
    test_months: int = 6  # the most recent N months are held out as the test set
    seed: int = 42
    optuna_trials: int = 40
    interval_coverage: float = 0.8  # target coverage of the likely-price range

    # Serving
    api_url: str = "http://localhost:8000"


settings = Settings()
