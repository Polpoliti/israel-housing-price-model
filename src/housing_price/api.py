"""FastAPI service: ``POST /predict`` returns a price estimate with its explanation."""

from __future__ import annotations

import logging
from datetime import date
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, model_validator

from housing_price import __version__
from housing_price.config import CITIES
from housing_price.predict import load_bundle, predict_one

logger = logging.getLogger(__name__)

# A fixed bound keeps the published schema stable; new buildings sold at completion can
# carry the current or next year.
MAX_YEAR_BUILT = 2030

CityName = Literal[tuple(CITIES.values())]  # type: ignore[valid-type]


class ApartmentIn(BaseModel):
    """Description of the apartment to price."""

    city: CityName = Field(examples=["Tel Aviv-Yafo"])
    property_type: Literal["apartment", "garden", "rooftop"] = "apartment"
    area_sqm: float = Field(ge=20, le=400, examples=[85])
    rooms: float = Field(ge=1, le=8, multiple_of=0.5, examples=[3.5])
    year_built: int | None = Field(default=None, ge=1900, le=MAX_YEAR_BUILT, examples=[1995])
    gush: int | None = Field(
        default=None,
        gt=0,
        description="Cadastral block (gush). Used when it has past deals in the city; "
        "otherwise the city-level model answers and `notes` explains why.",
        examples=[6970],
    )
    deal_date: date | None = Field(
        default=None, description="Defaults to the latest date the model was trained on."
    )

    @model_validator(mode="after")
    def _plausible_room_size(self) -> ApartmentIn:
        if self.area_sqm / self.rooms < 8:
            raise ValueError("area per room is below 8 m2, check area_sqm and rooms")
        return self


class PredictionOut(BaseModel):
    """Estimate, a split-conformal 80% range, and per-feature effects in percent."""

    price: float
    price_low: float
    price_high: float
    base_price: float
    contributions: dict[str, float]
    trained_until: str
    gush_status: Literal["not_provided", "used", "unknown", "other_city"] = Field(
        description="Whether the gush was used, or why it was ignored."
    )
    location_level: Literal["gush", "city"] = Field(
        description="'gush' when the estimate used the gush, otherwise 'city'."
    )
    notes: list[str] = Field(default_factory=list, description="Warnings about the input.")


app = FastAPI(
    title="Israeli Apartment Price Estimator",
    version=__version__,
    description=(
        "Price estimates for apartments in Israel's 10 largest cities, from LightGBM models "
        "trained on Israel Tax Authority deal records. Every estimate comes with a calibrated "
        "80% range and SHAP effects per factor. Evaluation, limitations and code: "
        "https://github.com/Polpoliti/israel-housing-price-model"
    ),
    license_info={"name": "MIT"},
)


@app.get("/health")
def health() -> dict[str, str]:
    """Liveness check that also confirms the model can be loaded."""
    try:
        bundle = load_bundle()
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    return {"status": "ok", "trained_until": bundle["trained_until"]}


@app.post("/predict", response_model=PredictionOut)
def predict(apartment: ApartmentIn) -> PredictionOut:
    """Estimate the sale price of one apartment."""
    try:
        result = predict_one(**apartment.model_dump())
    except FileNotFoundError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    logger.info("predicted %.0f for %s", result.price, apartment.city)
    return PredictionOut(**result.__dict__)
