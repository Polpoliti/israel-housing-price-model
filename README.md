# Israeli Apartment Price Estimator

End-to-end ML system that estimates the sale price of an existing apartment in 10 large Israeli cities, explains each estimate with SHAP, and serves it through a FastAPI service and a Streamlit app.

**Live demo:** [israel-apartment-prices.streamlit.app](https://israel-apartment-prices.streamlit.app/)

![Streamlit demo](docs/streamlit_demo.png)

[![CI](https://github.com/polpoliti/israel-housing-price-model/actions/workflows/ci.yml/badge.svg)](https://github.com/polpoliti/israel-housing-price-model/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Problem

Buyers and sellers in Israel usually price an apartment from a handful of nearby listings, and asking prices are not sale prices. The Israel Tax Authority publishes every reported real-estate deal, but the raw register is hard to use: it mixes offices, parking spots, partial ownership shares and bulk sales with ordinary apartment sales.

**Question:** given an apartment's city, location block, size, rooms and age, what would it sell for today, and why?

## Key Results

Test set: the **last 6 months of data (Jan to Jun 2026, 7,263 deals)**. Every model was trained only on deals from before that window (169,835 deals, 2019 to 2025).

| Model | MAE (NIS) | MAPE | Median error | Within 10% of the price |
| --- | ---: | ---: | ---: | ---: |
| Median price/m² of the block × area | 502,954 | 19.4% | 16.1% | 31.8% |
| Ridge regression | 418,801 | 17.6% | 12.5% | 41.5% |
| **LightGBM (Optuna-tuned)** | **294,053** | **11.9%** | **7.6%** | **60.4%** |

LightGBM cuts the absolute error by 42% compared with the appraiser-style baseline. For the typical apartment the estimate is within 7.6% of the real price.

<p>
  <img src="reports/figures/mape_by_city.png" width="49%" alt="MAPE by city">
  <img src="reports/figures/predicted_vs_actual.png" width="40%" alt="Predicted vs actual">
</p>

**Where the model is strong and where it is weak:**

- **Strong:** cities with uniform housing stock, such as Holon and Petah Tikva (8.2% MAPE), and the middle of the market, 1.5–2.5M NIS (9.0%).
- **Weak:** Jerusalem (15.9%) and Haifa (13.5%), whose blocks mix very different neighborhoods and building types; apartments under 1.5M NIS (19.1%), where a fixed error in shekels is a large error in percent; and luxury units above 4M NIS (14.0%).

**What drives the price** (SHAP on the test set): location dominates, followed by the market trend, area and rooms.

![SHAP summary](reports/figures/shap_summary.png)

## Approach

1. **Data:** 1.28M raw records for 10 cities, downloaded from the open mirror of the Tax Authority register at [over.org.il](https://www.over.org.il/projects/deals). Each city is one request, sent 5 seconds apart and cached on disk. nadlan.gov.il was not scraped: its deals API is protected by reCAPTCHA (see [DECISIONS.md](DECISIONS.md#1-data-source-overorgil-mirror-of-the-tax-authority-register)).
2. **Cleaning:** [pandera](https://pandera.readthedocs.io/) schemas validate the raw file and the clean table. Every rule logs how many rows it drops. The rules keep whole-unit sales of existing apartments and drop partial shares, bulk deals, pre-sales and months still affected by reporting lag. 177,098 deals remain.
3. **Features:** area, rooms, m² per room, year built, building age, property type, city, a market-trend index, and the **gush** (cadastral block). The data has no street address, so the gush is the location unit. It is target-encoded with smoothing toward the city mean, and the encoder is fit on training rows only.
4. **Time-based split:** the model is trained on the past and tested on the most recent 6 months. A random split would put deals from the same building and month on both sides, which makes accuracy look better than it would be on new deals. Optuna tunes 40 trials on a second time split inside the training period.
5. **Target:** log(price) with an L1 objective, so errors are relative and robust to outliers.
6. **Explanations:** LightGBM's exact TreeSHAP values (`pred_contrib=True`), shown as a percent effect per feature. The effects multiply back to the prediction, and a test checks this.
7. **Uncertainty:** the range shown is the 80th percentile of relative error on the test set (±16.8%). It comes from measured errors, not an assumption.

**Iterations that shaped the model** (all logged in MLflow, details in [DECISIONS.md](DECISIONS.md)):

- **Pre-sales removed.** The first model reached 18.6% MAPE. 89% of its worst errors were pre-sales, which include below-market subsidised programmes that the data cannot tell apart. They had 33% MAPE, compared with 12% for existing apartments.
- **Building-level encoding tested and rejected.** A leakage-free, building-level (gush + helka) location encoding was tested. It gained only 0.4 points and was not adopted.

![MLflow runs](docs/mlflow_runs.png)

## Architecture

```mermaid
flowchart LR
    A[over.org.il<br>Tax Authority deals] -->|ingest.py<br>rate-limited, cached| B[(data/raw<br>CSV per city)]
    B -->|validate.py<br>pandera| C[clean.py]
    C --> D[(deals.parquet)]
    D --> E[features.py<br>time split +<br>gush encoding]
    E --> F[train.py<br>baselines + LightGBM<br>+ Optuna]
    F -->|params, metrics| G[(MLflow)]
    F --> H[(model.joblib)]
    H --> I[FastAPI<br>/predict]
    H --> J[Streamlit app]
    I -.->|docker compose| J
```

## Tech Stack

| Area | Tools |
| --- | --- |
| Data | pandas, pyarrow, httpx, pandera |
| Modelling | LightGBM, scikit-learn, Optuna, SHAP |
| Tracking | MLflow (SQLite store) |
| Serving | FastAPI, pydantic, Streamlit, Plotly |
| Engineering | uv, ruff, pytest, pre-commit, Make, Docker, docker compose, GitHub Actions |

## How to Run

The trained model is included in the repo, so the app runs without training:

```bash
make setup     # install dependencies with uv
make run       # API on :8000 and Streamlit on :8501
```

To rebuild everything from the raw data (about 15 minutes to download, about 30 minutes to train):

```bash
make data && make train
```

Other commands: `make test`, `make lint`, `make eda` (rebuilds the EDA notebook), `make mlflow` (experiment UI on :5000), `make docker` (API and UI in containers).

API example:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"city": "Tel Aviv-Yafo", "area_sqm": 85, "rooms": 3.5, "year_built": 1995, "gush": 6900}'
```

## Project Structure

```
├── src/housing_price/
│   ├── config.py      # settings and paths (env vars: HOUSING_*)
│   ├── ingest.py      # download + cache raw deals per city
│   ├── validate.py    # pandera schemas for raw and clean data
│   ├── clean.py       # business rules, each logged
│   ├── features.py    # features, gush target encoding, time split
│   ├── train.py       # baselines, Optuna, LightGBM, MLflow, artifacts
│   ├── evaluate.py    # MAE / MAPE and error by segment
│   ├── predict.py     # load model, predict + SHAP explanation
│   ├── api.py         # FastAPI service
│   └── report.py      # README figures
├── app/streamlit_app.py
├── tests/             # cleaning rules, leakage, API (pytest)
├── notebooks/         # EDA only (generated by build_eda.py)
├── models/            # trained model, metrics, reference deals
├── reports/figures/
├── Dockerfile, docker-compose.yml, Makefile
├── .github/workflows/ # CI + monthly data refresh
└── DECISIONS.md       # what was decided, alternatives, and why
```

## Limitations & Next Steps

- **Location is coarse.** The register has no address, only the gush, and users rarely know their gush (it can be looked up on [govmap.gov.il](https://www.govmap.gov.il)). Without one, the estimate is city-level. Next: map addresses to gushim with the national address register.
- **No floor, condition, parking or elevator.** These fields are missing from the source, and they explain much of the remaining error.
- **Pre-sales are out of scope** (see above). A separate model would need a source that flags subsidised deals.
- **Market level is frozen at the training cutoff** (end of 2025). Tree models do not extrapolate trends. Refitting monthly on all data is automated in `.github/workflows/monthly-retrain.yml`, but the new metrics still need a human review.
- **One price range for all cities.** The ±16.8% range should be computed per city, since errors vary from 8% to 16%.

## Author

**Ariel Politi**: B.Sc. in Data Science · [GitHub](https://github.com/polpoliti)

Data: Israel Tax Authority real-estate deals register, via [over.org.il](https://www.over.org.il/projects/deals). Not financial advice.
