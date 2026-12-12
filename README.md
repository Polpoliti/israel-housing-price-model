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

All numbers come from one **frozen evaluation** ([`models/evaluation/test_2025-12-31_2026-06-30.json`](models/evaluation/test_2025-12-31_2026-06-30.json)): models trained only on the 169,835 deals up to Dec 2025, scored on the **next 6 months (Jan to Jun 2026, 7,263 deals)**, which they never saw. Each test deal is scored twice: **with its gush** (cadastral block), and **city-level**, with the gush hidden, as when a user leaves it empty. The live model was then retrained on all deals through 30 Jun 2026 and is not re-scored, because it has seen the test months ([DECISIONS #13](DECISIONS.md#13-frozen-evaluation-then-a-refit-for-serving)).

| Model | MAPE, with gush | Median error, with gush | Within 10%, with gush | MAPE, city-level | Median error, city-level |
| --- | ---: | ---: | ---: | ---: | ---: |
| Block median price/m², trend-adjusted | 16.6% | 11.7% | 43.8% | 19.9% | 14.4% |
| Ridge regression | 17.6% | 12.5% | 41.5% | 20.9% | 15.0% |
| **LightGBM (Optuna-tuned)** | **11.8%** | **7.3%** | **61.5%** | **16.0%** | **10.4%** |

- With the gush, the typical estimate is within **7.3%** of the real price, and LightGBM cuts MAPE by 4.9 points against the strongest baseline. Without the gush it is within **10.4%**, using a separate city-level model ([DECISIONS #19](DECISIONS.md#19-city-level-estimates-a-separate-model-not-gush-masking)).
- **80% price range:** split-conformal, calibrated per city and mode on the 6 months before the test window. On the test deals it held **82.2%** of prices in both modes (75.6% to 88.1% by city with the gush), with a median width of 38% of the estimate with the gush and 47% city-level ([DECISIONS #10](DECISIONS.md#10-price-range-split-conformal-per-city-and-per-mode)).
- **Bias:** median signed error -0.15% with the gush, +0.20% city-level. Errors by true-price decile run from +3.7% (cheapest) to -5.8% (most expensive), which is regression to the mean; by predicted-price decile they stay within ±1.8%.

<p>
  <img src="reports/figures/mape_by_city.png" width="49%" alt="MAPE by city">
  <img src="reports/figures/predicted_vs_actual.png" width="40%" alt="Predicted vs actual">
</p>

**Where the model is strong and where it is weak** (with the gush):

- **Strong:** cities with uniform housing stock: Petah Tikva (7.9% MAPE), Holon (8.2%) and Rishon LeZion (8.3%).
- **Weak:** Jerusalem (15.6%), Haifa (13.4%) and Tel Aviv-Yafo (13.0%), whose blocks mix very different buildings. Without the gush, Tel Aviv-Yafo is the weakest city by far (17.7% median error), because location inside the city matters most there.

**What drives the price** (SHAP values of the live model on recent deals): location dominates, followed by the market trend, area and rooms.

![SHAP summary](reports/figures/shap_summary.png)

## Approach

1. **Data:** 1.28M raw records for 10 cities, downloaded from the open mirror of the Tax Authority register at [over.org.il](https://www.over.org.il/projects/deals). Each city is one request, sent 5 seconds apart and cached on disk. nadlan.gov.il was not scraped: its deals API is protected by reCAPTCHA (see [DECISIONS.md](DECISIONS.md#1-data-source-overorgil-mirror-of-the-tax-authority-register)).
2. **Cleaning:** [pandera](https://pandera.readthedocs.io/) schemas validate the raw file and the clean table. Every rule logs how many rows it drops. The rules keep whole-unit sales of existing apartments and drop partial shares, bulk deals, pre-sales and months still affected by reporting lag. 177,098 deals remain.
3. **Features:** area, rooms, m² per room, year built, building age, property type, city, a market-trend index, and the **gush** (cadastral block). The data has no street address, so the gush is the location unit. It is target-encoded with smoothing toward the city mean, and the encoder is fit on training rows only.
4. **Time-based windows:** Optuna tunes 40 trials on Jan to Jun 2025, conformal intervals are calibrated on Jul to Dec 2025, and the frozen test is Jan to Jun 2026. A random split would put deals from the same building and month on both sides, which makes accuracy look better than it would be on new deals.
5. **Target:** log(price) with an L1 objective, so errors are relative and robust to outliers.
6. **Explanations:** LightGBM's exact TreeSHAP values (`pred_contrib=True`), shown as a percent effect per feature. The effects multiply back to the prediction, and a test checks this.
7. **Uncertainty:** split-conformal 80% ranges in log space (so they can be asymmetric), one per city and per mode, calibrated on a window the calibration model never trained on.
8. **Input checks:** a gush that the model has never seen in the selected city (unknown, or from another city) is dropped with a visible note, and the estimate is labelled city-level.

**Iterations that shaped the model** (all logged in MLflow, details in [DECISIONS.md](DECISIONS.md)):

- **Pre-sales removed.** The first model reached 18.6% MAPE. 89% of its worst errors were pre-sales, which include below-market subsidised programmes that the data cannot tell apart. They had 33% MAPE, compared with 12% for existing apartments.
- **Building-level encoding tested and rejected.** A leakage-free, building-level (gush + helka) location encoding was tested. It gained only 0.4 points and was not adopted.
- **External review, then fixes.** An outside reviewer tested the live app. Each finding was reproduced with [`scripts/audit.py`](scripts/audit.py) before fixing: an invalid gush was silently ignored; the ±16.8% range was calibrated on the test set itself and covered only 60% of prices city-level; the block-median baseline ignored the price trend; and the headline 7.6% was a with-gush number while the default flow has no gush. Suspected under-prediction was checked and not confirmed.

![MLflow runs](docs/mlflow_runs.png)

## Architecture

```mermaid
flowchart LR
    A[over.org.il<br>Tax Authority deals] -->|ingest.py<br>rate-limited, cached| B[(data/raw<br>CSV per city)]
    B -->|validate.py<br>pandera| C[clean.py]
    C --> D[(deals.parquet)]
    D --> E[features.py<br>time split +<br>gush encoding]
    E --> F[train.py<br>Optuna, conformal calibration,<br>frozen evaluation, refit]
    F -->|params, metrics| G[(MLflow)]
    F --> K[(evaluation/*.json<br>frozen test metrics)]
    F --> H[(model.joblib<br>gush + city models)]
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
│   ├── train.py       # windows, Optuna, calibration, frozen evaluation, refit
│   ├── intervals.py   # split-conformal ranges per city and mode
│   ├── evaluate.py    # MAE / MAPE and error by segment
│   ├── predict.py     # gush check, predict + SHAP explanation
│   ├── comps.py       # comparable deals for the UI
│   ├── api.py         # FastAPI service
│   └── report.py      # README figures
├── app/streamlit_app.py
├── scripts/           # audit of the review findings, experiments
├── tests/             # cleaning, leakage, intervals, baseline, training flow, API
├── notebooks/         # EDA only (generated by build_eda.py)
├── models/            # live model, frozen evaluation JSON, reference deals
├── reports/figures/
├── Dockerfile, docker-compose.yml, Makefile
├── .github/workflows/ # CI + monthly data refresh
└── DECISIONS.md       # what was decided, alternatives, and why
```

## Limitations & Next Steps

- **Location is coarse.** The register has no address, only the gush, and users rarely know their gush (it can be looked up on [govmap.gov.il](https://www.govmap.gov.il)). Without one, the estimate is city-level and its median error is about 40% higher (10.4% vs 7.3%). Next: map addresses or neighbourhoods to gushim.
- **No floor, condition, parking or elevator.** These fields are missing from the source, and they explain much of the remaining error.
- **Pre-sales are out of scope** (see above). A separate model would need a source that flags subsidised deals.
- **The market level is frozen at the last training month** (Jun 2026). Tree models cannot extrapolate the date trend, so a later date gets the same market effect. A design that predicts price relative to a separately nowcast city index is proposed in [DECISIONS #18](DECISIONS.md#18-limitation-the-date-trend-cannot-be-extrapolated).
- **One test window.** The metrics come from a single 6-month split. A rolling-origin backtest would show how stable they are over time.
- **The monthly refresh workflow** retrains and uploads the results for review, but does not deploy and has no metric gate yet.

## Author

**Ariel Politi**: B.Sc. in Data Science · [GitHub](https://github.com/polpoliti)

Data: Israel Tax Authority real-estate deals register, via [over.org.il](https://www.over.org.il/projects/deals). Not financial advice.
