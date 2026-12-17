# Israeli Apartment Price Estimator

End-to-end ML system that estimates the sale price of an apartment in Israel's 10 largest cities, gives a calibrated 80% range and a SHAP explanation for every estimate, and serves it through a FastAPI service and a Streamlit app (English and Hebrew). A monthly GitHub Actions job retrains it and deploys only if a metric gate passes.

**Live demo:** [israel-apartment-prices.streamlit.app](https://israel-apartment-prices.streamlit.app/) · **API reference:** [polpoliti.github.io/israel-housing-price-model](https://polpoliti.github.io/israel-housing-price-model/) · **Model card:** [MODEL_CARD.md](MODEL_CARD.md)

![Streamlit demo](docs/streamlit_demo.png)

[![CI](https://github.com/polpoliti/israel-housing-price-model/actions/workflows/ci.yml/badge.svg)](https://github.com/polpoliti/israel-housing-price-model/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

## Problem

Buyers and sellers in Israel usually price an apartment from a handful of nearby listings, and asking prices are not sale prices. The Israel Tax Authority publishes every reported real-estate deal, but the raw register is hard to use: it mixes offices, parking spots, partial ownership shares and bulk sales with ordinary apartment sales.

**Question:** given an apartment's city, location block, size, rooms and age, what would it sell for today, and why?

## Key Results

<!-- metrics:readme-results:start -->
All numbers come from one **frozen evaluation** ([`models/evaluation/test_2025-12-31_2026-06-30.json`](models/evaluation/test_2025-12-31_2026-06-30.json)): models trained only on the 169,835 deals up to Dec 2025, scored on the **next 6 months (2025-12-31 to 2026-06-30, 7,263 deals)**, which they never saw. Each test deal is scored twice: **with its gush** (cadastral block), and **city-level**, with the gush hidden, as when a user leaves it empty. The live model was then retrained on all deals through 30 Jun 2026 and is not re-scored, because it has seen the test months ([DECISIONS #13](DECISIONS.md#13-frozen-evaluation-then-a-refit-for-serving)).

| Model | MAPE, with gush | Median error, with gush | Within 10%, with gush | MAPE, city-level | Median error, city-level |
| --- | ---: | ---: | ---: | ---: | ---: |
| Block median price/m², trend-adjusted | 16.6% | 11.7% | 43.8% | 19.9% | 14.4% |
| Ridge regression | 17.6% | 12.5% | 41.5% | 20.9% | 15.0% |
| **LightGBM (Optuna-tuned)** | **11.8%** | **7.3%** | **61.5%** | **16.0%** | **10.4%** |

- With the gush, the typical estimate is within **7.3%** of the real price, and LightGBM cuts MAPE by 4.9 points against the strongest baseline. Without the gush it is within **10.4%**, using a separate city-level model ([DECISIONS #19](DECISIONS.md#19-city-level-estimates-a-separate-model-not-gush-masking)).
- **80% price range:** split-conformal, calibrated per city and mode on the 6 months before the test window. On the test deals it held **82.2%** of prices with the gush and **82.2%** city-level (75.6% to 88.1% by city with the gush), with a median width of 38% of the estimate with the gush and 47% city-level ([DECISIONS #10](DECISIONS.md#10-price-range-split-conformal-per-city-and-per-mode)).
- **Bias:** median signed error −0.15% with the gush, +0.20% city-level. Errors by true-price decile run from +3.7% (cheapest) to −5.8% (most expensive), which is regression to the mean; by predicted-price decile they stay within ±1.8%.

**Where the model is strong and where it is weak** (MAPE with the gush): strongest in Petah Tikva (7.9%), Holon (8.2%), Rishon LeZion (8.3%); weakest in Jerusalem (15.6%), Haifa (13.4%), Tel Aviv-Yafo (13.0%). Without the gush the weakest city is Tel Aviv-Yafo (17.7% median error), where location inside the city matters most.
<!-- metrics:readme-results:end -->

<p>
  <img src="reports/figures/mape_by_city.png" width="49%" alt="MAPE by city">
  <img src="reports/figures/predicted_vs_actual.png" width="40%" alt="Predicted vs actual">
</p>

**Stable over time.** A rolling-origin backtest retrains on all deals before each half-year and scores that half-year ([`backtest.json`](models/evaluation/backtest.json), `make backtest`).

<!-- metrics:backtest:start -->
The median error with the gush stays between 7.3% and 8.6%, always well below the baseline:

| Test half-year | Deals | LightGBM, with gush | LightGBM, city-level | Block-median baseline |
| --- | ---: | ---: | ---: | ---: |
| H1 2024 | 12,847 | 8.3% | 11.5% | 12.2% |
| H2 2024 | 12,119 | 7.8% | 11.2% | 12.7% |
| H1 2025 | 9,475 | 7.6% | 10.8% | 12.2% |
| H2 2025 | 9,058 | 8.6% | 11.4% | 13.1% |
| H1 2026 | 7,263 | 7.3% | 10.4% | 11.7% |

The values are median errors. Hyper-parameters were tuned on H1 2025, so earlier rows are not fully out-of-sample.
<!-- metrics:backtest:end -->

**Largest misses.** Most of the worst errors are deals priced far below their block. In the Jan to Jun 2026 test window, six of the 15 largest come from one Jerusalem block (gush 30343) on one day, sold at 12% to 29% of the block's median price per m², while the other 52 deals in that block that day have a median error of 3.7%. <!-- metrics:readme-misses:start -->The 21 test deals (0.29%) under 40% of their block median are likely non-market sales; they stay in the test set, add 1.2 points to MAPE (10.6% without them) and leave the median error at 7.3%.<!-- metrics:readme-misses:end --> The app's *Model evaluation* tab lists the 15 largest misses with rule-based likely causes, error by price decile, bias and coverage by city.

**What drives the price** (SHAP values of the live model on recent deals): location dominates, followed by the market trend, area and rooms.

![SHAP summary](reports/figures/shap_summary.png)

## Approach

1. **Data:** 1.28M raw records for 10 cities, downloaded from the open mirror of the Tax Authority register at [over.org.il](https://www.over.org.il/projects/deals). Each city is one request, sent 5 seconds apart and cached on disk. nadlan.gov.il was not scraped: its deals API is protected by reCAPTCHA (see [DECISIONS.md](DECISIONS.md#1-data-source-overorgil-mirror-of-the-tax-authority-register)).
2. **Cleaning:** [pandera](https://pandera.readthedocs.io/) schemas validate the raw file and the clean table. Every rule logs how many rows it drops. The rules keep whole-unit sales of existing apartments and drop partial shares, bulk deals, pre-sales and months still affected by reporting lag. <!-- metrics:deal-count:start -->177,098<!-- metrics:deal-count:end --> deals remain.
3. **Features:** area, rooms, m² per room, year built, building age, property type, city, a market-trend index, and the **gush** (cadastral block). The data has no street address, so the gush is the location unit. It is target-encoded with smoothing toward the city mean, and the encoder is fit on training rows only.
4. **Time-based windows:** Optuna tunes 40 trials on Jan to Jun 2025, conformal intervals are calibrated on Jul to Dec 2025, and the frozen test is Jan to Jun 2026. A random split would put deals from the same building and month on both sides, which makes accuracy look better than it would be on new deals.
5. **Target:** log(price) with an L1 objective, so errors are relative and robust to outliers.
6. **Explanations:** LightGBM's exact TreeSHAP values (`pred_contrib=True`), shown as a percent effect per feature. The effects multiply back to the prediction, and a test checks this.
7. **Uncertainty:** split-conformal 80% ranges in log space (so they can be asymmetric), one per city and per mode, calibrated on a window the calibration model never trained on.
8. **Monthly refresh with a metric gate:** a scheduled workflow re-downloads the register, retrains, reruns the frozen evaluation on the newest 6 months and deploys the new model only if [`gate.py`](src/housing_price/gate.py) passes (median error up by at most 1 point, or 1.5 city-level; coverage at least 75%; at least 3,000 test deals; a lead of at least 2 MAPE points over the baseline; and no overlap between training and test windows). A deployed model is published as a GitHub release asset with a committed checksum pointer; if the app cannot fetch it, it serves the committed model and retries later. The app shows how recent the data is.
9. **Input checks:** a gush that the model has never seen in the selected city (unknown, or from another city) is dropped with a visible note, and the estimate is labelled city-level.

**Iterations that shaped the model** (all logged in MLflow, details in [DECISIONS.md](DECISIONS.md)):

- **Pre-sales removed.** The first model reached 18.6% MAPE. 89% of its worst errors were pre-sales, which include below-market subsidised programmes that the data cannot tell apart. They had 33% MAPE, compared with 12% for existing apartments.
- **Building-level encoding tested and rejected.** A leakage-free, building-level (gush + helka) location encoding was tested. It gained only 0.4 points and was not adopted.
- **A fair baseline.** A block-median baseline that ignores the price trend under-predicts 2026 deals by 13.6%. Adjusting it with a city price index built from training data only makes it a stronger, fairer comparison, and LightGBM with the gush still beats it in all five backtest windows.
- **Separate city-level model.** Most users do not know their gush, so city-level estimates get their own model, conformal ranges and reported metrics, rather than being judged by the with-gush numbers. Diagnostics for input handling, coverage, bias and the baseline are reproducible with [`scripts/model_diagnostics.py`](scripts/model_diagnostics.py).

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
    H --> J[Streamlit app<br>English / Hebrew]
    I -.->|docker compose| J
    K --> L{gate.py<br>metric gate}
    M([monthly GitHub Action]) -->|ingest, train| F
    L -->|pass: publish model| H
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

Other commands: `make backtest` (rolling-origin backtest, about 30 minutes), `make evaluate` (deciles and worst misses), `make test`, `make lint`, `make eda` (rebuilds the EDA notebook), `make mlflow` (experiment UI on :5000), `make docker` (API and UI in containers), `make api-docs` (regenerates the OpenAPI reference in `docs/api`), `make docs` (rewrites the numbers in README and MODEL_CARD from the evaluation files). With the API running, interactive docs are at `localhost:8000/docs`.

API example:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" \
  -d '{"city": "Tel Aviv-Yafo", "area_sqm": 85, "rooms": 3.5, "year_built": 1995, "gush": 6970}'
```

The response holds the estimate, the 80% range, SHAP effects per feature, `location_level` (`gush` or `city`) and `notes` that explain an ignored gush.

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
│   ├── eval_report.py # deciles, worst misses, outlier sensitivity
│   ├── backtest.py    # rolling-origin backtest
│   ├── gate.py        # metric gate for the monthly refresh
│   ├── predict.py     # gush check, predict + SHAP explanation
│   ├── comps.py       # comparable deals for the UI
│   ├── api.py         # FastAPI service
│   ├── report.py      # README figures
│   ├── docs_metrics.py # README / model-card numbers from the evaluation files
│   └── model_store.py # loads the refreshed model from a GitHub release (sha256-checked)
├── app/               # Streamlit app, English/Hebrew text (i18n.py)
├── scripts/           # model diagnostics, experiments, OpenAPI export
├── tests/             # cleaning, leakage, intervals, baseline, training flow, API
├── notebooks/         # EDA only (generated by build_eda.py)
├── models/            # live model, evaluation and backtest JSON, reference deals
├── docs/api/          # OpenAPI schema + ReDoc page
├── reports/figures/
├── Dockerfile, docker-compose.yml, Makefile
├── .github/workflows/ # CI, gated monthly refresh, API docs
├── MODEL_CARD.md      # intended use, data, metrics, limitations
└── DECISIONS.md       # what was decided, alternatives, and why
```

## Limitations & Next Steps

- **Location is coarse.** The register has no address, only the gush, and users rarely know their gush (it can be looked up on [govmap.gov.il](https://www.govmap.gov.il)). Without one, the estimate is city-level and <!-- metrics:readme-gap:start -->its median error is 10.4% instead of 7.3%<!-- metrics:readme-gap:end -->. Next: map addresses or neighbourhoods to gushim.
- **No floor, condition, parking or elevator.** These fields are missing from the source, and they explain much of the remaining error.
- **Pre-sales are out of scope** (see above). A separate model would need a source that flags subsidised deals.
- **The market level is frozen at the last training month** (<!-- metrics:trained-through:start -->Jun 2026<!-- metrics:trained-through:end -->). Tree models cannot extrapolate the date trend, so a later date gets the same market effect. A design that predicts price relative to a separately nowcast city index is proposed in [DECISIONS #18](DECISIONS.md#18-limitation-the-date-trend-cannot-be-extrapolated).
- **The register lags.** Deals arrive weeks to months after signing, and incomplete months are dropped, so the newest data is always a few months old.
- **Cheap apartments are the hardest.** <!-- metrics:readme-cheap:start -->In the lowest price decile the median bias is +3.7% and the 80% range covers 74% instead of 80%.<!-- metrics:readme-cheap:end --> Per-decile calibration is a possible next step.
- **Geo features not added yet.** Gush coordinates (distance to rail stations or the sea) need the official gush map layer from data.gov.il; integrating it is the next step, kept only if it improves the validation error.

## Author

**Ariel Politi**: B.Sc. in Data Science · [GitHub](https://github.com/polpoliti)

Data: Israel Tax Authority real-estate deals register, via [over.org.il](https://www.over.org.il/projects/deals). Not financial advice.
