# Decisions

Each entry: what was decided, the alternatives, and why. Newest decisions are added at the bottom.

## 1. Data source: over.org.il mirror of the Tax Authority register

- **Decided:** download deals from the public CSV export of [over.org.il](https://www.over.org.il/projects/deals) ("Versions for the People"), which mirrors the Israel Tax Authority real-estate deals register (the same data shown on nadlan.gov.il).
- **Alternatives:**
  - nadlan.gov.il directly. Its `robots.txt` allows crawling, but the deals API requires a reCAPTCHA token per request. Getting around that would break the site's terms, so it was ruled out.
  - data.gov.il. It has no deal-level real-estate dataset, only aggregates and unrelated housing programs.
  - Kaggle datasets. They are older snapshots with unclear provenance.
- **Why:** it is the same official data, public and without login. It can also be filtered per city, so each request is small. Requests are sequential, 5 seconds apart, and cached on disk, so `make data` downloads each city only once.

## 2. Scope: 10 large cities, deals from 2019 onward

- **Decided:** Tel Aviv-Yafo, Jerusalem, Haifa, Rishon LeZion, Petah Tikva, Ashdod, Netanya, Beer Sheva, Holon and Ramat Gan, from 2019 onward.
- **Alternatives:** the whole country (3.2M rows, 1998 to today); a single city.
- **Why:** these cities hold a large share of all deals. They also cover very different markets, from Beer Sheva to Tel Aviv, which makes the error-by-city analysis interesting. Data from before 2019 describes a different price level and adds little for estimating today's prices.

## 3. The source filter matches substrings

- **Found:** `settlement_code=70` (Ashdod) also returns Lod (7000), Ra'anana (8700) and others.
- **Decided:** keep only the exact code in `clean.load_raw`. The raw cache keeps the full response, because the source's behaviour may change.

## 4. What counts as a usable deal

Each rule logs how many rows it removes (`make data` prints them).

| Rule | Why |
| --- | --- |
| Only `דירה בבית קומות`, `דירת גן`, `דירת גג` | Offices, parking, land and houses are different markets. `מגורים` is too vague to trust. |
| `portion == 1` | A partial share (inheritance, divorce) is not a market price for the unit. |
| Drop bulk deals (same parcel, date and amount on several rows) | One contract for several units reports the total on each unit. |
| Area 20–400 m², rooms 1–8, price 200K–40M NIS, price/m² 3K–200K NIS | Removes data entry errors. The limits are wide, so real luxury and small units stay in. |
| `year_built` outside 1900 to deal year + 5 becomes NaN | `0` means unknown. LightGBM handles missing values natively, so the row is kept. |
| Drop trailing months with less than 50% of a typical month's volume | Deals are reported with a lag of weeks to months. The newest months are incomplete and skewed toward deals reported quickly. |

## 5. Location without addresses: target-encoded gush

- **Problem:** the register has no street address or neighborhood, only the cadastral block (gush) and parcel (helka). Location is the strongest price driver.
- **Decided:** use the gush as the location unit. Each gush is replaced by the smoothed mean log price per m² of its *training* deals, pulled toward the city mean when the gush has few deals: `(n·gush_mean + 20·city_mean) / (n + 20)`.
- **Alternatives:**
  - One-hot encoding or LightGBM's native categorical handling. With thousands of gushim, both tend to overfit.
  - Geocoding each parcel through GovMap. That means hundreds of thousands of requests to a service without a clear API policy.
- **Leakage guard:** the encoder is fit only on the training split. During tuning, a separate encoder is fit on the inner-train part, so validation prices never reach the features. `tests/test_features.py` checks this.

## 6. Time-based split instead of a random split

- **Decided:** the test set is the last 6 months of complete data. Optuna tunes on a second time split inside the training period.
- **Why:** the model is used to price future deals. A random split puts deals from the same building and month in both train and test, which makes the score look better than it would be on new deals. A time split also measures drift in the market.

## 7. Target: log price, L1 objective

- **Decided:** predict `log(price)` with LightGBM's `regression_l1` objective.
- **Why:** prices span from 0.3M to 20M+. On the log scale, errors are relative, so a 100K error counts more on a 1M apartment than on a 10M one, which matches how people judge an estimate. The L1 loss is robust to the outliers that survive cleaning. MAPE is the headline metric for the same reason.

## 8. Baselines

1. **Trend-adjusted block median.** Each training deal's price per m² is divided by a monthly price index of its city (trailing 3-month median, from training data only). The gush median of that ratio (the city's, for gushim with fewer than 5 deals) times the city's last known index value, times the area, gives the estimate. No information from the test period is used. This is roughly how an appraiser would get a first number.
2. **Ridge regression** on the same features as LightGBM, with one-hot encoded categories.

A model only earns its complexity if it clearly beats both.

- **Fixed after an external review:** the first version of baseline 1 pooled 2019 to 2025 prices without adjusting for time, so it under-predicted 2026 deals by 13.6% at the median and scored 19.4% MAPE, worse than Ridge. Only 1.1% of test deals used the city fallback, so the fallback was not the problem; the time trend was. The trend-adjusted version is a stronger and fairer baseline, and it narrows LightGBM's lead.

## 9. Explanations with LightGBM's built-in SHAP

- **Decided:** per-request explanations use `predict(pred_contrib=True)`, which returns exact TreeSHAP values without running the `shap` library in the API. The `shap` library is used only for the global summary figure.
- **Why:** this is fast and exact, with one less heavy dependency at serving time. Because the target is log price, each contribution `c` is shown as a `exp(c) − 1` percent effect. The effects multiply back to the predicted price, and a test checks that.

## 10. Price range: split-conformal, per city and per mode

- **Before (replaced):** one global ±q, with q the 80th percentile of relative error **on the test set itself**. Its 79% test coverage held by construction, ranged from 69% (Haifa) to 91% (Holon) by city, and fell to 60% for city-level estimates.
- **Decided:** split-conformal intervals (`intervals.py`).
  - A model trained before the calibration window (the 6 months before the test window) scores that window. It never trained on it.
  - Residuals are taken in log space, and the lower and upper tails are separate quantiles, so the range can be asymmetric.
  - One pair of quantiles per city and mode (with gush / city-level). A stratum with fewer than 200 calibration deals uses the quantiles pooled over all cities for that mode; the evaluation file lists which strata fell back.
  - Coverage is then measured on the test window, which neither the calibration nor the quantiles saw.
- **How the live model uses it:** the live model is refit on all data with the same settings and reuses the calibration quantiles as multiplicative offsets. This assumes its errors on new deals are no larger than the calibration model's; it trains on more and more recent data, so if anything the range is slightly conservative.
- **Alternatives:** quantile regression (two more models, no coverage guarantee) or conformalized quantile regression (better adaptivity, more complexity).

## 11. Experiment tracking: MLflow with a local SQLite store

- **Decided:** `sqlite:///mlflow.db`, with one run per model.
- **Why:** MLflow 3 recommends a database store over the file store. It needs no server, and `make mlflow` opens the UI.

## 12. Serving: one image, two services

- **Decided:**
  - One Docker image. docker compose runs it twice: once as the FastAPI service and once as the Streamlit UI that calls the API.
  - On Streamlit Community Cloud, the UI loads the model in-process (`HOUSING_USE_API` unset), because that platform runs a single process.
- **Why:** one image keeps the build simple, and the in-process mode makes free hosting possible without changing the code.

## 13. Frozen evaluation, then a refit for serving

- **Before (replaced):** the served model was the evaluated model, trained only up to the start of the test window. Its estimates lagged the market by 6 months.
- **Decided:**
  1. The evaluation is run once per data version and frozen: models trained only on deals before the test window are scored on it, with and without the gush, and the result is written to `models/evaluation/test_<start>_<end>.json` with the windows, settings and git commit.
  2. The live model uses the same settings, refit on all deals up to the latest one.
  3. The app and README only report the frozen numbers, and say that the live model was retrained afterwards. The live model is never scored on the test window, because it has seen it.
- **Why:** reported metrics stay honest, and the served model knows the most recent market. A test (`test_train.py`) checks that the evaluation's training window ends before its test window and that the deployed model covers all the data.

## 14. Scope: existing apartments only (pre-sales excluded)

- **Found:** the first LightGBM had 18.6% test MAPE but a 9.0% median error. The mean was driven by a tail: 7.5% of test deals were predicted at more than 1.5× their price, and they made up 44% of the total error. 89% of that tail were **pre-sales**, where the building is completed after the deal year.
- **Why pre-sales are different:**
  - They include subsidised government programmes (e.g. Dira Behanacha) sold well below market, and the register has no field that marks them.
  - Their share jumped from 12% of training deals to 34% of the test window, so the model met a mix it had rarely seen.
  - With the same model, pre-sale MAPE was 32.9% and existing-apartment MAPE 11.7%.
- **Tried first:** explicit `is_presale` and `years_to_completion` features. They barely helped (pre-sale MAPE 32.2%), because subsidised and market pre-sales look the same in the data.
- **Decided:** drop pre-sales in cleaning and present the model as an estimator for existing apartments, which is what a person pricing a home needs. The API and UI only accept a `year_built` up to the current year.
- **Next step:** a separate pre-sale model, if a source that flags subsidised deals can be found.

## 15. Experiment: parcel-level (building) location encoding, not adopted

- **Idea:** past deals in the same building (gush + helka) should predict price better than the whole gush. Encode a time-relative "location premium" using only deals before each row's date, so the training features carry no leakage at all.
- **Result** (same LightGBM params, existing apartments, test set):

| Location features | MAPE | Median error | Within 10% |
| --- | --- | --- | --- |
| Gush target encoding (adopted) | 11.90% | 7.50% | 60.8% |
| Gush + parcel premium, prior deals only | 12.19% | 7.69% | 59.8% |
| Gush encoding + parcel premium | 11.92% | 7.43% | 61.2% |

- **Decided:** keep the simpler gush encoding. The best variant gained 0.4 points of "within 10%", which is within noise and not worth the extra complexity. One likely reason: the gush already captures most of the location signal, and most buildings have only a few resales over 7 years.

## 16. The trained model is committed (compressed), raw data is not

- **Decided:** commit `models/model.joblib` (both models, compressed), the reference deals the UI uses for its comparison chart (deal attributes only, no personal data), and the frozen evaluation JSON files.
- **Alternatives:**
  - A GitHub Release asset or the Hugging Face Hub. Both add a download step, plus a token while the repo is private.
  - Training inside the deployment. That needs the 230 MB raw download and about 30 minutes of compute at every start.
- **Why:** the demo deploys straight from the repo on Streamlit Community Cloud, and anyone who clones the repo can run `make run` without training first. Raw and processed data stay out of git and are rebuilt with `make data`.
- **Update (monthly refresh):** committing a new 31 MB bundle every month would add about 370 MB of history a year. Since the repo is public, a release asset needs no token, so the refresh now publishes each new bundle as a GitHub release asset and commits only `models/model_pointer.json` (URL and SHA-256). The app downloads the asset once into `models/cache/`; if the download fails or the checksum does not match, it falls back to the committed bundle, so a fresh clone still runs offline (`model_store.py`). A local `make train` removes the pointer, because the bundle it just wrote is the current one.
- **No silent mix of models:** the refresh downloads the published asset back and checks its SHA-256 before it commits the pointer and the docs, so the README never describes a model the app cannot load. If the app still cannot fetch the release at startup (e.g. GitHub is unavailable), it serves the committed model, shows a notice naming both evaluations, and every figure on the page comes from the serving model's own evaluation; it retries every 10 minutes. If `models/` is read-only (docker-compose mounts it `:ro`), the downloaded model is cached in the system temp directory.

## 17. Data check: `year_built` in the register

Triggered by an external review: the comparable deals for a Tel Aviv resale had a median year built of 2018.

- **Missing:** 0.9% of clean deals (Tel Aviv 3.6%, Netanya 1.9%, Jerusalem 1.8%, the rest under 0.5%). Values of 0, or more than 5 years after the deal, are set to NaN in cleaning. They are **not imputed**: LightGBM routes NaN natively, and only the Ridge baseline fills them with the median.
- **Why recent years are so common:** 20.8% of deals are in buildings completed in the deal year or the year before (24.9% within 2 years). These are mostly first sales of new apartments at or after completion. They are legitimate market prices, and the register has no flag that separates them from resales. Pre-sales (completion after the deal year) are already excluded (decision 14).
- **Old buildings are recorded by decade:** 88% of years before 1990 end in 0 (10% would be expected), so for old buildings `year_built` is only accurate to about ±5 years.
- **Decided:** no change to the data. The model already uses building age. The bug was in the comparables card, which ignored age and so compared a 1995 building mostly with new buildings; it now matches ±15 years of construction (`comps.py`). The UI says "whole-apartment sales, including new buildings sold at completion" instead of "existing apartments".

## 18. Limitation: the date trend cannot be extrapolated

- **The problem:** LightGBM is piecewise constant in `months_since_2019`, so every date after the last training month gets the same market-timing effect as that month. The live model prices every apartment at the market level of its last training month (`trained_until`), whatever date is requested. This was fine on the frozen test (median bias -0.3% over 6 months of a flat market), but it would drift in a rising or falling market.
- **Proposed, not built yet:** split the price into a market level and a relative price:
  1. A monthly price index per city (e.g. a repeat-sales or a median-hedonic index, like the trend-adjusted baseline's `city_price_index`).
  2. The model predicts `log(price) - log(index[city, month])`, so it learns location, size and age effects that are stable over time, with no date feature.
  3. The index is nowcast separately for months after the data (last value, or a simple trend or ARIMA model with its own backtest), and the estimate is `exp(relative) x index_nowcast`.
  This makes the time assumption explicit and testable, and a refresh only needs a new index value, not a full retrain. It needs a rolling-origin backtest to show it beats the current model on future windows.

## 19. City-level estimates: a separate model, not gush masking

- **The problem:** every training deal has a gush, but most users leave it empty. An empty gush became "city mean encoding, 0 deals", an input the model never saw in training. City-level estimates had a 13.3% median error on the test set (7.6% with the gush).
- **Experiment** (`scripts/experiment_gush_masking.py`, same fixed LightGBM settings, results in `models/evaluation/experiment_gush_masking.json`). The choice was made on the **validation** window (Jul to Dec 2025, model trained before it); test numbers are shown for the record only.

| Variant | Validation: MAPE with gush | Validation: median error, city-level | Test: MAPE with gush | Test: median error, city-level |
| --- | --- | --- | --- | --- |
| No masking (previous) | 13.62% | 14.14% | 11.94% | 13.33% |
| Gush hidden on 15% of rows | 13.75% | 11.51% | 12.07% | 10.98% |
| Gush hidden on 25% of rows | 14.04% | 11.61% | 12.16% | 10.88% |
| **Separate city-level model** | **13.62%** | **11.29%** | **11.94%** | **10.51%** |

- **Decided:** a second LightGBM trained with every gush hidden, used only when no valid gush is given. Masking was rejected because it made gush-level estimates worse, which was the condition for keeping it. The separate model leaves gush-level estimates unchanged by construction and was also the best city-level variant.
- **Cost:** two models in the bundle (about twice the size) and twice the training time. Both reuse the hyper-parameters tuned for the gush model; tuning the city model separately is a possible next step.

## 20. Stability check: a rolling-origin backtest

**Decided:** besides the single frozen test, score five consecutive half-years (H1 2024 to H1 2026). Each window gets models trained on every deal before it, with the hyper-parameters of the frozen evaluation (`backtest.py`, `models/evaluation/backtest.json`).
**Alternatives:** re-tune Optuna inside every window (5× the compute, about 2.5 hours); report only the one test window.
**Why:** one 6-month split can be lucky. Across five windows the median error with the gush stays between 7.3% and 8.6%, and the baseline is worse in every window, so the headline is not a fluke. Reusing one set of hyper-parameters makes the windows before H2 2025 slightly optimistic (they were tuned on H1 2025); the README says so.

## 21. Monthly refresh: deploy only behind a metric gate

**Decided:** `monthly-retrain.yml` re-downloads the register, retrains, reruns the frozen evaluation and commits the new model (which redeploys the app) only if `housing_price.gate` passes. The thresholds: median error may rise by at most 1 point with the gush and 1.5 points city-level; 80% coverage at least 75% in both modes; at least 3,000 test deals; at least a 2-point MAPE lead over the block-median baseline; the evaluation model must not have trained on its test window. A manual run defaults to a dry run.
**Alternatives:** retrain and deploy blindly; open a pull request for a human to merge; compare on a fixed test window.
**Why:** every month moves the test window, so a fixed window would soon be in the training data. Comparing consecutive windows with a tolerance catches a broken download or cleaning change without blocking normal month-to-month noise (the backtest moves by up to 1 point between half-years). The commit is made under the repository owner's name, so the history shows one author.

## 22. Hebrew version: translate the user flow, keep the technical tabs in English

**Decided:** a language switch (`?lang=he`) translates the header, form, estimate, explanation, comparable deals and city prices, and switches them to right-to-left. The *Model evaluation* and *About the model* tabs stay in English with a note. Numbers, prices and charts stay left-to-right.
**Alternatives:** translate everything; no Hebrew.
**Why:** most users of an Israeli price tool read Hebrew, and the technical tabs are aimed at reviewers who read English. All text lives in `app/i18n.py`, and a test checks that every string exists in both languages with the same placeholders.
