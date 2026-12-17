# Model card: Israeli Apartment Price Estimator

Every metric below is written by `make docs` from `models/evaluation/`: the frozen
evaluation the deployed model points to, its `_details.json` (`make evaluate`) and
`backtest.json` (`make backtest`). A test fails if this file and those files disagree.

## Model details

| | |
| --- | --- |
| Task | Regression: sale price of one apartment, in shekels |
| Models | Two LightGBM regressors on log price with an L1 objective: a **gush model** (uses the cadastral block) and a **city-level model** (trained with every gush hidden) |
| Features | City, property type, area, rooms, year built, building age, m² per room, months since 2019, and for the gush model the block's smoothed log price/m² and its number of past deals |
| Hyper-parameters | Tuned with Optuna on the 6-month validation window before calibration |
| Price range | Split-conformal 80% interval on log residuals, separate lower and upper tails, per city × mode, calibrated on Jul–Dec 2025 by a model that never trained on it |
| Explanations | Exact TreeSHAP contributions from LightGBM (`pred_contrib`), grouped into five factors in the app |

<!-- metrics:version:start -->Current evaluation: `test_2025-12-31_2026-06-30` (models trained to 2025-12-30, tested on 2025-12-31 to 2026-06-30); hyper-parameters from 40 Optuna trials on 2024-12-31 to 2025-06-30; the deployed model was retrained on all deals through 30 Jun 2026.<!-- metrics:version:end -->

## Intended use

- **For:** a quick, explained estimate of what a typical resale apartment, or a new
  apartment sold at completion, would sell for in one of the 10 cities, with a range
  that says how sure the estimate is.
- **Not for:** mortgage, tax, legal or investment decisions; pricing pre-sales
  ("on paper"), offices, land, parking or partial shares; cities outside the 10; or
  any apartment where floor, condition, view or renovation matter a lot, because the
  register does not record them.

## Data

- **Source:** the Israel Tax Authority deals register, through the over.org.il open
  mirror. Public records of completed sales: date, block/parcel, property type, area,
  rooms, year built, price. No names.
- **Scope:** Tel Aviv-Yafo, Jerusalem, Haifa, Rishon LeZion, Petah Tikva, Ashdod,
  Netanya, Beer Sheva, Holon, Ramat Gan; deals from January 2019.
- **Cleaning:** whole-unit residential sales only; implausible areas, prices and
  room counts removed; bulk deals and months still incomplete in the register
  dropped. <!-- metrics:deal-count:start -->177,098<!-- metrics:deal-count:end --> deals remain. Details: `DECISIONS.md` #3, #4, #14, #17.
- **Windows** (each 6 months, walking back from the latest deal):

<!-- metrics:card-windows:start -->
| Window | Dates | Deals | Used for |
| --- | --- | --- | --- |
| tune fit | 2019-01-01 to 2024-12-30 | 151,302 | fitting during tuning |
| tune validation | 2024-12-31 to 2025-06-30 | 9,475 | choosing hyper-parameters |
| calibration | 2025-07-01 to 2025-12-30 | 9,058 | conformal interval quantiles |
| **test** | **2025-12-31 to 2026-06-30** | **7,263** | **reported metrics, scored once** |
<!-- metrics:card-windows:end -->

## Evaluation

Scored on the test window by models trained only on deals before it.
"With gush": the real block was given. "City-level": the same deals with the gush hidden.

<!-- metrics:card-results:start -->
| Model | Mode | MAPE | Median error | Within 10% | Median bias |
| --- | --- | ---: | ---: | ---: | ---: |
| **LightGBM** | with gush | **11.8%** | **7.3%** | **61.5%** | −0.2% |
| Block median price/m², trend-adjusted | with gush | 16.6% | 11.7% | 43.8% | +0.8% |
| Ridge regression | with gush | 17.6% | 12.5% | 41.5% | +5.9% |
| **LightGBM** | city-level | **16.0%** | **10.4%** | **48.4%** | +0.2% |
| Block median (falls back to city) | city-level | 19.9% | 14.4% | 36.9% | +0.7% |
| Ridge regression | city-level | 20.9% | 15.0% | 35.4% | +8.1% |
<!-- metrics:card-results:end -->

<!-- metrics:card-coverage:start -->
**80% range:** 82.2% of real prices fell inside it with the gush and 82.2% city-level. Median width: 38% of the estimate with the gush, 47% city-level. Per city, with the gush, coverage runs from 75.6% (Ashdod) to 88.1% (Tel Aviv-Yafo). No stratum fell back to the pooled quantile (the smallest stratum had 325 calibration deals; the minimum is 200).
<!-- metrics:card-coverage:end -->

**Stability over time** (rolling-origin backtest, same hyper-parameters, each model
trained on all deals before its half-year):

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

## Where it is weaker

<!-- metrics:card-weaker:start -->
- **Cheap deals.** In the lowest price decile (under ₪1.1M) the median error with the gush is 10.7%, the median bias is +3.7% and the 80% range covers 74%: a fixed error in shekels is a larger share of a small price.
- **City-level in Tel Aviv-Yafo, Jerusalem, Haifa.** Without the gush the median error there is 13.4% to 17.7%.
- **Non-market deals.** 21 test deals (0.29%) sold for under 40% of their block's median price/m². They add 1.2 points to MAPE (10.6% without them; median error 7.3% without them). They stay in the test set.
- **Unseen blocks.** 0.29% of test deals were in a block with no training deals; the city-level model prices them.
<!-- metrics:card-weaker:end -->

## Limitations and risks

- **No date extrapolation.** Tree models cannot extend the price trend past the
  last training month, so every estimate is effectively priced at the latest month
  in the data. A proposed fix (price relative to a city index, with the index
  forecast separately) is in `DECISIONS.md` #18.
- **Missing attributes.** Floor, condition, view, parking, elevator and exact
  address are not in the register; they explain much of the remaining error.
- **Register lag.** Deals reach the register weeks to months after signing; the
  newest months are dropped until they are complete.
- **Fairness.** The model has no personal data. Its error differs by city and price
  level (above), so a range, not just a point estimate, is always shown.

## Maintenance

A scheduled GitHub Actions workflow (`monthly-retrain.yml`) re-downloads the
register on the 2nd of each month, retrains, reruns the frozen evaluation and
deploys only if `housing_price.gate` passes: the median error may not rise by more
than 1 point (1.5 city-level), coverage must stay at 75% or more, the test window
must have at least 3,000 deals, the lead over the baseline must be at least 2 MAPE
points, and the evaluation model must not have trained on its test window.
