# Monitoring

**The signals the weekly batch produces, how each is computed, what they showed on synthetic data, why "drift" doesn't measure drift yet, and a monitoring design for a live forecast**

> **Evidence boundary.** The monitoring rules are **specified** in [decisions.py](src/shelfsense/decisions.py) and tested. They were **reproduced** on 29 November 2026 on the demo fixture and on the 400-series synthetic panel. Nothing is scheduled, so no monitoring history exists, and there are no alerts or thresholds anywhere in the repository.

---

## 1. What the weekly batch measures

```mermaid
flowchart LR
  H[History up to D] --> R[Forecast made at D-7<br/>for D-6 to D]
  H --> A[Actuals D-6 to D]
  R --> J[forecast_vs_actual]
  A --> J
  J --> I[forecast_error_by_item<br/>WAPE, bias, MAE]
  J --> W[weekly WAPE<br/>by Monday week]
  W --> DR[forecast drift]
  J --> DA[department accuracy]
```

Each run scores one realized window: the 7 days ending on the decision date, forecast as of 7 days earlier. That's the right comparison for a store manager, because the forecast couldn't have seen the actuals.

| Output | Grain | Content |
| --- | --- | --- |
| `forecast_vs_actual.csv` | Item, store, day | Forecast, actual, signed and absolute error |
| `forecast_error_by_item.csv` | Item, store | Rows, WAPE, bias, MAE, department |
| `monitoring.csv`, `weekly_wape` | Monday-start week | WAPE and row count |
| `monitoring.csv`, `forecast_drift` | One row | Latest week's WAPE, mean of earlier weeks, difference |
| `monitoring.csv`, `department_accuracy` | Department | WAPE and row count |

Positive drift means the latest week is worse. Drift is unset until two weeks have a WAPE.

## 2. Reproduced values

Synthetic panel, decision date Friday 2012-03-23, 400 series:

| Record | Key | Rows | WAPE | Drift |
| --- | --- | ---: | ---: | ---: |
| `weekly_wape` | 2012-03-12 | 800 | 0.3399 | |
| `weekly_wape` | 2012-03-19 | 2,000 | 0.4298 | |
| `forecast_drift` | 2012-03-19 | | 0.4298 | **0.0899** |
| `department_accuracy` | FOODS_1 | 700 | 0.4136 | |
| `department_accuracy` | FOODS_2 | 700 | 0.3269 | |
| `department_accuracy` | HOBBIES_1 | 700 | 0.5736 | |
| `department_accuracy` | HOUSEHOLD_1 | 700 | 0.3837 | |

The demo fixture prints `item_wape=0.0000` and `drift=0.0000`, because its weekly pattern repeats exactly.

## 3. Drift that isn't drift

**[F8](PROJECT_COMPLETION.md#5-findings) (Medium).** The 0.0899 above looks like a model getting worse. It isn't.

| Observation | Explanation |
| --- | --- |
| The two "weeks" have 800 and 2,000 rows | They're 2 days (Saturday, Sunday) and 5 days (Monday to Friday) of the same 7-day window |
| They come from one forecast | Both were made at 2012-03-16 |
| Drift = 0.4298 − 0.3399 | Weekday WAPE minus weekend WAPE, from one forecast run |
| A Sunday decision date | Would give one Monday week and no drift at all |
| `monitoring.csv` is rewritten every run | Earlier weeks are never kept, so drift across real weeks can't be computed |

So with a weekly schedule, drift is either undefined or a weekday-mix artifact. Fix: append each run's realized week to a history table keyed by decision date and model version, and compute drift over that history.

## 4. What's missing for a live forecast

| Signal | Why | How |
| --- | --- | --- |
| A persisted history | Everything else depends on it | Append to a Delta table: decision date, model version, series, forecast, actual |
| Tracking signal | Catches persistent bias early, which WAPE hides | Cumulative error ÷ mean absolute error per series. Alert when it leaves about ±4 |
| Bias as a share of units | AutoETS under-forecast by about 4% on synthetic data, which shrinks every order | Σ error ÷ Σ actual per week and department |
| Service-level outcome | The business metric: did the order cover demand? | Share of series where 7-day demand ≤ order-up-to ([REORDER_ENGINE](REORDER_ENGINE.md)) |
| Data checks before scoring | A late or partial day makes every forecast wrong | Row count per day against the trailing mean, no future dates, price coverage |
| Input drift | Price and demand distributions shift before accuracy does | Population stability index on `sell_price` and on mean weekly units by department |
| Champion against challenger | Shows whether the alias is still right | Score the candidate in shadow each week on the same rows |
| Thresholds and an owner | A metric nobody watches isn't monitoring | WAPE and bias limits per department, with a job notification to a named owner |

## 5. On Databricks (not built)

The weekly batch would run as a Lakeflow Job after the sales refresh, write `forecast_vs_actual` and a `forecast_monitoring` history table to `${catalog}.shelfsense`, and use a Databricks SQL alert on the history table for the WAPE, bias, and tracking-signal thresholds. Job failure notifications cover the case where nothing runs at all. The repository has none of this, and the bundle defines no job ([architecture](docs/architecture.md)).

## 6. Related documents

[REORDER_ENGINE](REORDER_ENGINE.md) · [BACKTESTING](BACKTESTING.md) · [RUNBOOK](RUNBOOK.md) · Repository: [forecasting guide](docs/forecasting-guide.md), [business case](docs/business-case.md)
