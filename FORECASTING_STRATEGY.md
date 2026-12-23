# Forecasting Strategy

**The decision ShelfSense serves, the grain and horizons it forecasts, why it pairs a global model with local ones, how it handles sparse demand, and how it would scale on Databricks**

> **Evidence boundary.** The strategy below is what the code **specifies** and what the synthetic end-to-end run **reproduced** on 29 November 2026. Accuracy figures come from 400 synthetic series in the M5 layout, not from Walmart data. The scaling section is a **design**: Spark, `applyInPandas`, StatsForecast, and feature tables are **not built**, and the memory figure for full M5 is an extrapolation.

---

## 1. The decision

| Question | Answer in the code |
| --- | --- |
| Who decides? | A store manager, for one item in one store |
| What? | Whole units to order now |
| When? | Weekly, on a decision date `D` |
| Covering what? | The 7-day lead time, `D+1` to `D+7` |
| Measured how? | WAPE, bias, and MAE on units. Revenue isn't the target ([business case](docs/business-case.md)) |
| With what buffer? | Safety stock at a 95% service level, see [REORDER_ENGINE](REORDER_ENGINE.md) |

Units are the target because the shelf needs a count. A price change moves revenue while demand for shelf space stays the same.

## 2. Grain and horizons

| Choice | M5 path (built) | Lakehouse contract (specified only) |
| --- | --- | --- |
| Series | `item_id` × `store_id`, 30,490 in full M5 | National daily units, product daily units. Store daily units blocked |
| Clock | Calendar `date` from `calendar.csv` | `sale_date` on RetailPulse gold |
| Backtest horizon | 28 days | 7 and 28 days |
| Decision horizon | 7 days | 7 and 28 days |
| Origin schedule | Three fixed folds | Every 7 days after 56 days of history |
| History start | First positive sale per series | First sale on the gold table |

The decision runs at 7 days, but the only backtest is at 28 days. That mismatch is [F7](BACKTESTING.md#5-the-untested-decision-horizon).

## 3. Model families

```mermaid
flowchart TB
  F[Feature table] --> G[Global LightGBM<br/>one model, all series]
  H[Raw sales history] --> L[Local AutoETS<br/>one model per series]
  F --> N[Baselines<br/>lag_28, mean_28_lag28]
  G --> M[Results matrix]
  L --> M
  N --> M
  M --> C{Pooled WAPE below<br/>seasonal naive?}
  C -->|yes| CH[champion alias]
  C -->|no| CA[candidate alias]
```

| Family | What it learns | Strength | Weakness |
| --- | --- | --- | --- |
| Global LightGBM | One mapping from lags, rolling statistics, price, and calendar to units, shared by every series | Learns price, SNAP, and event effects across series. Works for short series | Without an item or store identifier, two series with the same recent history get the same forecast. Sees nothing newer than 28 days |
| Local AutoETS | A level, an optional trend, and a weekly season per series | Uses the latest days. Cheap and explainable | Ignores price and events. Additive errors on counts. Needs 14 days for a season |
| Seasonal naive | Sales 28 days earlier | Hard to beat on stable series | Noisy. The weakest bar in practice |
| 28-day moving average | Mean of the 28 days ending 28 days earlier | Smooth | Lags trends and promotions |

Running both families is sound practice: global tree models and local statistical models fail in different places, and M5's winning entries leaned on global LightGBM. The comparison only means something if the two are scored on the same rows at the decision horizon, which isn't the case yet ([F6](MODEL_COMPARISON.md#5-is-the-comparison-fair), [F7](BACKTESTING.md#5-the-untested-decision-horizon)).

## 4. Which model makes the order

**[F1](PROJECT_COMPLETION.md#5-findings) (High).** The champion alias is never read. `run_weekly_batch` defaults to `MODEL_AUTOETS` and refits AutoETS on the visible history ([ML card](docs/ml-card.md) caveats). On the synthetic panel, LightGBM won the backtest and AutoETS still produced all 400 orders.

LightGBM couldn't make the order even if it were asked: `build_features` writes one row per existing sales row, so there are no feature rows for `D+1` to `D+7`. Details and the fix are in [MODEL_COMPARISON](MODEL_COMPARISON.md#6-from-champion-to-order).

## 5. Sparse and intermittent demand

M5 is dominated by slow movers. ShelfSense segments series by mean daily units before the first fold: slow below 1, medium 1 to under 5, fast 5 or more.

| Segment (synthetic, LightGBM) | Share of scored rows | Share of units sold | WAPE |
| --- | ---: | ---: | ---: |
| Fast | 16% | 62% | 0.2353 |
| Medium | 39% | 31% | 0.4933 |
| Slow | 45% | 7% | 1.2194 |

**[F10](PROJECT_COMPLETION.md#5-findings) (Medium).** Slow-mover WAPE is above 1 for every model (1.07 to 1.23), so on nearly half the rows the forecast error exceeds the units sold. Pooled WAPE hides this, because fast movers carry 62% of the units. Nothing in the code is designed for intermittency:

| Missing | Why it matters |
| --- | --- |
| A Poisson or Tweedie objective | `objective="regression"` minimises squared error, which targets the mean and treats a zero like any other number |
| Croston, SBA, or TSB | The standard methods for intermittent series: they forecast demand size and the interval between demands separately |
| A probabilistic forecast | For a slow mover the useful output is P(demand ≥ k), not a mean of 0.3 units |
| Per-segment champion | A model that wins pooled WAPE can lose on slow movers. On the synthetic run AutoETS (1.0915) beat LightGBM (1.2194) on slow movers |

## 6. Hierarchy

The [repository strategy](docs/forecasting-strategy.md) notes that product units should sum to national units on RetailPulse and leaves forecast reconciliation for later. On M5 there's a natural hierarchy too (item, department, category, store, state). Nothing reconciles forecasts across it. For replenishment that's acceptable, because orders are placed per item and store. For planning at department level it isn't.

## 7. Scale and compute

**[F4](PROJECT_COMPLETION.md#5-findings) (High).** Every step reads its whole input into Python lists and dictionaries in one process. That's fine for tests and was fine for 400 synthetic series. It won't fit full M5.

| Measured on synthetic data | 400 series (157,773 rows) | 800 series (318,020 rows) |
| --- | ---: | ---: |
| Features, peak memory | 280 MB | 547 MB |
| Training, peak memory | 489 MB | 783 MB |
| Marginal cost per row | — | About 1.7 KB (features) and 1.9 KB (training) |

Run time has a worse problem than memory. `daily_sigma` scans the whole history once per series, so the reorder step grows with series × rows. It took 7.3 s of the 10.2 s decision step for 400 series and extrapolates to roughly 58 hours at full M5 ([REORDER_ENGINE](REORDER_ENGINE.md#7-speed)).

Full M5 has 30,490 series × 1,941 days = 59.2 million rows before launch trimming. At 1.7 to 1.9 KB per row, features and training would each need **about 100 GB**. That's an extrapolation, not a measurement, and launch trimming would reduce the row count somewhat. The model data itself is small: 59.2 million rows × 11 features as 32-bit floats is about 2.6 GB. The cost comes from Python objects (`Decimal`, `date`, dictionaries per row), not from LightGBM.

### How it would map to Databricks (not built)

```mermaid
flowchart LR
  V[(UC volume<br/>M5 CSVs)] --> SL[Delta: sales_long<br/>unpivot + joins]
  SL --> FT[Feature table<br/>PK item, store, date TIMESERIES]
  SL --> AE[AutoETS per series<br/>applyInPandas or StatsForecast]
  FT --> LG[LightGBM<br/>one large node, NumPy]
  AE --> RM[Results matrix<br/>MLflow]
  LG --> RM
  RM --> REG[UC models<br/>aliases]
  REG --> JOB[Weekly Lakeflow Job<br/>score + reorder]
```

| Step | Databricks approach | Notes from the documentation |
| --- | --- | --- |
| Long sales | Spark unpivot of the `d_N` columns, joins to calendar and prices, written to Delta | 59 million narrow rows is a small Delta table |
| Features | Spark window functions on a dense date spine, or `groupBy("item_id", "store_id").applyInPandas(...)` reusing `features.py` | `applyInPandas` loads **all data for a group into memory**, needs an output schema, and doesn't apply `maxRecordsPerBatch` to groups. One series is 1,941 rows, so per-series groups are safe. Grouping by store wouldn't be |
| AutoETS | StatsForecast `AutoETS(season_length=7)` on a Spark DataFrame, or `applyInPandas` wrapping `ets.py` | StatsForecast runs on Spark through Fugue when `forecast` receives a Spark DataFrame. It needs `unique_id`, `ds`, `y` columns and `statsforecast` installed on the workers |
| LightGBM | Pull the feature matrix into NumPy on one memory-optimised node, or train per department | 2.6 GB of float32 features fits in memory. Distributed training isn't needed at this size |
| Weekly decision | A Lakeflow Job that loads the `@champion` model, scores `D+1` to `D+7`, and writes the four decision tables | Needs F1 and F2 fixed first |

A sketch of the per-series step, to show the shape rather than tested code:

```python
from pyspark.sql import functions as F
import pandas as pd
from shelfsense.ets import autoets_forecast

def forecast_series(pdf: pd.DataFrame) -> pd.DataFrame:
    pdf = pdf.sort_values("date")
    fit = autoets_forecast(pdf["sales"].astype(float).tolist(), 7)
    last = pdf["date"].max()
    return pd.DataFrame({
        "item_id": pdf["item_id"].iloc[0],
        "store_id": pdf["store_id"].iloc[0],
        "date": [last + pd.Timedelta(days=h) for h in range(1, 8)],
        "forecast": [max(0.0, v) for v in fit.values],
        "spec": fit.spec,
    })

schema = "item_id string, store_id string, date date, forecast double, spec string"
forecasts = (
    sales_long.where(F.col("date") <= decision_date)
    .groupBy("item_id", "store_id")
    .applyInPandas(forecast_series, schema=schema)
)
```

## 8. Strategy changes, in order

| # | Change | Closes |
| ---: | --- | --- |
| 1 | Make the order use the registered champion, and build future feature rows for LightGBM | F1 |
| 2 | Backtest at the 7-day decision horizon on weekly origins, the protocol the contract already names | F7 |
| 3 | Score every model on the same rows, and compare with the best baseline, not the weakest | F6 |
| 4 | Add a Tweedie objective and a TSB or Croston-type local model, and pick a champion per mover segment | F10 |
| 5 | Move the pipeline to Spark with per-series `applyInPandas` or StatsForecast | F4 |

## 9. Related documents

[BACKTESTING](BACKTESTING.md) · [MODEL_COMPARISON](MODEL_COMPARISON.md) · [REORDER_ENGINE](REORDER_ENGINE.md) · Repository: [forecasting strategy](docs/forecasting-strategy.md), [forecasting design](docs/forecasting-design.md), [ML card](docs/ml-card.md)
