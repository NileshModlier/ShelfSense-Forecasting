# Backtesting

**How ShelfSense cuts time into folds, the three error measures and how they're computed, the segments it reports, the results on synthetic data, and the decision horizon the backtest never tests**

> **Evidence boundary.** The fold logic and metrics are **specified** in [features.py](src/shelfsense/features.py), [training.py](src/shelfsense/training.py), and [backtest.py](src/shelfsense/backtest.py), and locked by unit tests **run** on 29 November 2026. The results below were **reproduced** on 400 synthetic series in the M5 layout. They show that the machinery works, not how the models do on Walmart data. The lakehouse rolling-origin calendar is **specified** and tested but has never scored a forecast.

---

## 1. Two calendars

| | M5 path | Lakehouse contract |
| --- | --- | --- |
| Status | Runs | Specified, never used to score |
| Shape | Three contiguous 28-day folds ending on the last date | An origin every 7 days, starting after 56 days of history |
| Horizons | 28 days | 7 and 28 days, each with its own origin list |
| Training rows | Every row dated before the fold | Every allowed row dated on or before the origin |
| Code | `rolling_folds`, `train_models` | `rolling_origins` |
| Seasonal naive | Sales 28 days earlier (`lag_28`) | Sales 7 days earlier, or zero |

## 2. The M5 folds

```mermaid
gantt
  dateFormat YYYY-MM-DD
  axisFormat %b %d
  section Fold 1
  Train            :done, 2011-01-29, 2011-12-30
  Test             :active, 2011-12-31, 28d
  section Fold 2
  Train            :done, 2011-01-29, 2012-01-27
  Test             :active, 2012-01-28, 28d
  section Fold 3
  Train            :done, 2011-01-29, 2012-02-24
  Test             :active, 2012-02-25, 28d
```

Dates are from the synthetic run. `rolling_folds` counts back from the last date in the feature table: fold 3 ends there, and each earlier fold ends the day before the next one starts. `fold_problems` rejects anything that isn't three contiguous, non-overlapping 28-day windows numbered in time order.

Training expands: fold 3 trains on everything fold 1 trained on plus 56 more days. Both models are refit from scratch for each fold. Because sales features stop 28 days before their target, the newest sales any test-day feature reads is the day before the fold starts. Fold length and embargo are the same 28 days, which is what makes this legal.

## 3. Metrics

All three are in [backtest.py](src/shelfsense/backtest.py). Values are `Decimal`, quantized to 4 decimal places, half up.

| Metric | Formula | Empty or zero input | Reads as |
| --- | --- | --- | --- |
| WAPE | Σ\|forecast − actual\| ÷ Σ actual | `None` when actuals sum to 0 | Share of units missed. 0.38 means errors equal 38% of units sold |
| Bias | Mean of (forecast − actual) | `None` with no pairs | Units per row. Negative means under-forecasting |
| MAE | Mean of \|forecast − actual\| | `None` with no pairs | Units per row |

MAPE isn't used, because most item-days in M5 sell zero units and a percentage of zero is undefined. WAPE weights each miss by volume, so it tracks the cost of getting the big sellers wrong.

| Metric worth adding | Why |
| --- | --- |
| Bias as a share of units (Σ error ÷ Σ actual) | Bias in units per row is hard to compare across segments |
| RMSSE, or WRMSSE as M5 scored it | The M5 competition's own metric. Scale-free, so slow and fast movers can be compared |
| Quantile loss | Needed once the forecast is probabilistic ([REORDER_ENGINE](REORDER_ENGINE.md)) |
| Error at the 7-day aggregate | The order depends on the weekly sum, where daily errors partly cancel |

## 4. Segments and results

The results matrix has one row per model, fold, and segment: overall for each fold and for all folds pooled, by department, and by mover class (slow below 1 unit a day, medium 1 to under 5, fast 5 or more, measured before fold 1).

**Reproduced, 400 synthetic series, 11,200 rows per fold:**

| Model | Fold 1 | Fold 2 | Fold 3 | Pooled WAPE | Bias | MAE |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Seasonal naive | 0.4935 | 0.4930 | 0.4800 | 0.4888 | −0.0297 | 1.7346 |
| 28-day moving average | 0.4017 | 0.4106 | 0.4043 | 0.4056 | −0.0415 | 1.4393 |
| LightGBM | 0.3832 | 0.3877 | 0.3747 | **0.3818** | −0.0289 | 1.3551 |
| AutoETS | 0.3943 | 0.4029 | 0.3932 | 0.3968 | −0.1509 | 1.4083 |

| Pooled WAPE by segment | Seasonal naive | Moving average | LightGBM | AutoETS |
| --- | ---: | ---: | ---: | ---: |
| Fast (5,376 rows) | 0.3233 | 0.2837 | 0.2353 | 0.2590 |
| Medium (13,104 rows) | 0.6599 | 0.5046 | 0.4933 | 0.5223 |
| Slow (15,120 rows) | 1.2304 | 1.0730 | 1.2194 | 1.0915 |
| FOODS_1 | 0.5022 | 0.4206 | 0.3921 | 0.4157 |
| FOODS_2 | 0.4304 | 0.3610 | 0.3301 | 0.3466 |
| HOBBIES_1 | 0.7234 | 0.5771 | 0.5873 | 0.5856 |
| HOUSEHOLD_1 | 0.4419 | 0.3689 | 0.3429 | 0.3561 |

What to read from it: LightGBM leads overall and on fast and medium movers. On slow movers and HOBBIES_1, the moving average and AutoETS do better. AutoETS under-forecasts by 0.15 units per row, about 4% of mean demand, which feeds straight into the order. A single pooled champion hides all of that ([F10](FORECASTING_STRATEGY.md#5-sparse-and-intermittent-demand)).

## 5. The untested decision horizon

**[F7](PROJECT_COMPLETION.md#5-findings) (Medium).** The model that places orders is never evaluated the way it's used.

| | Backtest | Weekly order |
| --- | --- | --- |
| AutoETS horizon | 1 to 28 days ahead | 1 to 7 days ahead |
| LightGBM horizon | A fixed 28-day lag | Not used |
| Number of origins | 3 | 1 a week |
| What's scored | Daily WAPE over 28 days | The 7-day sum that sets the order |

AutoETS's 28-day WAPE mixes short-horizon days, where it's strong, with long-horizon days, where it's weak, so it says little about its 7-day accuracy. The contract already names the right protocol: a rolling origin every 7 days with separate 7-day and 28-day lists ([repository backtesting](docs/backtesting.md)). `rolling_origins` implements it. Nothing calls it on M5.

Monitoring doesn't fill the gap: each weekly batch scores exactly one realized week ([MONITORING](MONITORING.md)).

## 6. How much to trust three folds

| Concern | Why it matters | What would help |
| --- | --- | --- |
| Three origins | Model rankings can flip with the season the folds land in | 52 weekly origins over the last year of M5 |
| No uncertainty | A 0.01 WAPE gap might be noise | A paired bootstrap over series, or a Diebold–Mariano test on the weekly errors |
| One fixed window | The last 84 days may include holidays or not | Report per-origin WAPE and look at the spread |
| Fixed hyperparameters | Nothing is tuned, so there's no risk of tuning on the test folds today. Tuning later must use inner folds | Nested validation once tuning starts |
| Different row sets | Baselines skip rows the models score ([F6](MODEL_COMPARISON.md#5-is-the-comparison-fair)) | Score all models on the intersection |

## 7. Run it

```bash
python -m shelfsense.features   # writes sales_features.csv and baseline_results.csv
python -m shelfsense.training   # writes results_matrix.csv, registry.json, wape_by_model.svg, logs to MLflow
```

`results_matrix.csv` columns: `model, fold_id, segment_type, segment, rows, wape, bias, mae`. Pooled rows have `fold_id = all`.

## 8. Related documents

[MODEL_COMPARISON](MODEL_COMPARISON.md) · [LEAKAGE_POLICY](LEAKAGE_POLICY.md) · [MONITORING](MONITORING.md) · Repository: [backtesting](docs/backtesting.md), [ML card](docs/ml-card.md)
