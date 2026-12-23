# ML card

ShelfSense predicts daily unit sales for one item in one store, then turns the next seven predictions into a replenishment quantity. This card covers the two trained models and the decision rule that consumes a 7-day forecast.

## Model details

| | LightGBM | AutoETS |
| --- | --- | --- |
| Name | `lightgbm_global` | `autoets_local` |
| Registry name | `retail.ml.lightgbm_global` | `retail.ml.autoets_local` |
| Scope | One model for every item-store series | One model per item and store |
| Family | Gradient-boosted trees | Additive ETS: ANN, AAN, ANA, AAA |
| Horizon in the backtest | 28 days | 28 days |
| Horizon in the weekly order | Available as a trained model | 7 days, the lead time |
| Prediction floor | Clipped at zero | Clipped at zero |

LightGBM uses `n_estimators=40`, `num_leaves=7`, `min_child_samples=1`, and `random_state=7`. The label column `sales` is excluded from its inputs. AutoETS searches a coarse smoothing grid and keeps the lowest AIC. Season length is 7 when the history has at least 14 days. Multiplicative errors are omitted because daily demand contains zeros.

The weekly batch scores with AutoETS at horizon 7, using history through the decision date.

## Intended use

| Use | Fit |
| --- | --- |
| A weekly unit forecast for an item that has already launched in that store | Yes |
| A suggested order at a 7-day lead time and a 95% service level | Yes |
| Staffing, pricing, or promotion lift | No |
| A forecast for a person, a household, or a ZIP code | No |
| A store total, until `gold_store_day_sales` exists | No |

Unknown on-hand is treated as zero, which raises the suggested order. A buyer with a live inventory feed should pass on-hand by item and store.

## Training data

M1 builds `retail.ml.sales_long` from the Walmart M5 Accuracy files: `sales_train_evaluation.csv`, `calendar.csv`, and `sell_prices.csv`. The grain is `item_id`, `store_id`, and `date`. The published layout is 3,049 items, 10 stores, and 30,490 series. Those files are not stored in this repository. Tests use fixtures with the same grain.

Launch trimming drops days before the first positive sale. Later zeros stay. A series that never sells is dropped. Price is joined on store, item, and Walmart week. A missing week leaves `sell_price` null.

## Features and leakage

Sales features for target date `T` read sales on or before `T - 28`.

| Feature | Definition |
| --- | --- |
| `lag_28`, `lag_35`, `lag_56` | Sales 28, 35, and 56 days before `T` |
| `mean_7_lag28` | Mean of the 7 days ending on the cutoff |
| `mean_28_lag28` | Mean of the 28 days ending on the cutoff |
| `std_28_lag28` | Sample standard deviation of those 28 days |
| `price_vs_4wk` | Price on `T` divided by the mean price on those 28 days, minus 1 |
| `sell_price`, `day_of_week`, `snap`, `event_flags` | Known on `T` |

Windows follow the calendar. A missing day still lags to the calendar date, not to the previous row. An unknown event type fails the build. `customer_id`, `customer_unique_id`, and `customer_zip_code_prefix` are blocked names. `gold.customer_rfm` and `gold.seller_delivery` are denied because they look through the end of a rebuild.

## Evaluation

M3 uses three contiguous, non-overlapping 28-day folds. Fold 3 ends on the last date in the feature table. Each model trains on rows dated before the fold and scores the fold. The matrix reports WAPE, bias, and MAE overall, by department, and by mover class.

| Score | Definition |
| --- | --- |
| WAPE | Sum of absolute errors divided by the sum of actuals. `None` when actuals sum to 0 |
| Bias | Mean of predicted minus actual. Positive means the forecast was high |
| MAE | Mean absolute error |

MAPE is not used. Product-days are often zero, and a percentage of zero is undefined. Scores are quantized to four decimal places, half up.

Movers use mean daily sales before the first fold: slow below 1, medium from 1 up to 5, fast at 5 or above. Department comes from `dept_id` or the `CAT_DEPT` prefix of `item_id`.

Seasonal naive predicts `lag_28`. The 28-day moving average predicts `mean_28_lag28`.

## Champion selection

`select_champion` keeps a trained model only when its pooled WAPE across all three folds is strictly below seasonal naive. Among those models it picks the lowest WAPE, then the lowest MAE, then the smallest absolute bias, then the model name. The winner receives the alias `champion`. The other trained model receives `candidate`. If neither beats the naive, both stay `candidate`.

That alias is the experiment appointment. The manual gate in `shelfsense.governance` stays closed: `CHAMPION_APPOINTMENTS_OPEN` is false.

## Decision rule

The reorder is a formula, not a third model.

| Input | Value |
| --- | --- |
| Lead time `L` | 7 days |
| Service level | 95% |
| `z` | 1.64485 |
| `sigma` | Sample standard deviation of daily units over the 28 days ending on the decision date |
| Safety stock | `z × sigma × sqrt(L)` |
| Lead-time demand | Sum of the seven forecasts |
| Suggested order | Ceiling of order-up-to minus on-hand, and 0 when on-hand already covers it |

Fewer than two observations in the sigma window leaves safety stock and the suggested order unset.

## Monitoring

| Signal | Definition |
| --- | --- |
| Weekly WAPE | Realized forecasts grouped by the Monday that starts the week |
| Forecast drift | Latest week's WAPE minus the mean WAPE of the earlier weeks |
| Department accuracy | WAPE by department on the same realized rows |

Positive drift means the latest week is worse than the earlier weeks. Drift is unset until two weeks have a WAPE.

## Caveats

- The weekly scorer refits AutoETS on the visible history. It does not load a previously registered binary.
- LightGBM in the 28-day backtest sees embargoed features. A 7-day operational LightGBM score would need future feature rows built with the same embargo. The shipped weekly path uses AutoETS.
- Safety stock treats daily errors as independent when it scales by `sqrt(L)`, and it uses the spread of recent demand as `sigma`.
- A constant series has zero safety stock. A series shorter than two days has no order.
- Local tests prove the rules on fixtures. They do not report a WAPE on the full 30,490 M5 series, because that extract is not in the repository.
- The empty `shelfsense` schema is what the bundle deploys. The decision CSVs are the local stand-in for `retail.ml.forecasts` and the three tables beside it.
