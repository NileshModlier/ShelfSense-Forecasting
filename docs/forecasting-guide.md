# Forecasting guide

This is the path from a wide sales file to a suggested order, and the five rules that keep that path honest.

## Leakage prevention

A feature is known at decision time, or it is not a feature.

On the M5 panel, every sales feature for target date `T` uses sales from `T - 28` or earlier. `lag_28` is that cutoff day. `lag_35` and `lag_56` sit further back. The 7-day mean, the 28-day mean, and the 28-day sample standard deviation all end on the cutoff. The price comparison uses the same 28 price days. Posted price, day of week, SNAP, and event flags are known on `T` without looking at that day's sales.

The weekly batch applies a second cutoff. `score_week` drops every row dated after the decision date before AutoETS sees the history. The closed week is forecast as of seven days earlier, so the actuals being graded are not in that fit. A spike on the decision date can change the forward week. It cannot change the forecast that is compared with the decision date's actual.

On the lakehouse side, `shelfsense.leakage` allow-lists `gold.daily_sales`, `gold.product_price_history`, and `gold.review_trend`. It denies `gold.customer_rfm` because recency and NTILE ranks use the end of the gold build. It denies `gold.seller_delivery` because that table has no as-of date. Person ids and ZIP prefixes are blocked column names. The only permitted evaluation protocol is `rolling_origin`.

## Backtesting strategy

Scores are MAE, bias, and WAPE from `shelfsense.backtest`. Bias is predicted minus actual. WAPE is the sum of absolute errors divided by the sum of actuals, and it is absent when actuals sum to zero.

The M5 backtest is three expanding folds:

1. `rolling_folds` cuts the last 84 days into three 28-day windows.
2. Fold 1 is the earliest. Fold 3 ends on the last date.
3. Training rows have `date` strictly before the fold start.
4. The test rows are the fold.
5. The matrix keeps fold ids `1`, `2`, `3`, and `all`, plus department and mover slices.

The lakehouse contract is a weekly rolling origin. The first origin needs 56 days of history. The last origin leaves a full 7-day or 28-day window of actuals. Each horizon has its own origin list. A random split and a single holdout are not acceptance tests.

Seasonal naive on the M5 path is `lag_28`. The moving-average baseline is `mean_28_lag28`. Both are features, so they obey the embargo.

## Champion selection

`select_champion` reads the pooled `all` row for each trained model.

A model is eligible when that WAPE is strictly below the seasonal-naive WAPE. The winner is the eligible model with the lowest WAPE, then the lowest MAE, then the smallest absolute bias, then the earlier name. The winner's registry alias is `champion`. The other model's alias is `candidate`. No eligible model means both aliases stay `candidate`.

`retail.ml.lightgbm_global` and `retail.ml.autoets_local` are the registered names. Local MLflow uses SQLite. `MLFLOW_REGISTRY_URI=databricks-uc` publishes them to Unity Catalog.

The experiment alias does not open `CHAMPION_APPOINTMENTS_OPEN`. A lakehouse champion still needs a ready series, a horizon of 7 or 28, a rolling-origin report, a leakage attestation, an approver, and that flag set to true. The flag is false.

## Monitoring strategy

Monitoring reads the realized week, not the forward week. Those forecasts were made without the actuals they are scored against.

| Signal | How it is computed | How to read it |
| --- | --- | --- |
| Weekly WAPE | Group realized days by Monday week start, then WAPE | The error rate for that week of units |
| Forecast drift | Latest weekly WAPE minus the mean of the earlier weekly WAPEs | Positive means the latest week got worse |
| Department accuracy | WAPE by department on the same rows | Which department carried the miss |

Item-level WAPE, bias, and MAE land in `retail.ml.forecast_error_by_item`. Drift needs two weeks that have a WAPE. One week leaves drift unset.

## Reorder logic

1. Forecast dates `D+1` through `D+7` for each item and store.
2. Sum those seven forecasts. That is lead-time demand.
3. Compute `sigma` on daily units from `D-27` through `D`. Sample standard deviation, so the divisor is `n - 1`.
4. Safety stock is `1.64485 × sigma × sqrt(7)`, quantized to four decimal places, half up.
5. Order-up-to is lead-time demand plus safety stock.
6. Suggested units are the ceiling of order-up-to minus on-hand. A non-positive gap orders zero.
7. With fewer than two daily observations, `sigma`, safety stock, order-up-to, and the suggested order are all unset.

Forecasts are clipped at zero before the sum. On-hand defaults to zero when the caller omits it. Suggestions sort by store, then by suggested units descending, then by item.

## Worked shape

A series that repeats the week `4, 5, 6, 7, 8, 9, 10` has lead-time demand 49 when AutoETS keeps that week. Safety stock is then the only reason the order exceeds 49. `scripts/demo_decision.py` prints that case. A flat series has `sigma` of zero, safety stock of zero, and an order equal to the ceiling of lead-time demand minus on-hand.

## Commands

```bash
python -m shelfsense.sales_long
python -m shelfsense.features
python -m shelfsense.training
python -m shelfsense.decisions
```

Each later command reads the CSV the earlier one wrote under `data/out/`. The M5 files belong in `data/m5/`. Without them, `python scripts/demo_decision.py` and `python -m pytest tests/unit` still exercise the rules.
