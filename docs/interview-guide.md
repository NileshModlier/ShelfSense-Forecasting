# Interview guide

Short answers for a design interview about this repository. Each answer names the module a reviewer can open.

## What problem does ShelfSense solve?

It gives a store a weekly unit order for an item that already sells there. The lead time is 7 days and the service level is 95%. The forecast is an input to that order, and the order is what the manager acts on. `shelfsense.decisions` builds the four tables.

## Why is the target units, not revenue?

Units are what replenishment buys. A price change moves revenue while the count on the shelf is unchanged. Revenue stays a RetailPulse definition, with freight excluded, and it is not the score.

## How do you stop leakage?

Sales features for a target day stop 28 days earlier: `lag_28`, `lag_35`, `lag_56`, and the means and standard deviation that end on that cutoff. Calendar, SNAP, events, and the posted price are allowed on the target day because they are known without that day's sales. The weekly scorer drops rows after the decision date before the model sees them. The week used for forecast-versus-actual is fit as of seven days earlier. On the lakehouse, `shelfsense.leakage` denies RFM, seller delivery, and person identifiers, and it allows only a rolling-origin protocol.

## Why WAPE, and why not MAPE?

WAPE divides total absolute error by total actual units, so a miss on a fast seller counts more. MAPE divides by each day's actual. Many item-days are zero, and that ratio is undefined. WAPE itself is `None` when the whole window sold nothing, which is recorded as absent rather than as zero error.

## How is the backtest built?

Three contiguous 28-day folds, expanding training, no overlap in the test windows. The matrix has an overall row, a department row, and a mover row. Slow is mean daily units below 1 before the first fold, medium is from 1 up to 5, and fast is 5 or above. The lakehouse contract is a separate calendar: an origin every 7 days, horizons of 7 and 28, and 56 days of history before the first origin.

## When does a model become the champion?

On the experiment, only when pooled WAPE is strictly below seasonal naive (`lag_28`). Ties break on MAE, then absolute bias, then the model name. The other trained model stays `candidate`. If neither wins, there is no experiment champion.

The manual gate is still closed. `CHAMPION_APPOINTMENTS_OPEN` is false, and `champion_blockers` rejects a promotion of a lakehouse series. Those are two appointments, and the tests keep them apart.

## Why both LightGBM and AutoETS?

LightGBM is one global model on the embargoed feature row, so it can share strength across items. AutoETS is one additive model per item and store, chosen by AIC from ANN, AAN, ANA, and AAA. Additive errors are required because zeros break a multiplicative model. The weekly order uses AutoETS at a 7-day horizon, fit on history through the decision date.

## Walk through the reorder.

Sum the seven daily forecasts. Estimate `sigma` as the sample standard deviation of the last 28 daily sales, through the decision date. Safety stock is `1.64485 × sigma × sqrt(7)`. Add it to lead-time demand. Subtract on-hand, and round the positive gap up to a whole unit. Unknown on-hand is zero. One observation leaves the order unset, because a standard deviation needs two points.

## What do you monitor after go-live?

Weekly WAPE on realized forecasts, grouped by the Monday that starts the week. Drift is the latest week's WAPE minus the mean of the earlier weeks. Department accuracy is WAPE on the same rows, split by department. Positive drift means the latest week got worse. Item WAPE, bias, and MAE sit on `retail.ml.forecast_error_by_item`.

## What is deliberately unfinished?

The Databricks bundle deploys `{catalog}.shelfsense` and no tables and no jobs. The full M5 extract is not in git, so the published WAPE of all 30,490 series is not a number this repo claims. RetailPulse has no store-day fact yet, and ShelfSense does not substitute `seller_id`. The suggestion does not submit a purchase order.

## What would you add next?

A warehouse check that product units sum to national units on each `sale_date`. A registered binary loaded by the weekly job, with the git SHA and the gold table version on the run. An on-hand feed so unknown stock is no longer treated as zero. Opening the manual champion gate only after a person has a backtest and a leakage attestation for one series and one horizon.
