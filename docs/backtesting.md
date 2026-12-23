# Backtesting

The acceptance test for the RetailPulse series is a rolling origin on the published gold dates. `shelfsense.backtest.rolling_origins` builds that calendar. `mae`, `bias`, and `wape` score any forecast. This document does not query the warehouse.

The Walmart M5 path uses those same three scores on a second calendar. M2 and M3 cut three contiguous 28-day folds. Training rows are dated before the fold. Seasonal naive on that path is `lag_28`. A random split is refused on both calendars.

## Calendar

Inputs are the minimum and maximum `sale_date` on the series source, the horizon, a minimum history of 56 days, and a step of 7 days.

| Rule | Definition |
| --- | --- |
| First origin | `first_sale + 55 days`, so the span from the first sale through the origin is 56 days |
| Last origin | `last_sale - horizon_days`, so the target window has an actual on every day |
| Step | 7 days |
| Empty calendar | Returned when the first origin is after the last origin |

History includes the origin. The label excludes the origin. A 7-day horizon and a 28-day horizon each get their own origin list, because the 28-day list must stop earlier.

Training rows at an origin are every allowed observation dated on or before that origin. The history grows as the origin moves forward. The evaluation dates are still the weekly origins, not a single cut at the end of the sample.

An origin that cannot see a full horizon is omitted rather than scored on a shorter window. Mixing horizons inside one number is a different test.

## What is scored

For each ready series, each horizon, and each origin:

| Item | Grain of the score |
| --- | --- |
| National | One actual and one prediction per target date |
| Product | One actual and one prediction per product and target date, including zero-filled product-days |

The three scores are computed on that set of pairs.

| Score | Definition | Empty or zero actuals |
| --- | --- | --- |
| MAE | Mean of the absolute error | `None` when there are no pairs |
| Bias | Mean of predicted minus actual. Positive means the forecast was high | `None` when there are no pairs |
| WAPE | Sum of absolute errors divided by the sum of actuals | `None` when the actuals sum to zero |

Values are quantized to four decimal places, half up. MAPE is not a contracted score. A zero actual makes a percentage undefined, and product-days are often zero.

The pairs must be the same length. A missing prediction is a failed run, not a skipped day.

## Reference

The seasonal-naive reference predicts each target date with the units from seven days earlier, if that date is on or before the origin, and with zero otherwise. Phase 2 implements it and writes the three scores. A later candidate is compared with those scores on the same origins. The comparison is per series and per horizon.

This phase locks the formulas with fixed pairs in `tests/unit/test_backtest.py`. It does not compute a reference from gold.

## Report a later run must keep

| Field | Purpose |
| --- | --- |
| `series_id` | Which contract was scored |
| `horizon_days` | 7 or 28 |
| `protocol` | `rolling_origin` |
| Origin list | The dates `rolling_origins` returned for that span |
| `git_sha` | The ShelfSense revision |
| `source_table` | The RetailPulse table |
| `source_version` | The table version or the refresh id that produced it |
| MAE, bias, WAPE | The three scores, with `None` recorded as absent rather than as zero |
| Reference scores | The same three scores for the seasonal-naive reference, once it exists |

`ml/experiments/` is the folder for that report. It is empty now.

## Warehouse checks that wait

These checks need a SQL warehouse and start in phase 2:

1. Read the min and max `sale_date` from `gold.daily_sales` and from `gold.product_price_history`.
2. Build both origin calendars.
3. Confirm that, for each `sale_date`, product units sum to national units.
4. Score the reference. Record WAPE as absent on an all-zero product window instead of substituting zero.

Until those queries exist, a backtest record cannot be true, and `candidate_blockers` keeps `backtest_recorded` as a required field that this phase does not set on any real run.

## Failure rules

| Condition | Result |
| --- | --- |
| Horizon outside 7 and 28 | `ValueError` from the calendar |
| `last_sale` before `first_sale` | `ValueError` |
| Actual and predicted lengths differ | `ValueError` from the score |
| Actuals sum to zero | WAPE is `None` |
| Feature date after the origin | The run fails the leakage check and is not a backtest record |
