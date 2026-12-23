# Portfolio summary

**ShelfSense** is a demand-forecasting and replenishment project. It converts item-store sales into a 7-day forecast and a suggested order, with the leakage rules, the backtest, and the champion rule written down and tested.

## What a reviewer can run

From the repository root, with no data files:

```bash
python scripts/demo_decision.py
python -m pytest tests/unit -q
```

The demo prints a 7-day horizon, lead-time demand, safety stock, and a whole-unit order for one repeating weekly pattern. The unit tests lock the grain, the 28-day sales embargo, the folds, WAPE, the alias rule, and the reorder math.

## What was built

| Stage | Output |
| --- | --- |
| M1 | `retail.ml.sales_long`, one row per item, store, and day, trimmed at launch |
| M2 | `retail.ml.sales_features` and baseline scores for seasonal naive and a 28-day mean |
| M3 | LightGBM and AutoETS, a results matrix, MLflow tracking, registry aliases |
| M4 | Forecasts, forecast versus actual, error by item, reorder suggestions, weekly monitor |
| Platform | Databricks bundle for schema `shelfsense`, CI for pytest and ruff |

RetailPulse remains the system of record for gold. ShelfSense does not import that package. Table names are the contract.

## The five rules

| Rule | Statement |
| --- | --- |
| Leakage prevention | Sales features stop 28 days before the target. The weekly score ignores rows after the decision date. Person ids and end-of-build tables are denied. |
| Backtesting strategy | Three expanding 28-day folds. Metrics are WAPE, bias, and MAE, overall and by department and mover. |
| Champion selection | The experiment alias `champion` requires pooled WAPE strictly below seasonal naive. The manual lakehouse gate stays closed. |
| Monitoring strategy | Weekly WAPE, drift against earlier weeks, and department accuracy, all on forecasts made before the actuals. |
| Reorder logic | 95% service level, lead time 7 days, safety stock `z × sigma × sqrt(L)`, order rounded up to whole units. |

## Honest limits

The bundle deploys an empty schema. The M5 CSV extract is gitignored, so fixture tests are the evidence in this repository. Unknown on-hand is treated as zero. The weekly job refits AutoETS on the visible history. A store-level series on RetailPulse gold waits on `gold_store_day_sales`.

## Where to read next

| Document | Read it for |
| --- | --- |
| [Forecasting guide](forecasting-guide.md) | The five rules, in operating order |
| [ML card](ml-card.md) | Models, features, metrics, caveats |
| [Business case](business-case.md) | Why the order looks like this |
| [Architecture](architecture.md) | Lakehouse boundary and modules |
| [Demo script](demo-script.md) | A ten-minute walkthrough |
| [Interview guide](interview-guide.md) | Spoken answers with file pointers |
| [Resume bullets](resume-bullets.md) | Lines that match the code |
| [LinkedIn post](linkedin-post.md) | A short public description |
