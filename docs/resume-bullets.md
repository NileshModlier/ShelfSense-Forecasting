# Resume bullets

Use the lines that match the role. Each one describes this repository. None of them states a WAPE lift on the full Walmart M5 extract, because that extract is not committed here and this repo does not publish that score.

## Forecasting and decisions

- Built ShelfSense, a Python forecasting package that turns item-store daily sales into a 7-day unit forecast and a suggested replenishment order at a 95% service level.
- Implemented safety stock as `z × sigma × sqrt(lead time)` with a 7-day lead time, sample demand volatility over 28 days, and a whole-unit order rounded up from the order-up-to level.
- Scored forecast versus actual on a closed week whose model was fit before those actuals, and published item WAPE, weekly WAPE, forecast drift, and department accuracy for store review.

## Modeling and evaluation

- Trained a global LightGBM model and per-series additive AutoETS models on three expanding, non-overlapping 28-day folds, and reported WAPE, bias, and MAE overall, by department, and for slow, medium, and fast movers.
- Awarded an experiment champion alias only when pooled WAPE beat a 28-day seasonal naive, and kept a separate manual approval gate closed so a clean candidate could not promote itself.
- Logged parameters, the results matrix, and a WAPE chart to MLflow, with Unity Catalog model names ready when the registry URI is set to Databricks.

## Data and leakage

- Reshaped the Walmart M5 wide sales file into `retail.ml.sales_long` at item-store-day grain, joined calendar and weekly price, and trimmed each series at its first positive sale.
- Enforced a 28-day sales embargo on lags, rolling means, and rolling standard deviation, including across missing calendar days, and blocked end-of-build features such as RFM ranks and undated seller tables.
- Kept person identifiers and ZIP prefixes off the feature list, and limited the acceptance protocol to a rolling origin.

## Platform

- Packaged the project as a Databricks Asset Bundle that deploys a `shelfsense` schema beside an existing RetailPulse lakehouse, with GitHub Actions running pytest and ruff.
- Locked the contract, the embargo, the folds, the champion rule, and the reorder math in unit tests that run without a warehouse and without the raw M5 files.
