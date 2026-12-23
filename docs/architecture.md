# Architecture

ShelfSense forecasts item-store unit demand and turns the next week into a reorder. It sits beside the RetailPulse lakehouse. RetailPulse owns bronze, silver, and gold. ShelfSense owns the forecast, the backtest, and the store-manager decision.

Two paths are real today.

| Path | What runs | Where the rows land |
| --- | --- | --- |
| Walmart M5 panel | Long sales, leak-free features, LightGBM, AutoETS, weekly reorder | Local CSV under `data/out/`, named `retail.ml.*` |
| Lakehouse contract | Series rules, cutoff, rolling-origin calendar, manual registry gate | `{catalog}.shelfsense`, an empty schema |

The Databricks bundle deploys that schema and no job. The M5 files are not in git. Unit tests lock both paths on fixtures.

## Decision flow

```mermaid
flowchart TB
  m5[M5 calendar, prices, and sales]
  long[retail.ml.sales_long]
  features[retail.ml.sales_features]
  baselines[seasonal naive and 28-day mean]
  train[LightGBM global and AutoETS local]
  matrix[WAPE, bias, MAE by fold, department, mover]
  alias[experiment champion or candidate]
  week[7-day score through the decision date]
  orders[reorder suggestions]
  monitor[weekly WAPE, drift, department accuracy]

  m5 --> long --> features
  features --> baselines
  features --> train --> matrix --> alias
  long --> week --> orders
  week --> monitor
```

Sales after the decision date never enter the score. The closed week is scored from seven days earlier and joined to the actuals that have arrived.

## Lakehouse boundary

```mermaid
flowchart LR
  refresh[retailpulse_refresh]
  gold[gold.daily_sales and gold.product_price_history]
  contract[ShelfSense series contract]
  schema[schema shelfsense]

  refresh --> gold --> contract
  contract --> schema
```

| Question | Owner |
| --- | --- |
| What sold, on which day, for which product? | RetailPulse `gold` |
| Which orders were canceled or unavailable? | RetailPulse, already applied in gold |
| How many units should a store expect next week? | ShelfSense, on the M5 item-store panel |
| Who may see a customer ZIP or a person id? | RetailPulse `governance` |

`gold.daily_sales` is one row per purchase date. `gold.product_price_history` is one row per product and purchase date. The store-day grain stays blocked until RetailPulse publishes `gold_store_day_sales`. `seller_id` is not a store. ShelfSense does not write back into `gold`, `silver`, or `governance`.

## Modules

| Module | Responsibility |
| --- | --- |
| `contract` | Series, horizons 7 and 28, 56-day minimum history, weekly origin step |
| `leakage` | Allow-list, PII columns, rolling-origin as the only protocol |
| `backtest` | Origin calendar, MAE, bias, WAPE |
| `governance` | Candidate evidence and the closed manual champion gate |
| `sales_long` | Wide M5 sales to one row per item, store, and day |
| `features` | 28-day sales embargo, baselines, three 28-day folds |
| `ets` | Additive AutoETS: ANN, AAN, ANA, AAA |
| `training` | LightGBM, fold matrix, experiment alias, MLflow log |
| `decisions` | 7-day score, safety stock, reorder, weekly monitor |

## What the bundle deploys

```mermaid
flowchart LR
  repo[This repository] --> cli[Databricks CLI bundle deploy]
  lake[RetailPulse repository] --> lakecli[RetailPulse bundle deploy]
  cli --> schema[Schema shelfsense]
  lakecli --> gold[Schemas silver gold governance]
  schema --> ws[Free Edition workspace]
  gold --> ws
```

| Target | Mode | Schema | Jobs |
| --- | --- | --- | --- |
| `dev` | `development` | `shelfsense` | None |
| `prod` | `production` | `shelfsense` | None |

Both targets use the RetailPulse workspace host. The catalog is `var.catalog`, default `main`. The bundle creates `shelfsense` and does not create the catalog. `dev` and `prod` share the schema name, so destroy drops it. Free Edition limits still apply: serverless compute, one active pipeline per pipeline type, and no custom storage location. ShelfSense adds no pipeline.

## Authentication

The CLI profile is `DEFAULT`, the same profile RetailPulse uses. Set `workspace_host` to that workspace URL before deploy.

## Reproducibility

A training run stores the results matrix, a WAPE chart, and the alias assignment. Local tracking uses SQLite. Set `MLFLOW_REGISTRY_URI=databricks-uc` to publish the Unity Catalog names. Fitted binaries are gitignored. The git SHA identifies the code. A RetailPulse table version, when the lakehouse path is scored, identifies the gold build.
