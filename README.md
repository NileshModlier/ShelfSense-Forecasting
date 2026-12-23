# ShelfSense Forecasting

ShelfSense turns item-store sales into a 7-day unit forecast and a suggested store order. It sits beside the RetailPulse lakehouse: RetailPulse publishes what sold, and ShelfSense decides what to expect next week.

**Status: M1–M4 complete, packaged for review.** The library builds the long sales fact, a leak-free feature table, LightGBM and AutoETS, and the weekly reorder. The Databricks bundle deploys the empty `shelfsense` schema. The manual champion gate stays closed.

## Portfolio

| Document | What it is |
| --- | --- |
| [Portfolio summary](docs/portfolio-summary.md) | One page for a reviewer |
| [Architecture](docs/architecture.md) | Boundary, modules, and what deploy creates |
| [ML card](docs/ml-card.md) | Models, data, metrics, caveats |
| [Business case](docs/business-case.md) | Why the order is units, buffer, and service level |
| [Forecasting guide](docs/forecasting-guide.md) | Leakage, backtest, champion, monitor, reorder |
| [Demo script](docs/demo-script.md) | A ten-minute walkthrough |
| [Interview guide](docs/interview-guide.md) | Spoken answers with file pointers |
| [Resume bullets](docs/resume-bullets.md) | Lines that match the code |
| [LinkedIn post](docs/linkedin-post.md) | A short public description |

Design contracts, still in force:

- [Forecasting design](docs/forecasting-design.md)
- [Forecasting strategy](docs/forecasting-strategy.md)
- [Leakage policy](docs/leakage-policy.md)
- [Backtesting](docs/backtesting.md)
- [Model governance](docs/model-governance.md)
- [M1 data profile](docs/data-profile.md)

## Case study site

A dark, single-page case study for recruiters and forecasting teams lives in `site/`. It uses the same rules as the library and labels the 58-unit order as the demo fixture.

```bash
python -m http.server 8765 --directory site
```

Open `http://127.0.0.1:8765`. Vercel deploys it from the repository root: `vercel.json` copies `site/` into the static output. Deploying the `site` directory by itself also works, because `index.html` is its root.

## How a week becomes an order

```mermaid
flowchart TB
  sales[Item-store daily sales]
  features[Features stopped 28 days before the target]
  models[LightGBM global and AutoETS local]
  score[7-day forecast through the decision date]
  order[Safety stock and suggested units]
  watch[Weekly WAPE, drift, department accuracy]

  sales --> features --> models --> score --> order
  score --> watch
```

| Rule | What it requires |
| --- | --- |
| Leakage prevention | Sales features use `T - 28` and earlier. Rows after the decision date are dropped before the score. Person ids and end-of-build tables are denied. |
| Backtesting strategy | Three expanding 28-day folds. Scores are WAPE, bias, and MAE, overall, by department, and by mover. |
| Champion selection | The experiment alias `champion` requires pooled WAPE strictly below seasonal naive. `CHAMPION_APPOINTMENTS_OPEN` stays false. |
| Monitoring strategy | Weekly WAPE, drift against earlier weeks, and department accuracy, on a week forecast before its actuals. |
| Reorder logic | Lead time 7 days, service level 95%, safety stock `z × sigma × sqrt(L)`, whole units rounded up. |

`z` is 1.64485. `sigma` is the sample standard deviation of daily units over the 28 days ending on the decision date. Unknown on-hand counts as zero. A series with fewer than two days in that window has no suggested order.

## Run it

No M5 files and no warehouse are required:

```bash
python scripts/demo_decision.py
python -m pytest tests/unit -q
python -m ruff check .
```

The demo is one item in one store, repeating a weekly pattern. It prints the 7 forecasts' demand, the safety stock, and the suggested order. The walkthrough is [docs/demo-script.md](docs/demo-script.md).

When `data/m5/` holds `calendar.csv`, `sell_prices.csv`, and `sales_train_evaluation.csv`:

```bash
python -m shelfsense.sales_long
python -m shelfsense.features
python -m shelfsense.training
python -m shelfsense.decisions
```

Those commands write `data/out/`. The table names are `retail.ml.sales_long`, `retail.ml.sales_features`, `retail.ml.baseline_results`, `retail.ml.forecasts`, `retail.ml.forecast_vs_actual`, `retail.ml.forecast_error_by_item`, and `retail.ml.reorder_suggestions`.

## What the models are

The feature key is `item_id`, `store_id`, and `date`. The same item on the same date is a different series in each store. LightGBM fits one model on the embargoed features and does not receive `sales` as an input. AutoETS fits one additive model per series (ANN, AAN, ANA, AAA) and keeps the lowest AIC. Forecasts are clipped at zero. The weekly order uses AutoETS at a 7-day horizon.

Seasonal naive predicts `lag_28`. The moving average predicts `mean_28_lag28`. A slow mover averages below 1 unit a day before the first fold, a medium mover from 1 up to 5, and a fast mover at 5 or above.

Training logs to the MLflow experiment `shelfsense-forecasting`. Registered names are `retail.ml.lightgbm_global` and `retail.ml.autoets_local`. Set `MLFLOW_REGISTRY_URI=databricks-uc` to publish those names in Unity Catalog.

## Lakehouse contract

| Series | Source | Grain | Status |
| --- | --- | --- | --- |
| `national_daily_units` | `gold.daily_sales` | One purchase date | Ready |
| `product_daily_units` | `gold.product_price_history` | One product and purchase date | Ready |
| `store_daily_units` | `gold_store_day_sales` | One store and calendar day | Blocked until RetailPulse publishes it |

The decision target is `units`. Contracted horizons are 7 and 28 days. The acceptance protocol is a rolling origin every 7 days, with 56 days of history before the first origin. ShelfSense does not import the `retailpulse` package. A rename of a gold table changes `src/shelfsense/contract.py` in the same review.

## Repository

```text
.
├── databricks.yml
├── pyproject.toml
├── scripts/demo_decision.py
├── resources/shelfsense.schema.yml
├── src/shelfsense
├── tests/unit
├── ml
└── docs
```

| Location | Holds |
| --- | --- |
| `src/shelfsense` | Contract, long sales, features, training, and the weekly decision batch |
| `tests/unit` | Pytest for those rules, with no warehouse |
| `resources` | Bundle definition for the `shelfsense` schema |
| `docs` | Portfolio, design, leakage, backtest, and registry rules |
| `ml` | Reserved for run reports. Fitted binaries are gitignored |

## Prerequisites

- Python 3.12 and [uv](https://docs.astral.sh/uv/), for a full install
- The RetailPulse bundle on the same workspace, when you deploy the schema
- Databricks CLI 0.283.0 or newer, for that deploy

## Configure and deploy

```bash
databricks bundle validate --target dev --var="workspace_host=https://dbc-xxxxxxxx-xxxx.cloud.databricks.com"
databricks bundle deploy --target dev
```

| Target | Schema | What it deploys |
| --- | --- | --- |
| `dev` (default) | `shelfsense` | The empty schema |
| `prod` | `shelfsense` | The same schema |

`dev` and `prod` share the schema name. Destroying either target drops `shelfsense` and leaves RetailPulse `gold` in place.

GitHub Actions runs the unit tests and lint on pull requests and on `main`. A push to `main` deploys `--target prod` when `DATABRICKS_HOST` and `DATABRICKS_TOKEN` are set.

```bash
uv sync
uv run pytest
uv run ruff check .
```
