# Project Overview

**The problem ShelfSense solves, what was built in milestones M1 to M4, how the brief compares with the code, and the numbers that describe it**

> **Evidence boundary.** Built from `ShelfSense_Forecasting.zip` on 29 November 2026. The forecasting and decision rules are **specified** in tested Python, and the full pipeline was **reproduced** here on synthetic data in the M5 file layout. The real Walmart M5 extract isn't in the repository, so no number in this document is a Walmart accuracy. Nothing has run on Databricks: the bundle deploys an empty schema.

---

## 1. The problem

A store manager has to decide, every week, how many units of each item to order before the next delivery. Order too few and the shelf empties; order too many and stock ages and ties up cash. The decision needs three things:

1. A forecast of unit demand for the days until the next delivery
2. A buffer for demand that runs above the forecast
3. A way to tell, a week later, whether the forecast was any good

ShelfSense produces all three for one item in one store at a time, on the grain of the Walmart M5 Accuracy dataset: 3,049 items × 10 stores = 30,490 series, 1,941 days of sales ([data profile](docs/data-profile.md)).

## 2. What it is and isn't

| ShelfSense is | ShelfSense isn't |
| --- | --- |
| A Python package with four command-line steps that read and write CSV | A Databricks job, pipeline, or notebook |
| A leak-free feature table and two trained model families with a fold-by-fold results matrix | A tuned model, or a score on the real M5 data |
| A weekly 7-day forecast and an order-up-to suggestion at a 95% service level | A purchase-order system: it doesn't know inventory, case packs, or suppliers |
| A contract for reading RetailPulse gold tables later, with a closed champion gate | Code that reads RetailPulse today |
| Tracked in MLflow with registry aliases | A registered, loadable model |

## 3. Milestones

| Milestone | Delivered | Evidence |
| --- | --- | --- |
| Platform setup | Series contract, leakage allow-list, rolling-origin calendar, metrics, closed champion gate, empty schema bundle | Specified, 25 tests (contract, leakage, governance, backtest, bundle) |
| M1 Long sales | `retail.ml.sales_long`: one row per item, store, and day, with calendar date, Walmart week, and price | Specified, 7 tests. Reproduced |
| M2 Features | `retail.ml.sales_features` and baseline scores on three 28-day folds | Specified, 8 tests. Reproduced |
| M3 Training | LightGBM, AutoETS, results matrix, champion alias, MLflow log | Specified, 9 tests. Reproduced |
| M4 Decisions | Forecasts, forecast versus actual, error by item, reorder suggestions, monitoring | Specified, 8 tests. Reproduced |
| Case study | Static site in `site/`, deployable to Vercel | Present. Not reviewed beyond its claims |

The tables are named `retail.ml.*`, but they're CSV files under `data/out/`. Nothing creates a `retail` catalog or an `ml` schema ([F17](PROJECT_COMPLETION.md#5-findings)).

## 4. How it fits beside RetailPulse

```mermaid
flowchart LR
  subgraph RP[RetailPulse lakehouse]
    G[gold.daily_sales<br/>gold.product_price_history]
  end
  subgraph SS[ShelfSense]
    C[contract.py, leakage.py,<br/>governance.py]
    P[M5 pipeline<br/>sales_long to reorder]
  end
  G -.->|names only, never read| C
  M5[(M5 CSVs)] --> P
  P --> OUT[(data/out CSVs)]
```

There are two paths, and they don't touch ([architecture](docs/architecture.md)):

| Path | Data | What exists |
| --- | --- | --- |
| Lakehouse contract | RetailPulse gold (Olist orders): a national series and a product series. A store series is blocked | Rules and tests only. No code reads gold |
| M5 panel | Walmart M5 item-store sales | The whole pipeline, run locally |

The models are trained on a series (M5 item × store) that the contract doesn't list, so the governance gate can't evaluate them. That's [F11](PROJECT_COMPLETION.md#5-findings), covered in [MODEL_REGISTRY](MODEL_REGISTRY.md).

## 5. The brief against the repository

| Brief | In the repository | Evidence |
| --- | --- | --- |
| Databricks | One schema, `{catalog}.shelfsense`, default catalog `main`. No job, no compute, no tables | Defined |
| LightGBM | One global `LGBMRegressor` with 11 features, refit per fold | Specified. Reproduced |
| MLflow 3 | MLflow tracking of params, metrics, and files. Works on MLflow 3.18.0, but `pyproject.toml` allows 2.12. No logged model | Reproduced |
| Unity Catalog | The schema, and UC registry names if `MLFLOW_REGISTRY_URI=databricks-uc` | Defined. Never exercised |
| Feature tables | A CSV with a Python-enforced primary key `(item_id, store_id, date)` | Not built |
| Model Registry | SQLite registry, aliases `champion` and `candidate`. Versions point at a JSON file | Reproduced |
| `applyInPandas` | None. Series are grouped in Python dictionaries | Not built |
| StatsForecast | None. A 175-line additive ETS with a fixed smoothing grid | Not built |

**[F12](PROJECT_COMPLETION.md#5-findings) (Medium).** Four of the eight technologies named in the brief aren't used. That's a framing problem, not a code defect: describe the project as "Python forecasting with MLflow tracking and a Databricks bundle", and present feature tables, `applyInPandas`, and StatsForecast as the scaling plan in [FORECASTING_STRATEGY](FORECASTING_STRATEGY.md#7-scale-and-compute).

## 6. What hasn't happened

**[F5](PROJECT_COMPLETION.md#5-findings) (High).** There's no result on the data the project is about, and no run on the platform it targets.

| Missing | Consequence |
| --- | --- |
| The M5 files | No WAPE, bias, or service level for Walmart data. The repository says so ([resume bullets](docs/resume-bullets.md)) |
| A Databricks run | The bundle has deployed nothing that's been observed. MLflow has never written to a Databricks workspace or Unity Catalog |
| A RetailPulse read | The contract's national and product series have never been scored |

To close it: run the pipeline on M5 on a machine or cluster large enough (see F4), record the results matrix, and log it to a Databricks experiment.

## 7. Numbers

| Item | Value | Tag |
| --- | --- | --- |
| Source files | 10 Python modules, 3,087 lines | — |
| Unit tests | 57. All pass with full dependencies. 55 pass, 1 fails, 1 skips with the CI install | Run |
| Lint | Clean | Run |
| Repository docs | 15 in `docs/`, plus `ml/` and `tests/` READMEs | — |
| Synthetic panel | 40 items × 10 stores = 400 series, 2011-01-29 to 2012-03-23, 157,773 rows after trimming | Reproduced |
| Folds | 2011-12-31 to 2012-01-27, 2012-01-28 to 2012-02-24, 2012-02-25 to 2012-03-23 | Reproduced |
| Pooled WAPE | Seasonal naive 0.4888, moving average 0.4056, LightGBM 0.3818, AutoETS 0.3968 | Reproduced |
| Run time, 400 series | Sales long 1.1 s, features 3.8 s, training 11.9 s, decisions 10.2 s | Reproduced |
| Peak memory, 400 series | 51 MB, 280 MB, 489 MB, 167 MB for the same four steps | Reproduced |
| Demo order | 58 units for one repeating weekly pattern | Run |

## 8. Related documents

[README](README.md) · [FORECASTING_STRATEGY](FORECASTING_STRATEGY.md) · [PROJECT_COMPLETION](PROJECT_COMPLETION.md) · Repository: [architecture](docs/architecture.md), [business case](docs/business-case.md), [forecasting strategy](docs/forecasting-strategy.md)
