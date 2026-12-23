# ShelfSense Forecasting

**A Python forecasting package that turns item-store daily sales in the Walmart M5 layout into a leak-free feature table, a global LightGBM model and per-series AutoETS models scored on three 28-day folds, and a weekly 7-day forecast with a safety-stock reorder suggestion**

> **Evidence boundary.** Written on 29 November 2026 from `ShelfSense_Forecasting.zip` (repository status "M1–M4 complete, packaged for review"). Everything that ran here ran **locally in plain Python**: the 57 unit tests, lint, the demo, and an end-to-end run on **synthetic data in the M5 file layout**. The real M5 files aren't in the repository, so **there is no WAPE on Walmart data**. The Databricks bundle deploys **one empty schema** and nothing has run on a workspace. Several technologies in the brief aren't in the code: **StatsForecast** (AutoETS is hand-written), **`applyInPandas`** and Spark (none), **Unity Catalog feature tables** (the features are a CSV), and **MLflow 3 logged models** (MLflow logs metrics and files, and the registered "versions" point at a JSON file).

---

## Evidence tags used in every document

| Tag | Meaning |
| --- | --- |
| **Run** | Executed here on 29 November 2026: unit tests, lint, the demo script |
| **Reproduced** | Executed here end to end with MLflow 3.18.0 and LightGBM 4.7.0 on synthetic data written in the M5 file layout. It shows what the code does, not how it would score on Walmart's data |
| **Specified** | A Python rule in `src/shelfsense` covered by unit tests |
| **Defined** | Bundle YAML or a workflow that, as far as the repository shows, has never run on a workspace |
| **Not built** | Named in the brief or the repository's docs, but absent from the code |

## What it is

```mermaid
flowchart LR
  M5[M5 CSVs<br/>calendar, prices, sales] --> SL[sales_long<br/>item x store x day]
  SL --> F[sales_features<br/>28-day sales embargo]
  F --> B[baselines<br/>seasonal naive, 28-day mean]
  F --> T[LightGBM global<br/>AutoETS per series]
  T --> MX[results matrix<br/>WAPE, bias, MAE]
  MX --> AL[alias champion<br/>or candidate]
  SL --> W[weekly batch<br/>AutoETS, 7 days]
  W --> RO[reorder suggestions]
  W --> MON[weekly WAPE, drift,<br/>department accuracy]
```

| Piece | Technology | Status |
| --- | --- | --- |
| Long sales fact | Python: wide M5 to one row per item, store, day. Calendar and weekly price joins. Trim before first sale | **Specified**, 7 tests. **Reproduced** |
| Feature table | Python: lags 28/35/56, rolling mean and std ending 28 days before the target, price ratio, calendar, SNAP, events | **Specified**, 8 tests. **Reproduced**. A CSV, not a feature table |
| Baselines | Seasonal naive (`lag_28`) and the 28-day moving average (`mean_28_lag28`) | **Specified**. **Reproduced** |
| Global model | LightGBM `LGBMRegressor`, 40 trees, 11 features | **Specified**, 9 training tests. **Reproduced** |
| Local models | Hand-written additive AutoETS (ANN, AAN, ANA, AAA), grid search, lowest AIC | **Specified**. **Reproduced**. Not StatsForecast |
| Champion rule | Pooled WAPE strictly below seasonal naive. Ties on MAE, then absolute bias, then name | **Specified**. **Reproduced** |
| Experiment tracking | MLflow: parent run, nested run per model, params, metrics, matrix, chart | **Reproduced** with MLflow 3.18.0 and SQLite |
| Registry | `retail.ml.lightgbm_global`, `retail.ml.autoets_local`, aliases `champion` and `candidate` | **Reproduced** locally. The versions point at `registry.json`, not a model (F2) |
| Weekly decision | AutoETS 7-day forecast, closed-week forecast versus actual, safety stock, whole-unit order | **Specified**, 8 tests. **Reproduced** |
| Lakehouse contract | RetailPulse series, horizons, leakage allow-list, rolling-origin calendar, closed champion gate | **Specified**, 16 tests. No code reads RetailPulse |
| Databricks | Bundle with one schema, `{catalog}.shelfsense`, no job | **Defined** |
| CI/CD | GitHub Actions: pytest and ruff, then bundle deploy to `prod` from `main` | **Defined**. The test job fails as written (F9) |

## Evidence

| Check | Result | Tag |
| --- | --- | --- |
| `pytest tests/unit` with the CI install (`pytest pyyaml ruff`) | **55 passed, 1 failed, 1 skipped**. The MLflow test can't import `mlflow`; the LightGBM test skips | Run |
| `pytest tests/unit` with `lightgbm` and `mlflow` installed | **57 passed** | Run |
| `ruff check .` (0.17.6) | Clean | Run |
| `scripts/demo_decision.py` | Lead-time demand 49, sigma 2.0367, safety stock 8.8634, order **58**, closed-week WAPE 0 | Run |
| End to end on 400 synthetic series × 420 days (157,773 rows) | Pooled WAPE: seasonal naive 0.4888, moving average 0.4056, **LightGBM 0.3818 (champion)**, AutoETS 0.3968 | Reproduced |
| Weekly order on that panel | 400 orders, 12,986 units, all from **AutoETS** although LightGBM was champion (F1) | Reproduced |
| Loading `models:/retail.ml.lightgbm_global@champion` | Fails: the version's source is `registry.json` and there's no `MLmodel` (F2) | Reproduced |
| Reorder coverage, 12 decision dates × 400 series | 7-day demand covered **85.5%** of the time against a 95% target. 14-day demand (review plus lead time) **24.1%** (F3) | Reproduced |
| Peak memory, 400 then 800 series | Training 489 MB then 783 MB: about 1.9 KB per extra row, **about 100 GB** extrapolated to full M5 (F4) | Reproduced, extrapolated |
| Any Databricks run, any real M5 score | None in the repository | — |

## Where the brief's technologies sit

| Technology | Used? | Where |
| --- | --- | --- |
| Databricks | Bundle only: one schema, `engine: direct`, `dev` and `prod` | `databricks.yml`, `resources/shelfsense.schema.yml` |
| LightGBM | Yes, one global `LGBMRegressor` | `src/shelfsense/training.py` |
| MLflow 3 | Runs with MLflow 3.18.0 here, but `pyproject.toml` allows `mlflow>=2.12`. No `log_model`, so no MLflow 3 `LoggedModel` | `log_experiment` in `training.py` |
| Unity Catalog | The schema, plus UC model names when `MLFLOW_REGISTRY_URI=databricks-uc`. Never exercised | `training.py`, `docs/model-governance.md` |
| Feature tables | **No.** `retail.ml.sales_features` is a CSV with a primary key enforced in Python | `src/shelfsense/features.py` |
| Model Registry | Local SQLite registry with aliases. Versions don't contain models | `_register_aliases` in `training.py` |
| `applyInPandas` | **No.** Pure Python loops over series | — |
| StatsForecast | **No.** Additive ETS written by hand | `src/shelfsense/ets.py` |

The documents explain each one as built and show how it would map to the Databricks feature, marked **Not built**.

## Run the local checks

```bash
uv sync                          # installs lightgbm and mlflow as well
uv run pytest                    # 57 tests
uv run ruff check .
python scripts/demo_decision.py  # one order, no data files needed
```

With the M5 files in `data/m5/` the pipeline is four commands. See [RUNBOOK.md](RUNBOOK.md) first: at full M5 size the in-memory pipeline won't fit on a laptop (F4).

```bash
python -m shelfsense.sales_long
python -m shelfsense.features
python -m shelfsense.training
python -m shelfsense.decisions
```

## Known gaps

| ID | Severity | Gap |
| --- | --- | --- |
| F1 | High | The weekly order always uses AutoETS. The champion is never consulted, and LightGBM can't score future dates because feature rows exist only where sales exist |
| F2 | High | Registered versions point at `registry.json`. Nothing loads, no signature exists, and Unity Catalog requires one for new versions |
| F3 | High | Safety stock uses the spread of demand rather than forecast error and covers the lead time only. On synthetic data it covered 85.5% of 7-day demand against 95% |
| F4 | High | Single-process Python with every row in memory: about 100 GB extrapolated for full M5. The reorder step is quadratic: about 58 hours extrapolated. No Spark |
| F5 | High | No real M5 score and no Databricks run exist |

All 21 findings are in [PROJECT_COMPLETION.md](PROJECT_COMPLETION.md).

## Documentation map

| Document | Read it for |
| --- | --- |
| [PROJECT_OVERVIEW](PROJECT_OVERVIEW.md) | Problem, scope, milestones, the brief against the code |
| [FORECASTING_STRATEGY](FORECASTING_STRATEGY.md) | Decision, grain, horizons, model families, scale |
| [LEAKAGE_POLICY](LEAKAGE_POLICY.md) | Embargo, decision-date cutoff, denied sources, residual leaks |
| [FEATURE_ENGINEERING](FEATURE_ENGINEERING.md) | Every feature, how it's computed, the feature-table mapping |
| [BACKTESTING](BACKTESTING.md) | Folds, metrics, segments, the untested 7-day horizon |
| [MODEL_COMPARISON](MODEL_COMPARISON.md) | LightGBM, AutoETS, baselines, champion rule, results |
| [MLFLOW_GUIDE](MLFLOW_GUIDE.md) | What's tracked, what MLflow 3 would add |
| [MODEL_REGISTRY](MODEL_REGISTRY.md) | Aliases, the two champion gates, Unity Catalog |
| [MONITORING](MONITORING.md) | Weekly WAPE, drift, department accuracy, what to add |
| [REORDER_ENGINE](REORDER_ENGINE.md) | Safety stock, the order, measured coverage, fixes |
| [RUNBOOK](RUNBOOK.md) | Install, run, deploy, failure playbooks |
| [INTERVIEW_GUIDE](INTERVIEW_GUIDE.md) | 325 questions in 7 topics |
| [PORTFOLIO_SUMMARY](PORTFOLIO_SUMMARY.md) | One-page summary |
| [PROJECT_COMPLETION](PROJECT_COMPLETION.md) | Verification, findings, readiness |

The repository's own design notes are in [docs/](docs/architecture.md). The [ML card](docs/ml-card.md) is candid about several of these gaps, and these documents cite it rather than repeat it.
