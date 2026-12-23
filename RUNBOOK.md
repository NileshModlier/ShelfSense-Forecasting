# Runbook

**How to install, run, and deploy ShelfSense, what each step prints and writes, how CI behaves today, and what to do when a step fails**

> **Evidence boundary.** Install, tests, the demo, and all four pipeline steps were **run** or **reproduced** here on 29 November 2026 on Python 3.12.3, on synthetic data in the M5 layout. The real M5 extract and **a Databricks deploy were not tried**: the deploy steps are **defined** in the bundle and workflow and are given as the repository documents them. Timings are from a cloud container and are only a guide.

---

## 1. Prerequisites

| Need | Version | Why |
| --- | --- | --- |
| Python | 3.12 (`pyproject.toml` requires `>=3.12,<3.13`) | The package |
| `uv` | Any recent | `uv sync` installs `lightgbm`, `mlflow`, and the dev group |
| M5 files | `calendar.csv`, `sell_prices.csv`, `sales_train_evaluation.csv` in `data/m5/` | Only for the pipeline. Gitignored |
| Memory | About 2 KB per sales row for features and training | 157,773 rows peaked at 489 MB. Full M5 won't fit on a laptop ([F4](FORECASTING_STRATEGY.md#7-scale-and-compute)) |
| Databricks CLI | 0.283.0 or newer | Deploy only |

## 2. Install and check

```bash
uv sync
uv run pytest            # expect 57 passed
uv run ruff check .      # expect "All checks passed!"
python scripts/demo_decision.py
```

Expected demo output:

```text
model=autoets_local horizon_days=7
first_forecast_date=2011-03-26
lead_time_demand=49.0000
sigma_daily=2.0367
safety_stock=8.8634
order_up_to=57.8634
suggested_order=58
realized_days=7
item_wape=0.0000
drift=0.0000
```

If `pytest` reports one failure in `test_experiment_logs_params_metrics_and_chart` and one skip, `mlflow` and `lightgbm` aren't installed. That's the CI situation ([section 6](#6-ci-and-deploy)).

## 3. Run the pipeline

```mermaid
flowchart LR
  A[sales_long] --> B[features]
  B --> C[training]
  A --> D[decisions]
```

| Step | Command | Writes to `data/out/` | 400 synthetic series |
| --- | --- | --- | --- |
| 1 | `python -m shelfsense.sales_long` | `sales_long.csv` | 1.1 s, 51 MB |
| 2 | `python -m shelfsense.features` | `sales_features.csv`, `baseline_results.csv` | 3.8 s, 280 MB |
| 3 | `python -m shelfsense.training` | `results_matrix.csv`, `registry.json`, `wape_by_model.svg`, `mlruns/` | 11.9 s, 489 MB |
| 4 | `python -m shelfsense.decisions [--decision-date YYYY-MM-DD]` | `forecasts.csv`, `forecast_vs_actual.csv`, `forecast_error_by_item.csv`, `reorder_suggestions.csv`, `monitoring.csv` | 10.2 s, 167 MB |

Step 4 reads `sales_long.csv`, not the features or the model, so it doesn't depend on step 3 ([F1](MODEL_COMPARISON.md#6-from-champion-to-order)). Without `--decision-date` it uses the last date in the file. Run it only after that day's sales are complete, because the sigma window includes the decision date.

Each step prints a summary, for example `retail.ml.sales_long rows=157773 series=400 ...` and `champion=lightgbm_global reason=...`.

## 4. Weekly operation (as it would run)

Not scheduled anywhere. As a procedure:

1. Load the week's sales into `data/m5/` (or the long table) and rerun step 1.
2. Run step 4 with the decision date.
3. Read `reorder_suggestions.csv` by store, largest orders first.
4. Check `forecast_error_by_item.csv` for items with large errors last week.
5. Copy `monitoring.csv` somewhere before the next run, because the next run overwrites it ([F8](MONITORING.md#3-drift-that-isnt-drift)).
6. Retrain (steps 2 and 3) on a slower cadence, for example monthly, and record the champion.

## 5. Deploy the bundle

```bash
databricks bundle validate --target dev --var="workspace_host=https://dbc-xxxxxxxx-xxxx.cloud.databricks.com"
databricks bundle deploy --target dev
```

| Target | Mode | Creates |
| --- | --- | --- |
| `dev` (default) | `development`, schema name prefix skipped | `${catalog}.shelfsense`, catalog default `main` |
| `prod` | `production` | The same schema |

That's all it creates: no table, job, model, or compute. The bundle uses `engine: direct` and the `DEFAULT` CLI profile shared with RetailPulse.

**[F16](PROJECT_COMPLETION.md#5-findings) (Low).** `dev` and `prod` share the schema name, so `databricks bundle destroy` on either target drops `shelfsense` for both. The repository says so in `databricks.yml` and the [architecture](docs/architecture.md) doc. Harmless while the schema is empty. Fix before the first table: `shelfsense_dev` for `dev`, or a per-user prefix.

## 6. CI and deploy

`.github/workflows/ci.yml` has two jobs: `test` on every pull request and push to `main`, then `deploy` on `main` only, after `test`.

**[F9](PROJECT_COMPLETION.md#5-findings) (Medium).**

| Problem | Evidence | Fix |
| --- | --- | --- |
| The test job fails | CI installs only `pytest pyyaml ruff`. With that install: **55 passed, 1 failed** (`ModuleNotFoundError: mlflow`), **1 skipped** (no `lightgbm`). Reproduced locally with the same packages on Python 3.12, not on GitHub | Install the project: `pip install -e . pytest pyyaml ruff`, or `uv sync` |
| So deploy never runs | `deploy` has `needs: test` | Follows from the fix above |
| Long-lived personal token | `DATABRICKS_TOKEN` secret | OAuth workload identity federation for GitHub Actions, or a service principal's OAuth secret |
| Unpinned action | `databricks/setup-cli@main` | Pin a release tag or commit SHA |
| No approval before `prod` | Every push to `main` deploys | A GitHub environment with required reviewers |
| Skips silently without secrets | The deploy step exits 0 with a message | Acceptable for a portfolio fork. Fail instead once a workspace exists |

Good parts worth keeping: `permissions: contents: read`, a `concurrency` group that doesn't cancel an in-progress deploy, and `bundle validate` before `bundle deploy`.

## 7. Failure playbooks

| Symptom | Cause | Action |
| --- | --- | --- |
| `Missing M5 input: ...`, exit 2 | Files not in `data/m5/` | Place the three CSVs, or pass `--sales`, `--calendar`, `--prices` |
| `duplicate product-day ...` | Repeated sales row, calendar day, or price key | The partial output is removed. Deduplicate the source and rerun |
| `no calendar row for ...` | Sales day missing from `calendar.csv` | Use the matching M5 calendar |
| `unknown event type ...` | A new event category | Add it to `EVENT_BITS` deliberately. Don't map it to 0 |
| `feature columns do not match the contract` | A stale or hand-edited features CSV | Rerun step 2 |
| `expected 3 folds` or overlap errors | Custom folds passed in code | Use `rolling_folds` |
| Process killed, or `MemoryError` | Panel too large for in-memory Python | Run a subset of stores, or move to Spark ([F4](FORECASTING_STRATEGY.md#7-scale-and-compute)) |
| `ModuleNotFoundError: mlflow` in step 3 | Dev install only | `uv sync` |
| Registry versions keep increasing | Each training run registers a new version | Expected. `registry.json` will still say version 1 ([F15](MODEL_REGISTRY.md#4-version-numbers-that-drift)) |
| `forecaster returned fewer than 7 days` | A custom forecaster | Return at least 7 values |
| A suggested order is blank | Fewer than 2 days of sales in the 28-day window | Expected for brand-new series. Decide a manual rule |

## 8. Reset

```bash
rm -rf data/out        # all outputs, including the MLflow store and registry
```

The pipeline keeps no other state: every step writes under `data/out/`.

## 9. Related documents

[MONITORING](MONITORING.md) · [MODEL_REGISTRY](MODEL_REGISTRY.md) · [PROJECT_COMPLETION](PROJECT_COMPLETION.md) · Repository: [demo script](docs/demo-script.md), [architecture](docs/architecture.md), [tests](tests/README.md)
