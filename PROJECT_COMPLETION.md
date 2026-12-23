# Project Completion

**What ShelfSense delivers, what was verified on 29 November 2026, the 21 findings, and the gates before its orders could be trusted in a store**

> **Evidence boundary.** "Complete" here means milestones M1 to M4 are **specified in tested Python** and the whole pipeline **runs end to end locally**. This review ran the tests, lint, and demo, then reproduced the pipeline on synthetic data in the M5 file layout with MLflow 3.18.0 and LightGBM 4.7.0. It didn't have the real M5 files or a Databricks workspace, so **no accuracy on Walmart data and no platform behaviour were observed**. Databricks, MLflow 3, Unity Catalog, feature-store, `applyInPandas`, and StatsForecast facts were checked against their documentation.

---

## 1. Summary

| Area | Status |
| --- | --- |
| Forecasting rules | **Specified and tested.** 57 unit tests pass with full dependencies. Leakage controls are careful and well tested |
| End-to-end pipeline | **Reproduced locally** on 400 synthetic series. LightGBM beat both baselines and AutoETS on pooled WAPE |
| Model to order | **Broken link.** The order always uses AutoETS, and the registered "models" are JSON files (F1, F2) |
| Reorder rule | **Under-covers.** 85.5% against a 95% target on synthetic data, 24.1% over the review-plus-lead-time period (F3) |
| Scale | **Laptop-sized.** About 100 GB and 58 hours extrapolated for full M5 (F4) |
| Databricks | **Defined.** One empty schema. No run |
| Readiness | Portfolio-ready with honest framing. **Not** ready to place orders until F1 to F3 are fixed and a real M5 backtest is recorded (F5) |

## 2. Brief versus repository

| Technology in the brief | In the repository | Evidence |
| --- | --- | --- |
| Databricks | Bundle: one schema, `dev` and `prod`, `engine: direct` | Defined |
| LightGBM | Global `LGBMRegressor`, 40 trees, 11 features | Specified. Reproduced |
| MLflow 3 | Tracking of params, metrics, files. Runs on 3.18.0. Requirement is `mlflow>=2.12`. No logged model | Reproduced |
| Unity Catalog | Schema. UC model names behind `MLFLOW_REGISTRY_URI` | Defined. Never exercised |
| Feature tables | A CSV with a Python-enforced key | Not built |
| Model Registry | Local SQLite registry with `champion` and `candidate` aliases on JSON-backed versions | Reproduced |
| `applyInPandas` | None | Not built |
| StatsForecast | None. Hand-written additive AutoETS | Not built |

## 3. Verification on 29 November 2026

| Check | Result | Tag |
| --- | --- | --- |
| `pytest tests/unit -q`, Python 3.12.3, CI's install (`pytest pyyaml ruff`) | 55 passed, 1 failed (`mlflow` missing), 1 skipped (`lightgbm` missing) | Run |
| Same with `mlflow` 3.18.0 and `lightgbm` 4.7.0 | 57 passed | Run |
| `ruff check .` (0.17.6) | All checks passed | Run |
| `scripts/demo_decision.py` | Order 58, safety stock 8.8634, WAPE 0, drift 0. Matches the demo script | Run |
| Pipeline on 400 synthetic series × 420 days | 157,773 rows. All four steps succeed | Reproduced |
| Results matrix | Pooled WAPE: naive 0.4888, moving average 0.4056, LightGBM 0.3818, AutoETS 0.3968. LightGBM champion | Reproduced |
| Weekly decision | 400 orders, 12,986 units, all from AutoETS | Reproduced |
| MLflow store | 1 parent run (12 params, 40 metrics, 3 artifacts), 2 nested runs, 0 logged models | Reproduced |
| Load `models:/retail.ml.lightgbm_global@champion` | Fails: no `MLmodel` | Reproduced |
| Second training run | Versions 2 created, aliases moved, `registry.json` still says 1 | Reproduced |
| Monitoring | "Weeks" of 800 and 2,000 rows from one forecast. Drift 0.0899 is weekday against weekend | Reproduced |
| Reorder coverage, 4,800 decisions | 85.5% over 7 days, 24.1% over 14 days, forecast alone 49.5% | Reproduced |
| Forecast-error sigma instead | 91.9% over 7 days. 92.4% over 14 days with review period included | Reproduced |
| Baselines and models on a launch-heavy panel (120 series × 200 days) | Rows scored 10,038, 9,798, 10,080, 10,080. LightGBM champion while behind the moving average as reported, ahead on matched rows | Reproduced |
| Memory, 400 then 800 series | Training 489 MB then 783 MB. About 100 GB extrapolated to full M5 | Reproduced, extrapolated |
| Reorder step time | 7.3 s of 10.2 s for 400 series, quadratic. About 58 hours extrapolated | Reproduced, extrapolated |
| Platform facts used in these documents | Checked against Databricks, MLflow, and Nixtla documentation | Cited |
| Any Databricks run, any real M5 result | None in the repository | — |

## 4. Deliverables by milestone

| Milestone | Delivered | Evidence |
| --- | --- | --- |
| Platform setup | Contract, leakage rules, rolling-origin calendar, metrics, closed gate, schema bundle | Specified, 25 tests |
| M1 Long sales | Wide to long, calendar and price joins, launch trim, profile | Specified, 7 tests. Reproduced |
| M2 Features | 28-day embargo, 11 model features, baselines, three folds | Specified, 8 tests. Reproduced |
| M3 Training | LightGBM, AutoETS, results matrix, champion alias, MLflow | Specified, 9 tests. Reproduced |
| M4 Decisions | Forecasts, forecast versus actual, item error, reorder, monitoring | Specified, 8 tests. Reproduced |
| Documentation | 15 documents in this set, plus 15 repository docs | This set |

## 5. Findings

| ID | Severity | Finding | Covered in |
| --- | --- | --- | --- |
| F1 | **High** | The weekly order always uses AutoETS. The champion alias is never read, `model` is only a label, and LightGBM can't score future dates because feature rows exist only where sales exist | [MODEL_COMPARISON](MODEL_COMPARISON.md#6-from-champion-to-order) |
| F2 | **High** | Registered versions point at `registry.json`. No logged model, flavor, or signature. Loading by alias fails, and Unity Catalog requires a signature on new versions | [MODEL_REGISTRY](MODEL_REGISTRY.md#3-what-a-version-contains) |
| F3 | **High** | Safety stock uses demand spread, assumes independent daily errors, and covers L instead of R + L. 85.5% coverage against 95% on synthetic data, 24.1% over 14 days. Forecast-error sigma reached 91.9% | [REORDER_ENGINE](REORDER_ENGINE.md#4-why-it-falls-short) |
| F4 | **High** | Single-process Python with every row in memory: about 100 GB extrapolated for full M5. Reorder step quadratic: about 58 hours. No Spark | [FORECASTING_STRATEGY](FORECASTING_STRATEGY.md#7-scale-and-compute) |
| F5 | **High** | No result on M5 and no run on Databricks. The bundle deploys an empty schema | [PROJECT_OVERVIEW](PROJECT_OVERVIEW.md#6-what-hasnt-happened) |
| F6 | Medium | Baselines are scored on fewer rows than the models, and the champion only has to beat the weakest baseline | [MODEL_COMPARISON](MODEL_COMPARISON.md#5-is-the-comparison-fair) |
| F7 | Medium | The 7-day decision horizon is never backtested. The contract's weekly rolling origin never runs | [BACKTESTING](BACKTESTING.md#5-the-untested-decision-horizon) |
| F8 | Medium | "Drift" compares part-weeks of one forecast. Monitoring history is overwritten. No thresholds or alerts | [MONITORING](MONITORING.md#3-drift-that-isnt-drift) |
| F9 | Medium | CI's test job fails without `mlflow`, so deploy never runs. Personal token, unpinned `setup-cli@main`, no approval | [RUNBOOK](RUNBOOK.md#6-ci-and-deploy) |
| F10 | Medium | No intermittent-demand handling. Slow-mover WAPE above 1 for every model. Squared-error objective | [FORECASTING_STRATEGY](FORECASTING_STRATEGY.md#5-sparse-and-intermittent-demand) |
| F11 | Medium | The manual gate governs lakehouse series no code reads. The M5 models sit outside the contract and the gate | [MODEL_REGISTRY](MODEL_REGISTRY.md#2-two-champion-decisions) |
| F12 | Medium | StatsForecast, `applyInPandas`, feature tables, and MLflow 3 logged models from the brief aren't used | [PROJECT_OVERVIEW](PROJECT_OVERVIEW.md#5-the-brief-against-the-repository) |
| F13 | Low | Launch trimming uses each series' first-ever sale, a whole-file fact the repository's own policy calls leakage | [LEAKAGE_POLICY](LEAKAGE_POLICY.md#6-residual-leaks) |
| F14 | Low | The feature table holds the label and has no future rows, which matters once it's a Unity Catalog feature table | [FEATURE_ENGINEERING](FEATURE_ENGINEERING.md#6-as-a-unity-catalog-feature-table-not-built) |
| F15 | Low | `registry.json` hardcodes version 1. Reruns register new versions and move the aliases | [MODEL_REGISTRY](MODEL_REGISTRY.md#4-version-numbers-that-drift) |
| F16 | Low | `dev` and `prod` share the `shelfsense` schema. Destroying either drops it | [RUNBOOK](RUNBOOK.md#5-deploy-the-bundle) |
| F17 | Low | Tables and models are named `retail.ml.*`. The bundle deploys `{catalog}.shelfsense`, and nothing creates `retail.ml` | [MLFLOW_GUIDE](MLFLOW_GUIDE.md#5-names-and-namespaces) |
| F18 | Low | LightGBM is fixture-sized: 40 trees, 7 leaves, `min_child_samples=1`, no identity features, no tuning | [MODEL_COMPARISON](MODEL_COMPARISON.md#7-lightgbm-configuration) |
| F19 | Low | The target day's price is treated as known 28 days ahead | [LEAKAGE_POLICY](LEAKAGE_POLICY.md#6-residual-leaks) |
| F20 | Low | On-hand defaults to 0. No on-order stock, case packs, minimums, or shelf life | [REORDER_ENGINE](REORDER_ENGINE.md#6-inventory-inputs) |
| F21 | Low | Repository docs overstate in three places: UC names "ready", `ml/models/` "for signatures", "57 tests" in CI | [MLFLOW_GUIDE](MLFLOW_GUIDE.md#6-documentation-drift) |

**Totals:** 0 critical, 5 high, 7 medium, 9 low.

The repository deserves credit for naming several of these limits itself: the [ML card](docs/ml-card.md) states that the weekly path uses AutoETS, that LightGBM would need future feature rows, that sigma is demand spread with √L scaling, and that there's no full-M5 WAPE. These findings add measurement to those statements and find the ones it doesn't name.

## 6. Readiness gates

| Gate | Before | Status | Closes |
| --- | --- | :---: | --- |
| Order made by the registered champion, loaded by alias, version recorded on each row | Any order is acted on | ✗ | F1, F2 |
| Safety stock from forecast error over R + L, with a coverage test | Any order is acted on | ✗ (fix measured locally: 92%) | F3, F20 |
| A 7-day backtest on weekly origins, all models on the same rows, beating the best baseline | Calling a model champion | ✗ | F6, F7 |
| A full M5 run with the results matrix recorded in MLflow | Quoting any accuracy | ✗ | F5 |
| Pipeline on Spark, or a measured single-node run of full M5 | Running at M5 scale | ✗ | F4 |
| Monitoring history and alerts | Running weekly unattended | ✗ | F8 |
| CI green, pinned actions, approval on `prod` | Automated deploys | ✗ | F9 |
| Unit tests | Merge | ✓ Run | — |
| Lint clean | Merge | ✓ Run | — |

## 7. Next sprint

| # | Work | Estimate | Closes |
| ---: | --- | --- | --- |
| 1 | Install the project in CI. Pin `setup-cli`. Add a GitHub environment for `prod` | 0.5 day | F9 |
| 2 | Log LightGBM with `mlflow.lightgbm.log_model` and a signature, and AutoETS as a `pyfunc`. Register under `${catalog}.shelfsense`. Write the returned version | 1 day | F2, F15, F17 |
| 3 | Future feature rows (or horizon-specific features), a forecaster per model name, the weekly batch loading `@champion` | 2 days | F1 |
| 4 | Weekly rolling-origin backtest at 7 days, matched rows, best-baseline bar, bootstrap interval | 1.5 days | F6, F7 |
| 5 | Forecast-error safety stock over R + L, inventory position input, a seeded coverage test | 1 day | F3, F20 |
| 6 | Group history per series once in the reorder step. Monitoring history table and thresholds | 1 day | F4 (part), F8 |
| 7 | Run full M5 on a large single node or Spark with per-series `applyInPandas`. Record the matrix | 2 days | F4, F5 |
| 8 | Tweedie objective, identity features, a TSB-type model, per-segment champion | 2 days | F10, F18 |

Estimates are judgement for one engineer, not measurements.

## 8. Documentation set

[README](README.md) · [PROJECT_OVERVIEW](PROJECT_OVERVIEW.md) · [FORECASTING_STRATEGY](FORECASTING_STRATEGY.md) · [LEAKAGE_POLICY](LEAKAGE_POLICY.md) · [FEATURE_ENGINEERING](FEATURE_ENGINEERING.md) · [BACKTESTING](BACKTESTING.md) · [MODEL_COMPARISON](MODEL_COMPARISON.md) · [MLFLOW_GUIDE](MLFLOW_GUIDE.md) · [MODEL_REGISTRY](MODEL_REGISTRY.md) · [MONITORING](MONITORING.md) · [REORDER_ENGINE](REORDER_ENGINE.md) · [RUNBOOK](RUNBOOK.md) · [INTERVIEW_GUIDE](INTERVIEW_GUIDE.md) · [PORTFOLIO_SUMMARY](PORTFOLIO_SUMMARY.md)

## 9. Sign-off

| Role | Name | Decision | Date |
| --- | --- | --- | --- |
| Author | Nilesh P Raghavan | Built and documented | |
| Reviewer | | Approve for portfolio use. **Not** approved for placing orders until gates 1 to 4 close | |
