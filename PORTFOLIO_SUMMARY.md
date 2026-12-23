# ShelfSense Forecasting: Portfolio Summary

**A demand-forecasting and replenishment package that builds leak-free features from item-store sales, compares a global LightGBM model with per-series exponential smoothing on rolling folds, and turns a 7-day forecast into a safety-stock order**

> **Evidence boundary.** Written in Python and run locally: 57 unit tests pass, and the full pipeline was reproduced on 29 November 2026 on synthetic data in the Walmart M5 layout. The real M5 files aren't in the repository, so **no Walmart accuracy is claimed**. The Databricks bundle deploys an empty schema and **hasn't run on a workspace**. StatsForecast, `applyInPandas`, and Unity Catalog feature tables are the scaling plan, not part of the build.

---

## The problem

A store manager needs a number to order each week for each item, before the next delivery arrives. Too few empties the shelf; too many ties up cash and space. Most item-days in a store sell nothing, so the forecast has to cope with sparse demand, and it mustn't look better in testing than it will be in the store.

## What I built

| Part | What it does |
| --- | --- |
| Long sales fact | Reshapes M5's wide file to one row per item, store, and day, joins calendar and weekly price, and fails loudly on duplicates or gaps |
| Leak-free features | Lags, rolling means, and volatility that all stop 28 days before the target day, computed on calendar days so gaps can't shift a lag |
| Two model families | A global LightGBM model across all series and an additive AutoETS model per series, written from scratch |
| Rolling backtest | Three 28-day folds with expanding training, WAPE, bias, and MAE overall, by department, and by slow, medium, and fast movers |
| Champion rule | A model becomes champion only if its pooled WAPE beats seasonal naive. A separate manual gate stays closed |
| MLflow tracking | Parameters, 40 metrics, the results matrix, and a chart per run, with registry aliases |
| Weekly decision | A 7-day forecast, last week's forecast against actuals, safety stock at 95%, and a whole-unit order |

```mermaid
flowchart LR
  S[Item-store<br/>sales] --> F[Features<br/>28-day embargo]
  F --> M[LightGBM and<br/>AutoETS]
  M --> B[Backtest<br/>3 folds]
  B --> C[Champion<br/>alias]
  S --> W[7-day forecast]
  W --> O[Safety stock<br/>and order]
  W --> Q[Forecast vs actual]
```

## Design choices worth discussing

1. **Two cutoffs against leakage.** A 28-day feature embargo for training, and a decision-date cutoff for the weekly forecast, each locked by tests that inject future sales and check nothing moves.
2. **WAPE instead of MAPE.** Most item-days are zero, so percentage error is undefined. WAPE weights misses by volume.
3. **Global and local models side by side.** They fail in different places, and the results matrix shows where.
4. **Experiment champion separate from approval.** An automatic alias for the best backtest, and a closed manual gate that needs evidence and a named approver.
5. **The order is a formula, not a model.** Lead-time demand plus a safety stock anyone can recompute by hand.

## Evidence

| Claim | Evidence |
| --- | --- |
| Rules for grain, embargo, folds, metrics, champion, and reorder | 57 unit tests, **Run** |
| The pipeline runs end to end | 400 synthetic series, 157,773 rows, all four steps, **Reproduced** |
| LightGBM beats the baselines on that data | Pooled WAPE 0.3818 against 0.4888 (seasonal naive) and 0.4056 (moving average), **Reproduced** |
| Accuracy on Walmart M5 | **Not measured** |
| Running on Databricks | **Not run.** Bundle defined |

## What my own review found

| Finding | Why it matters |
| --- | --- |
| **F1** The weekly order always uses AutoETS | The backtest winner never reaches the store. Switching the model name only relabels the rows |
| **F2** Registered versions are JSON files | Nothing can be loaded or served by alias, and Unity Catalog would refuse versions without a signature |
| **F3** Safety stock under-covers | 85.5% of weeks covered against a 95% target on synthetic data. Using forecast error instead raised it to 92% |
| **F4** It won't fit full M5 | About 100 GB of memory and 58 hours for the reorder step, extrapolated. The fix is Spark with per-series `applyInPandas` |
| **F5** No Walmart result or Databricks run | Every number is from synthetic data |

All 21 findings, with fixes and a sprint plan, are in [PROJECT_COMPLETION](PROJECT_COMPLETION.md).

## Skills shown

| Area | Shown by |
| --- | --- |
| Time-series ML | Embargoed lag features, rolling-origin folds, global versus local models, exponential smoothing from first principles |
| Evaluation | WAPE, bias, MAE, segment analysis, finding that two comparisons weren't like-for-like |
| Inventory science | Safety stock, service level, review period versus lead time, measuring coverage instead of trusting the formula |
| MLOps | MLflow tracking, registry aliases, champion gates, and knowing what Unity Catalog requires of a model version |
| Engineering | Deterministic Decimal arithmetic, CSV contracts, 57 tests, a Databricks bundle and CI |
| Judgement | Profiling memory and run time to show where the design stops scaling, and saying plainly what hasn't been run |

## Links

[README](README.md) · [REORDER_ENGINE](REORDER_ENGINE.md) · [MODEL_COMPARISON](MODEL_COMPARISON.md) · [INTERVIEW_GUIDE](INTERVIEW_GUIDE.md) · [GitHub](https://github.com/NileshModlier)
