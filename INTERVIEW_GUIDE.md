# Interview Guide

**325 questions on forecasting, time series, Databricks ML, feature engineering, MLflow, LightGBM, and demand forecasting, each answered with the principle and the ShelfSense evidence**

> **Evidence boundary.** Answers cite the ShelfSense repository as of 29 November 2026. The package is **Python run locally**: the 57 unit tests pass, and the full pipeline was **reproduced** on 400 synthetic series in the Walmart M5 file layout. **The real M5 files aren't in the repository, so there's no Walmart accuracy to quote.** The Databricks bundle deploys an empty schema and **nothing has run on a workspace**. StatsForecast, `applyInPandas`, Unity Catalog feature tables, and MLflow 3 logged models are **not used**. Say this first in an interview. Platform facts were checked against Databricks, MLflow, and Nixtla documentation where an answer depends on them, but products change, so confirm details before quoting them.

---

## How to use this guide

Each answer has two parts. **Principle** is what a strong candidate says at any company. **In ShelfSense** is your evidence: the file, the rule, the number, and what you'd change. Senior ML and forecasting interviewers usually follow up with "how do you know it works?", "what breaks at full scale?", and "what would you do differently?". The last questions in each section cover those. Numbers marked synthetic come from the reproduction, never from Walmart data.

| # | Section | Questions |
| ---: | --- | --- |
| 1 | [Forecasting](#1-forecasting-q1q100) | Q1–Q100 |
| 2 | [Time Series](#2-time-series-q101q150) | Q101–Q150 |
| 3 | [Databricks ML](#3-databricks-ml-q151q200) | Q151–Q200 |
| 4 | [Feature Engineering](#4-feature-engineering-q201q250) | Q201–Q250 |
| 5 | [MLflow](#5-mlflow-q251q275) | Q251–Q275 |
| 6 | [LightGBM](#6-lightgbm-q276q300) | Q276–Q300 |
| 7 | [Demand Forecasting](#7-demand-forecasting-q301q325) | Q301–Q325 |

### 60-second pitch

> "ShelfSense turns item-store daily sales in the Walmart M5 layout into a weekly order. Every sales feature stops 28 days before its target, and the weekly forecast refuses any row after the decision date. Both rules are locked by tests that inject future sales and check nothing moves. It trains a global LightGBM model and a per-series exponential smoothing model on three rolling 28-day folds, and reports WAPE, bias, and MAE by department and by slow, medium, and fast movers. A model becomes champion only if it beats seasonal naive, and that's tracked in MLflow with registry aliases. The weekly batch turns a 7-day forecast into safety stock and a whole-unit order at a 95% service level. It's Python run locally. The Databricks bundle deploys a schema, and the M5 files aren't in the repository, so I validated it end to end on synthetic data. That run found the gaps that matter: the order uses AutoETS rather than the champion, the registered versions aren't loadable models, and the safety stock covered 85% of weeks instead of 95%. Sizing the buffer from forecast error got it to 92% on the same data."

---
## 1. Forecasting (Q1–Q100)

Problem framing (Q1–Q10), leakage (Q11–Q25), backtesting and evaluation (Q26–Q45), baselines and the champion (Q46–Q58), model families (Q59–Q70), the weekly decision (Q71–Q82), monitoring (Q83–Q90), judgement (Q91–Q100).

### Q1. What does ShelfSense do, in one minute?

**Principle.** Describe a forecasting system by the decision it serves, the data it uses, how it predicts, and how you know the predictions are good.

**In ShelfSense.** It gives a store manager a whole-unit order for one item in one store each week. It builds leak-free features from M5-style sales, compares a global LightGBM model with per-series AutoETS on three 28-day folds, and converts a 7-day AutoETS forecast into safety stock and an order. It runs locally in Python. The bundle deploys an empty Databricks schema.

### Q2. Why forecast units instead of revenue?

**Principle.** Forecast the quantity the decision consumes. Revenue mixes price and volume, so a price change can improve a revenue forecast while the stocking decision gets worse.

**In ShelfSense.** The target is units sold (`sales`). The [business case](docs/business-case.md) says it directly: the shelf needs a count, and revenue stays a RetailPulse definition beside the forecast.

### Q3. What's the forecast grain, and why?

**Principle.** Forecast at the level where the decision is made. Aggregating fine forecasts up is easier than splitting coarse forecasts down.

**In ShelfSense.** Item × store × day, keyed by `(item_id, store_id, date)`. The same item in two stores is two series. Full M5 has 30,490 of them.

### Q4. Why a 7-day horizon for the order and 28 days for the backtest?

**Principle.** The decision horizon follows the replenishment cycle. The evaluation horizon should match it, or at least include it.

**In ShelfSense.** Lead time is 7 days, so the order covers `D+1` to `D+7`. The backtest uses 28-day folds because the feature embargo is 28 days. They don't match, and the 7-day decision is never backtested. That's finding F7.

### Q5. Who uses the outputs?

**Principle.** Name a reader for every output, or the output gets ignored.

**In ShelfSense.** Store managers read `reorder_suggestions`, sorted by store and then largest order first. Planners read `forecast_vs_actual` and `forecast_error_by_item`. Whoever owns the model reads `monitoring.csv`.

### Q6. What data does it use?

**Principle.** Know every source's grain, key, and gaps before modelling.

**In ShelfSense.** The three M5 Accuracy files: wide daily sales by item and store (`d_1` to `d_1941`), a calendar with events and SNAP flags by state, and weekly sell prices by store and item. They aren't in the repository, so tests use fixtures and I generated synthetic data in the same layout.

### Q7. What's deliberately out of scope?

**Principle.** A clear "won't do" list protects a forecasting project from becoming a planning system.

**In ShelfSense.** Price optimisation, promotion lift, staffing, store totals, and placing purchase orders. It doesn't know inventory: on-hand is whatever the caller passes, and zero otherwise.

### Q8. How does ShelfSense relate to RetailPulse?

**Principle.** Keep the system of record separate from its consumers, and couple them by a published contract rather than shared code.

**In ShelfSense.** RetailPulse owns bronze, silver, and gold. ShelfSense names two gold tables in `contract.py` and doesn't import the RetailPulse package. But no code reads those tables yet, and the M5 models aren't covered by that contract (F11).

### Q9. Why is the store series on the lakehouse blocked?

**Principle.** Don't invent a grain the source doesn't have.

**In ShelfSense.** `gold.daily_sales` has no store key, and `seller_id` isn't a store. `store_daily_units` stays `BLOCKED` with a required reason until RetailPulse publishes `gold_store_day_sales`. The dataclass refuses a blocked series without a reason.

### Q10. "How accurate is it?" What do you answer?

**Principle.** Give the number you have, say where it came from, and say what you don't have.

**In ShelfSense.** "On 400 synthetic series in the M5 layout, LightGBM's pooled WAPE was 0.38 against 0.49 for seasonal naive. I don't have a Walmart number, because the extract isn't in the repository, and synthetic data is easier than real data." Never quote the synthetic figure as M5.

### Q11. What is leakage in forecasting?

**Principle.** Any information in training or evaluation that wouldn't be available when the forecast is made. It makes backtests look better than live performance.

**In ShelfSense.** Two moments are protected: training, where sales features stop 28 days before the target, and the weekly decision, where rows after the decision date are dropped.

### Q12. How does the 28-day embargo work?

**Principle.** For a direct model with horizon up to `h`, every lagged feature must be at least `h` days old.

**In ShelfSense.** `sales_cutoff(T) = T − 28`. `lag_28`, `lag_35`, `lag_56`, and the 7- and 28-day means and standard deviation all end on or before that day. `embargo_violations` returns any date newer than the cutoff, and a test checks it's empty.

### Q13. Why 28 days and not 7?

**Principle.** The embargo must be at least the longest horizon the model is asked to forecast.

**In ShelfSense.** The folds are 28 days long, so the last day of a fold is 28 days from the training cutoff. A 7-day embargo would leak inside the fold. For the 7-day order it's conservative, wasting the latest three weeks of sales.

### Q14. Which features are allowed on the target day itself?

**Principle.** Anything known in advance without looking at demand: calendar, planned events, planned prices.

**In ShelfSense.** `sell_price`, `day_of_week`, `snap` for the series' state, and `event_flags`. Price is the debatable one, because a promotion price four weeks out may not be decided yet (F19).

### Q15. How are lags computed when a day is missing?

**Principle.** Lag by calendar time, not by row position, or a gap shifts every later lag.

**In ShelfSense.** Each series sits on a dense day index from first to last date, with `None` for missing days. `lag_28` is the calendar day 28 days back. `test_lag_counts_calendar_days_across_a_gap` locks it.

### Q16. Why does a rolling mean return null if one day is missing?

**Principle.** A silent partial window changes the feature's meaning row by row.

**In ShelfSense.** `_window_mean_std` returns a value only when every day in the window is observed. LightGBM sees `NaN` and routes it. The baselines skip those rows, which has its own cost (F6).

### Q17. How does the weekly forecast avoid seeing the future?

**Principle.** Filter by the decision date before fitting, not after predicting.

**In ShelfSense.** `score_week` keeps only rows dated on or before `D`, then fits AutoETS per series. `run_weekly_batch` applies the same filter before anything else.

### Q18. How do you test for leakage?

**Principle.** Inject an implausible future value and assert the output doesn't change.

**In ShelfSense.** One test adds 1,000 units on `D + 1` and checks the seven forecasts are unchanged. Another changes recent sales and prices and checks embargoed features don't move.

### Q19. What's the "closed week", and why is it forecast from `D − 7`?

**Principle.** To grade a forecast fairly, make it exactly as it would have been made at the time.

**In ShelfSense.** The batch refits AutoETS on history through `D − 7`, forecasts `D − 6` to `D`, and joins actuals. `test_closed_week_does_not_see_the_decision_day` proves day `D` isn't in that fit.

### Q20. Why are random splits refused?

**Principle.** A random split trains on days after the ones it tests, so it measures interpolation, not forecasting.

**In ShelfSense.** `protocol_permitted` returns true only for `rolling_origin`. Random row splits, k-fold over days, and a single holdout are named and denied in the [leakage policy](docs/leakage-policy.md).

### Q21. Why is `gold.customer_rfm` denied as a feature source?

**Principle.** A table computed over the whole history encodes the future when joined to a past date.

**In ShelfSense.** RFM recency is measured from the last purchase date in the whole gold build, and the scores are `NTILE` ranks over that build. At a historical origin those values depend on later purchases.

### Q22. Why block PII column names on allowed tables?

**Principle.** Defence in depth: a person identifier can arrive on any table through a careless join.

**In ShelfSense.** `customer_id`, `customer_unique_id`, and `customer_zip_code_prefix` are blocked names wherever they appear. `candidate_blockers` refuses a feature list containing them.

### Q23. Is any leakage left?

**Principle.** Say what you found yourself. It shows you looked.

**In ShelfSense.** Two small ones. Launch trimming finds each series' first sale over the whole file, which the repository's own policy calls leakage (F13). And the target day's price is assumed known 28 days ahead (F19). Neither was measured to change a result.

### Q24. What's "fit inside the origin" leakage?

**Principle.** Any transform with fitted state (scaling, encoding, imputation) must be fit on that origin's training rows only.

**In ShelfSense.** There are no fitted transforms yet: features are raw lags and windows. The leakage policy already requires this for later phases, naming target encodings and whole-history means as examples.

### Q25. Does the safety-stock sigma window leak?

**Principle.** A statistic is legal if every input is known at decision time.

**In ShelfSense.** Sigma covers `D − 27` to `D`, including the decision day. That's legal only if the batch runs after day `D` has closed. I'd write that into the runbook as a scheduling rule.

### Q26. Describe the backtest.

**Principle.** Repeated forecast origins, training only on the past, scoring only the window after each origin.

**In ShelfSense.** `rolling_folds` cuts the last 84 days into three contiguous 28-day folds. For each fold, both models train on rows dated before it and predict it. The matrix reports WAPE, bias, and MAE per fold, pooled, by department, and by mover class.

### Q27. Why an expanding window rather than a sliding one?

**Principle.** Expanding uses all history and suits stable processes. Sliding adapts faster when old data misleads.

**In ShelfSense.** Training rows are everything before the fold, so it expands. With one year of synthetic history, keeping it all is right. On M5's five years, I'd test a sliding window for LightGBM.

### Q28. Why are fold length and embargo both 28 days?

**Principle.** The embargo must cover the furthest day forecast in a fold.

**In ShelfSense.** The last day of a fold is 28 days after the training cutoff, and its `lag_28` is the day before the fold starts. If folds were longer, features for the last days would read inside the fold.

### Q29. Why WAPE as the headline metric?

**Principle.** WAPE is total absolute error divided by total actuals. It weights misses by volume and stays defined when individual days are zero.

**In ShelfSense.** `wape` in `backtest.py`. A WAPE of 0.38 means errors equal 38% of units sold. It's what decides the champion.

### Q30. Why not MAPE or sMAPE?

**Principle.** MAPE divides by each actual and is undefined at zero. sMAPE is bounded but behaves oddly near zero and penalises over- and under-forecasts asymmetrically.

**In ShelfSense.** Most M5 item-days are zero, so MAPE is excluded in the code and the docs.

### Q31. What does bias tell you that WAPE doesn't?

**Principle.** Direction. Two models with the same WAPE can over- and under-forecast, and the inventory cost differs.

**In ShelfSense.** Bias is mean forecast minus actual. On synthetic data AutoETS had bias −0.15 units per row, about 4% under, which shrinks every order. LightGBM was −0.03.

### Q32. Why report MAE too?

**Principle.** MAE is in units, easy to explain, and breaks ties WAPE can't.

**In ShelfSense.** MAE is the first tie-breaker in `select_champion`. LightGBM's synthetic MAE was 1.36 units per row.

### Q33. Why compute metrics in `Decimal`, rounded to 4 places?

**Principle.** Reproducible metrics should round the same way everywhere and survive a round-trip through files.

**In ShelfSense.** Metrics are `Decimal`, quantized half-up to 0.0001. The CSV matrix reproduces exactly. The cost is speed, which matters at M5 scale.

### Q34. What happens when actuals sum to zero?

**Principle.** Record "undefined", not zero error.

**In ShelfSense.** `wape` returns `None`, and the CSV writes an empty cell. A test locks it.

### Q35. Why segment results by mover class?

**Principle.** Pooled metrics are dominated by high-volume series. Slow movers fail differently and need their own view.

**In ShelfSense.** Slow is below 1 unit a day, medium 1 to under 5, fast 5 or more, from history before fold 1. On synthetic data, fast movers were 16% of rows and 62% of units.

### Q36. Is the mover classification leak-free?

**Principle.** A segment label is a feature of the evaluation, so it must use only pre-test data.

**In ShelfSense.** `_mover_map` uses rows dated before fold 1 only. It's fixed for all three folds, which is conservative for folds 2 and 3.

### Q37. What did the segments show on synthetic data?

**Principle.** Read segments for where the winner loses.

**In ShelfSense.** LightGBM won on fast (0.24) and medium (0.49) movers. On slow movers every model's WAPE was above 1, and AutoETS (1.09) beat LightGBM (1.22). HOBBIES_1 was hardest for every model.

### Q38. How many origins are enough?

**Principle.** Enough to cover the seasonal cycle and give a stable ranking. For weekly retail decisions, dozens of weekly origins.

**In ShelfSense.** Three. Rankings could flip with the season those 84 days land in. I'd use 52 weekly origins over the last year of M5.

### Q39. How do you know a WAPE difference is real?

**Principle.** Resample: a paired bootstrap over series, or a Diebold–Mariano test on per-origin losses.

**In ShelfSense.** Nothing tests significance. LightGBM's 0.0238 lead over the moving average on synthetic data looks real at 33,600 rows, but with three origins I can't show it.

### Q40. What's the rolling-origin calendar in the contract?

**Principle.** Weekly origins with enough history and a full target window.

**In ShelfSense.** `rolling_origins` puts the first origin 55 days after the first sale (56 days of history including the origin), steps by 7 days, and stops when the horizon would run past the last sale. It's tested and never used to score.

### Q41. Why do 7-day and 28-day horizons get separate origin lists?

**Principle.** A longer horizon needs more actuals after the origin, so its last valid origin is earlier.

**In ShelfSense.** The last origin is `last_sale − horizon_days`. Mixing horizons in one list would score a 28-day forecast on a truncated window.

### Q42. What metric did the M5 competition use, and would you add it?

**Principle.** M5 Accuracy used WRMSSE: RMSE scaled by each series' naive error, weighted by dollar sales, across the hierarchy.

**In ShelfSense.** Not implemented. I'd add RMSSE so slow and fast movers are comparable, and WRMSSE to compare with published M5 results.

### Q43. Is the pooled WAPE comparison like-for-like?

**Principle.** Every model must be scored on exactly the same rows.

**In ShelfSense.** No. Baselines skip rows where their lag is null, models score every row. On a synthetic panel with recent launches, rows were 10,038 and 9,798 for the baselines and 10,080 for the models. That's F6.

### Q44. What's the gap between the backtest and the decision?

**Principle.** Backtest the way you'll use the model.

**In ShelfSense.** The backtest scores AutoETS at 1 to 28 days ahead. The order uses it at 1 to 7 days, summed over the week. That use is never tested (F7).

### Q45. How would you redesign the backtest?

**Principle.** Match the decision, increase origins, equalise rows, measure uncertainty.

**In ShelfSense.** Weekly origins from `rolling_origins`, 7-day forecasts scored on the weekly total and daily, every model on the same rows, a best-baseline bar, and a bootstrap interval on the WAPE gap.

### Q46. Why have baselines at all?

**Principle.** A model's value is its improvement over something trivial. Without a baseline, a WAPE means nothing.

**In ShelfSense.** Seasonal naive and a 28-day moving average, computed from the same embargoed features, so they obey the same rules.

### Q47. Why is seasonal naive `lag_28` rather than `lag_7`?

**Principle.** A baseline must obey the same information limit as the models.

**In ShelfSense.** With a 28-day embargo, `lag_7` isn't available for most days in a fold. `lag_28` is four weeks back, so it keeps the weekday. The lakehouse contract uses a 7-day lag because its design differs.

### Q48. Why a 28-day moving average?

**Principle.** A smooth level estimate that's hard to beat on noisy series.

**In ShelfSense.** It beat seasonal naive by 6 to 11 WAPE points in every synthetic run, which makes it the better bar.

### Q49. How is the champion chosen?

**Principle.** A written, testable rule beats a judgement call made after seeing the numbers.

**In ShelfSense.** `select_champion` keeps a trained model only if its pooled WAPE is strictly below seasonal naive, then picks the lowest WAPE, breaking ties on MAE, absolute bias, and name. The winner gets the `champion` alias.

### Q50. Why strictly below, not "at most"?

**Principle.** A tie with the baseline means the model adds complexity for nothing.

**In ShelfSense.** `row.wape >= reference.wape` makes a model ineligible. `test_no_champion_when_both_models_lose_to_seasonal_naive` locks the losing case.

### Q51. Why break ties on MAE, then bias, then name?

**Principle.** Tie-breaks should be deterministic and ordered by business relevance.

**In ShelfSense.** MAE is error in units, absolute bias favours the less one-sided model, and the name makes the result reproducible. `test_tied_wape_breaks_on_mae` locks the first step.

### Q52. What happens when no model beats seasonal naive?

**Principle.** Say so, and keep the baseline rather than promoting a loser.

**In ShelfSense.** `select_champion` returns `None`, both models get `candidate`, and the reason reads "no trained model beat the seasonal naive pooled WAPE".

### Q53. What's the difference between the experiment alias and the manual gate?

**Principle.** Automatic evaluation and human approval are separate controls.

**In ShelfSense.** The alias is set automatically for the M5 models after every training run. The manual gate in `governance.py` covers lakehouse series and is closed. They don't connect: the gate never sees the M5 models (F11).

### Q54. What evidence does the manual gate require?

**Principle.** Approval should rest on evidence attached to the request, not on memory.

**In ShelfSense.** A ready series, a contracted horizon, the `rolling_origin` protocol, a git SHA, the source table and its version, a backtest record, a leakage attestation, no PII or denied sources, and an approver.

### Q55. Why is `CHAMPION_APPOINTMENTS_OPEN` false?

**Principle.** Ship the gate closed and open it with a deliberate, reviewed change.

**In ShelfSense.** No lakehouse candidate exists yet. `champion_blockers` always adds "champion appointments are closed during platform setup", and a test fails if a clean candidate gets through.

### Q56. Is beating seasonal naive a good bar?

**Principle.** The bar should be the best simple method, plus a margin bigger than noise.

**In ShelfSense.** It's the weakest bar available. The moving average beat it by 6 to 11 points in every synthetic run, so a model could lose to the moving average and still be champion. On one panel that's what the reported matrix showed (F6).

### Q57. One champion overall, or one per segment?

**Principle.** If segments behave differently and the decision is per series, choose per segment.

**In ShelfSense.** One pooled champion. On synthetic data AutoETS beat LightGBM on slow movers, so a per-mover champion would use both.

### Q58. How do you avoid overfitting the champion choice?

**Principle.** More origins, a holdout period never used for selection, and a significance test.

**In ShelfSense.** With three folds and two candidates the risk is low, because nothing is tuned. It grows once hyperparameters are searched. Then I'd tune on inner folds and select on later ones.

### Q59. Why a global model and local models?

**Principle.** Global models share strength across series and use covariates. Local models adapt to each series' level and recent changes.

**In ShelfSense.** One LightGBM over all series, and one AutoETS per item and store. The results matrix shows where each wins.

### Q60. What does LightGBM learn here?

**Principle.** A tree ensemble mapping features to the target, shared across series.

**In ShelfSense.** From 11 features (three lags, three rolling statistics, the price ratio, price, weekday, SNAP, events) to daily units, with squared-error loss. With no identity feature, two series with the same recent history get the same forecast.

### Q61. What does AutoETS do here?

**Principle.** Exponential smoothing tracks a level, optionally a trend and a season, and selects the form by an information criterion.

**In ShelfSense.** `ets.py` tries ANN, AAN, ANA, and AAA on a fixed grid of smoothing values, and keeps the lowest AIC. The weekly season needs at least 14 days of history.

### Q62. Why no multiplicative error or season?

**Principle.** Multiplicative ETS divides by the level and breaks on zeros.

**In ShelfSense.** Daily item demand has many zeros, so the module docstring excludes it. That's a sound choice.

### Q63. Why write ETS by hand instead of using StatsForecast?

**Principle.** Fewer dependencies and full control, against accuracy, speed, and maintenance.

**In ShelfSense.** The repository keeps dependencies to LightGBM and MLflow, and the grid makes results deterministic. StatsForecast would fit the smoothing parameters, offer damped trends, and run on Spark. I'd switch for M5 scale.

### Q64. What are the hand-written ETS's weaknesses?

**Principle.** Know your own implementation's shortcuts.

**In ShelfSense.** Smoothing values come from a 4 × 2 × 2 grid instead of being estimated. Initial states are heuristic. A perfect fit returns an AIC of about −10^18. And it's 36 pure-Python fits per series per fold.

### Q65. What did the models score on synthetic data?

**Principle.** Quote numbers with their source.

**In ShelfSense.** On 400 synthetic series, pooled WAPE was 0.4888 for seasonal naive, 0.4056 for the moving average, 0.3818 for LightGBM, and 0.3968 for AutoETS. Synthetic, not Walmart.

### Q66. Does it matter that LightGBM has no item or store identifier?

**Principle.** Identity features let a global model learn series-specific levels.

**In ShelfSense.** Yes. Lags carry the level, but only from 28 or more days ago. Categorical item, department, and store features are the first thing I'd add (F18).

### Q67. Why clip forecasts at zero?

**Principle.** Demand can't be negative. Unclipped regression can predict below zero near zero.

**In ShelfSense.** Both models return `max(0, value)`. A Tweedie or Poisson objective would make clipping unnecessary for LightGBM.

### Q68. Would you ensemble the two models?

**Principle.** Averages of models with different errors often beat both.

**In ShelfSense.** Not built. With LightGBM at 0.3818 and AutoETS at 0.3968 failing on different segments, a simple average is worth one backtest run.

### Q69. What about deep learning: DeepAR, N-BEATS, TFT?

**Principle.** They can win on large, related series, at a high cost in compute and tuning. Gradient boosting was very strong in M5.

**In ShelfSense.** Not used. I'd get a proper 7-day backtest on real M5 first. A neural model is a later experiment, not a fix for the current gaps.

### Q70. What about ARIMA?

**Principle.** ARIMA models autocorrelation directly. It struggles with many zeros and is slow to fit across tens of thousands of series.

**In ShelfSense.** Not used. ETS covers level, trend, and weekly season more cheaply. For intermittent series, neither is the right tool.

### Q71. Walk through the weekly batch.

**Principle.** Forecast forward, grade the last forecast, then decide.

**In ShelfSense.** `run_weekly_batch` takes history through `D`, forecasts `D+1` to `D+7`, refits as of `D − 7` to forecast the closed week, joins actuals, computes item error, builds reorder suggestions, and writes monitoring rows.

### Q72. How is lead-time demand computed?

**Principle.** The sum of daily forecasts over the lead time.

**In ShelfSense.** The seven AutoETS forecasts, each clipped at zero and quantized, summed per series.

### Q73. How is safety stock computed?

**Principle.** Classic formula: `z × σ × √L` for a target cycle service level.

**In ShelfSense.** `z` is 1.64485, `σ` is the sample standard deviation of daily units over the 28 days ending on `D`, and `L` is 7.

### Q74. Walk through the demo numbers.

**Principle.** Be able to recompute your own example by hand.

**In ShelfSense.** Sales repeat 4 to 10. Lead-time demand is 49, sigma 2.0367, safety stock 1.64485 × 2.0367 × √7 = 8.8634, order-up-to 57.8634, order 58.

### Q75. Why does a perfectly forecast series still get 8.86 units of safety stock?

**Principle.** Safety stock should cover forecast error, not demand variability the forecast already explains.

**In ShelfSense.** Sigma measures the spread of daily demand, which here is entirely the weekly pattern. The forecast predicts it exactly, so the buffer protects against nothing. That's the root of F3.

### Q76. Does the rule deliver 95% service?

**Principle.** Measure the service a policy delivers. Don't trust the formula.

**In ShelfSense.** On 4,800 synthetic decisions, 7-day demand fit under the order-up-to level 85.5% of the time. Over 14 days, the period a weekly order must cover, 24.1%.

### Q77. Why √L, and when is it wrong?

**Principle.** Variances of independent daily errors add, so the standard deviation grows with √L. Correlated errors grow faster.

**In ShelfSense.** A forecast with the wrong level is wrong every day of the week, so errors are positively correlated and √7 understates the weekly error.

### Q78. What's the review period, and why does it matter?

**Principle.** With periodic review every `R` days and lead time `L`, an order must cover `R + L` days.

**In ShelfSense.** Orders are weekly (R = 7) and arrive after 7 days, so stock ordered on `D` must last until `D + 14`. The rule covers 7.

### Q79. How would you fix safety stock?

**Principle.** Size the buffer from forecast error over the protection period, at the level of the decision.

**In ShelfSense.** I measured it: sigma from each series' last eight 7-day forecast errors gave 91.9% coverage, and over 14 days with a 14-day error, 92.4%. An empirical quantile or a probabilistic forecast would close the rest.

### Q80. What does unknown on-hand do?

**Principle.** Order equals target minus inventory position. A missing position over-orders.

**In ShelfSense.** On-hand defaults to zero, so every series orders the full order-up-to every week: 12,986 units on one synthetic decision date. On-order stock isn't modelled at all (F20).

### Q81. Which model makes the order?

**Principle.** The model that won evaluation should be the one in production, loaded by a registry reference.

**In ShelfSense.** Always AutoETS. The champion alias is never read, and passing `model="lightgbm_global"` just relabels AutoETS output. That's F1, the highest-impact finding.

### Q82. Why can't LightGBM make the order today?

**Principle.** A direct model needs feature rows for the dates it predicts.

**In ShelfSense.** `build_features` writes rows only for dates with sales, so `D + 1` to `D + 7` have none. The fix is future feature rows built with the same embargo, or horizon-specific features.

### Q83. What does monitoring compute?

**Principle.** Accuracy over time, a trend signal, and a breakdown that points to causes.

**In ShelfSense.** Weekly WAPE by Monday week, drift as the latest week minus the mean of earlier weeks, and WAPE by department, all on the closed week. Item-level WAPE, bias, and MAE go to a separate table.

### Q84. Why monitor the realized week, not the forward week?

**Principle.** You can only grade a forecast once its actuals exist, and it must have been made without them.

**In ShelfSense.** The realized week was forecast at `D − 7` and graded against `D − 6` to `D`.

### Q85. Is the drift signal right?

**Principle.** Drift compares the same measure across time periods.

**In ShelfSense.** No. A Friday decision splits the realized 7 days into a 2-day and a 5-day "week" from the same forecast, so drift of 0.0899 on synthetic data was weekdays against the weekend. History is overwritten each run (F8).

### Q86. What would you add to monitoring?

**Principle.** History, thresholds, owners, and the business outcome.

**In ShelfSense.** A history table keyed by decision date and model version, a tracking signal for bias, data checks before scoring, coverage of actual demand by the order, and alerts with a named owner.

### Q87. What's a tracking signal?

**Principle.** Cumulative forecast error divided by mean absolute error. It flags persistent bias when it drifts beyond about ±4.

**In ShelfSense.** Not built. It would have caught AutoETS's 4% under-forecast on synthetic data within a few weeks.

### Q88. How would you catch data problems before scoring?

**Principle.** Check volume, freshness, and ranges before the model runs.

**In ShelfSense.** The build already fails on duplicates, missing calendar days, and unknown events. I'd add a row-count check per day against the trailing mean and a check that the decision date is complete.

### Q89. When should you retrain?

**Principle.** On a schedule, plus when monitored error degrades past a threshold.

**In ShelfSense.** AutoETS refits every week by design. LightGBM retrains only when someone runs training. I'd retrain monthly and on a sustained WAPE rise.

### Q90. How would you monitor the business outcome?

**Principle.** Measure what the decision was for: availability and stock.

**In ShelfSense.** The share of series where actual demand fit under the order-up-to level, and stock-outs once inventory data exists. That's the measure that exposed F3.

### Q91. What are your three most important findings?

**Principle.** Lead with impact on the decision.

**In ShelfSense.** The order never uses the champion (F1). The registered versions aren't models (F2). The safety stock covered 85.5% of weeks against 95% (F3).

### Q92. What does the repository already admit?

**Principle.** Credit honest documentation. It's rarer than good code.

**In ShelfSense.** The [ML card](docs/ml-card.md) says the weekly path refits AutoETS, LightGBM would need future feature rows, sigma is demand spread with √L scaling, and there's no full-M5 WAPE. My review adds measurements to those statements.

### Q93. What breaks at full M5 scale?

**Principle.** Size it before running it.

**In ShelfSense.** Memory: about 1.9 KB per row in training, roughly 100 GB extrapolated. Time: the reorder step scans all history per series, about 58 hours extrapolated. Both are extrapolations from 400 and 800 series (F4).

### Q94. What would you do in your first week on this codebase?

**Principle.** Make CI green, then fix what affects decisions.

**In ShelfSense.** Install the project in CI (F9), log a real model with a signature (F2), and wire the order to the champion (F1).

### Q95. What's the best-designed part?

**Principle.** Name something specific and say why.

**In ShelfSense.** The leakage controls: calendar-day lags, null windows instead of partial ones, and tests that inject future sales.

### Q96. What would you remove?

**Principle.** Code that looks like a control but controls nothing is worse than no code.

**In ShelfSense.** Either connect the lakehouse gate to the models that exist or move it to a design document. As it stands it governs series nobody reads.

### Q97. How would you explain WAPE to a store manager?

**Principle.** In units and money, not formulas.

**In ShelfSense.** "Last week, for every 100 units you sold, the forecast was off by about 38 in total, counting overs and unders. Lower is better."

### Q98. How do you present the results honestly?

**Principle.** Separate built, run, and planned. Give sources for numbers.

**In ShelfSense.** "The rules are built and tested. The pipeline runs end to end on synthetic data. No Walmart score yet. Databricks is a schema."

### Q99. What did building it teach you?

**Principle.** A good answer names a mistake and what changed.

**In ShelfSense.** Measuring the decision, not just the forecast. The forecast metrics looked healthy while the order missed its service level by ten points.

### Q100. With a month, what would ShelfSense look like?

**Principle.** A credible plan in priority order.

**In ShelfSense.** Weeks 1–2: CI, real models in the registry, champion wired to the order, forecast-error safety stock over R + L. Week 3: weekly 7-day backtest on full M5 on Spark. Week 4: Tweedie objective, identity features, a TSB model, per-segment champions, and monitoring history with alerts.

## 2. Time Series (Q101–Q150)

Fundamentals (Q101–Q110), seasonality and the calendar (Q111–Q118), exponential smoothing (Q119–Q130), other model families (Q131–Q138), evaluation (Q139–Q145), judgement (Q146–Q150).

### Q101. What makes time-series data different from i.i.d. data?

**Principle.** Observations are ordered and dependent. Shuffling destroys the structure you're modelling, and the future can't be used to explain the past.

**In ShelfSense.** Every split is by date. Rows are sorted by series and date before any window is computed.

### Q102. What's stationarity, and does it matter here?

**Principle.** A stationary series has a stable mean, variance, and autocorrelation over time. ARIMA needs it, usually after differencing. ETS and tree models handle level shifts in their own ways.

**In ShelfSense.** Neither model needs stationarity. ETS tracks a moving level and trend. LightGBM uses lags and rolling means, which carry the current level.

### Q103. What are the components of a time series?

**Principle.** Level, trend, seasonality, and noise, plus effects of external drivers such as price and holidays.

**In ShelfSense.** AutoETS models level, optional trend, and weekly season. LightGBM gets price, SNAP, and events as features. Neither models annual seasonality explicitly.

### Q104. How does autocorrelation show up in retail sales?

**Principle.** Today's sales resemble yesterday's and last week's same weekday. That's why lags are the strongest features.

**In ShelfSense.** The embargo forces the nearest lag to be 28 days old. Lags of 28, 35, and 56 are all multiples of 7, so they keep the weekday.

### Q105. Direct or recursive multi-step forecasting?

**Principle.** Recursive feeds each prediction back as an input, so errors compound. Direct predicts each horizon from information at the origin, with one model per horizon or a fixed gap.

**In ShelfSense.** LightGBM is direct with a fixed 28-day gap. AutoETS is a state-space model, so its multi-step forecasts come from the fitted state.

### Q106. What are a forecast origin and a horizon?

**Principle.** The origin is the last moment whose data you may use. The horizon is how far past it you forecast.

**In ShelfSense.** In the weekly batch, the origin is the decision date `D` and the horizon is 7 days. In the backtest, the origin is the day before each fold and the horizon is 28 days.

### Q107. Point forecast or probabilistic forecast?

**Principle.** A point forecast gives one number, usually the mean or median. A probabilistic forecast gives a distribution or quantiles. Inventory decisions need the latter.

**In ShelfSense.** Point forecasts only. Safety stock is bolted on with a normal approximation. A 95th-percentile forecast would replace it more honestly.

### Q108. What's a cold start?

**Principle.** A series with little or no history. Options: zero, a category average known at the origin, or a similar item's profile.

**In ShelfSense.** On the lakehouse, the design says a product with no sales before the origin gets zero. On M5, series start at their first sale, and features are null for the first 28 to 56 days.

### Q109. How do you classify intermittent demand formally?

**Principle.** Syntetos and Boylan use the average demand interval (ADI) and the squared coefficient of variation of demand sizes (CV²), with cut-offs of 1.32 and 0.49, to separate smooth, erratic, intermittent, and lumpy demand.

**In ShelfSense.** It uses mean daily units instead: slow below 1, medium 1 to 5, fast above. That separates volume, not intermittency. ADI and CV² would pick the right model per series.

### Q110. How does launch trimming relate to cold start?

**Principle.** Removing pre-launch days avoids training on zeros that mean "not stocked", not "no demand".

**In ShelfSense.** `trim_before_launch` drops days before the first positive sale. Good for training. But it uses the whole file to find that day, so an item that hasn't sold yet never appears in a test window (F13).

### Q111. What seasonalities exist in daily retail sales?

**Principle.** Weekly (weekends), monthly (paydays, benefit cycles), annual (holidays, seasons), plus moving holidays.

**In ShelfSense.** Weekly through lags and `day_of_week`, benefit cycles through SNAP, holidays through `event_flags`. Annual isn't captured.

### Q112. How does ShelfSense capture weekly seasonality?

**Principle.** Seasonal terms in a local model, weekday features in a global one.

**In ShelfSense.** AutoETS uses a season length of 7 when there are at least 14 days. LightGBM gets `day_of_week` and lags that are multiples of 7.

### Q113. How would you capture annual seasonality?

**Principle.** Year-over-year lags, Fourier terms, or day-of-year features.

**In ShelfSense.** I'd add `lag_364` (52 weeks, same weekday) and a mean around it. It's older than any horizon, so the embargo doesn't constrain it.

### Q114. How are holidays and events handled?

**Principle.** Encode them as features known in advance, ideally with lead and lag days.

**In ShelfSense.** `event_flags` is a bit mask of M5's four event types across both event columns. An unknown type fails the build. Days before and after events aren't encoded.

### Q115. What's SNAP, and why is it a feature?

**Principle.** SNAP is the US food assistance programme. Benefit days lift food sales, and M5 flags them per state.

**In ShelfSense.** `snap` picks the flag for the series' state from `snap_CA`, `snap_TX`, or `snap_WI`. It's known in advance.

### Q116. How does M5 encode the weekday?

**Principle.** Read the source's conventions, not your assumptions.

**In ShelfSense.** M5's `wday` runs 1 for Saturday to 7 for Friday, because Walmart weeks start on Saturday. `day_of_week` copies it. Trees don't care about the order, but a linear model would.

### Q117. Why Monday-start weeks for monitoring?

**Principle.** A reporting week should match the business calendar.

**In ShelfSense.** `_week_start` uses ISO Monday. That conflicts with Walmart's Saturday weeks and with a Friday decision date, and it's the reason the drift signal splits one forecast into two "weeks" (F8).

### Q118. What's `wm_yr_wk`, and how is it used?

**Principle.** A Walmart fiscal week id that keys the weekly price table.

**In ShelfSense.** The calendar supplies `wm_yr_wk` for each day, and the price join uses store, item, and that week. A missing week leaves `sell_price` null.

### Q119. What's simple exponential smoothing?

**Principle.** The forecast is a weighted average of past values with weights decaying geometrically. The level updates as `level = α × actual + (1 − α) × previous level`.

**In ShelfSense.** That's the ANN case in `_fit_nonseasonal`, with α from {0.2, 0.4, 0.6, 0.8}.

### Q120. What does α control?

**Principle.** How fast the level reacts. High α follows recent values. Low α smooths noise.

**In ShelfSense.** It's picked from a grid by AIC rather than optimised. A noisy slow mover would probably want α below 0.2, which the grid doesn't offer.

### Q121. What does a trend term add?

**Principle.** Holt's method adds a slope updated with its own smoothing parameter β, so forecasts extrapolate a trend.

**In ShelfSense.** AAN and AAA use β from {0.1, 0.3}. The trend isn't damped, so a 28-day forecast can drift too far.

### Q122. What does a seasonal term add?

**Principle.** Holt-Winters adds one seasonal index per period, updated with γ.

**In ShelfSense.** ANA and AAA keep seven additive indices, updated with γ from {0.1, 0.3}, initialised from the first week's deviations from its mean.

### Q123. What's the ETS taxonomy?

**Principle.** Error (additive or multiplicative), trend (none, additive, damped), season (none, additive, multiplicative). Each combination is a state-space model with a likelihood.

**In ShelfSense.** Four of them: ANN, AAN, ANA, AAA. Additive error only, no damping.

### Q124. What's a damped trend, and why might it help?

**Principle.** It shrinks the trend toward zero over the horizon. Damped trends are often more accurate at long horizons than straight-line extrapolation.

**In ShelfSense.** Not offered. For 28-day forecasts on demand that rises and falls, I'd add it, or switch to StatsForecast, which includes it.

### Q125. How is AIC used for model selection?

**Principle.** AIC = −2 log-likelihood + 2k. It rewards fit and penalises parameters. Lower is better.

**In ShelfSense.** `_aic` uses `n × log(SSE/n) + 2k`, the Gaussian form. The lowest AIC wins, ties going to the simpler model, then the lower α.

### Q126. Why AICc for short series?

**Principle.** AICc adds a small-sample correction. Plain AIC favours over-parameterised models when n is small relative to k.

**In ShelfSense.** It uses AIC. AAA counts 12 parameters, so for series with a few weeks of history, AICc would be safer.

### Q127. How are the ETS states initialised?

**Principle.** Either estimate initial states with the smoothing parameters, or use a heuristic such as the first season's mean.

**In ShelfSense.** Heuristic. The seasonal fit starts from the first week's mean and deviations, and the trend from the change between the first two weeks' means, spread over seven days.

### Q128. How many parameters does AAA count?

**Principle.** Smoothing parameters plus initial states.

**In ShelfSense.** 2 (α, level) + 2 (β, trend) + 1 + 7 (γ and seven indices) = 12. Counting a grid-picked value as a fitted parameter is a reasonable convention.

### Q129. What happens with too little history for a season?

**Principle.** Fall back to a non-seasonal model rather than fit a season on one cycle.

**In ShelfSense.** With fewer than 14 days, only ANN and AAN are tried. With no history the forecast is zero. With one observation it repeats that value.

### Q130. Why might AutoETS under-forecast?

**Principle.** A level that reacts slowly on a growing series, a trend that's under-estimated, or a poorly initialised season can all bias forecasts low. Clipping at zero pushes the other way.

**In ShelfSense.** On synthetic data AutoETS bias was −0.15 units per row, about 4% under, against −0.03 for LightGBM. I haven't isolated the cause. The synthetic generator's positive trends are a likely contributor.

### Q131. How does ARIMA differ from ETS?

**Principle.** ARIMA models autocorrelations of a differenced series. ETS models unobserved components. Linear ETS models have ARIMA equivalents, but not all ARIMA models are ETS.

**In ShelfSense.** Not used. For tens of thousands of short, zero-heavy series, ETS is cheaper and as good.

### Q132. What's Croston's method?

**Principle.** For intermittent demand, smooth the non-zero demand sizes and the intervals between them separately. The forecast is size ÷ interval.

**In ShelfSense.** Not built. It's the natural local model for the slow movers, where every model's WAPE exceeded 1.

### Q133. What's TSB, and why prefer it sometimes?

**Principle.** Teunter–Syntetos–Babai smooths the probability of demand each period instead of the interval, so it can decay toward zero for an item that's dying.

**In ShelfSense.** Not built. M5 has items that stop selling, which Croston keeps forecasting. TSB would be my first choice.

### Q134. What's the SBA correction?

**Principle.** Syntetos–Boylan approximation multiplies Croston's forecast by (1 − α/2) to remove its known upward bias.

**In ShelfSense.** Not built. Worth knowing if you propose Croston.

### Q135. When would you use Prophet?

**Principle.** For a handful of business series with strong holidays and changepoints, where analysts want to tune components. It's rarely the most accurate at scale.

**In ShelfSense.** Not a fit for 30,490 sparse daily series.

### Q136. What's hierarchical forecasting?

**Principle.** Forecasting at several aggregation levels and making them add up: bottom-up, top-down, or optimal reconciliation.

**In ShelfSense.** Not done. M5 has item, department, category, store, and state levels. Orders are per item and store, so bottom-up is fine for replenishment, but a department plan would need reconciliation.

### Q137. What's MinT reconciliation?

**Principle.** Minimum-trace reconciliation adjusts base forecasts at every level using the error covariance so they're coherent and, under assumptions, more accurate.

**In ShelfSense.** Not used. The repository's strategy leaves reconciliation as a later decision.

### Q138. What's a global model in forecasting research?

**Principle.** One model trained across many series, learning shared patterns. M4 and M5 results made global models mainstream.

**In ShelfSense.** `lightgbm_global` is one. It's trained on all series' rows in each fold.

### Q139. What's time-series cross-validation?

**Principle.** Several origins, each training on the past and testing on the next window. Also called rolling-origin or walk-forward evaluation.

**In ShelfSense.** Three origins with 28-day test windows on M5. The contract specifies weekly origins, which never run.

### Q140. Why must the test window come after the training window?

**Principle.** Otherwise the model learns from the future it's tested on.

**In ShelfSense.** `_guard_fold` raises if any training row is inside or after the fold.

### Q141. When do you need a gap between training and test?

**Principle.** When features or labels span several days, so adjacent rows share information. The gap stops that overlap leaking.

**In ShelfSense.** The 28-day embargo plays that role for features. Labels are single days, so no extra gap is needed.

### Q142. What's a scaled error?

**Principle.** MASE and RMSSE divide error by a naive method's in-sample error, so scores compare across series of different volumes.

**In ShelfSense.** Not used. WAPE is volume-weighted, which is right for the business but hides slow movers. RMSSE by segment would complement it.

### Q143. How do you evaluate a prediction interval?

**Principle.** Coverage (how often actuals fall inside), width, and pinball loss for quantiles.

**In ShelfSense.** I evaluated the order-up-to level as a one-sided 95% interval: it covered 85.5% of weeks. That's a coverage test, and the repository has none.

### Q144. How do you evaluate a forecast at the 7-day level?

**Principle.** Sum forecasts and actuals over the period and compute error on the sums. Daily errors partly cancel.

**In ShelfSense.** Not done in the backtest. The order depends on the 7-day sum, so that's the error that matters.

### Q145. Accuracy or value?

**Principle.** Accuracy measures the forecast. Value measures the decision: stock-outs, waste, cost.

**In ShelfSense.** Forecast metrics looked healthy, but the order's coverage missed by ten points. Value is what the store feels.

### Q146. When is a naive forecast good enough?

**Principle.** When the series is stable, or the decision is insensitive to forecast error, or the cost of a model exceeds its gain.

**In ShelfSense.** The moving average came within 2.4 WAPE points of LightGBM on synthetic data. For slow movers it beat it.

### Q147. How do structural breaks affect ETS and LightGBM?

**Principle.** ETS adapts at a speed set by α. A global tree model adapts only through its features, and here those features are 28 days old.

**In ShelfSense.** A sudden step change shows up in AutoETS within days. LightGBM can't see it for four weeks.

### Q148. How would you handle a shock like a pandemic or a store closure?

**Principle.** Flag the period, exclude or down-weight it in training, and use fast-adapting models while it lasts.

**In ShelfSense.** No mechanism exists. A per-store event flag and a manual override on the order would be the minimum.

### Q149. What's the biggest time-series mistake in ShelfSense?

**Principle.** Choose the one that affects decisions most.

**In ShelfSense.** Evaluating at a 28-day horizon and deciding at a 7-day one. Everything downstream, including the champion, rests on a test of a different task.

### Q150. Which time-series technique would you add first?

**Principle.** The one that fixes the largest error.

**In ShelfSense.** Quantile forecasts of 7- and 14-day totals. They fix the safety stock (F3) and give slow movers a meaningful forecast.

## 3. Databricks ML (Q151–Q200)

The bundle and platform (Q151–Q160), Unity Catalog for ML (Q161–Q168), feature engineering in Unity Catalog (Q169–Q176), distributed forecasting (Q177–Q186), jobs and operations (Q187–Q194), judgement (Q195–Q200).

### Q151. What does the Databricks bundle deploy?

**Principle.** Know exactly what your deployment creates, and say it plainly.

**In ShelfSense.** One Unity Catalog schema, `${catalog}.shelfsense`, with `catalog` defaulting to `main`. No table, job, model, or compute. `resources/shelfsense.schema.yml` is the only resource file.

### Q152. What kind of bundle is it?

**Principle.** Bundles describe Databricks resources as YAML in the repository and deploy them with the Databricks CLI, per target environment.

**In ShelfSense.** `databricks.yml` calls it a Declarative Automation Bundle, and the resume bullets call it a Databricks Asset Bundle. It has `dev` and `prod` targets and includes `resources/*.yml`.

### Q153. What does `engine: direct` mean?

**Principle.** The direct engine deploys bundle resources through Databricks APIs instead of the Terraform-based engine.

**In ShelfSense.** Set in `databricks.yml`. It matches RetailPulse, which shares the workspace.

### Q154. What do `development` and `production` modes change?

**Principle.** Development mode isolates a developer's deployment, for example by prefixing resource names with the user. Production mode is for shared, controlled deployments.

**In ShelfSense.** `dev` is development, but `presets.skip_name_prefix_for_schema: true` turns the prefix off for the schema, so both targets create the same `shelfsense` schema (F16). `prod` sets an explicit `root_path`.

### Q155. Why share the RetailPulse workspace and catalog?

**Principle.** A consumer should sit next to the data it reads, so grants and lineage stay in one metastore.

**In ShelfSense.** The bundle uses the same host, the `DEFAULT` CLI profile, and the same catalog. It never manages `gold`, `silver`, or `governance`.

### Q156. What's the risk of `dev` and `prod` sharing a schema?

**Principle.** A development action can destroy production data.

**In ShelfSense.** `bundle destroy` on either target drops `shelfsense`. The repository warns about it. Harmless while the schema is empty, so fix it before the first table.

### Q157. How would you add the weekly job to the bundle?

**Principle.** Define the job as a resource with tasks, compute, parameters, a schedule, and notifications.

**In ShelfSense.** A `resources/shelfsense_weekly.job.yml` with tasks for long sales, scoring, reorder, and monitoring, a `decision_date` parameter, a weekly schedule after the sales refresh, and failure notifications.

### Q158. How should CI authenticate to Databricks?

**Principle.** Short-lived, non-personal credentials: workload identity federation or a service principal.

**In ShelfSense.** A personal access token in `DATABRICKS_TOKEN`, with `databricks/setup-cli@main` unpinned and no approval before `prod` (F9).

### Q159. What does Free Edition constrain?

**Principle.** Design inside the platform's documented limits.

**In ShelfSense.** The [architecture](docs/architecture.md) lists serverless compute only, one active pipeline per pipeline type, and no custom storage location. ShelfSense adds no pipeline, so it fits.

### Q160. Where would you train at M5 scale on Databricks?

**Principle.** Size the job first: the feature matrix, not the raw data, decides the node.

**In ShelfSense.** 59.2 million rows × 11 float32 features is about 2.6 GB, so LightGBM fits on one large node. I'd check what memory serverless compute offers before planning that fit, and spread the per-series AutoETS across the cluster.

### Q161. How does Unity Catalog govern models?

**Principle.** Models are securable objects under `catalog.schema.model`, with privileges, aliases, and lineage alongside tables.

**In ShelfSense.** Registered names are `retail.ml.lightgbm_global` and `retail.ml.autoets_local`. They'd go to Unity Catalog with `MLFLOW_REGISTRY_URI=databricks-uc`. That's never been run.

### Q162. What does Unity Catalog require of a new model version?

**Principle.** Databricks documents that new model versions in Unity Catalog must have a model signature.

**In ShelfSense.** No signature exists, because no model is logged. The version source is `registry.json`. Registration to Unity Catalog would be refused (F2).

### Q163. Why aliases rather than stages?

**Principle.** Stages aren't supported for models in Unity Catalog. Aliases like `@champion` point at a specific version and can move.

**In ShelfSense.** It already uses aliases: `champion` and `candidate`. That part is correct for Unity Catalog.

### Q164. What privileges does registering need?

**Principle.** `CREATE MODEL` on the schema, plus `USE SCHEMA` and `USE CATALOG`.

**In ShelfSense.** No grants are defined. The training identity would need them on whichever schema holds the models.

### Q165. What's the default registry in MLflow 3?

**Principle.** Databricks documents that the default registry URI in MLflow 3 is `databricks-uc`.

**In ShelfSense.** The code sets the registry URI explicitly from `MLFLOW_REGISTRY_URI`, falling back to the local SQLite store.

### Q166. Where would ShelfSense's tables and models live?

**Principle.** One namespace per project, configurable per environment.

**In ShelfSense.** The names say `retail.ml`, but the bundle creates `${catalog}.shelfsense` and nothing creates `retail.ml` (F17). I'd use `${catalog}.shelfsense` for everything.

### Q167. Who would get access to forecast tables?

**Principle.** Grant on aggregates by role, and never to everyone by default.

**In ShelfSense.** The [governance doc](docs/model-governance.md) plans `SELECT` for the three RetailPulse roles and excludes `account users`. Forecasts carry no person id or ZIP.

### Q168. What does lineage give you?

**Principle.** Which data trained which model, and which tables a model's outputs feed. It's how you answer an audit.

**In ShelfSense.** Today the only lineage is a JSON file and a run id. On Databricks, Delta tables, Unity Catalog models, and feature lookups would record it.

### Q169. What's a feature table in Unity Catalog?

**Principle.** On Databricks Runtime 13.3 LTS and above, any Unity Catalog Delta table with a primary key can serve as a feature table.

**In ShelfSense.** `retail.ml.sales_features` is a CSV with a key enforced in Python. It isn't one (F12).

### Q170. What's a time-series feature table?

**Principle.** A table whose primary key includes a timestamp column marked `TIMESERIES`, for example `PRIMARY KEY (user_id, event_timestamp TIMESERIES)`. The timestamp can be a date.

**In ShelfSense.** The natural key is `(item_id, store_id, date TIMESERIES)`.

### Q171. How does a point-in-time lookup work?

**Principle.** With `timestamp_lookup_key`, each training row gets the latest feature values at or before its timestamp, or null if none exist.

**In ShelfSense.** Looking up at `T − h` against a table of "as of" statistics would apply the embargo at lookup time, for any horizon.

### Q172. What's `lookback_window` for?

**Principle.** It limits how old a looked-up value may be, so a stale value isn't silently used.

**In ShelfSense.** It would stop a series with a long gap from borrowing months-old statistics.

### Q173. Can a time-series feature table be partitioned?

**Principle.** No. The documentation says it can't have partition columns and recommends liquid clustering.

**In ShelfSense.** I'd cluster by store, item, and date.

### Q174. Are Unity Catalog primary keys enforced?

**Principle.** No. Primary and foreign key constraints are informational.

**In ShelfSense.** `write_feature_table` checks duplicates and removes the partial file. That check must stay when the table moves to Delta.

### Q175. What would break if today's feature table became a UC feature table?

**Principle.** Labels don't belong in feature tables, and serving needs rows for future dates.

**In ShelfSense.** The table holds `sales`, the label, so a lookup without explicit feature names would leak it. And there are no rows for `D + 1` to `D + 7` (F14).

### Q176. What's gained by training through feature lookups?

**Principle.** The model is logged with its feature specification, so batch scoring fetches the same features automatically and lineage is recorded.

**In ShelfSense.** It would remove the risk of the weekly batch computing features differently from training, which matters once LightGBM scores orders.

### Q177. What's a pandas UDF?

**Principle.** A Python function Spark runs on Arrow batches as pandas objects, much faster than row-at-a-time UDFs.

**In ShelfSense.** None exist. Every step runs in plain Python on one machine.

### Q178. What does `groupBy().applyInPandas()` do?

**Principle.** It passes each group to a Python function as a pandas DataFrame and combines the returned DataFrames, which must match a declared schema.

**In ShelfSense.** Group by `item_id` and `store_id`, and call `autoets_forecast` inside. `ets.py` needs no change.

### Q179. What are its memory risks?

**Principle.** All of a group's data is loaded into memory before the function runs, which can cause out-of-memory errors when groups are skewed. `maxRecordsPerBatch` isn't applied to groups.

**In ShelfSense.** One series is at most 1,941 rows, so per-series groups are safe. Grouping by store would put about 5.9 million rows in one group.

### Q180. What schema does `applyInPandas` need?

**Principle.** An output schema as a `StructType` or a DDL string, matching the returned columns.

**In ShelfSense.** For example `item_id string, store_id string, date date, forecast double, spec string`.

### Q181. How would you run AutoETS per series on Spark?

**Principle.** Either wrap your own function in `applyInPandas`, or use a library built for distributed forecasting.

**In ShelfSense.** `applyInPandas` over `ets.py` is the smallest change. StatsForecast is the better model.

### Q182. How does StatsForecast run on Spark?

**Principle.** StatsForecast works on Spark, Dask, and Ray through Fugue. Passing a Spark DataFrame to `forecast` distributes the work across series.

**In ShelfSense.** Rename columns to `unique_id`, `ds`, `y`, call `StatsForecast(models=[AutoETS(season_length=7)], freq="D").forecast(df=sdf, h=7)`.

### Q183. What must be installed for that?

**Principle.** The library must be on every worker, not just the driver.

**In ShelfSense.** On a job cluster, a library dependency. On serverless, the environment's dependency list.

### Q184. How would you train LightGBM at M5 scale?

**Principle.** Use NumPy or pandas on one large node if the matrix fits. Train per store or department with `applyInPandas` if it doesn't. Distributed LightGBM libraries exist for larger data.

**In ShelfSense.** About 2.6 GB of float32 features fits on one node. The current Python lists of `Decimal` objects are what make it 100 GB.

### Q185. Why isn't the current pipeline distributed?

**Principle.** Many projects start on a laptop. The question is whether the design can move.

**In ShelfSense.** It's pure Python with per-row dictionaries, and the reorder step is quadratic. Features and AutoETS are per series, so they port well to `applyInPandas`. The reorder step needs a rewrite (F4).

### Q186. How would you handle skew?

**Principle.** Choose the grouping so the largest group fits comfortably in memory.

**In ShelfSense.** Group by series. M5 series all have the same maximum length, so per-series groups have no skew.

### Q187. How would you schedule the weekly batch?

**Principle.** A job triggered after the upstream refresh, with retries, notifications, and a parameter for the decision date.

**In ShelfSense.** A Lakeflow Job: long sales, then forecasting, reorder, and monitoring tasks, run after the sales refresh. None is defined today.

### Q188. Batch scoring or a serving endpoint?

**Principle.** Match the decision cadence. Weekly decisions don't need real-time serving.

**In ShelfSense.** Batch. A serving endpoint would add cost and nothing else.

### Q189. How should the job load the model?

**Principle.** By alias, so promotion doesn't need a code change, with the resolved version recorded.

**In ShelfSense.** `mlflow.pyfunc.load_model("models:/<catalog>.shelfsense.lightgbm_global@champion")`, after F2 and F1 are fixed.

### Q190. What's an MLflow 3 deployment job?

**Principle.** A Lakeflow Job linked to a registered model that runs evaluation, approval, and deployment steps when a new version appears.

**In ShelfSense.** A good home for `champion_blockers`: the gate becomes a job task, and the approver becomes a recorded approval.

### Q191. How would you monitor on Databricks?

**Principle.** Write metrics to a history table, alert on thresholds, and notify on job failure.

**In ShelfSense.** A Delta table of weekly forecast error by decision date and model version, a Databricks SQL alert on WAPE and bias, and job notifications.

### Q192. How do you make a weekly run reproducible?

**Principle.** Record the code version, data version, and model version on every output.

**In ShelfSense.** Git SHA as a run tag, the Delta version of `sales_long`, and the model version on each forecast row. None is recorded today.

### Q193. Where would the M5 files live?

**Principle.** Raw files go in a Unity Catalog volume, governed like tables.

**In ShelfSense.** A managed volume in `${catalog}.shelfsense`, read once into a Delta `sales_long` table.

### Q194. How would you test the Databricks pieces?

**Principle.** Unit tests in CI, `bundle validate` on pull requests, and integration tests against a dev target.

**In ShelfSense.** Two tests check the bundle YAML. `tests/integration` is a README saying integration tests start when a forecast table exists.

### Q195. What's actually on Databricks today?

**Principle.** Be exact.

**In ShelfSense.** A bundle that would create an empty schema. No deployment is recorded, and nothing has run.

### Q196. What would you build on Databricks first?

**Principle.** The thinnest path that proves the platform works end to end.

**In ShelfSense.** M5 in a volume, `sales_long` in Delta, per-series AutoETS with `applyInPandas`, a logged LightGBM with a signature in Unity Catalog, and one weekly job writing the four decision tables.

### Q197. Which Databricks facts did you check?

**Principle.** Verify product behaviour against documentation before relying on it.

**In ShelfSense.** Unity Catalog's signature requirement, aliases instead of stages, `CREATE MODEL` privileges, the MLflow 3 default registry, time-series feature tables and point-in-time lookups, `applyInPandas` memory behaviour, and StatsForecast on Spark.

### Q198. What would it cost to run?

**Principle.** Estimate by workload: weekly scoring is small, retraining is periodic, storage is negligible.

**In ShelfSense.** No measurement exists. The weekly AutoETS refit over 30,490 series is the main recurring cost. I'd measure one run before estimating.

### Q199. What does Free Edition mean for this project?

**Principle.** A free tier is right for a portfolio and wrong for a production schedule with commitments.

**In ShelfSense.** Its documented limits fit a schema and one weekly job. A real retailer would use a paid workspace with service principals and separate environments.

### Q200. How would you describe the Databricks work honestly?

**Principle.** What's defined, what's run, what's next.

**In ShelfSense.** "It's packaged as a bundle that creates a schema next to RetailPulse. The forecasting runs locally in Python. The Databricks plan is Spark with per-series `applyInPandas` or StatsForecast, Unity Catalog models with signatures, and a weekly job."

## 4. Feature Engineering (Q201–Q250)

The long sales fact (Q201–Q208), lags and windows (Q209–Q220), calendar, price, and external drivers (Q221–Q228), leakage-safe design (Q229–Q236), storage and feature tables (Q237–Q243), improvements and judgement (Q244–Q250).

### Q201. Why convert M5's wide file to a long table?

**Principle.** Long format (one row per entity and time) is what joins, windows, and models expect. Wide format with a column per day doesn't scale or join.

**In ShelfSense.** `melt_sales` turns `d_1` to `d_1941` into rows with `d` and `sales`, keyed by item and store.

### Q202. How does it make sure day columns are in order?

**Principle.** Sort by the number, not the string, and fail on gaps.

**In ShelfSense.** `day_columns` orders by the integer after `d_`, so `d_10` follows `d_9`. A gap, a duplicate, or a first column other than `d_1` fails the build.

### Q203. How are calendar and prices joined?

**Principle.** Join on the source's real keys and fail on duplicate keys.

**In ShelfSense.** Calendar on `d` adds `date` and `wm_yr_wk`. Prices on store, item, and week add `sell_price`. A repeated key fails. A missing price week keeps the row with a null price.

### Q204. Why keep rows with a missing price?

**Principle.** Dropping rows changes the label. A null feature is better than a missing day.

**In ShelfSense.** Sales still happened. Price coverage is reported as priced rows ÷ rows, and LightGBM receives `NaN`.

### Q205. What's launch trimming?

**Principle.** Days before an item was stocked aren't zero demand. Training on them biases a model toward zero.

**In ShelfSense.** Each series starts at its first positive sale. Later zeros stay. Series that never sell are dropped. The catch is that the first sale is found over the whole file (F13).

### Q206. How is the grain enforced?

**Principle.** Assert uniqueness of the key at write time, and fail loudly.

**In ShelfSense.** `(item_id, store_id, date)` must be unique. A duplicate removes the partial file and exits with an error.

### Q207. What does the build print?

**Principle.** Every data step should report counts a person can sanity-check.

**In ShelfSense.** Rows, series, priced rows, price coverage, and duplicate count. On the synthetic panel: 157,773 rows and 400 series.

### Q208. Does the long build fit in memory at M5 scale?

**Principle.** Stream where you can.

**In ShelfSense.** `iter_sales_long` streams one series at a time, but the writer keeps every key in a set for the duplicate check and every date in a list, so memory still grows with rows. It peaked at 51 MB on 400 series. The feature step is the one that holds everything.

### Q209. Which lag features exist?

**Principle.** Lags at the horizon and at seasonal multiples beyond it.

**In ShelfSense.** `lag_28`, `lag_35`, and `lag_56`: four, five, and eight weeks back, all on the same weekday as the target.

### Q210. Which rolling features exist?

**Principle.** Rolling means smooth noise. Rolling standard deviations describe volatility.

**In ShelfSense.** `mean_7_lag28`, `mean_28_lag28`, and `std_28_lag28`, all ending on the cutoff.

### Q211. Why sample standard deviation?

**Principle.** Dividing by `n − 1` gives an unbiased variance estimate from a sample.

**In ShelfSense.** `_window_mean_std` divides by `length − 1` and clamps a tiny negative variance from rounding to zero.

### Q212. How are windows computed efficiently?

**Principle.** Prefix sums make any window's sum and sum of squares a subtraction.

**In ShelfSense.** `_prefix` builds running counts, totals, and squares once per series. Each window is constant time.

### Q213. Why count observations inside the window?

**Principle.** To tell a full window from a partial one.

**In ShelfSense.** The count prefix shows how many days were observed. Anything less than the window length returns null.

### Q214. What's `price_vs_4wk`?

**Principle.** Relative price captures promotions better than absolute price.

**In ShelfSense.** Price on the target day ÷ mean price over the 28 days ending on the cutoff, minus 1. A 20% discount shows as −0.2.

### Q215. Why lag the reference price as well?

**Principle.** The reference must obey the same cutoff as other history.

**In ShelfSense.** The 28 reference prices end on `T − 28`. Only the posted price on `T` is current.

### Q216. What happens to features in a series' first weeks?

**Principle.** Expect nulls and decide how models handle them.

**In ShelfSense.** `lag_28` is null for the first 28 days after launch, and `lag_56` and `mean_28_lag28` for longer. LightGBM handles `NaN`. Baselines skip those rows, which makes the comparison uneven (F6).

### Q217. Why lags at multiples of 7?

**Principle.** Weekly seasonality is strong in retail. Same-weekday lags carry it.

**In ShelfSense.** 28, 35, and 56 are all multiples of 7, so each lag is the same weekday as the target.

### Q218. What about exponentially weighted means?

**Principle.** They weight recent days more without a hard window edge.

**In ShelfSense.** Not built. An EWMA ending on the cutoff would be a cheap addition.

### Q219. What about recency features such as days since the last sale?

**Principle.** For intermittent demand, time since the last sale and the length of zero runs are strong predictors.

**In ShelfSense.** Not built. They'd help slow movers, where WAPE is above 1.

### Q220. Why 4 decimal places everywhere?

**Principle.** Consistent precision keeps files reproducible.

**In ShelfSense.** Means, standard deviations, and price ratios are `Decimal`, rounded half-up to 0.0001. The cost is memory and speed.

### Q221. How is the day of week encoded?

**Principle.** As a categorical or integer the model can split on.

**In ShelfSense.** M5's `wday`, 1 for Saturday to 7 for Friday. Trees split on it fine.

### Q222. How are events encoded?

**Principle.** Compactly, without losing overlapping events.

**In ShelfSense.** A bit mask: Cultural 1, National 2, Religious 4, Sporting 8, combining both event columns. Two events on one day set two bits.

### Q223. Why fail on an unknown event type?

**Principle.** A new category should be a decision, not a silent zero.

**In ShelfSense.** `_event_flags` raises "unknown event type". `test_unknown_event_type_is_rejected` locks it.

### Q224. Why is the bit mask a questionable encoding for trees?

**Principle.** A tree splits on numeric thresholds. Combined bits make thresholds mix unrelated categories.

**In ShelfSense.** A split at `event_flags > 3` groups Religious and Sporting together. Four binary columns would be cleaner.

### Q225. How is SNAP chosen per series?

**Principle.** Use the flag for the entity's own region.

**In ShelfSense.** `snap_<state_id>` from the calendar. An unknown state fails the build.

### Q226. Is the posted price a safe feature?

**Principle.** Only if it's known when the forecast is made.

**In ShelfSense.** M5 supplied future prices, so the code mirrors the competition. In a store, a promotion four weeks out may not be decided (F19).

### Q227. What external drivers are missing?

**Principle.** Weather, local events, competitor prices, and stock-outs all move demand.

**In ShelfSense.** None. M5 doesn't include them. Stock-outs matter most: a zero caused by an empty shelf isn't zero demand.

### Q228. How would you detect censored demand from stock-outs?

**Principle.** Zero sales on a normally busy item, or runs of zeros ending when stock arrives, suggest censoring. Without inventory data, flag and exclude suspicious runs.

**In ShelfSense.** Not handled. The demand sigma would also be inflated by stock-out zeros.

### Q229. How do you prove a feature is leak-free?

**Principle.** List the dates each feature reads and assert none is after the cutoff. Then test by perturbing the future.

**In ShelfSense.** `sales_feature_sources(T)` lists the dates each sales feature reads, and `embargo_violations` must be empty. A second test changes recent sales and checks features don't move.

### Q230. What's the difference between feature time and target time?

**Principle.** A feature row is built for a target date. Its inputs must be known before the forecast origin, which can be much earlier than the target.

**In ShelfSense.** Each row is keyed by the target date `T`. Its sales inputs end at `T − 28`.

### Q231. Can features computed for the target date be reused for other horizons?

**Principle.** Only if they're at least as old as the longest horizon.

**In ShelfSense.** With a 28-day embargo, yes for any horizon up to 28 days, at the cost of freshness.

### Q232. How would you build features for a 7-day horizon?

**Principle.** Either horizon-specific features ending at `T − h`, or "as of" statistics looked up at the origin.

**In ShelfSense.** I'd store per-series statistics ending on each day and look them up at the decision date. The same table then serves every horizon.

### Q233. Why is the label in the feature table a problem?

**Principle.** A feature store should hold only features. Labels in the same table invite accidental use.

**In ShelfSense.** `sales` sits next to the features. Training excludes it in code, but a feature lookup without named features would bring it in (F14).

### Q234. What are "global facts", and why are they dangerous?

**Principle.** Statistics computed over the full history, such as a product's lifetime mean or first sale, leak the future into past rows.

**In ShelfSense.** The leakage policy bans them. Launch trimming is one that slipped through (F13).

### Q235. How would you add target encoding safely?

**Principle.** Fit it within each training fold, ideally out-of-fold, and only on data before the cutoff.

**In ShelfSense.** None exists. For item or store levels I'd prefer native categorical features in LightGBM, which avoid a separate encoding step.

### Q236. Is the mover segment a feature?

**Principle.** Segment labels used in evaluation must be leak-free too.

**In ShelfSense.** It's an evaluation label, not a model input, computed from days before fold 1. It could become a feature if recomputed at each origin.

### Q237. How are features stored today?

**Principle.** Know your storage and its contract.

**In ShelfSense.** A CSV, `data/out/sales_features.csv`, with a fixed column order checked on read ("feature columns do not match the contract").

### Q238. Why check the column order on read?

**Principle.** Silent schema drift between steps is a classic pipeline bug.

**In ShelfSense.** `read_feature_table` compares the header with `FEATURE_COLUMNS` and raises on any difference.

### Q239. What would a Delta table add?

**Principle.** Types, versioning, time travel, and governed access.

**In ShelfSense.** The Delta version of the feature table would identify a run's data, which the repository needs for reproducibility and doesn't have.

### Q240. How would you key a time-series feature table?

**Principle.** Entity keys plus a `TIMESERIES` timestamp key.

**In ShelfSense.** `PRIMARY KEY (item_id, store_id, date TIMESERIES)`, with the columns `NOT NULL` and liquid clustering instead of partitions.

### Q241. Where do calendar and price features belong?

**Principle.** With the entity that owns them: the date, or the store, item, and week.

**In ShelfSense.** In separate lookup tables keyed by date and by store, item, and week, looked up at the target date.

### Q242. How would features be served for the weekly order?

**Principle.** Compute or look up features for future dates at scoring time, with the same code as training.

**In ShelfSense.** Today there are no future rows, which is why LightGBM can't order (F1). Training through feature lookups would make scoring use the same definitions.

### Q243. How much space do the features take?

**Principle.** Measure before choosing storage and compute.

**In ShelfSense.** On 400 series, the feature step peaked at 280 MB for 157,773 rows. As float32 columns, full M5 would be about 2.6 GB of model inputs.

### Q244. Which features would you add first?

**Principle.** The ones that address the biggest errors.

**In ShelfSense.** Item, department, and store as categoricals. Then intermittency features (days since last sale, share of zero days), then `lag_364`.

### Q245. How would you add hierarchy features?

**Principle.** Aggregates at department and store level capture shared shocks.

**In ShelfSense.** Rolling department-store means ending on the cutoff. They're computed across series, so they belong in Spark, not per-series Python.

### Q246. How would you choose among features?

**Principle.** Backtest with and without, by segment. Use importance as a hint only.

**In ShelfSense.** No feature importance is logged. I'd log LightGBM's gain importance per fold to MLflow.

### Q247. How would you handle promotions without a promotion table?

**Principle.** Infer them from price drops relative to a reference price.

**In ShelfSense.** `price_vs_4wk` already does this. A "price below reference by more than 10%" flag would make it explicit.

### Q248. What's the feature engineering risk you worry about most?

**Principle.** Train-serve skew: features computed differently in training and in production.

**In ShelfSense.** It hasn't arisen yet only because production doesn't use the features. It will the day LightGBM makes orders.

### Q249. What's the best feature-engineering decision in the code?

**Principle.** Name a specific choice and its reason.

**In ShelfSense.** Lags by calendar day with null windows. It removes a whole class of silent errors on gappy data.

### Q250. How would you describe the feature work honestly?

**Principle.** Strengths, limits, next step.

**In ShelfSense.** "Eleven leak-free features on calendar days, tested by injecting future values. They're conservative for a 7-day decision, there are no identity or intermittency features, and they live in a CSV rather than a feature table."

## 5. MLflow (Q251–Q275)

What's logged (Q251–Q258), models and signatures (Q259–Q267), reproducibility (Q268–Q272), judgement (Q273–Q275).

### Q251. What does ShelfSense log to MLflow?

**Principle.** Enough to compare runs and reproduce them: parameters, metrics, artifacts, and the model.

**In ShelfSense.** A parent run `m3-results` with 12 parameters, 40 metrics, the results matrix, a WAPE chart, and `registry.json`. Two nested runs, one per model, each with 3 metrics, 1 parameter, and a `models/model.json`. No model.

### Q252. Why a parent run with nested runs?

**Principle.** One experiment-level summary, with per-model detail underneath, keeps comparisons tidy.

**In ShelfSense.** The parent holds the comparison and the alias assignment. Each nested run holds one model's pooled scores.

### Q253. Which parameters are logged, and which are missing?

**Principle.** Log everything needed to rerun: data, code, configuration, environment.

**In ShelfSense.** Logged: embargo, horizon, fold count, mover thresholds, LightGBM features and tree count, AutoETS settings, approver, champion. Missing: the git SHA, a data version, the other LightGBM hyperparameters, and library versions.

### Q254. How are metrics named?

**Principle.** Consistent, parseable names make search and charts easy.

**In ShelfSense.** `<model>_wape`, `<model>_bias`, `<model>_mae` for pooled scores, and `<model>_<segment type>_<segment>_wape` for departments and movers.

### Q255. Why log the results matrix as a file too?

**Principle.** Some results are tables, not scalars. An artifact keeps the whole table with the run.

**In ShelfSense.** `results_matrix.csv` has every fold and segment with rows, WAPE, bias, and MAE. It's the only place per-fold numbers live.

### Q256. Why SQLite for tracking?

**Principle.** A local database backend supports the registry and concurrent reads. A plain file store is the older option.

**In ShelfSense.** `_sqlite_uri` points at `data/out/mlruns/mlflow.db`. The code comment says the file store "is no longer accepted".

### Q257. How is the registry URI chosen?

**Principle.** Make the registry configurable per environment.

**In ShelfSense.** `MLFLOW_REGISTRY_URI` if set, otherwise the same SQLite store. Setting `databricks-uc` would target Unity Catalog.

### Q258. What's in `models/model.json`?

**Principle.** Know whether your "model artifact" can actually predict.

**In ShelfSense.** The model name, the feature column list, and either the number of LightGBM folds fit or the last fold's AutoETS selections. No weights and no `MLmodel` file. It can't predict.

### Q259. What is an MLflow model, formally?

**Principle.** A directory with an `MLmodel` file listing flavors, plus the serialised model, an environment specification, and optionally a signature and input example.

**In ShelfSense.** None is produced. `search_logged_models` returned zero on the reproduced store.

### Q260. What's a signature, and how do you create one?

**Principle.** The model's input and output schema. `mlflow.models.infer_signature(X, predictions)` builds it from real data.

**In ShelfSense.** None exists, and Unity Catalog requires one for new versions. For LightGBM it would be the 11 feature columns in, one float out.

### Q261. What's an input example for?

**Principle.** It documents a valid request and lets MLflow validate the model at logging time.

**In ShelfSense.** Five rows of the feature frame would do.

### Q262. Why a `pyfunc` model for AutoETS?

**Principle.** `mlflow.pyfunc.PythonModel` wraps custom logic in a standard interface for any model that isn't a supported flavor.

**In ShelfSense.** AutoETS refits per series from history, so the pyfunc's `predict` would take a series' history and return seven forecasts. The grid and AIC rule are its "weights".

### Q263. How would you log LightGBM?

**Principle.** Use the built-in flavor so loading, signatures, and serving just work.

**In ShelfSense.** `mlflow.lightgbm.log_model(model, name="lightgbm_global", signature=..., input_example=...)`. The flavor accepts scikit-learn-style LightGBM models such as `LGBMRegressor`.

### Q264. What's a `LoggedModel` in MLflow 3?

**Principle.** A first-class object with its own id, linked to runs, parameters, metrics, and evaluation results, so a model can be tracked across its lifecycle.

**In ShelfSense.** None exist, because nothing calls `log_model`. Running on MLflow 3.18.0 isn't the same as using MLflow 3's model features.

### Q265. What changed in `log_model` in MLflow 3?

**Principle.** `name` replaces `artifact_path`, which is deprecated but still supported.

**In ShelfSense.** Not used yet. New code should pass `name`.

### Q266. How do you load a model by alias?

**Principle.** `models:/<name>@<alias>`. The alias can move to a new version without a code change.

**In ShelfSense.** `models:/retail.ml.lightgbm_global@champion` resolves to a version, then fails to load because the source has no `MLmodel` (F2).

### Q267. How do you load a model by id in MLflow 3?

**Principle.** `models:/<model_id>` loads a specific logged model, independent of the registry.

**In ShelfSense.** The weekly batch could record the model id on each forecast row for traceability.

### Q268. Why aren't per-fold metrics in MLflow, and how would you add them?

**Principle.** Use the `step` argument to log a series of values for one metric.

**In ShelfSense.** `_metrics` logs only pooled rows. `mlflow.log_metric("lightgbm_global_wape", value, step=fold_id)` would chart fold stability.

### Q269. How would you record the training data?

**Principle.** `mlflow.log_input` with a dataset object records its source and a digest.

**In ShelfSense.** Nothing records which sales file trained a model. A Delta table version or a file hash would do it.

### Q270. How do you tie a run to code?

**Principle.** MLflow can record the Git commit when it detects the repository. Otherwise set a tag yourself.

**In ShelfSense.** The reproduced runs carry no commit tag. The governance doc names the git SHA as half of reproducibility, so I'd set it explicitly.

### Q271. What happens when training runs twice?

**Principle.** Each registration creates a new version. Anything recording a version number must read it from the registry.

**In ShelfSense.** Version 2 is created and the aliases move to it, but `registry.json` still says version 1 because it's hardcoded (F15).

### Q272. Why does CI fail on the MLflow test?

**Principle.** CI must install what the tests import.

**In ShelfSense.** CI installs `pytest pyyaml ruff` only. The MLflow test fails with `ModuleNotFoundError` and the LightGBM test skips: 55 passed, 1 failed, 1 skipped (F9).

### Q273. Would you use autologging?

**Principle.** Autologging captures parameters, metrics, and the model with little code, but it logs per fit and doesn't know your evaluation design.

**In ShelfSense.** For LightGBM, autologging inside each fold would capture the model and its parameters. The custom WAPE matrix would still be logged by hand.

### Q274. How does MLflow help compare a challenger?

**Principle.** Search runs by metric and parameter, and compare them side by side.

**In ShelfSense.** All models live in one experiment with consistent metric names, so `search_runs` ordered by `metrics.lightgbm_global_wape` works today.

### Q275. How do you describe the MLflow work honestly?

**Principle.** What's tracked, what's missing.

**In ShelfSense.** "Every training run logs its parameters, 40 metrics, the full results matrix, and a chart, and sets registry aliases. It doesn't log a loadable model yet, so the registry versions point at a JSON file. That's the first thing I'd fix."

## 6. LightGBM (Q276–Q300)

How it works (Q276–Q282), objectives and data (Q283–Q289), tuning and interpretation (Q290–Q295), judgement (Q296–Q300).

### Q276. What is LightGBM?

**Principle.** A gradient-boosting library that builds decision trees one after another, each fitting the errors of the ensemble so far. It's fast because of histogram-based splits and leaf-wise growth.

**In ShelfSense.** `lgb.LGBMRegressor` in `LightGBMGlobal.fit_predict`, refit for each fold.

### Q277. Leaf-wise or level-wise growth?

**Principle.** LightGBM grows the leaf with the largest loss reduction (leaf-wise), which is efficient but can overfit. `num_leaves` and `min_child_samples` control it.

**In ShelfSense.** `num_leaves=7` keeps trees small. `min_child_samples=1` works against that.

### Q278. What's histogram-based splitting?

**Principle.** Features are bucketed into bins, and splits are searched over bins rather than raw values. It's fast and memory-efficient.

**In ShelfSense.** Defaults are used. Integer lags and weekday have few distinct values, so binning loses nothing.

### Q279. What does `num_leaves` control?

**Principle.** The maximum leaves per tree, which sets model complexity in leaf-wise growth.

**In ShelfSense.** 7, a fixture-sized value. At M5 scale I'd search between about 31 and 255.

### Q280. What does `min_child_samples` do?

**Principle.** The minimum rows per leaf. Higher values regularise.

**In ShelfSense.** 1, so a leaf can fit a single row. Fine for unit tests, risky on millions of rows (F18).

### Q281. How do `n_estimators` and `learning_rate` trade off?

**Principle.** Smaller learning rates need more trees and usually generalise better. Pick the count by early stopping.

**In ShelfSense.** 40 trees at 0.1. On M5 I'd use 0.03 to 0.05 with hundreds to thousands of trees.

### Q282. How do you early-stop with time series?

**Principle.** Use the last part of the training period as validation, never the test fold.

**In ShelfSense.** Not used. Inside each fold I'd hold out the final 28 training days for early stopping.

### Q283. Which objective is used, and which would you use?

**Principle.** Squared error predicts the mean and is pulled by outliers. Poisson and Tweedie suit non-negative counts with many zeros.

**In ShelfSense.** `objective="regression"`. I'd try `tweedie`, which was common among strong M5 solutions, and drop the zero clipping.

### Q284. What's Tweedie loss?

**Principle.** A family between Poisson and gamma with a mass at zero, controlled by a variance power between 1 and 2.

**In ShelfSense.** `tweedie_variance_power` around 1.1 to 1.5 would be the first grid to try.

### Q285. How does LightGBM handle missing values?

**Principle.** It learns a default direction for missing values at each split.

**In ShelfSense.** Null features become `NaN` in `_frame`, so young series still get predictions.

### Q286. How does LightGBM handle categorical features?

**Principle.** Natively: declare columns as categorical, and it finds splits over category groups without one-hot encoding.

**In ShelfSense.** None are declared. Item, department, store, and state would be the first additions.

### Q287. What happens without identity features?

**Principle.** The model treats series with identical features as identical.

**In ShelfSense.** Two series with the same lags, price, and calendar get the same forecast, even if one is always busier. Lags carry level, but only from 28 days back.

### Q288. Do `subsample` and `colsample_bytree` do anything here?

**Principle.** Row subsampling in LightGBM only takes effect with a bagging frequency (`subsample_freq`) above zero. Column subsampling works on its own.

**In ShelfSense.** Both are 1.0, so neither does anything. That's fine for deterministic tests.

### Q289. Is training deterministic?

**Principle.** A fixed seed helps, but thread scheduling can still change results slightly. LightGBM has a `deterministic` option for exact repeats.

**In ShelfSense.** `random_state=7`. With no subsampling, results should repeat for the same version and data.

### Q290. How would you tune it?

**Principle.** A search (for example Bayesian with Optuna) on inner folds, scored on the business metric, with early stopping.

**In ShelfSense.** Untuned. I'd tune `num_leaves`, `min_child_samples`, learning rate, regularisation, and the Tweedie power on folds before the test period.

### Q291. How do you interpret the model?

**Principle.** Gain importance for a quick view, SHAP values for direction and interactions.

**In ShelfSense.** Nothing is logged. I'd log gain importance per fold to MLflow and check that price and SNAP effects point the right way.

### Q292. Can LightGBM give quantile forecasts?

**Principle.** Yes: `objective="quantile"` with `alpha=0.95` predicts the 95th percentile.

**In ShelfSense.** A 95th-percentile model of the 7- or 14-day total would set the order-up-to level directly and replace the normal-approximation safety stock.

### Q293. One global model or one per store?

**Principle.** Global shares strength. Per-store or per-department models capture local behaviour and parallelise easily.

**In ShelfSense.** One global model. Per-store models would map neatly onto `applyInPandas`, with 10 groups for M5.

### Q294. Why did LightGBM win on synthetic data with only 40 trees?

**Principle.** Synthetic data reflects its generator. Simple models can win when the generator is simple.

**In ShelfSense.** The generator uses multiplicative weekday, price, SNAP, and event effects that the features describe directly. Real M5 will be harder.

### Q295. How is LightGBM refit per fold?

**Principle.** Retraining per origin is the honest way to backtest a model you'll retrain in production.

**In ShelfSense.** A new `LGBMRegressor` is fit on rows before each fold. The fitted models are kept in `boosters`, but none is saved.

### Q296. What happens with fewer than two training rows?

**Principle.** Guard degenerate cases explicitly.

**In ShelfSense.** It predicts that row's sales, or zero with no rows, clipped at zero.

### Q297. Would you add monotone constraints?

**Principle.** Constraints encode known relationships, such as demand not rising with price, and improve robustness.

**In ShelfSense.** A decreasing constraint on `price_vs_4wk` is worth testing.

### Q298. How is the label kept out of the inputs?

**Principle.** Assert it in code, not by convention.

**In ShelfSense.** `_guard_fold` raises if `sales` is in `LIGHTGBM_FEATURES`.

### Q299. How would you scale LightGBM training?

**Principle.** Compact NumPy arrays first. Then more memory, or split the problem, before reaching for distributed training.

**In ShelfSense.** Replace per-row Python lists with float32 arrays (about 2.6 GB for full M5), or train per store.

### Q300. What would you change first?

**Principle.** The change that most affects decisions.

**In ShelfSense.** Make it able to score the forward week, with future feature rows. Then a Tweedie objective and categorical identity features.

## 7. Demand Forecasting (Q301–Q325)

Inventory policy (Q301–Q308), segmentation and constraints (Q309–Q314), business adoption (Q315–Q320), judgement (Q321–Q325).

### Q301. What's the difference between demand and sales?

**Principle.** Sales are demand censored by availability. An empty shelf records zero sales, not zero demand.

**In ShelfSense.** It forecasts sales and treats them as demand. M5 has no stock data, so stock-out zeros are learned as real zeros and inflate the sigma.

### Q302. What's an (R, S) policy?

**Principle.** Periodic review: every `R` days, order enough to raise inventory position to `S`.

**In ShelfSense.** Weekly review, order-up-to level `S` = 7-day forecast + safety stock. A correct `S` would cover `R + L` = 14 days (F3).

### Q303. What's an order-up-to level?

**Principle.** The target inventory position after ordering: expected demand over the protection period plus safety stock.

**In ShelfSense.** `order_up_to` = lead-time demand + safety stock, rounded to 4 places before the ceiling.

### Q304. What's inventory position?

**Principle.** On-hand plus on-order minus backorders. Orders should be computed from it, not from on-hand alone.

**In ShelfSense.** Only on-hand exists, and it defaults to zero. On-order isn't modelled (F20).

### Q305. Cycle service level or fill rate?

**Principle.** Cycle service level is the probability of no stock-out in a cycle. Fill rate is the share of demand met from stock. The same buffer gives a higher fill rate than cycle service level.

**In ShelfSense.** `z = 1.64485` targets a 95% cycle service level. The documents don't say which is meant, and a buyer would usually ask about fill rate.

### Q306. How do you choose a service level?

**Principle.** Balance the cost of a stock-out against the cost of holding. The newsvendor critical ratio, underage ÷ (underage + overage), gives the optimal quantile.

**In ShelfSense.** 95% for every item. A per-department level based on margin and shelf life would be better.

### Q307. Why is the newsvendor model relevant?

**Principle.** For a single period with uncertain demand, the optimal order is the critical-ratio quantile of the demand distribution. It's why quantile forecasts matter.

**In ShelfSense.** The order is a mean plus a normal buffer. A quantile forecast at the critical ratio is the direct version.

### Q308. What about lead-time variability?

**Principle.** Variable lead times add variance: σ² over the lead time includes demand variance and lead-time variance.

**In ShelfSense.** Lead time is fixed at 7 days. Supplier lead-time data would extend the formula.

### Q309. Should safety stock vary by item class?

**Principle.** Yes. High-value, high-volume items deserve tighter control, and erratic items need different methods.

**In ShelfSense.** One rule for all. On synthetic data the median safety stock was 35% of the order-up-to level, applied the same way to slow movers whose models have WAPE above 1.

### Q310. What's ABC/XYZ classification?

**Principle.** ABC ranks items by value or volume. XYZ ranks by demand variability. Together they set service levels and methods.

**In ShelfSense.** The mover classes are an ABC-like split by volume. An XYZ split by variability would choose between smooth and intermittent methods.

### Q311. How do you handle perishables?

**Principle.** Shorter protection periods, lower service levels, and markdown or waste in the cost function.

**In ShelfSense.** Not handled. A 35% buffer on fresh FOODS items would create waste.

### Q312. How do case packs and minimum orders change things?

**Principle.** Round to the pack size and respect minimums, which adds an expected overstock of half a pack.

**In ShelfSense.** Orders are single units, rounded up. Pack rounding would raise them further.

### Q313. How do promotions affect replenishment?

**Principle.** Forecast the uplift ahead of time, raise the order before the promotion, and lower it after to avoid post-promotion overstock.

**In ShelfSense.** LightGBM sees the price ratio, but it doesn't make orders. AutoETS, which does, ignores price.

### Q314. Does ShelfSense risk the bullwhip effect?

**Principle.** Order variability amplifies up the supply chain when orders overreact to demand noise or ignore stock in transit.

**In ShelfSense.** With on-hand zero, every week orders the full order-up-to, 12,986 units on one synthetic decision date. Real use needs inventory position, or orders will swing.

### Q315. How would you measure business value?

**Principle.** Availability, inventory level, waste, and labour, compared with the current process.

**In ShelfSense.** Nothing measured. I'd compare coverage and average stock against the store's current ordering on matched items.

### Q316. How would you run a pilot?

**Principle.** A controlled test: some stores or items use the new order, matched ones don't, with the metrics fixed in advance.

**In ShelfSense.** A few departments in two stores, ShelfSense orders reviewed by the manager, four to eight weeks, measuring stock-outs and stock.

### Q317. How do you get managers to trust the order?

**Principle.** Show the reasoning, show last week's accuracy, and allow overrides.

**In ShelfSense.** The order is a formula anyone can recompute, and `forecast_vs_actual` shows last week. That's a good basis.

### Q318. How should manual overrides be handled?

**Principle.** Allow them, log them with a reason, and measure whether they help.

**In ShelfSense.** No override path exists. I'd add one before a pilot.

### Q319. What's forecast value added?

**Principle.** The accuracy each step of the process adds over the previous one, starting from a naive forecast. Steps that don't add value get removed.

**In ShelfSense.** The results matrix already measures model value over naive. With overrides, the same comparison would show whether people improve the forecast.

### Q320. How would you forecast new items?

**Principle.** Use attributes and similar items' launch curves, then switch to the item's own history as it builds.

**In ShelfSense.** New series have no order until two days of sales, and null lags for four weeks. A global model with item attributes would cover the gap.

### Q321. How would you handle substitution and cannibalisation?

**Principle.** When one item is out or on promotion, related items move. Cross-item features or category-level models capture it.

**In ShelfSense.** Not modelled. Department-level rolling features would be a first step.

### Q322. What's the right review frequency?

**Principle.** A trade-off between ordering cost and safety stock: shorter reviews need less buffer.

**In ShelfSense.** Weekly, matching the 7-day lead time. Twice-weekly review would cut the protection period from 14 to about 10 days.

### Q323. How would you handle a store-level shock?

**Principle.** Detect it fast and let a person override.

**In ShelfSense.** AutoETS adapts within days. Monitoring by department and store, with an alert, would flag it. No mechanism exists yet.

### Q324. What does 12,986 units on one decision date tell you?

**Principle.** Sanity-check totals against what a store can receive and hold.

**In ShelfSense.** It's the full order-up-to for 400 synthetic series with no stock counted: 7 days of forecast plus a third more as safety stock. It shows why on-hand data is a precondition for using the order.

### Q325. How would you describe ShelfSense to a supply-chain director?

**Principle.** Business language, honest limits, a clear next step.

**In ShelfSense.** "It proposes a weekly order per item and store from a tested forecast, with the reasoning visible. On synthetic data the buffer covered 85% of weeks rather than the 95% target, and I know how to fix that. The next step is a real-data backtest and a small pilot with stock levels included."

---

## Quick reference

| Fact | Value |
| --- | --- |
| Language and runtime | Python 3.12, pure Python plus LightGBM and MLflow |
| Grain | `(item_id, store_id, date)`. 30,490 series in full M5 |
| Steps | `sales_long` → `features` → `training`. `sales_long` → `decisions` |
| Embargo | Sales features end on `T − 28` |
| Features | `lag_28`, `lag_35`, `lag_56`, `mean_7_lag28`, `mean_28_lag28`, `std_28_lag28`, `price_vs_4wk`, `sell_price`, `day_of_week`, `snap`, `event_flags` |
| Folds | Three contiguous 28-day folds ending on the last date. Training rows before each fold |
| Metrics | WAPE (headline), bias, MAE. `Decimal`, 4 dp half-up. WAPE `None` when actuals sum to 0 |
| Movers | Slow < 1, medium 1 to < 5, fast ≥ 5 units a day, before fold 1 |
| Baselines | Seasonal naive `lag_28`. Moving average `mean_28_lag28` |
| LightGBM | `LGBMRegressor`, 40 trees, 7 leaves, `min_child_samples=1`, squared error, seed 7 |
| AutoETS | Hand-written. ANN, AAN, ANA, AAA. α {0.2, 0.4, 0.6, 0.8}, β {0.1, 0.3}, γ {0.1, 0.3}. Lowest AIC |
| Champion | Pooled WAPE strictly below seasonal naive. Ties: MAE, abs bias, name. Aliases `champion`, `candidate` |
| Manual gate | `CHAMPION_APPOINTMENTS_OPEN = False` |
| Reorder | L = 7, z = 1.64485, σ = sample std of daily units `D − 27` to `D`, SS = z σ √7, order = ⌈LTD + SS − on-hand⌉ |
| MLflow | Experiment `shelfsense-forecasting`, SQLite, 12 params and 40 metrics on the parent run. No logged model |
| Registry | `retail.ml.lightgbm_global`, `retail.ml.autoets_local`. Version source `registry.json` |
| Databricks | Bundle creates `${catalog}.shelfsense`, default `main`. No job |
| Tests | 57 pass with full dependencies. CI install: 55 pass, 1 fail, 1 skip |
| Synthetic results | 400 series: naive 0.4888, moving average 0.4056, LightGBM 0.3818, AutoETS 0.3968 |
| Reorder coverage | 85.5% over 7 days, 24.1% over 14 days. Forecast-error sigma: 91.9% and 92.4% |
| Scale | About 100 GB memory and 58 hours for the reorder step at full M5, extrapolated |
| Findings | 21: 5 high, 7 medium, 9 low |

## Answers to avoid

| Don't say | Say instead |
| --- | --- |
| "LightGBM achieved a WAPE of 0.38 on M5" | "On synthetic data in the M5 layout it scored 0.38 against 0.49 for seasonal naive. I don't have a Walmart number" |
| "I used StatsForecast" | "I wrote an additive AutoETS by hand. StatsForecast on Spark is how I'd scale it" |
| "It runs on Databricks with applyInPandas" | "It's Python run locally. The bundle creates a schema. `applyInPandas` per series is the plan" |
| "Features are in a Unity Catalog feature table" | "Features are a CSV with a primary key enforced in code. Here's how I'd make it a time-series feature table" |
| "Models are registered in Unity Catalog" | "Training sets aliases in a local MLflow registry, but the versions point at a JSON file, so I'd log a real model with a signature first" |
| "The champion model drives the orders" | "The orders use AutoETS today. Wiring the champion in needs future feature rows" |
| "Safety stock guarantees 95% service" | "I measured it: 85% on synthetic data. Sizing it from forecast error got to 92%" |
| "Monitoring tracks drift" | "It computes a drift number, but with one realized week per run it compares weekdays with the weekend. History is the fix" |
| "CI and CD are green" | "CI fails as written because it doesn't install MLflow. That's a one-line fix" |
| "It's production-ready" | "The rules are tested and the pipeline runs end to end. It isn't ready to place orders" |
