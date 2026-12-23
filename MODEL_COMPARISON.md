# Model Comparison

**The two trained models and two baselines, how the champion is chosen, the synthetic results, whether the comparison is fair, and why the champion never reaches the order**

> **Evidence boundary.** Models, baselines, and the champion rule are **specified** in [training.py](src/shelfsense/training.py) and [ets.py](src/shelfsense/ets.py) and tested. Every number here was **reproduced** on 29 November 2026 on synthetic data in the M5 layout with LightGBM 4.7.0. There's **no result on Walmart data**. AutoETS is the repository's own implementation, **not StatsForecast**.

---

## 1. The contestants

| Model | Kind | Inputs | Fit per fold |
| --- | --- | --- | --- |
| `seasonal_naive` | Baseline | `lag_28` | None |
| `moving_average_28` | Baseline | `mean_28_lag28` | None |
| `lightgbm_global` | One gradient-boosted tree model for every series | 11 embargoed features | Once, on all training rows |
| `autoets_local` | One additive exponential-smoothing model per series | That series' raw sales | Once per series, on its training history |

Both trained models clip forecasts at zero.

## 2. LightGBM as configured

```python
lgb.LGBMRegressor(
    objective="regression", n_estimators=40, learning_rate=0.1, num_leaves=7,
    min_child_samples=1, subsample=1.0, colsample_bytree=1.0, random_state=7, verbosity=-1,
)
```

Features: `lag_28`, `lag_35`, `lag_56`, `mean_7_lag28`, `mean_28_lag28`, `std_28_lag28`, `price_vs_4wk`, `sell_price`, `day_of_week`, `snap`, `event_flags`. Missing values become `NaN`, which LightGBM routes natively. A training set with fewer than two rows falls back to that row's sales, or zero.

## 3. AutoETS as written

| Aspect | `ets.py` | StatsForecast `AutoETS` |
| --- | --- | --- |
| Model family | Additive error only: ANN, AAN, ANA, AAA | Additive and multiplicative error, trend, and season, including damped trend |
| Smoothing parameters | A fixed grid: α ∈ {0.2, 0.4, 0.6, 0.8}, β ∈ {0.1, 0.3}, γ ∈ {0.1, 0.3} | Estimated by numerical optimisation |
| Initial states | First week's mean and deviations | Estimated with the parameters |
| Selection | Lowest AIC from the sum of squared errors, ties by simpler model then α | Information criterion over the candidate set |
| Fits per series | 36 | Depends on the model string |
| Season | Weekly (7), only with 14 or more days | Any season length |
| Scale-out | None | Spark, Dask, or Ray through Fugue |

Dropping multiplicative error is deliberate and right for demand with zeros. Writing ETS by hand keeps the dependency list to LightGBM and MLflow, and the grid makes results deterministic. The cost is accuracy, because the smoothing parameters aren't fitted, and speed, because each series runs 36 pure-Python fits.

## 4. Champion rule

```mermaid
flowchart TB
  P[Pooled overall row<br/>per trained model] --> E{WAPE strictly below<br/>seasonal naive?}
  E -->|no| X[not eligible]
  E -->|yes| R[rank by WAPE, then MAE,<br/>then abs bias, then name]
  R --> W[winner: alias champion]
  R --> O[other model: alias candidate]
  X --> O
```

`select_champion` reads the pooled row (`fold_id = all`, segment `overall`) for each trained model. If neither beats seasonal naive, there's no champion and both models are `candidate`. Three tests lock it: the winner beats the naive, no winner when both lose, and a WAPE tie broken on MAE.

**Reproduced result, 400 synthetic series:** LightGBM 0.3818 against seasonal naive 0.4888, so `lightgbm_global` gets `champion` and `autoets_local` gets `candidate`. The full matrix is in [BACKTESTING](BACKTESTING.md#4-segments-and-results).

## 5. Is the comparison fair?

**[F6](PROJECT_COMPLETION.md#5-findings) (Medium).** Two things stop the pooled numbers from being a like-for-like contest.

**Different rows.** A baseline is scored only where its feature isn't null. The trained models are scored on every row. Series that launched less than 28 or 56 days before a fold have null lags, so the baselines skip exactly the hardest rows. On the main synthetic panel every series was old enough for this not to matter (33,600 rows each). On a second panel with recent launches (120 series × 200 days) it did:

| Model | Rows scored | Reported pooled WAPE | WAPE on the 9,798 rows all four share |
| --- | ---: | ---: | ---: |
| Seasonal naive | 10,038 | 0.5342 | 0.5307 |
| 28-day moving average | 9,798 | 0.4225 | 0.4225 |
| LightGBM | 10,080 | 0.4255 | **0.4198** |
| AutoETS | 10,080 | 0.4365 | 0.4329 |

In the reported matrix LightGBM lost to the moving average and was made champion anyway. On matched rows it narrowly won. Either way, a reader of `results_matrix.csv` can't tell which.

**The weakest bar.** The champion only has to beat seasonal naive, which is the weakest baseline in every run here. The 28-day moving average beat it by 6 to 11 WAPE points. A model that beats the naive but loses to the moving average would still become champion.

Fix: score every model on the intersection of rows (and report the launch rows separately), and require the champion to beat the best baseline by a margin that a bootstrap says is real.

## 6. From champion to order

**[F1](PROJECT_COMPLETION.md#5-findings) (High).** The champion alias is written to the registry and never read.

```mermaid
flowchart LR
  T[training.py] -->|alias champion| REG[(registry)]
  D[decisions.py] -->|default model| AE[AutoETS refit<br/>on visible history]
  REG -.->|never read| D
  AE --> ORD[reorder suggestions]
```

| Fact | Where |
| --- | --- |
| `run_weekly_batch` defaults to `model=MODEL_AUTOETS` and the CLI doesn't override it | `decisions.py` |
| `model` is only a label. Passing `model="lightgbm_global"` with no `forecaster` still runs AutoETS and writes the LightGBM name on the rows | `score_week` |
| LightGBM can't score `D + 1` to `D + 7`: `build_features` writes rows only for dates that have sales | `features.py` |
| The repository acknowledges the AutoETS refit and the missing future feature rows | [ML card](docs/ml-card.md) caveats |

On the synthetic run, LightGBM won the backtest and AutoETS produced all 400 orders (12,986 units). The labelling trap is the more serious half: a configuration change that looks like "switch to the champion" would silently do nothing.

Fix, in order:

1. Make `model` select the forecaster, and raise if the name has no implementation.
2. Build future feature rows for `D + 1` to `D + 7` with the same embargo (or horizon-specific features, see [FEATURE_ENGINEERING](FEATURE_ENGINEERING.md#5-horizon-and-the-embargo)).
3. Load the model by alias, `models:/<name>@champion`, after F2 is fixed so that something loadable is registered ([MODEL_REGISTRY](MODEL_REGISTRY.md)).

## 7. LightGBM configuration

**[F18](PROJECT_COMPLETION.md#5-findings) (Low).** The settings are sized for unit-test fixtures:

| Setting | Value | At M5 scale |
| --- | --- | --- |
| `n_estimators` | 40 | Hundreds to thousands, with early stopping on a validation fold |
| `num_leaves` | 7 | Usually 31 to 255 for millions of rows |
| `min_child_samples` | 1 | A leaf can fit one row. Fine for fixtures, prone to overfit at scale |
| `objective` | `regression` (squared error) | `tweedie` or `poisson` suits non-negative, zero-heavy counts |
| Identity features | None | Item, department, store, and state as categorical features let one model learn series levels |
| Tuning | None | Search on inner folds only |

That LightGBM still won on synthetic data with this configuration says more about the data than about the model.

## 8. What a forecasting specialist would add

| Addition | Why |
| --- | --- |
| A TSB or Croston-type model | Slow movers are 45% of rows and every model's WAPE is above 1 on them |
| A champion per segment | AutoETS beat LightGBM on slow movers (1.0915 against 1.2194) |
| A simple ensemble, such as the mean of LightGBM and AutoETS | Often beats both members when they err differently |
| Quantile forecasts | The order needs the 95th percentile of weekly demand, not the mean ([REORDER_ENGINE](REORDER_ENGINE.md)) |
| Statistical significance | A bootstrap over series before calling a winner |

## 9. Related documents

[BACKTESTING](BACKTESTING.md) · [MODEL_REGISTRY](MODEL_REGISTRY.md) · [REORDER_ENGINE](REORDER_ENGINE.md) · Repository: [ML card](docs/ml-card.md), [model governance](docs/model-governance.md)
