# Leakage Policy

**The two cutoffs that keep ShelfSense from seeing the future, the sources and columns it refuses, the tests that lock each rule, and two residual leaks**

> **Evidence boundary.** Every rule here is **specified** in `src/shelfsense` and locked by unit tests that were **run** on 29 November 2026. The end-to-end synthetic run **reproduced** the embargo on 157,773 rows with no violation raised. The lakehouse rules govern RetailPulse tables that **no code reads yet**, so they're tested but have never filtered real data. The repository's own [leakage policy](docs/leakage-policy.md) is the design source, and this document cites it.

---

## 1. The principle

A feature must be known when the forecast is made. Anything dated after that moment, or computed from data that includes it, is leakage, and leakage makes a backtest look better than the live forecast will be.

ShelfSense has two moments to protect:

| Moment | Rule | Where |
| --- | --- | --- |
| Training and backtest | A sales feature for target date `T` reads sales from `T − 28` or earlier | `features.py` |
| Weekly decision | Nothing dated after the decision date `D` enters the forecast | `decisions.py` |

```mermaid
flowchart LR
  subgraph Embargo[Feature embargo for target T]
    S56[T-56] --- S35[T-35] --- S28[T-28<br/>cutoff]
  end
  S28 -.-|27 days never read| T[T<br/>label]
  K[price, day of week,<br/>SNAP, events on T] --> T
```

## 2. Feature embargo

`SALES_EMBARGO_DAYS = 28`. Every sales-derived feature ends on the cutoff `T − 28` ([features.py](src/shelfsense/features.py)):

| Feature | Dates read | Visible at |
| --- | --- | --- |
| `lag_28` | `T − 28` | Cutoff |
| `lag_35` | `T − 35` | Before cutoff |
| `lag_56` | `T − 56` | Before cutoff |
| `mean_7_lag28` | `T − 34` to `T − 28` | Cutoff |
| `mean_28_lag28`, `std_28_lag28` | `T − 55` to `T − 28` | Cutoff |
| `price_vs_4wk` | Price on `T` against mean price `T − 55` to `T − 28` | Cutoff, plus the posted price on `T` |

Features known without looking at demand are allowed on `T` itself: `sell_price`, `day_of_week`, `snap` for the series' state, and `event_flags`.

Two details make the embargo hold in awkward cases:

- **Calendar lags, not row lags.** Sales are placed on a dense day index per series, so a missing day stays missing. `lag_28` is the calendar day 28 days back, not the 28th previous row. `test_lag_counts_calendar_days_across_a_gap` locks this.
- **Incomplete windows return null.** A rolling mean is computed only when every day in the window is observed. A partial window would silently mix fewer days.

The embargo is horizon-agnostic: a 28-day cutoff is legal for every target day in a 28-day fold. For a 7-day decision it's conservative, because the latest 21 days are thrown away. See [FEATURE_ENGINEERING](FEATURE_ENGINEERING.md#5-horizon-and-the-embargo).

## 3. Training cutoff

`train_models` fits each fold on rows dated strictly before the fold start. `_guard_fold` raises if a training row sits inside the fold, a test row sits outside it, or `sales` appears in `LIGHTGBM_FEATURES`. AutoETS is fit on the same training rows. The mover segment, which labels each series slow, medium, or fast, is computed only from days before fold 1.

## 4. Decision-date cutoff

```mermaid
sequenceDiagram
  participant H as Sales history
  participant W as score_week
  participant O as Order
  participant M as Monitor
  H->>W: rows dated on or before D
  W->>O: forecast D+1 to D+7
  H->>W: rows dated on or before D-7
  W->>M: forecast D-6 to D
  H->>M: actuals D-6 to D
```

`score_week` drops every row dated after the decision date before fitting. The closed week is forecast as of `D − 7`, so the actuals it's graded against weren't in its fit. Two tests lock this:

| Test | What it proves |
| --- | --- |
| `test_weekly_score_stops_at_the_decision_date_and_covers_seven_days` | 1,000 units sold on `D + 1` don't change the seven forecasts |
| `test_closed_week_does_not_see_the_decision_day` | The realized forecast for day `D` was made without day `D` |

The sigma window for safety stock is `D − 27` to `D`, so it includes day `D`. That's correct only if the batch runs after day `D` has closed. The runbook should say so.

## 5. Lakehouse sources and columns

These rules govern RetailPulse gold. They're tested, but nothing reads gold yet ([leakage.py](src/shelfsense/leakage.py)).

| Source | Verdict | Reason in code |
| --- | --- | --- |
| `gold.daily_sales` | Allowed. Visible by `sale_date` | National series |
| `gold.product_price_history` | Allowed. Visible by `sale_date` | Product series. Price columns are lags only |
| `gold.review_trend` | Allowed. Visible by `review_date` | Covariate |
| `gold.customer_rfm` | Denied | Recency and `NTILE` ranks use the end of the gold build |
| `gold.seller_delivery` | Denied | Full-history aggregate with no as-of date |
| `gold.customer_geo` | Denied | PII, not a demand grain |
| `governance.customers_*` | Denied | Access-policy views |
| `silver.orders_current` | Denied | Would fork the cancel and unavailable rule |
| `bronze.order_events` | Denied | Landed payload |
| Anything else | Denied | Outside the allow-list |

`customer_id`, `customer_unique_id`, and `customer_zip_code_prefix` are blocked column names on any table. The only permitted evaluation protocol is `rolling_origin`. A random split, k-fold over days, and a single holdout are refused by name. The three M5 folds are rolling origins in substance (expanding training, test after training), though not at the contract's 7-day step.

## 6. Residual leaks

Neither of these was found to change a result materially, but both are worth naming in an interview.

**[F13](PROJECT_COMPLETION.md#5-findings) (Low). Launch trimming looks at the whole file.** `trim_before_launch` drops each series' days before its first positive sale, computed over every date in the file, and drops series that never sell. The repository's own policy names "a product's first-ever sale date computed through the end of gold" as leakage ([leakage policy](docs/leakage-policy.md)). The effect: if an item launches inside a test fold, its pre-launch zero days vanish from that fold, and a model is never asked to forecast an item that hasn't sold yet. A live system would face those rows. The size of the effect wasn't measured. Fix: trim at the first sale on or before each origin, or keep pre-launch rows with a `launched` flag and exclude them from scoring explicitly.

**[F19](PROJECT_COMPLETION.md#5-findings) (Low). The target day's price is treated as known 28 days ahead.** `sell_price` and `price_vs_4wk` use the price on `T`. In M5 that's a weekly average of the posted price, and the competition supplied future prices, so the code mirrors the competition setting. In a store, a promotion four weeks out may not be decided yet, and a weekly average can include markdowns made in response to slow sales. Fix: use the price known at the cutoff, or a planned-price feed with its own as-of date.

## 7. What a reviewer can check

| Check | How |
| --- | --- |
| No sales feature reads past the cutoff | `embargo_violations(target)` returns an empty tuple. Locked by `test_sales_feature_sources_stop_at_the_embargo` |
| Late sales don't move early features | `test_recent_sales_and_prices_do_not_change_embargoed_features` |
| Folds don't overlap | `fold_problems` and `test_three_folds_are_contiguous_28_day_windows` |
| Denied sources stay denied | `tests/unit/test_leakage.py` |
| The label is never a LightGBM input | `_guard_fold` raises |

## 8. Related documents

[FEATURE_ENGINEERING](FEATURE_ENGINEERING.md) · [BACKTESTING](BACKTESTING.md) · Repository: [leakage policy](docs/leakage-policy.md), [forecasting design](docs/forecasting-design.md)
