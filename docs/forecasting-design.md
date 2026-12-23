# Forecasting design

ShelfSense forecasts item units. The facts already live in RetailPulse gold. This document fixes the grain, the clock, and the columns a later model may see. It does not choose an estimator.

## Decision

After each successful `retailpulse_refresh`, the question is how many item units will sell on each day of the next 7 days, and on each day of the next 28 days.

| Choice | Value | Why |
| --- | --- | --- |
| Target | `units` | `gold.daily_sales.units` and `gold.product_price_history.units` are both `COUNT(*)` of item rows |
| Companion | `revenue` | Reported beside units. A price change moves revenue while unit demand is unchanged |
| Clock | Purchase date | `sale_date` is `to_date` of the order purchase timestamp |
| Horizons | 7 and 28 days | Replenishment week and planning month |
| Origin step | 7 days | One decision per week inside the acceptance protocol |
| Minimum history | 56 days, including the origin | Two 28-day windows before the first scored origin |

`orders` on `gold.daily_sales` is a national companion. `average_price`, `min_price`, and `max_price` are outcomes of the same item rows as `units`. They are features only on dates on or before the origin. They are not targets.

Freight stays out of the target. RetailPulse already defines revenue as the sum of item price.

## Series

| Series | Table | Keys | Status |
| --- | --- | --- | --- |
| `national_daily_units` | `gold.daily_sales` | `sale_date` | Ready |
| `product_daily_units` | `gold.product_price_history` | `product_id`, `sale_date` | Ready |
| `store_daily_units` | `gold_store_day_sales` | store identifier, `sale_date` | Blocked |

The store series uses the planned RetailPulse name. Column names for the store identifier are fixed when that dataset is published. `seller_id` is not a substitute.

## Decision time

```mermaid
flowchart LR
  history[sale_date on or before the origin]
  origin[Origin]
  week[Days origin plus 1 through origin plus 7]
  month[Days origin plus 1 through origin plus 28]

  history --> origin
  origin --> week
  origin --> month
```

The origin for a live forecast is the maximum `sale_date` in `gold.daily_sales` after the refresh that produced it. Backtest origins are a subset of historical purchase dates, chosen by `shelfsense.backtest.rolling_origins`. Each of those origins pretends the refresh stopped on that date.

A supervised example at origin `T` and horizon `h` has:

| Part | Dates |
| --- | --- |
| Features | Business dates `<= T` |
| Label | `units` on `T+1` through `T+h`, inclusive |

`shelfsense.leakage.target_window` returns that label span. Horizon 14 is not a label span.

## Feature classes allowed later

These classes are named so a later panel has a boundary. The panel is not built.

| Class | Rule |
| --- | --- |
| Lagged units and lagged revenue | Computed from rows with `sale_date <= origin` |
| Lagged price | `average_price`, `min_price`, and `max_price` on `sale_date <= origin` |
| Calendar | Day of week and month, known without looking at demand |
| Review covariate | `gold.review_trend` rows with `review_date <= origin` |
| Product attribute | A `silver.products_history` version whose validity starts on or before the origin, once that as-of read is designed |

Review rows are dated by `review_date`. A review written after the origin stays invisible even when the order was purchased earlier. ShelfSense does not attach a review to the purchase date.

Missing product-days are zeros in the future panel. An inner join that drops those days is a different series. `ZERO_FILL_MISSING_PRODUCT_DAYS` records that rule. A product with no sales on or before the origin has no lag; the reference forecast for that product is zero until a later phase defines a cold-start policy in writing.

## Reconciliation

For each `sale_date`, the sum of `gold.product_price_history.units` is expected to equal `gold.daily_sales.units`. Both views count item rows and drop statuses `canceled` and `unavailable`. That check runs when a warehouse is attached. This phase does not query the warehouse, and it does not add a reconciliation model.

National and product forecasts are separate series. A later phase can require the product forecasts to add up to the national forecast. That constraint is not in force yet.

## Reference forecast

The reference a later model has to beat is a seasonal naive forecast: the unit value from seven days before the target date, using only dates on or before the origin. A product with no such lag uses zero. The reference is specified here and is not implemented. MAPE is not the comparison score. WAPE, MAE, and bias are, as defined in [backtesting.md](backtesting.md).

## Worked cutoff

Origin `2018-01-10`, horizon 7.

| Row | Verdict |
| --- | --- |
| `gold.daily_sales` where `sale_date = 2018-01-10` | Feature |
| `gold.daily_sales` where `sale_date = 2018-01-11` | Label day, not a feature |
| `gold.product_price_history.average_price` on `2018-01-17` | Future price. Denied |
| `gold.review_trend` where `review_date = 2018-01-09` | Feature |
| `gold.review_trend` where `review_date = 2018-01-12` | Denied |
| Label | `units` on `2018-01-11` through `2018-01-17` |

## Out of scope for the design

- Estimator family, hyperparameters, and training code
- A feature table in Unity Catalog
- Customer-level demand, RFM segments, and ZIP geography
- Pricing optimization and promotion lift
- Writing forecasts back into RetailPulse gold
