# Leakage policy

A feature is known at the origin or it is not a feature. The label occupies the days after the origin. `shelfsense.leakage` is the check. This document is the reason for each denial.

RetailPulse gold is a full rebuild. Several published tables are correct as executive facts and unusable as historical features, because their definition looks at the end of the dataset.

## Cutoff

For origin `T`:

| Use | Allowed dates |
| --- | --- |
| Feature | Business date `<= T` |
| Label for horizon `h` | `T+1` through `T+h`, inclusive |
| `h` | 7 or 28 |

`feature_visible` implements the first row. `target_window` implements the second. A date equal to the origin is visible. The next day is a label day for every contracted horizon.

Visibility dates:

| Table | Column |
| --- | --- |
| `gold.daily_sales` | `sale_date` |
| `gold.product_price_history` | `sale_date` |
| `gold.review_trend` | `review_date` |

Price columns on the product table (`average_price`, `min_price`, `max_price`) describe the sales of that same `sale_date`. A price on a label day is future information. A price on or before the origin is a lag.

Calendar fields derived from the label date, such as day of week, are known without demand. They are allowed. A lag that reaches into the label window is not.

## Allow-list

| Table | Role |
| --- | --- |
| `gold.daily_sales` | National series and its lags |
| `gold.product_price_history` | Product series, lagged units, lagged revenue, lagged price |
| `gold.review_trend` | Covariate, filtered by `review_date` |

Any other table is denied. `feature_source_denial` returns the reason. Ready series in `shelfsense.contract` must sit on this list. The blocked store table must not.

## Denied published tables

| Table | Why it leaks or does not belong |
| --- | --- |
| `gold.customer_rfm` | `recency_days` is `DATEDIFF(MAX(purchase_date), last_purchase_date)` across the whole gold build. `r_score`, `f_score`, and `m_score` are `NTILE` ranks on that same build. A historical origin would see customers and ranks that depend on later purchases. |
| `gold.seller_delivery` | One row per seller for the full history. There is no as-of date. |
| `gold.customer_geo` | One row per `customer_id`, with state and ZIP prefix. It is PII, and it is not a demand grain. |
| `governance.customers_admin` | Access-policy view |
| `governance.customers_analyst` | Access-policy view |
| `governance.customers_regional` | Access-policy view |
| `silver.orders_current` | Current order status is already applied in gold. A second aggregation would fork the canceled and unavailable rule. |
| `bronze.order_events` | Landed payload, not a feature grain |

`customer_id`, `customer_unique_id`, and `customer_zip_code_prefix` are blocked column names even if they appear on an otherwise allowed table. `pii_columns` is that list, matching the RetailPulse governance tags.

## Splits

The acceptance protocol is `rolling_origin`. Each origin trains on rows dated on or before itself and scores only its own target window.

These splits are not protocols:

| Split | Why it is denied |
| --- | --- |
| Random row split | Puts a later day in training and an earlier day in evaluation |
| K-fold over days or products | Same failure, repeated |
| One holdout cut | A single origin. The acceptance calendar is the full `rolling_origins` set |

`protocol_permitted` returns true only for `rolling_origin`.

## Fitting inside an origin

When a later phase fits a transform, it fits on the training rows of that origin. The fit includes lags, encodings, and any scale. It excludes the target window and every later origin. A transform fit on the full gold table, then applied to an earlier origin, is leakage even when each raw column was allowed.

Global facts that use the end of the sample are in the same class as `gold.customer_rfm`. Examples: a product's first-ever sale date computed through the end of gold, a mean units by product computed through the end of gold, and a target encoding fit on the label.

## Labels that must not be rebuilt

Gold already drops `canceled` and `unavailable` from sales and price history. ShelfSense uses those published `units` values as the label. Rebuilding units from `silver.orders_current` or from order-item files is a second definition, and it is denied.

Missing product-days are zeros. Filling them from a future observation, or dropping them, changes the label.

## Promotions

RetailPulse has not published a promotion table. When it does, an offer is a feature only if the date a planner could have known it is on or before the origin. An uplift estimated from units inside the target window is a label, not a feature.

## Attestation

A candidate request carries `leakage_attested`. The attestation means a person checked the feature list against this document and against `cutoff_violations` for the run's origins. The flag does not replace the code checks. `candidate_blockers` still rejects denied sources, blocked names, and a protocol other than `rolling_origin`.
