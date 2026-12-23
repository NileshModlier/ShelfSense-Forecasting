# Forecasting strategy

ShelfSense exists because RetailPulse stops at published facts. The lakehouse answers what sold. ShelfSense will answer how many item units to expect next, on the grains RetailPulse has actually published.

Pricing optimization, promotion lift, and a forecast model stay out of the lakehouse. They are named as out of scope in the RetailPulse business context. This repository owns the forecast, and only the forecast.

## The operating decision

Store operations and merchandising need a unit number for the next week and the next four weeks, produced after the daily RetailPulse refresh. The number is item units, not revenue and not orders.

Revenue stays beside the forecast so a reader can see the RetailPulse definition, which is the sum of item price with freight excluded. It is not the quantity the forecast is judged on. A higher price would improve a revenue score while the replenishment quantity was unchanged.

The published book is the Olist order grain that RetailPulse rolled into gold:

| Need | Published fact | ShelfSense series |
| --- | --- | --- |
| How many units sell on a day? | `gold.daily_sales` | `national_daily_units` |
| How many units does each product sell on a day? | `gold.product_price_history` | `product_daily_units` |
| How many units does each store sell on a day? | Planned `gold_store_day_sales`, not published | `store_daily_units`, blocked |

`gold.daily_sales` has no store and no product. Treating it as a store forecast would invent a grain. `seller_id` on delivery facts is a seller, and `gold.seller_delivery` has no date. Neither becomes a store series.

## Sequence

| Phase | Outcome | Status |
| --- | --- | --- |
| Platform setup | Series, cutoff, backtest calendar, empty schema, registry gates | Done |
| M1 | `retail.ml.sales_long` from the Walmart M5 files | Done |
| M2 | Leak-free feature table and the two baselines | Done |
| M3 | LightGBM, AutoETS, results matrix, experiment alias | Done |
| M4 | Weekly 7-day score, error tables, reorder suggestions | Done |
| Manual champion | A person appoints one lakehouse series and horizon | Closed |

Querying `gold` still has to use the allow-list and stop at the origin. A lakehouse candidate still has to clear `candidate_blockers`. `CHAMPION_APPOINTMENTS_OPEN` stays false, so that manual appointment stays closed. The M5 experiment alias is a separate mark: it is awarded only when pooled WAPE beats seasonal naive.

## What a later model has to beat

On every rolling origin, for each ready series and each of the 7-day and 28-day horizons:

- WAPE below the seasonal-naive reference
- MAE and bias reported beside WAPE
- The same RetailPulse table version and git SHA recorded on the run

A win on one horizon, or on one series, does not appoint a champion for the other. The store series is not part of the comparison until RetailPulse publishes `gold_store_day_sales`.

On the lakehouse calendar, the seasonal-naive reference uses the unit value from seven days earlier, and zero when that lag does not exist. On the M5 panel, seasonal naive is `lag_28`, the same embargo the features use. Both bars use the WAPE, bias, and MAE formulas in `shelfsense.backtest`. `select_champion` enforces the M5 comparison.

## Demand shape

National days are a dense daily series. Product-days are sparse. The panel rule is that a product with no row on a date inside the history or the horizon contributes zero units. Dropping those dates would score a different, easier series.

A product that has never sold on or before the origin is a cold start. Its reference is zero. Borrowing that product's later sales, or the dataset-wide average computed through the end of gold, is leakage. A richer cold-start rule can be added in phase 2 only if it uses information dated on or before the origin.

## Hierarchy

Product units and national units come from the same item rows. Summing `gold.product_price_history.units` by `sale_date` should match `gold.daily_sales.units`. Phase 2 checks that invariant on the warehouse. Forecasts are not forced to reconcile in phase 2 or phase 3. Reconciliation is a separate decision after both series have a reference score.

## Users

The decision files are aggregates of units. Retail Admin, Analyst, and Regional Manager can be granted them under the same role names RetailPulse already uses. The grant is not applied, because the bundle creates `shelfsense` and no table. A Regional Manager's store cut waits on the blocked series. Person identifiers and ZIP prefixes stay in RetailPulse governance and are not copied into a feature list.

## Freshness

The RetailPulse refresh is daily. The live origin moves when that refresh succeeds. ShelfSense does not run an intraday forecast, and it does not refresh gold itself.

## Out of scope

- Rebuilding order lines from bronze or silver
- Customer-level demand, RFM, and delivery-time forecasts
- Review score as a target
- Promotion response, until RetailPulse publishes a promotion calendar with a decision-visible date
- Reverse ETL into a point-of-sale system
- Checking fitted binaries into git. They stay gitignored under `ml/models/`
