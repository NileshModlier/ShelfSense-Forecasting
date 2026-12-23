# Feature Engineering

**How the long sales fact is built, every feature in `retail.ml.sales_features` and how it's computed, what a Unity Catalog time-series feature table would change, and the features a forecasting team would add next**

> **Evidence boundary.** The long-sales build and the feature table are **specified** in [sales_long.py](src/shelfsense/sales_long.py) and [features.py](src/shelfsense/features.py), locked by 15 unit tests, and **reproduced** on 157,773 synthetic rows on 29 November 2026. The "feature table" is a CSV with a primary key enforced in Python. **No Unity Catalog feature table exists**. The mapping in section 6 is a design, checked against Databricks documentation but not built.

---

## 1. From wide M5 to a long fact

```mermaid
flowchart LR
  W[sales_train_evaluation<br/>one row per series,<br/>d_1 ... d_1941] --> L[melt to one row<br/>per series and day]
  L --> C[join calendar on d<br/>date, wm_yr_wk]
  C --> P[join sell_prices on<br/>store, item, week]
  P --> T[trim days before<br/>first sale]
  T --> SL[(sales_long)]
```

| Rule | Behaviour | Failure |
| --- | --- | --- |
| Day columns | `d_1` to `d_N` in numeric order, so `d_10` follows `d_9` | A gap, a duplicate, or a first column other than `d_1` fails the build |
| Calendar join | Adds `date` and `wm_yr_wk` | A sales day with no calendar row, or a repeated `d`, fails |
| Price join | Store, item, Walmart week | A repeated price key fails. A missing week keeps the row with a null price |
| Launch trim | Drops days before the first positive sale, and series that never sell | See [F13](LEAKAGE_POLICY.md#6-residual-leaks) |
| Grain | One row per `item_id`, `store_id`, `date` | A duplicate product-day removes the partial file and exits |

Columns: `item_id`, `dept_id`, `cat_id`, `store_id`, `state_id`, `d`, `date`, `wm_yr_wk`, `sales`, `sell_price`. The [data profile](docs/data-profile.md) documents each one.

On the synthetic panel, 400 series × 420 days became 157,773 rows after trimming. The step took 1.1 seconds and 51 MB.

## 2. The feature table

`build_features` emits one row per sales-long row, keyed by `(item_id, store_id, date)`.

| Column | Type | Definition | Known at |
| --- | --- | --- | --- |
| `item_id`, `store_id`, `date` | Key | The series and the target date | — |
| `sales` | Integer | Units sold on `date`. **The label**, kept in the table | Target day |
| `lag_28` | Integer | Sales on `date − 28` | Cutoff |
| `lag_35` | Integer | Sales on `date − 35` | Cutoff |
| `lag_56` | Integer | Sales on `date − 56` | Cutoff |
| `mean_7_lag28` | Decimal, 4 dp | Mean of the 7 days ending on the cutoff | Cutoff |
| `mean_28_lag28` | Decimal, 4 dp | Mean of the 28 days ending on the cutoff | Cutoff |
| `std_28_lag28` | Decimal, 4 dp | Sample standard deviation (divisor `n − 1`) of those 28 days | Cutoff |
| `price_vs_4wk` | Decimal, 4 dp | Price on `date` ÷ mean price on the 28 days ending on the cutoff, minus 1 | Cutoff and target day |
| `sell_price` | Decimal | Posted price on `date` | Target day |
| `day_of_week` | Integer | M5 `wday`: 1 is Saturday, 7 is Friday | Target day |
| `snap` | 0 or 1 | SNAP flag for the series' state on `date` | Target day |
| `event_flags` | Bit mask | Cultural 1, National 2, Religious 4, Sporting 8, from both event columns | Target day |

LightGBM uses the 11 columns from `lag_28` to `event_flags`. `sales` is excluded and `_guard_fold` enforces it. An unknown event type fails the build instead of becoming 0.

## 3. How it's computed

Each series is placed on a dense day index from its first to last date. Missing days are `None`. Prefix sums of count, total, and sum of squares give any window's mean and variance in constant time. A window returns a value only when every day in it was observed.

| Design choice | Why it's good | Cost |
| --- | --- | --- |
| Calendar-day lags | A gap can't shift a lag onto the wrong day | Needs a dense index per series |
| Decimal arithmetic, half-up to 4 dp | Reproducible values that round-trip through CSV exactly | Slow, and about 1.7 KB of memory per row ([F4](FORECASTING_STRATEGY.md#7-scale-and-compute)) |
| Null instead of a partial window | No silent averaging over fewer days | New series have null features for 28 to 56 days |
| Sample standard deviation | Unbiased variance for a window | — |

On 400 synthetic series this step took 3.8 seconds and 280 MB at peak. At 800 series, 547 MB.

## 4. Baselines from the same table

The two baselines are features, so they obey the embargo by construction:

| Baseline | Prediction | Scored rows |
| --- | --- | --- |
| Seasonal naive | `lag_28` | Rows where `lag_28` isn't null |
| 28-day moving average | `mean_28_lag28` | Rows where the full 28-day window exists |

Because each baseline skips its own null rows while the trained models score every row, the four models aren't scored on the same rows. On the synthetic panel all series were old enough for that not to matter. On a panel with recent launches it did ([F6](MODEL_COMPARISON.md#5-is-the-comparison-fair)).

## 5. Horizon and the embargo

The embargo fixes the gap between a feature and its target at 28 days or more. That suits a 28-day backtest. For the 7-day order it's wasteful: a forecast made on `D` for `D + 3` could use sales through `D`, but these features stop at `D − 25`.

| Approach | How | Trade-off |
| --- | --- | --- |
| Current | One feature set, every feature at least 28 days old | Simple, legal for 1 to 28 days, loses the most recent 3 weeks for short horizons |
| Horizon-specific models | One model per horizon `h`, features ending at `T − h` | 7 models for a week. Most accurate |
| Horizon as a feature | Rows for every (origin, `h`) pair, features ending at the origin, `h` as an input | One model, a much larger training set |
| Recursive | Predict `D+1`, feed it back as a lag | One model, but errors compound |

The top M5 entries mixed recursive and non-recursive LightGBM models. Any of the three would also fix [F1](MODEL_COMPARISON.md#6-from-champion-to-order), because it requires building feature rows for future dates.

## 6. As a Unity Catalog feature table (not built)

These facts are from Databricks documentation, checked on 29 November 2026:

| Fact | Consequence for ShelfSense |
| --- | --- |
| In Unity Catalog, a table with a `TIMESERIES` primary key column is a time-series feature table, for example `PRIMARY KEY (user_id, event_timestamp TIMESERIES)` | Key would be `(item_id, store_id, date TIMESERIES)` |
| The timestamp key can be `TimestampType` or `DateType`. The table can't have partition columns | `date` works as it is. Use liquid clustering, which Databricks recommends, instead of partitioning |
| A lookup with `timestamp_lookup_key` returns the latest feature values at or before that timestamp, or null when there are none | Point-in-time joins come for free |
| On Databricks Runtime 13.3 LTS and above, any Unity Catalog Delta table with primary keys and timestamp keys can be used as a feature table | No separate feature-store object is needed |
| Primary key constraints in Unity Catalog are informational, not enforced | Keep the duplicate check that `write_feature_table` does today |

A sketch of the table definition:

```sql
CREATE TABLE main.shelfsense.sales_features (
  item_id STRING NOT NULL,
  store_id STRING NOT NULL,
  date DATE NOT NULL,
  lag_28 INT, lag_35 INT, lag_56 INT,
  mean_7_lag28 DECIMAL(18,4), mean_28_lag28 DECIMAL(18,4), std_28_lag28 DECIMAL(18,4),
  price_vs_4wk DECIMAL(18,4),
  CONSTRAINT sales_features_pk PRIMARY KEY (item_id, store_id, date TIMESERIES)
) CLUSTER BY (store_id, item_id, date);
```

**[F14](PROJECT_COMPLETION.md#5-findings) (Low).** Two properties of today's table would bite as soon as it became a feature table:

| Property | Risk | Fix |
| --- | --- | --- |
| The label `sales` is a column | A lookup that doesn't name its features returns every non-key column, which would hand the target day's sales to the model | Keep labels out of feature tables. Name `feature_names` explicitly in every `FeatureLookup` |
| Rows exist only for dates with sales | There's nothing to look up for `D + 1` to `D + 7`, so the table can't serve the weekly order | Store "as of" statistics keyed by the cutoff date, and look them up at `T − h` |

The second fix also changes the design for the better. If the table stores, for each series and day, the statistics *ending* on that day (`sales`, mean of the last 7 and 28 days, and so on), the horizon is chosen at lookup time rather than baked into the columns:

```python
from databricks.feature_engineering import FeatureEngineeringClient, FeatureLookup
from pyspark.sql import functions as F

fe = FeatureEngineeringClient()
labels = labels.withColumn("cutoff_date", F.date_sub("date", horizon_days))
training_set = fe.create_training_set(
    df=labels,                       # item_id, store_id, date, cutoff_date, sales
    feature_lookups=[
        FeatureLookup(
            table_name="main.shelfsense.sales_asof",
            lookup_key=["item_id", "store_id"],
            timestamp_lookup_key="cutoff_date",
            feature_names=["units_asof", "mean_7_asof", "mean_28_asof", "std_28_asof"],
        ),
    ],
    label="sales",
    exclude_columns=["cutoff_date"],
)
```

Calendar, SNAP, event, and price features belong to the target day, not to the series history, so they'd come from a separate table keyed by date (and by store and item for price), looked up at `date`.

## 7. Features worth adding

| Feature | Why | Leakage rule |
| --- | --- | --- |
| Item, department, store as categorical features | Lets the global model learn level differences between series. Today two series with the same recent sales get the same forecast ([F18](MODEL_COMPARISON.md#7-lightgbm-configuration)) | Static, so safe |
| `lag_364` and year-over-year means | Annual seasonality: holidays, back to school | Older than any horizon |
| Days since last sale, zero-run length, share of zero days in 28 | Intermittency signals for slow movers ([F10](FORECASTING_STRATEGY.md#5-sparse-and-intermittent-demand)) | End on the cutoff |
| Rolling means at department and store level | Shared shocks such as a store closure | End on the cutoff |
| Price change versus last week, promotion depth | M5 demand reacts strongly to price | Known only if the price plan is (see [F19](LEAKAGE_POLICY.md#6-residual-leaks)) |
| Days to and from the next event | Demand moves before Thanksgiving and after paydays | Calendar, safe |

## 8. Related documents

[LEAKAGE_POLICY](LEAKAGE_POLICY.md) · [MODEL_COMPARISON](MODEL_COMPARISON.md) · Repository: [data profile](docs/data-profile.md), [ML card](docs/ml-card.md), [forecasting guide](docs/forecasting-guide.md)
