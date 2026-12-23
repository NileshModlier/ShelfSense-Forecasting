# Data profile

M1 builds `retail.ml.sales_long` from the Walmart M5 Accuracy files. The table is the sales fact. It has no lag, no rolling statistic, and no model score. Event names and SNAP flags stay on `calendar.csv` for the M2 feature table.

The three CSVs are not stored in this repository. Place them under `data/m5/` and run the builder. Until then, `tests/unit/test_sales_long.py` locks the grain on a four-day fixture.

## Sources

| File | Grain | Key | What M1 uses |
| --- | --- | --- | --- |
| `sales_train_evaluation.csv` | One item in one store | `item_id`, `store_id` | Identity columns and `d_1` … `d_N` sales |
| `calendar.csv` | One day | `d` | `date`, `wm_yr_wk` |
| `sell_prices.csv` | One item in one store in one Walmart week | `store_id`, `item_id`, `wm_yr_wk` | `sell_price` |

The evaluation sales file is wide: one row per item-store, and one column per day. The published M5 Accuracy layout is 3,049 items, 10 stores, 30,490 item-store rows, day columns `d_1` through `d_1941`, and a calendar that continues through `d_1969` for the forecast horizon. Those extra calendar days are not sales and do not appear in `sales_long`. `sell_prices` begins the week an item is offered in that store. This profile does not report a local row count for that extract.

Identity columns copied from the sales file are `item_id`, `dept_id`, `cat_id`, `store_id`, and `state_id`. The evaluation `id` column is `{item_id}_{store_id}_evaluation` and is not repeated on the long table.

## Steps

```mermaid
flowchart LR
  wide[sales_train_evaluation]
  long[One row per d_N]
  dated[Join calendar on d]
  priced[Join sell_prices on store item week]
  trimmed[Trim before first sales greater than 0]
  table[retail.ml.sales_long]

  wide --> long
  long --> dated
  dated --> priced
  priced --> trimmed
  trimmed --> table
```

1. **Wide to long.** Each `d_N` column becomes a row. Columns are ordered by `N`, so `d_10` follows `d_9`. A gap, a duplicate day column, or a first column other than `d_1` fails the build. `sales` is an integer.
2. **Calendar join.** `d` matches `calendar.d` and adds `date` and `wm_yr_wk`. A sales day with no calendar row fails the build. A repeated `d` in the calendar fails the build.
3. **Price join.** `store_id`, `item_id`, and `wm_yr_wk` match `sell_prices`. A repeated price key fails the build. A week with no price leaves `sell_price` null and keeps the row.
4. **Launch-date trimming.** For each item and store, the launch date is the first `date` with `sales > 0`. Earlier rows are removed, including zeros. The launch day stays. Zeros after launch stay. An item-store that never sells has no launch date and contributes no rows.

A price on a pre-launch week does not keep that week. Launch is the first positive sales day, not the first priced week.

## Output

Warehouse name: `retail.ml.sales_long`.

| Column | Type | Source |
| --- | --- | --- |
| `item_id` | string | sales |
| `dept_id` | string | sales |
| `cat_id` | string | sales |
| `store_id` | string | sales |
| `state_id` | string | sales |
| `d` | string | sales day column, such as `d_3` |
| `date` | date | calendar |
| `wm_yr_wk` | integer | calendar |
| `sales` | integer | sales day cell |
| `sell_price` | decimal, null when the week has no price | sell_prices |

Grain: one row per `item_id`, `store_id`, and `date`. That key is the product-day. Two stores selling the same item on the same date are two rows.

The local file written by the builder is `data/out/sales_long.csv`. Load that file into `retail.ml.sales_long`. The Databricks bundle still creates only the empty `shelfsense` schema. It does not create catalog `retail` or schema `ml`.

```bash
python -m shelfsense.sales_long
```

The command prints rows, series, priced rows, price coverage, and the duplicate count. A duplicate product-day removes the partial file and exits with an error. Missing inputs exit before a file is written.

## Invariants

| Check | Rule |
| --- | --- |
| Duplicate product-days | `item_id`, `store_id`, `date` is unique. Duplicate calendar days, price keys, or sales series fail the build |
| Spot check | A wide cell survives with its department, category, state, calendar date, Walmart week, unit sales, and that store's price |
| Price coverage | Priced rows divided by rows, after trimming. A missing week stays in the denominator with a null price. Another store's price does not attach |
| Launch trimming | Leading zeros are gone. The first positive day and later zeros remain. An all-zero series is absent |

Price coverage is quantized to four decimal places, half up. An empty table has no coverage.

## Illustration

The unit fixture has three item-store rows and four days. `d_1` through `d_3` are Walmart week `11101` (`2011-01-29` through `2011-01-31`). `d_4` is week `11102` (`2011-02-05`). `CA_2` lists `FOODS_1_001` at `9.99` in week `11101`; that price does not attach to `CA_1`.

| Series | Days | Result |
| --- | --- | --- |
| `FOODS_1_001` at `CA_1`, sales `0, 0, 4, 0` | Launch on `d_3` | `d_3` sales 4 at `2.00`, `d_4` sales 0 at `2.50` |
| `HOBBIES_1_008` at `CA_1`, sales `2, 0, 0, 1` | Launch on `d_1` | Four rows. `d_4` has a null price because week `11102` has no hobbies price |
| `HOUSEHOLD_1_001` at `TX_1`, sales `0, 0, 0, 0` | No launch | No rows |

The fixture table has 6 rows, 2 series, 5 priced rows, and price coverage `0.8333`. Dates run from `2011-01-29` through `2011-02-05`. Duplicate product-days: 0. These figures describe the fixture, not the full M5 extract.

## Out of scope

- Lags, rolling means, calendar events, and SNAP flags, which M2 adds to `retail.ml.sales_features`
- A fitted model. M2 scores only the seasonal-naive and 28-day moving-average baselines
- Rows for `d_1942` through `d_1969`
- Rebuilding RetailPulse gold
