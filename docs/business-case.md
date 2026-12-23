# Business case

A store manager needs a number of units to order, for a known item, in a known store, before the truck arrives. ShelfSense produces that number from a forecast the same code can defend.

## The decision

Lead time is 7 days. The service level is 95%. The order should cover expected demand over the lead time and a safety buffer for demand that runs hot. It should stay at zero when the shelf already holds enough.

| Piece | Business meaning |
| --- | --- |
| Lead-time demand | Units the forecast expects before the next receipt |
| Safety stock | Extra units so a typical busy week still makes the service level |
| On-hand | Units already in the store. Unknown stock is treated as empty |
| Suggested order | Whole units to buy. Fractional demand rounds up, because a partial unit is not a case the store can skip |

Safety stock is `z × sigma × sqrt(L)`. `z` is 1.64485, the one-sided 95% point of the normal distribution. `sigma` is the sample standard deviation of daily unit sales over the 28 days ending on the decision date. `L` is 7. The square root is the lead time in days, so a longer wait adds buffer more slowly than a straight multiple of `L`.

## Why units

The target is units sold. Revenue moves when price moves, while the shelf still needs the same count of items. RetailPulse already defines revenue with freight excluded. ShelfSense leaves that definition next to the forecast and does not optimize it.

## Why the forecast has to be late on purpose

A model that peeks at the week it is scoring will look accurate in a demo and miss in the store. Sales features stop 28 days before the target date. The weekly score refuses any row dated after the decision date. The week just finished is scored from seven days earlier, then compared with the actuals. That comparison is what the manager can audit on Monday.

## Cost of a wrong order

| Error | What the store feels | What the monitor shows |
| --- | --- | --- |
| Forecast high | Extra units, more holding cost, more risk of aging inventory | Positive bias |
| Forecast low | Empty shelf, lost sales, a missed service level | Negative bias, and a suggested order that was too small |
| A single bad week | One department or one item drives the miss | Weekly WAPE and department accuracy |
| A worsening model | This week is worse than the weeks before it | Positive forecast drift |

WAPE is the headline error because it weights a miss by how many units were actually sold. A one-unit miss on a fast mover matters more than a one-unit miss on a slow mover. MAPE is omitted because many item-days sell nothing, and a percentage of zero is undefined.

## What good means before a model is trusted

Seasonal naive predicts each day with the sales from 28 days earlier. A trained model receives the experiment alias `champion` only when its pooled WAPE on three held-out 28-day folds is strictly lower than that naive. A model that ties the naive, or loses to it, stays a candidate. The manual appointment for a lakehouse series stays closed until a person opens that gate.

## Who uses the output

| Reader | Table |
| --- | --- |
| Store manager | `retail.ml.reorder_suggestions`, largest orders first within the store |
| Planner checking the last week | `retail.ml.forecast_vs_actual` and `retail.ml.forecast_error_by_item` |
| Someone watching the model | Weekly WAPE, forecast drift, department accuracy |

Department comes from `dept_id` or from the category and department prefix on the item id, so FOODS and HOBBIES can be reviewed apart.

## Boundaries

The implemented panel is item and store, from the Walmart M5 layout. RetailPulse gold today can support a national series and a product series. A store series on that lakehouse waits until `gold_store_day_sales` is published. ShelfSense does not invent a store from `seller_id`.

The suggestion is a decision aid. It assumes a 7-day lead time, a 95% service level, and on-hand that the caller supplies. It does not place a purchase order, change a price, or schedule labor.
