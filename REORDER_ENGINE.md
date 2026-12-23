# Reorder Engine

**How a 7-day forecast becomes a whole-unit order, a worked example, the service level the rule actually delivered on synthetic data, why it falls short of 95%, and fixes measured on the same data**

> **Evidence boundary.** The reorder rule is **specified** in [decisions.py](src/shelfsense/decisions.py) and locked by 8 tests. The demo was **run** and the coverage checks were **reproduced** on 29 November 2026 on 400 synthetic series over 12 weekly decision dates (4,800 decisions). Synthetic demand is Poisson-like with weekly shape, price, SNAP, and event effects, so real M5 coverage could differ in either direction. No order has ever been placed with this rule.

---

## 1. The rule

```mermaid
flowchart LR
  F[7 daily forecasts<br/>D+1 to D+7] --> LTD[Lead-time demand<br/>sum]
  H[Sales D-27 to D] --> SG[sigma<br/>sample std]
  SG --> SS[Safety stock<br/>z x sigma x sqrt 7]
  LTD --> OUT[Order-up-to]
  SS --> OUT
  OH[On-hand<br/>default 0] --> ORD[Order = ceil<br/>order-up-to minus on-hand]
  OUT --> ORD
```

| Input | Value | Source |
| --- | --- | --- |
| Lead time `L` | 7 days | `LEAD_TIME_DAYS` |
| Service level | 95% | `SERVICE_LEVEL` |
| `z` | 1.64485, the one-sided 95% normal quantile | `Z_95` |
| `sigma` | Sample standard deviation of daily units, `D − 27` to `D` | `daily_sigma` |
| Safety stock | `z × sigma × √L`, 4 dp half-up | `safety_stock` |
| Lead-time demand | Sum of the seven AutoETS forecasts, each clipped at 0 | `reorder_suggestions` |
| Order-up-to | Lead-time demand + safety stock | |
| Suggested order | Ceiling of order-up-to − on-hand, or 0 if that's not positive | `_ceil_units` |

Fewer than two days in the sigma window leaves sigma, safety stock, order-up-to, and the order unset. A constant series has zero safety stock. Suggestions sort by store, then largest order first.

## 2. Worked example

The demo fixture is one item in store `CA_1` selling 4, 5, 6, 7, 8, 9, 10 every week for 56 days ([demo script](docs/demo-script.md)).

| Step | Value |
| --- | --- |
| Lead-time demand | 4 + 5 + … + 10 = **49.0000** |
| sigma over 28 days | **2.0367** |
| Safety stock | 1.64485 × 2.0367 × √7 = **8.8634** |
| Order-up-to | **57.8634** |
| Suggested order | ⌈57.8634 − 0⌉ = **58** |

The forecast is perfect here (closed-week WAPE 0), yet the rule still adds 8.86 units of safety stock. That's the first sign of the problem in section 4: sigma measures how much demand *varies*, including the weekly pattern the forecast already predicts, not how wrong the forecast *is*.

## 3. What it delivered

**Reproduced, 4,800 decisions, on-hand 0:** for each decision, did actual demand fit under the order-up-to level?

| Measure | Result | Target |
| --- | ---: | ---: |
| 7-day demand ≤ forecast alone | 49.5% | — |
| 7-day demand ≤ order-up-to (the rule as built) | **85.5%** | 95% |
| 14-day demand ≤ order-up-to | **24.1%** | 95% |
| Median safety stock as a share of order-up-to | 34.9% | — |

The forecast alone covers about half the weeks, which is what a median-unbiased forecast should do. Safety stock is a third of every order and still leaves the cycle service level ten points short.

## 4. Why it falls short

**[F3](PROJECT_COMPLETION.md#5-findings) (High).** Three modelling choices, two of which the [ML card](docs/ml-card.md) flags as assumptions:

| Choice | Effect |
| --- | --- |
| **sigma is demand spread, not forecast error** | It overstates uncertainty for series with a predictable weekly shape (the demo's 8.86 units) and understates it when the forecast is biased. AutoETS under-forecast by about 4% on this panel, and demand spread doesn't see that |
| **√L assumes independent daily errors** | Forecast errors across a week are correlated: if the level is wrong on Monday it's wrong all week. A persistent level error grows with `L`, not √L, so the buffer is too small |
| **The protection period is L, not R + L** | Orders are weekly (review period R = 7) and arrive after L = 7 days. Stock ordered on `D` must last until the *next* order arrives on `D + 14`. Covering only 7 days gives 24% coverage over the period that matters |

There's also a definitional point to make in an interview: "95% service level" here means a 95% chance of no stockout in the cycle (cycle service level). Retailers often mean fill rate, the share of demand served from stock, which is a different and usually higher number for the same buffer.

## 5. Fixes measured on the same data

Each alternative uses the repository's own AutoETS, refit at each weekly origin, and estimates sigma from that series' own past forecast errors over the previous 8 closed periods:

| Variant | sigma from | Covers | Coverage |
| --- | --- | --- | ---: |
| A. As built | Daily demand, 28 days, × √7 | 7 days | 85.5% |
| B. Forecast error | 7-day total forecast error, last 8 weeks | 7 days | **91.9%** |
| C. Forecast error, R + L | 14-day total forecast error, last 8 origins | 14 days | **92.4%** |

Measuring error at the level of the decision (the 7-day or 14-day total) gets most of the way. The remaining gap comes from estimating a standard deviation from 8 points and assuming normal errors for skewed, small counts. Two ways to close it:

| Approach | How |
| --- | --- |
| Empirical quantile | Order-up-to = forecast + the 95th percentile of past period errors, pooled within a mover segment so slow movers have enough history |
| Probabilistic forecast | Forecast the distribution directly (quantile LightGBM, or a Poisson or negative binomial on the forecast mean for slow movers) and take its 95th percentile |

For a periodic review policy the order-up-to level should be `S = forecast(R + L) + z × σ(R + L)`, and the order is `S − inventory position`, where inventory position is on-hand plus on-order minus backorders.

## 6. Inventory inputs

**[F20](PROJECT_COMPLETION.md#5-findings) (Low).** The rule knows only what the caller passes:

| Missing | Effect | Status in repository |
| --- | --- | --- |
| On-hand | Defaults to 0, so every week orders the full order-up-to. 12,986 units on one synthetic decision date | Acknowledged in the [ML card](docs/ml-card.md) |
| On-order and in-transit | Double-ordering when a previous order hasn't arrived | Not mentioned |
| Case pack, minimum order, shelf capacity | The order is in single units with no cap | Not mentioned |
| Shelf life | Perishable FOODS items can't take a 35% buffer | Not mentioned |

## 7. Speed

`daily_sigma` scans the entire history once for every series. On the 400-series panel the reorder step took **7.3 s** of the decision step's 10.2 s, against 0.8 s for the 400 AutoETS forecasts. Its cost grows with series × rows, which extrapolates to roughly **58 hours** at full M5 size. Grouping history by series once makes it linear. This is part of [F4](FORECASTING_STRATEGY.md#7-scale-and-compute).

## 8. Tests that lock the rule

| Test | Locks |
| --- | --- |
| `test_safety_stock_uses_z_sigma_and_sqrt_lead_time` | The formula |
| `test_reorder_covers_lead_time_demand_plus_safety_stock` | Order-up-to and the ceiling |
| `test_one_observation_leaves_safety_stock_unset` | The two-observation minimum |
| `test_decision_layer_writes_the_four_tables` | Output files and columns |

No test checks a coverage rate. A coverage test on a seeded synthetic panel would have caught F3.

## 9. Related documents

[MONITORING](MONITORING.md) · [MODEL_COMPARISON](MODEL_COMPARISON.md) · Repository: [business case](docs/business-case.md), [forecasting guide](docs/forecasting-guide.md), [ML card](docs/ml-card.md)
