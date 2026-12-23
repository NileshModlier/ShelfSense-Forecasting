# Demo script

Ten minutes. The audience can be a recruiter, a hiring manager, or a store-operations lead. Everything below runs from the repository root with no M5 extract and no Databricks warehouse.

Say this first:

> ShelfSense turns item-store sales into a weekly order. The forecast is not allowed to see the week it is grading, and a model is not called the champion unless it beats a seasonal naive on held-out folds.

## 1. Show the decision, about two minutes

```bash
python scripts/demo_decision.py
```

The fixture is one item in store `CA_1` for 56 days starting 2011-01-29. Sales repeat `4, 5, 6, 7, 8, 9, 10`.

Read the lines in this order:

| Line | What to say |
| --- | --- |
| `horizon_days=7` | The order covers the lead time, one forecast per day. |
| `model=autoets_local` | The weekly scorer is a local additive ETS model, clipped at zero. |
| `lead_time_demand=49.0000` | Those seven days sum to one copy of the weekly pattern, 4 through 10. |
| `sigma_daily` and `safety_stock` | Recent daily spread, scaled by `z × sqrt(7)` at 95%. |
| `suggested_order` | Ceiling of lead-time demand plus safety stock. On-hand was unknown, so it counts as zero. |
| `item_wape=0.0000` | The closed week was forecast from seven days earlier and matched the repeating pattern. |
| `drift=0.0000` | The latest week is no worse than the earlier week. |

On this fixture the safety stock prints as `8.8634`, the order-up-to level as `57.8634`, and the suggested order as `58`.

## 2. Show the leakage test, about two minutes

Open `tests/unit/test_decisions.py` and walk `test_weekly_score_stops_at_the_decision_date_and_covers_seven_days`.

The point to say out loud: a sale of 1,000 units on the day after the decision does not change the seven forecasts. The same file's closed-week test shows the decision day's sales are absent from the forecast that gets compared with that day.

If there is time, open `tests/unit/test_features.py` and point at the embargo: `lag_28` is the newest sales feature, and a gap in the panel still lags by calendar date.

## 3. Show champion selection, about two minutes

Open `src/shelfsense/training.py` at `select_champion`.

Say:

> Pooled WAPE has to be strictly better than seasonal naive. MAE, absolute bias, and the model name break ties. The other model stays a candidate. If both lose to the naive, there is no experiment champion.

Then open `src/shelfsense/governance.py` and show `CHAMPION_APPOINTMENTS_OPEN = False`.

Say:

> That flag is the manual gate for a lakehouse series. The experiment alias does not flip it. A unit test fails if a clean candidate becomes a champion while the flag is false.

## 4. Run the suite, about three minutes

```bash
python -m pytest tests/unit -q
python -m ruff check .
```

Fifty-seven tests cover the long-sales grain, the embargo, the three folds, WAPE, the alias rule, safety stock, and the reorder ceiling. Ruff is clean when the tree matches `pyproject.toml`.

## 5. Close on the boundary, about one minute

Open `docs/architecture.md`.

Say:

> RetailPulse owns what sold. ShelfSense owns the next week and the order. The store series on the lakehouse stays blocked until a real store-day table exists. The Databricks bundle deploys an empty schema. These CSVs and tests are the decision layer you can run today.

## If they ask to see training

Training wants `data/out/sales_features.csv`, which comes from the M5 files in `data/m5/`. Those files are gitignored and are not required for this demo. The training tests in `tests/unit/test_training.py` fit LightGBM and AutoETS on a small panel and check the alias.

## If the safety-stock number moves

The order formula is the contract, not a memorized 58. Recompute `1.64485 × sigma × sqrt(7)` from the printed `sigma_daily`. The suggested order is the ceiling of lead-time demand plus that safety stock when on-hand is zero.
