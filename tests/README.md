# Tests

Unit tests lock the forecasting contract, the M1 long-sales build, the M2 feature table, the M3 backtest, and the M4 decision layer: the 28-day sales embargo, three 28-day folds, baseline and model WAPE, the champion alias, safety stock, and the weekly reorder. They run locally with `pytest`. The M5 extract and a warehouse are not required. `python scripts/demo_decision.py` prints one order from the same rules. The reviewer packet is [docs/portfolio-summary.md](../docs/portfolio-summary.md).

Integration tests start when ShelfSense reads `gold.daily_sales` and `gold.product_price_history` in the RetailPulse workspace. They are not part of platform setup.

```bash
uv run pytest
uv run ruff check .
```
