"""Print one store-manager decision from a 56-day fixture.

No M5 extract and no warehouse are required. From the repository root:

    python scripts/demo_decision.py
"""

from __future__ import annotations

import sys
from datetime import date, timedelta
from pathlib import Path

START = date(2011, 1, 29)


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(root / "src"))
    from shelfsense.decisions import run_weekly_batch

    rows = [
        {
            "item_id": "FOODS_1_001",
            "store_id": "CA_1",
            "date": START + timedelta(days=offset),
            "sales": 4 + (offset % 7),
        }
        for offset in range(56)
    ]
    layer = run_weekly_batch(rows)
    order = layer.reorder_suggestions[0]
    print(f"model={layer.forecasts[0].model} horizon_days={len(layer.forecasts)}")
    print(f"first_forecast_date={layer.forecasts[0].date.isoformat()}")
    print(f"lead_time_demand={order.lead_time_demand}")
    print(f"sigma_daily={order.sigma_daily}")
    print(f"safety_stock={order.safety_stock}")
    print(f"order_up_to={order.order_up_to}")
    print(f"suggested_order={order.suggested_order}")
    print(f"realized_days={len(layer.forecast_vs_actual)}")
    print(f"item_wape={layer.forecast_error_by_item[0].wape}")
    print(f"drift={layer.forecast_drift.drift}")


if __name__ == "__main__":
    main()
