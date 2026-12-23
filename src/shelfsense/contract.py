"""Forecast series ShelfSense is allowed to score.

RetailPulse owns the tables. The names below are the published grains in
``docs/gold-layer.md`` and the planned store grain in ``docs/data-contract.md``
of that lakehouse. Nothing here reads Unity Catalog or fits a model.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

# Decision horizons, in days. 7 is the replenishment week. 28 is the planning month.
HORIZONS_DAYS: tuple[int, ...] = (7, 28)

# Days of history required before the first backtest origin, counting the origin.
MIN_HISTORY_DAYS = 56

# Days between acceptance-protocol origins.
ORIGIN_STEP_DAYS = 7

# Item rows. gold.daily_sales.units and gold.product_price_history.units are both COUNT(*).
DECISION_TARGET = "units"

# A missing product-day is a zero once a panel exists. The panel is not built in this phase.
ZERO_FILL_MISSING_PRODUCT_DAYS = True

# Both gold definitions count item rows and drop canceled and unavailable orders.
RECONCILIATION_INVARIANT = (
    "For each sale_date, the sum of gold.product_price_history.units equals gold.daily_sales.units."
)


class SeriesStatus(Enum):
    READY = "ready"
    BLOCKED = "blocked"


@dataclass(frozen=True)
class SeriesContract:
    """One demand series. ``source_table`` is the RetailPulse object ShelfSense will read."""

    series_id: str
    source_table: str
    grain: str
    keys: tuple[str, ...]
    target: str
    companion_measures: tuple[str, ...]
    status: SeriesStatus
    block_reason: str | None = None

    def __post_init__(self) -> None:
        if self.target != DECISION_TARGET:
            raise ValueError(f"{self.series_id} target must be {DECISION_TARGET}")
        if self.status is SeriesStatus.BLOCKED and not self.block_reason:
            raise ValueError(f"{self.series_id} is blocked and needs a reason")
        if self.status is SeriesStatus.READY and self.block_reason:
            raise ValueError(f"{self.series_id} is ready and cannot carry a block reason")


NATIONAL_DAILY = SeriesContract(
    series_id="national_daily_units",
    source_table="gold.daily_sales",
    grain="One purchase date across the published order book",
    keys=("sale_date",),
    target=DECISION_TARGET,
    companion_measures=("orders", "revenue"),
    status=SeriesStatus.READY,
)

PRODUCT_DAILY = SeriesContract(
    series_id="product_daily_units",
    source_table="gold.product_price_history",
    grain="One product on one purchase date",
    keys=("product_id", "sale_date"),
    target=DECISION_TARGET,
    companion_measures=("revenue",),
    status=SeriesStatus.READY,
)

STORE_DAILY = SeriesContract(
    series_id="store_daily_units",
    source_table="gold_store_day_sales",
    grain="One store on one calendar day",
    keys=("store_identifier", "sale_date"),
    target=DECISION_TARGET,
    companion_measures=("revenue",),
    status=SeriesStatus.BLOCKED,
    block_reason=(
        "RetailPulse lists gold_store_day_sales as a planned dataset. "
        "The table is not published, and gold.daily_sales has no store key."
    ),
)

SERIES: tuple[SeriesContract, ...] = (NATIONAL_DAILY, PRODUCT_DAILY, STORE_DAILY)


def ready_series() -> tuple[SeriesContract, ...]:
    """Series whose RetailPulse source is already published."""

    return tuple(series for series in SERIES if series.status is SeriesStatus.READY)


def series_by_id(series_id: str) -> SeriesContract:
    """Return the contracted series, or raise ``KeyError``."""

    for series in SERIES:
        if series.series_id == series_id:
            return series
    raise KeyError(series_id)
