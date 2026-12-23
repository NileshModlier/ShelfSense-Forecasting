"""Point-in-time rules for ShelfSense features.

A feature is known at an origin when its business date is on that origin or
earlier. The target window starts the next day. Tables that have no as-of
date, or that were scored against the end of the dataset, are denied.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from datetime import date, timedelta

from shelfsense.contract import HORIZONS_DAYS

# Gold grains ShelfSense may read. review_trend is a covariate, not a target.
ALLOWED_FEATURE_SOURCES = frozenset(
    {
        "gold.daily_sales",
        "gold.product_price_history",
        "gold.review_trend",
    }
)

# Date column that decides visibility for each allowed source.
VISIBILITY_DATE = {
    "gold.daily_sales": "sale_date",
    "gold.product_price_history": "sale_date",
    "gold.review_trend": "review_date",
}

# Columns on product_price_history that describe the same sales as the target.
# They are usable only on rows whose sale_date is on or before the origin.
CONTEMPORANEOUS_PRICE_COLUMNS = frozenset({"average_price", "min_price", "max_price"})

PII_COLUMNS = frozenset(
    {
        "customer_id",
        "customer_unique_id",
        "customer_zip_code_prefix",
    }
)

# Reasons are the policy. Tests lock the keys and the allow-list.
KNOWN_REJECTIONS: dict[str, str] = {
    "gold.customer_rfm": (
        "Recency is the gap to MAX(purchase_date) over the whole gold build, "
        "and the RFM scores are NTILE ranks on that same build."
    ),
    "gold.seller_delivery": "The table is a full-history aggregate with no as-of date.",
    "gold.customer_geo": "Customer geography is PII and is not a demand feature.",
    "governance.customers_admin": "Governance views are access policy, not features.",
    "governance.customers_analyst": "Governance views are access policy, not features.",
    "governance.customers_regional": "Governance views are access policy, not features.",
    "silver.orders_current": (
        "Order status is already applied in gold. ShelfSense does not re-aggregate orders."
    ),
    "bronze.order_events": "Bronze is the landed payload. ShelfSense reads gold grains only.",
}

ACCEPTANCE_PROTOCOL = "rolling_origin"


def feature_visible(observation_date: date, origin: date) -> bool:
    """Return whether a row dated ``observation_date`` is known at ``origin``."""

    return observation_date <= origin


def target_window(origin: date, horizon_days: int) -> tuple[date, date]:
    """Inclusive target dates: the day after ``origin`` through ``origin + horizon_days``."""

    if horizon_days not in HORIZONS_DAYS:
        allowed = ", ".join(str(day) for day in HORIZONS_DAYS)
        raise ValueError(f"horizon_days must be one of {allowed}")
    return origin + timedelta(days=1), origin + timedelta(days=horizon_days)


def cutoff_violations(observation_dates: Sequence[date], origin: date) -> tuple[date, ...]:
    """Dates that fall after the origin and therefore cannot be features."""

    return tuple(day for day in observation_dates if not feature_visible(day, origin))


def feature_source_denial(table: str) -> str | None:
    """Return why ``table`` cannot be a feature source, or ``None`` when it can."""

    if table in ALLOWED_FEATURE_SOURCES:
        return None
    if table in KNOWN_REJECTIONS:
        return KNOWN_REJECTIONS[table]
    if table.startswith(("governance.", "gold.customer")):
        return "Customer and governance objects are outside the forecast feature set."
    if table.startswith(("silver.", "bronze.")):
        return "ShelfSense reads published gold grains and does not re-aggregate orders."
    return "The table is outside the ShelfSense feature allow-list."


def pii_columns(columns: Iterable[str]) -> tuple[str, ...]:
    """Return contracted PII names present in ``columns``, in input order."""

    return tuple(column for column in columns if column in PII_COLUMNS)


def protocol_permitted(name: str) -> bool:
    """The acceptance split is a rolling origin. Random and k-fold splits are not named."""

    return name == ACCEPTANCE_PROTOCOL
