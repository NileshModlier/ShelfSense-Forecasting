"""Acceptance calendar and the scores a later forecast must report.

``rolling_origins`` chooses decision dates. The metric functions score a
forecast that already exists. They do not produce one.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

from shelfsense.contract import HORIZONS_DAYS, MIN_HISTORY_DAYS, ORIGIN_STEP_DAYS

RATE = Decimal("0.0001")
Number = int | Decimal


def rolling_origins(
    first_sale: date,
    last_sale: date,
    *,
    horizon_days: int,
    min_history_days: int = MIN_HISTORY_DAYS,
    step_days: int = ORIGIN_STEP_DAYS,
) -> tuple[date, ...]:
    """Origins that have ``min_history_days`` of history and a full target window.

    History includes the origin. The last origin is ``last_sale - horizon_days``,
    so every target day has an actual. The first origin is
    ``first_sale + min_history_days - 1``. Further origins step by ``step_days``.
    """

    if horizon_days not in HORIZONS_DAYS:
        allowed = ", ".join(str(day) for day in HORIZONS_DAYS)
        raise ValueError(f"horizon_days must be one of {allowed}")
    if min_history_days < 1 or step_days < 1:
        raise ValueError("min_history_days and step_days must be positive")
    if last_sale < first_sale:
        raise ValueError("last_sale is before first_sale")

    first_origin = first_sale + timedelta(days=min_history_days - 1)
    last_origin = last_sale - timedelta(days=horizon_days)
    if first_origin > last_origin:
        return ()

    origins: list[date] = []
    cursor = first_origin
    while cursor <= last_origin:
        origins.append(cursor)
        cursor += timedelta(days=step_days)
    return tuple(origins)


def mae(actual: Sequence[Number], predicted: Sequence[Number]) -> Decimal | None:
    """Mean absolute error. An empty pair has no score."""

    errors = _absolute_errors(actual, predicted)
    if not errors:
        return None
    return _quantize(sum(errors, Decimal(0)) / Decimal(len(errors)))


def bias(actual: Sequence[Number], predicted: Sequence[Number]) -> Decimal | None:
    """Mean of predicted minus actual. Positive means the forecast was high."""

    pairs = _pairs(actual, predicted)
    if not pairs:
        return None
    signed = [predicted_value - actual_value for actual_value, predicted_value in pairs]
    return _quantize(sum(signed, Decimal(0)) / Decimal(len(signed)))


def wape(actual: Sequence[Number], predicted: Sequence[Number]) -> Decimal | None:
    """Sum of absolute errors divided by the sum of actuals.

    The score is ``None`` when the actuals sum to zero, which is the honest
    result for an all-zero window. MAPE is not defined here because product-days
    are often zero.
    """

    pairs = _pairs(actual, predicted)
    if not pairs:
        return None
    denominator = sum((actual_value for actual_value, _ in pairs), Decimal(0))
    if denominator == 0:
        return None
    numerator = sum(
        (abs(predicted_value - actual_value) for actual_value, predicted_value in pairs),
        Decimal(0),
    )
    return _quantize(numerator / denominator)


def _pairs(actual: Sequence[Number], predicted: Sequence[Number]) -> list[tuple[Decimal, Decimal]]:
    if len(actual) != len(predicted):
        raise ValueError("actual and predicted must have the same length")
    return [
        (_decimal(left), _decimal(right))
        for left, right in zip(actual, predicted, strict=True)
    ]


def _absolute_errors(actual: Sequence[Number], predicted: Sequence[Number]) -> list[Decimal]:
    return [abs(predicted_value - actual_value) for actual_value, predicted_value in _pairs(actual, predicted)]


def _decimal(value: Number) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(value)


def _quantize(value: Decimal) -> Decimal:
    return value.quantize(RATE, rounding=ROUND_HALF_UP)
