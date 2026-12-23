"""M4 store-manager decisions from a weekly forecast batch.

The batch scores the next 7 days, the lead time. Safety stock is
``z × sigma × sqrt(L)`` at a 95% service level. ``sigma`` is the sample
standard deviation of daily unit sales over the 28 days ending on the
decision date. Suggested orders cover lead-time demand plus safety stock,
minus units already on hand. Unknown on-hand is treated as zero.
"""

from __future__ import annotations

import csv
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_CEILING, ROUND_HALF_UP, Decimal
from pathlib import Path

from shelfsense.backtest import bias, mae, wape
from shelfsense.ets import autoets_forecast
from shelfsense.features import RATE, sales_feature_sources
from shelfsense.training import MODEL_AUTOETS, department_id

LEAD_TIME_DAYS = 7
SERVICE_LEVEL = Decimal("0.95")
Z_95 = Decimal("1.64485")
SIGMA_WINDOW_DAYS = 28

FORECASTS_TABLE = "retail.ml.forecasts"
FORECAST_VS_ACTUAL_TABLE = "retail.ml.forecast_vs_actual"
FORECAST_ERROR_BY_ITEM_TABLE = "retail.ml.forecast_error_by_item"
REORDER_SUGGESTIONS_TABLE = "retail.ml.reorder_suggestions"

DEFAULT_SALES_PATH = Path("data/out/sales_long.csv")
DEFAULT_OUTPUT_DIR = Path("data/out")


@dataclass(frozen=True)
class ForecastRow:
    """One daily forecast inside the lead-time window."""

    item_id: str
    store_id: str
    date: date
    decision_date: date
    model: str
    forecast: Decimal


@dataclass(frozen=True)
class ForecastActual:
    """A forecast joined to the unit sales that actually happened."""

    item_id: str
    store_id: str
    date: date
    forecast: Decimal
    actual: int
    error: Decimal
    abs_error: Decimal


@dataclass(frozen=True)
class ItemError:
    """Accuracy for one item in one store."""

    item_id: str
    store_id: str
    department: str
    rows: int
    wape: Decimal | None
    bias: Decimal | None
    mae: Decimal | None


@dataclass(frozen=True)
class ReorderSuggestion:
    """Units to order so the lead time is covered at the service level."""

    item_id: str
    store_id: str
    department: str
    decision_date: date
    lead_time_days: int
    service_level: Decimal
    z: Decimal
    sigma_daily: Decimal | None
    safety_stock: Decimal | None
    lead_time_demand: Decimal
    on_hand: Decimal
    order_up_to: Decimal | None
    suggested_order: int | None


@dataclass(frozen=True)
class WeeklyWape:
    """WAPE for one Monday-start week of realized forecasts."""

    week_start: date
    wape: Decimal | None
    rows: int


@dataclass(frozen=True)
class ForecastDrift:
    """Latest week WAPE minus the mean WAPE of the earlier weeks."""

    latest_week: date | None
    latest_wape: Decimal | None
    prior_wape: Decimal | None
    drift: Decimal | None


@dataclass(frozen=True)
class DepartmentAccuracy:
    """WAPE for one department across realized forecasts."""

    department: str
    wape: Decimal | None
    rows: int


@dataclass(frozen=True)
class DecisionLayer:
    """The four decision tables plus the weekly monitor."""

    forecasts: tuple[ForecastRow, ...]
    forecast_vs_actual: tuple[ForecastActual, ...]
    forecast_error_by_item: tuple[ItemError, ...]
    reorder_suggestions: tuple[ReorderSuggestion, ...]
    weekly_wape: tuple[WeeklyWape, ...]
    forecast_drift: ForecastDrift
    department_accuracy: tuple[DepartmentAccuracy, ...]


def safety_stock(sigma: Decimal, *, lead_time_days: int = LEAD_TIME_DAYS) -> Decimal:
    """``z × sigma × sqrt(L)`` at the 95% service level."""

    if lead_time_days < 1:
        raise ValueError("lead time must be positive")
    scale = Decimal(lead_time_days).sqrt()
    return _quantize(Z_95 * sigma * scale)


def score_week(
    history: Sequence[Mapping[str, object]],
    decision_date: date,
    *,
    model: str = MODEL_AUTOETS,
    forecaster=None,
) -> tuple[ForecastRow, ...]:
    """Forecast the 7 days after ``decision_date``.

    Rows dated after the decision date are ignored. Each series receives one
    forecast per lead-time day.
    """

    visible = [row for row in history if _as_date(row["date"]) <= decision_date]
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in visible:
        grouped[_key(row)].append(row)
    forecasts: list[ForecastRow] = []
    for key in sorted(grouped):
        ordered = sorted(grouped[key], key=lambda row: _as_date(row["date"]))
        values = [float(row["sales"]) for row in ordered]
        if forecaster is not None:
            raw = forecaster(ordered, LEAD_TIME_DAYS)
        else:
            raw = autoets_forecast(values, LEAD_TIME_DAYS).values
        if len(raw) < LEAD_TIME_DAYS:
            raise ValueError("forecaster returned fewer than 7 days")
        item_id, store_id = key
        for step in range(1, LEAD_TIME_DAYS + 1):
            forecasts.append(
                ForecastRow(
                    item_id=item_id,
                    store_id=store_id,
                    date=decision_date + timedelta(days=step),
                    decision_date=decision_date,
                    model=model,
                    forecast=_quantize(max(Decimal(0), Decimal(str(raw[step - 1])))),
                )
            )
    return tuple(forecasts)


def compare_forecasts(
    forecasts: Sequence[ForecastRow],
    actuals: Sequence[Mapping[str, object]],
) -> tuple[ForecastActual, ...]:
    """Join forecasts to actual unit sales. Days without an actual are omitted."""

    observed = {
        (_key(row), _as_date(row["date"])): int(str(row["sales"]))
        for row in actuals
    }
    compared: list[ForecastActual] = []
    for forecast in forecasts:
        key = ((forecast.item_id, forecast.store_id), forecast.date)
        if key not in observed:
            continue
        actual = observed[key]
        error = forecast.forecast - Decimal(actual)
        compared.append(
            ForecastActual(
                item_id=forecast.item_id,
                store_id=forecast.store_id,
                date=forecast.date,
                forecast=forecast.forecast,
                actual=actual,
                error=_quantize(error),
                abs_error=_quantize(abs(error)),
            )
        )
    compared.sort(key=lambda row: (row.store_id, row.item_id, row.date))
    return tuple(compared)


def forecast_error_by_item(
    comparisons: Sequence[ForecastActual],
    history: Sequence[Mapping[str, object]],
) -> tuple[ItemError, ...]:
    """WAPE, bias, and MAE for each item in each store."""

    grouped: dict[tuple[str, str], list[ForecastActual]] = defaultdict(list)
    for row in comparisons:
        grouped[(row.item_id, row.store_id)].append(row)
    departments = _departments(history)
    rows: list[ItemError] = []
    for key in sorted(grouped):
        pairs = grouped[key]
        actual = [row.actual for row in pairs]
        predicted = [row.forecast for row in pairs]
        rows.append(
            ItemError(
                item_id=key[0],
                store_id=key[1],
                department=departments.get(key, department_id({"item_id": key[0]})),
                rows=len(pairs),
                wape=wape(actual, predicted),
                bias=bias(actual, predicted),
                mae=mae(actual, predicted),
            )
        )
    return tuple(rows)


def reorder_suggestions(
    forecasts: Sequence[ForecastRow],
    history: Sequence[Mapping[str, object]],
    decision_date: date,
    on_hand: Mapping[tuple[str, str], Decimal] | None = None,
) -> tuple[ReorderSuggestion, ...]:
    """Order-up-to quantity for the 7-day lead time, minus units on hand."""

    demand: dict[tuple[str, str], Decimal] = defaultdict(lambda: Decimal(0))
    for forecast in forecasts:
        if forecast.decision_date != decision_date:
            continue
        demand[_series(forecast)] += forecast.forecast
    departments = _departments(history)
    stock = on_hand or {}
    suggestions: list[ReorderSuggestion] = []
    for key in sorted(demand):
        sigma = daily_sigma(history, key, decision_date)
        held = stock.get(key, Decimal(0))
        lead_demand = _quantize(demand[key])
        if sigma is None:
            cushion = None
            target = None
            order = None
        else:
            cushion = safety_stock(sigma)
            target = _quantize(lead_demand + cushion)
            order = _ceil_units(target - held)
        suggestions.append(
            ReorderSuggestion(
                item_id=key[0],
                store_id=key[1],
                department=departments.get(key, department_id({"item_id": key[0]})),
                decision_date=decision_date,
                lead_time_days=LEAD_TIME_DAYS,
                service_level=SERVICE_LEVEL,
                z=Z_95,
                sigma_daily=sigma,
                safety_stock=cushion,
                lead_time_demand=lead_demand,
                on_hand=held,
                order_up_to=target,
                suggested_order=order,
            )
        )
    suggestions.sort(key=_suggestion_key)
    return tuple(suggestions)


def daily_sigma(
    history: Sequence[Mapping[str, object]],
    series: tuple[str, str],
    decision_date: date,
) -> Decimal | None:
    """Sample standard deviation of daily units over the 28 days through the decision date."""

    start = decision_date - timedelta(days=SIGMA_WINDOW_DAYS - 1)
    values = [
        Decimal(int(str(row["sales"])))
        for row in history
        if _key(row) == series and start <= _as_date(row["date"]) <= decision_date
    ]
    if len(values) < 2:
        return None
    mean = sum(values, Decimal(0)) / Decimal(len(values))
    variance = sum((value - mean) ** 2 for value in values) / Decimal(len(values) - 1)
    if variance < 0:
        variance = Decimal(0)
    return _quantize(variance.sqrt())


def weekly_wape(comparisons: Sequence[ForecastActual]) -> tuple[WeeklyWape, ...]:
    """WAPE by Monday-start week."""

    grouped: dict[date, list[ForecastActual]] = defaultdict(list)
    for row in comparisons:
        grouped[_week_start(row.date)].append(row)
    rows: list[WeeklyWape] = []
    for start in sorted(grouped):
        pairs = grouped[start]
        rows.append(
            WeeklyWape(
                week_start=start,
                wape=wape([row.actual for row in pairs], [row.forecast for row in pairs]),
                rows=len(pairs),
            )
        )
    return tuple(rows)


def forecast_drift(weeks: Sequence[WeeklyWape]) -> ForecastDrift:
    """How far the latest week's WAPE moved from the mean of the earlier weeks."""

    scored = [week for week in weeks if week.wape is not None]
    if not scored:
        return ForecastDrift(None, None, None, None)
    latest = scored[-1]
    earlier = scored[:-1]
    if not earlier:
        return ForecastDrift(latest.week_start, latest.wape, None, None)
    prior = sum((week.wape for week in earlier if week.wape is not None), Decimal(0))
    prior /= Decimal(len(earlier))
    prior_q = _quantize(prior)
    return ForecastDrift(
        latest.week_start,
        latest.wape,
        prior_q,
        _quantize((latest.wape or Decimal(0)) - prior_q),
    )


def department_accuracy(
    comparisons: Sequence[ForecastActual],
    history: Sequence[Mapping[str, object]],
) -> tuple[DepartmentAccuracy, ...]:
    """WAPE by department for realized forecasts."""

    departments = _departments(history)
    grouped: dict[str, list[ForecastActual]] = defaultdict(list)
    for row in comparisons:
        name = departments.get((row.item_id, row.store_id), department_id({"item_id": row.item_id}))
        grouped[name].append(row)
    rows: list[DepartmentAccuracy] = []
    for name in sorted(grouped):
        pairs = grouped[name]
        rows.append(
            DepartmentAccuracy(
                department=name,
                wape=wape([row.actual for row in pairs], [row.forecast for row in pairs]),
                rows=len(pairs),
            )
        )
    return tuple(rows)


def run_weekly_batch(
    history: Sequence[Mapping[str, object]],
    *,
    decision_date: date | None = None,
    on_hand: Mapping[tuple[str, str], Decimal] | None = None,
    model: str = MODEL_AUTOETS,
    forecaster=None,
) -> DecisionLayer:
    """Score the closed week and the next lead time, then build the decision tables."""

    if not history:
        raise ValueError("sales history is empty")
    resolved = decision_date or max(_as_date(row["date"]) for row in history)
    visible = [row for row in history if _as_date(row["date"]) <= resolved]
    forward = score_week(visible, resolved, model=model, forecaster=forecaster)
    origin = resolved - timedelta(days=LEAD_TIME_DAYS)
    realized = score_week(visible, origin, model=model, forecaster=forecaster)
    comparisons = compare_forecasts(realized, visible)
    errors = forecast_error_by_item(comparisons, visible)
    orders = reorder_suggestions(forward, visible, resolved, on_hand)
    weeks = weekly_wape(comparisons)
    return DecisionLayer(
        forecasts=forward,
        forecast_vs_actual=comparisons,
        forecast_error_by_item=errors,
        reorder_suggestions=orders,
        weekly_wape=weeks,
        forecast_drift=forecast_drift(weeks),
        department_accuracy=department_accuracy(comparisons, visible),
    )


def feature_dates_used(target: date) -> tuple[date, ...]:
    """Sales dates a lead-time feature row would read. All sit on or before the cutoff."""

    dates: list[date] = []
    for days in sales_feature_sources(target).values():
        dates.extend(days)
    return tuple(dates)


def write_decision_layer(layer: DecisionLayer, directory: Path) -> None:
    """Write the four decision tables and the monitor as CSV."""

    directory.mkdir(parents=True, exist_ok=True)
    _write(
        directory / "forecasts.csv",
        ("item_id", "store_id", "date", "decision_date", "model", "forecast"),
        (
            {
                "item_id": row.item_id,
                "store_id": row.store_id,
                "date": row.date.isoformat(),
                "decision_date": row.decision_date.isoformat(),
                "model": row.model,
                "forecast": format(row.forecast, "f"),
            }
            for row in layer.forecasts
        ),
    )
    _write(
        directory / "forecast_vs_actual.csv",
        ("item_id", "store_id", "date", "forecast", "actual", "error", "abs_error"),
        (
            {
                "item_id": row.item_id,
                "store_id": row.store_id,
                "date": row.date.isoformat(),
                "forecast": format(row.forecast, "f"),
                "actual": str(row.actual),
                "error": format(row.error, "f"),
                "abs_error": format(row.abs_error, "f"),
            }
            for row in layer.forecast_vs_actual
        ),
    )
    _write(
        directory / "forecast_error_by_item.csv",
        ("item_id", "store_id", "department", "rows", "wape", "bias", "mae"),
        (
            {
                "item_id": row.item_id,
                "store_id": row.store_id,
                "department": row.department,
                "rows": str(row.rows),
                "wape": _optional(row.wape),
                "bias": _optional(row.bias),
                "mae": _optional(row.mae),
            }
            for row in layer.forecast_error_by_item
        ),
    )
    _write(
        directory / "reorder_suggestions.csv",
        (
            "item_id",
            "store_id",
            "department",
            "decision_date",
            "lead_time_days",
            "service_level",
            "z",
            "sigma_daily",
            "safety_stock",
            "lead_time_demand",
            "on_hand",
            "order_up_to",
            "suggested_order",
        ),
        (
            {
                "item_id": row.item_id,
                "store_id": row.store_id,
                "department": row.department,
                "decision_date": row.decision_date.isoformat(),
                "lead_time_days": str(row.lead_time_days),
                "service_level": format(row.service_level, "f"),
                "z": format(row.z, "f"),
                "sigma_daily": _optional(row.sigma_daily),
                "safety_stock": _optional(row.safety_stock),
                "lead_time_demand": format(row.lead_time_demand, "f"),
                "on_hand": format(row.on_hand, "f"),
                "order_up_to": _optional(row.order_up_to),
                "suggested_order": "" if row.suggested_order is None else str(row.suggested_order),
            }
            for row in layer.reorder_suggestions
        ),
    )
    monitor_rows: list[dict[str, str]] = []
    for week in layer.weekly_wape:
        monitor_rows.append(
            {
                "record_type": "weekly_wape",
                "key": week.week_start.isoformat(),
                "rows": str(week.rows),
                "wape": _optional(week.wape),
                "prior_wape": "",
                "drift": "",
            }
        )
    drift = layer.forecast_drift
    monitor_rows.append(
        {
            "record_type": "forecast_drift",
            "key": "" if drift.latest_week is None else drift.latest_week.isoformat(),
            "rows": "",
            "wape": _optional(drift.latest_wape),
            "prior_wape": _optional(drift.prior_wape),
            "drift": _optional(drift.drift),
        }
    )
    for department in layer.department_accuracy:
        monitor_rows.append(
            {
                "record_type": "department_accuracy",
                "key": department.department,
                "rows": str(department.rows),
                "wape": _optional(department.wape),
                "prior_wape": "",
                "drift": "",
            }
        )
    _write(
        directory / "monitoring.csv",
        ("record_type", "key", "rows", "wape", "prior_wape", "drift"),
        monitor_rows,
    )


def _departments(history: Sequence[Mapping[str, object]]) -> dict[tuple[str, str], str]:
    found: dict[tuple[str, str], str] = {}
    for row in history:
        found[_key(row)] = department_id(row)
    return found


def _suggestion_key(row: ReorderSuggestion) -> tuple[str, int, str]:
    units = -1 if row.suggested_order is None else row.suggested_order
    return (row.store_id, -units, row.item_id)


def _week_start(day: date) -> date:
    return day - timedelta(days=day.weekday())


def _ceil_units(value: Decimal) -> int:
    if value <= 0:
        return 0
    return int(value.to_integral_value(rounding=ROUND_CEILING))


def _quantize(value: Decimal) -> Decimal:
    return value.quantize(RATE, rounding=ROUND_HALF_UP)


def _optional(value: Decimal | None) -> str:
    if value is None:
        return ""
    return format(value, "f")


def _key(row: Mapping[str, object]) -> tuple[str, str]:
    return str(row["item_id"]), str(row["store_id"])


def _series(row: ForecastRow) -> tuple[str, str]:
    return row.item_id, row.store_id


def _as_date(value: object) -> date:
    if type(value) is date:
        return value
    return date.fromisoformat(str(value))


def _write(path: Path, fieldnames: Sequence[str], rows: object) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import sys

    from shelfsense.sales_long import read_sales_long

    parser = argparse.ArgumentParser(description="Score the next lead time and write reorder suggestions.")
    parser.add_argument("--sales-long", type=Path, default=DEFAULT_SALES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--decision-date", default="")
    args = parser.parse_args(argv)
    if not args.sales_long.is_file():
        print(f"Missing sales history: {args.sales_long}", file=sys.stderr)
        return 2
    history = read_sales_long(args.sales_long)
    chosen = date.fromisoformat(args.decision_date) if args.decision_date else None
    layer = run_weekly_batch(history, decision_date=chosen)
    write_decision_layer(layer, args.output)
    orders = [row.suggested_order or 0 for row in layer.reorder_suggestions]
    print(
        f"{FORECASTS_TABLE} rows={len(layer.forecasts)} "
        f"{REORDER_SUGGESTIONS_TABLE} series={len(layer.reorder_suggestions)} "
        f"units={sum(orders)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
