"""M4 turns a 7-day forecast into safety stock and a store order."""

from datetime import date, timedelta
from decimal import Decimal

from shelfsense.decisions import (
    LEAD_TIME_DAYS,
    SERVICE_LEVEL,
    Z_95,
    ForecastRow,
    compare_forecasts,
    daily_sigma,
    department_accuracy,
    feature_dates_used,
    forecast_drift,
    forecast_error_by_item,
    reorder_suggestions,
    run_weekly_batch,
    safety_stock,
    score_week,
    weekly_wape,
    write_decision_layer,
)
from shelfsense.training import MODEL_AUTOETS

START = date(2011, 1, 29)
DECISION = START + timedelta(days=41)


def test_safety_stock_uses_z_sigma_and_sqrt_lead_time():
    sigma = Decimal(2)
    expected = (Z_95 * sigma * Decimal(LEAD_TIME_DAYS).sqrt()).quantize(Decimal("0.0001"))

    assert SERVICE_LEVEL == Decimal("0.95")
    assert LEAD_TIME_DAYS == 7
    assert safety_stock(sigma) == expected
    assert safety_stock(sigma) != (Z_95 * sigma * Decimal(LEAD_TIME_DAYS)).quantize(Decimal("0.0001"))


def test_weekly_score_stops_at_the_decision_date_and_covers_seven_days():
    history = _history(42, sales=4)
    seen: list[date] = []

    def forecaster(ordered, horizon):
        seen.append(max(row["date"] for row in ordered))
        assert horizon == 7
        assert all(row["date"] <= DECISION for row in ordered)
        return [4] * horizon

    forecasts = score_week(history, DECISION, forecaster=forecaster)
    leaked = history + [_sale(DECISION + timedelta(days=1), 1000)]
    again = score_week(leaked, DECISION, forecaster=forecaster)

    assert seen == [DECISION, DECISION]
    assert len(forecasts) == 7
    assert [row.date for row in forecasts] == [DECISION + timedelta(days=step) for step in range(1, 8)]
    assert all(row.model == MODEL_AUTOETS for row in forecasts)
    assert [row.forecast for row in forecasts] == [row.forecast for row in again]
    target = DECISION + timedelta(days=7)
    assert max(feature_dates_used(target)) == target - timedelta(days=28)
    assert max(feature_dates_used(target)) < DECISION


def test_closed_week_does_not_see_the_decision_day():
    calls: list[tuple[date, ...]] = []

    def forecaster(ordered, horizon):
        del horizon
        calls.append(tuple(row["date"] for row in ordered))
        return [4] * 7

    run_weekly_batch(_history(42, sales=4), decision_date=DECISION, forecaster=forecaster)
    origin = DECISION - timedelta(days=7)
    assert calls[0][-1] == DECISION
    assert calls[1][-1] == origin
    assert DECISION not in calls[1]


def test_forecast_vs_actual_and_item_error():
    forecasts = (
        _forecast(date(2011, 3, 7), Decimal(8)),
        _forecast(date(2011, 3, 8), Decimal(8)),
        _forecast(date(2011, 3, 9), Decimal(8)),
    )
    actuals = [
        _sale(date(2011, 3, 7), 5),
        _sale(date(2011, 3, 8), 5),
    ]
    compared = compare_forecasts(forecasts, actuals)
    errors = forecast_error_by_item(compared, actuals)

    assert len(compared) == 2
    assert compared[0].error == Decimal("3.0000")
    assert compared[0].abs_error == Decimal("3.0000")
    assert errors[0].department == "FOODS_1"
    assert errors[0].wape == Decimal("0.6000")
    assert errors[0].bias == Decimal("3.0000")
    assert errors[0].mae == Decimal("3.0000")


def test_reorder_covers_lead_time_demand_plus_safety_stock():
    forecasts = tuple(
        _forecast(DECISION + timedelta(days=step), Decimal("1.1000"), decision=DECISION)
        for step in range(1, 8)
    )
    history = _history(28, sales=4)
    assert daily_sigma(history, ("FOODS_1_001", "CA_1"), DECISION) == Decimal("0.0000")

    orders = reorder_suggestions(forecasts, history, DECISION, {("FOODS_1_001", "CA_1"): Decimal(4)})
    covered = reorder_suggestions(forecasts, history, DECISION, {("FOODS_1_001", "CA_1"): Decimal(20)})

    assert orders[0].lead_time_demand == Decimal("7.7000")
    assert orders[0].safety_stock == Decimal("0.0000")
    assert orders[0].order_up_to == Decimal("7.7000")
    assert orders[0].suggested_order == 4
    assert covered[0].suggested_order == 0


def test_monitoring_reports_weekly_wape_drift_and_department():
    comparisons = compare_forecasts(
        (
            _forecast(date(2011, 3, 7), Decimal(10), item="FOODS_1_001"),
            _forecast(date(2011, 3, 14), Decimal(20), item="HOBBIES_1_001"),
        ),
        [
            _sale(date(2011, 3, 7), 10, item="FOODS_1_001"),
            _sale(date(2011, 3, 14), 10, item="HOBBIES_1_001"),
        ],
    )
    weeks = weekly_wape(comparisons)
    drift = forecast_drift(weeks)
    departments = department_accuracy(comparisons, [])

    assert [week.wape for week in weeks] == [Decimal("0.0000"), Decimal("1.0000")]
    assert drift.latest_wape == Decimal("1.0000")
    assert drift.prior_wape == Decimal("0.0000")
    assert drift.drift == Decimal("1.0000")
    by_name = {row.department: row.wape for row in departments}
    assert by_name["FOODS_1"] == Decimal("0.0000")
    assert by_name["HOBBIES_1"] == Decimal("1.0000")


def test_one_observation_leaves_safety_stock_unset():
    history = [_sale(DECISION, 4)]
    forecasts = tuple(
        _forecast(DECISION + timedelta(days=step), Decimal(1), decision=DECISION)
        for step in range(1, 8)
    )

    assert daily_sigma(history, ("FOODS_1_001", "CA_1"), DECISION) is None
    order = reorder_suggestions(forecasts, history, DECISION)[0]
    assert order.safety_stock is None
    assert order.suggested_order is None


def test_decision_layer_writes_the_four_tables(tmp_path):
    layer = run_weekly_batch(_history(42, sales=4), decision_date=DECISION)
    write_decision_layer(layer, tmp_path)

    assert len(layer.forecasts) == 7
    assert layer.forecasts[0].date == DECISION + timedelta(days=1)
    assert layer.reorder_suggestions[0].suggested_order == 28
    assert (tmp_path / "forecasts.csv").is_file()
    assert (tmp_path / "forecast_vs_actual.csv").is_file()
    assert (tmp_path / "forecast_error_by_item.csv").is_file()
    assert (tmp_path / "reorder_suggestions.csv").is_file()
    assert (tmp_path / "monitoring.csv").is_file()


def _history(days: int, *, sales: int) -> list[dict[str, object]]:
    return [_sale(START + timedelta(days=offset), sales) for offset in range(days)]


def _sale(day: date, sales: int, *, item: str = "FOODS_1_001", store: str = "CA_1") -> dict[str, object]:
    return {
        "item_id": item,
        "store_id": store,
        "date": day,
        "sales": sales,
    }


def _forecast(
    day: date,
    forecast: Decimal,
    *,
    item: str = "FOODS_1_001",
    decision: date | None = None,
) -> ForecastRow:
    return ForecastRow(
        item_id=item,
        store_id="CA_1",
        date=day,
        decision_date=decision or day,
        model=MODEL_AUTOETS,
        forecast=forecast,
    )
