"""M2 features stay behind a 28-day sales embargo, and the baselines score three folds."""

from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal

import pytest

from shelfsense.backtest import wape
from shelfsense.features import (
    BASELINES,
    FEATURE_COLUMNS,
    FEATURE_PRIMARY_KEY,
    FEATURE_TABLE,
    MOVING_AVERAGE_28,
    RATE,
    SEASONAL_NAIVE,
    BaselineScore,
    build_features,
    embargo_violations,
    fold_problems,
    read_feature_table,
    rolling_folds,
    sales_cutoff,
    sales_feature_sources,
    score_baselines,
    write_baseline_results,
    write_feature_table,
)

START = date(2011, 1, 29)


def test_sales_feature_sources_stop_at_the_embargo():
    target = START + timedelta(days=80)
    cutoff = sales_cutoff(target)

    assert cutoff == target - timedelta(days=28)
    assert embargo_violations(target) == ()
    sources = sales_feature_sources(target)
    assert sources["lag_28"] == (cutoff,)
    assert sources["lag_35"] == (cutoff - timedelta(days=7),)
    assert sources["lag_56"] == (cutoff - timedelta(days=28),)
    assert sources["mean_7_lag28"][-1] == cutoff
    assert sources["mean_28_lag28"][0] == cutoff - timedelta(days=27)
    assert sources["std_28_lag28"] == sources["mean_28_lag28"]
    assert max(day for days in sources.values() for day in days) == cutoff


def test_recent_sales_and_prices_do_not_change_embargoed_features():
    leaked = _spike_series()
    clean = _spike_series(recent_sales=1, recent_price="2.00")
    calendar = _calendar(57, event_on=START + timedelta(days=56))
    leaked_rows = build_features(leaked, calendar)
    clean_rows = build_features(clean, calendar)
    target = START + timedelta(days=56)
    leaked_ca = _row(leaked_rows, store_id="CA_1", day=target)
    clean_ca = _row(clean_rows, store_id="CA_1", day=target)

    for column in (
        "lag_28",
        "lag_35",
        "lag_56",
        "mean_7_lag28",
        "mean_28_lag28",
        "std_28_lag28",
        "price_vs_4wk",
    ):
        assert leaked_ca[column] == clean_ca[column]

    assert leaked_ca["lag_28"] == 4
    assert leaked_ca["lag_35"] == 1
    assert leaked_ca["lag_56"] == 1
    assert leaked_ca["sales"] == 1
    assert leaked_ca["mean_7_lag28"] == Decimal("1.4286")
    assert leaked_ca["mean_28_lag28"] == Decimal("1.1071")
    assert leaked_ca["std_28_lag28"] == _expected_std()
    assert leaked_ca["price_vs_4wk"] == Decimal("0.2500")
    assert leaked_ca["sell_price"] == Decimal("2.50")
    assert leaked_ca["day_of_week"] == 1
    assert leaked_ca["snap"] == 1
    assert leaked_ca["event_flags"] == 9
    texas = _row(leaked_rows, store_id="TX_1", day=target)
    assert texas["snap"] == 0
    assert (leaked_ca["item_id"], leaked_ca["date"]) == (texas["item_id"], texas["date"])
    assert leaked_ca["store_id"] != texas["store_id"]


def test_lag_counts_calendar_days_across_a_gap():
    present = [offset for offset in range(31) if offset != 10]
    sales = []
    for offset in present:
        sales.append(_sale(offset, 5 if offset == 2 else 1))
    rows = build_features(sales, _calendar(31))
    target = _row(rows, store_id="CA_1", day=START + timedelta(days=30))

    assert target["lag_28"] == 5


def test_three_folds_are_contiguous_28_day_windows():
    last = START + timedelta(days=139)
    folds = rolling_folds(last)

    assert fold_problems(folds) == ()
    assert [fold.fold_id for fold in folds] == [1, 2, 3]
    assert folds[-1].end == last
    covered: list[date] = []
    for fold in folds:
        assert (fold.end - fold.start).days + 1 == 28
        day = fold.start
        while day <= fold.end:
            covered.append(day)
            assert max(source for days in sales_feature_sources(day).values() for source in days) < fold.start
            day += timedelta(days=1)
    assert len(covered) == len(set(covered)) == 84


def test_baseline_wape_on_three_folds():
    sales_values = [offset + 1 for offset in range(140)]
    rows = build_features(
        [_sale(offset, sales_values[offset]) for offset in range(140)],
        _calendar(140),
    )
    folds = rolling_folds(START + timedelta(days=139))
    scores = score_baselines(rows, folds)

    assert FEATURE_TABLE == "retail.ml.sales_features"
    assert FEATURE_PRIMARY_KEY == ("item_id", "store_id", "date")
    assert set(BASELINES) == {SEASONAL_NAIVE, MOVING_AVERAGE_28}
    assert len(scores) == 6
    for fold in folds:
        naive, average = _expected_fold_wape(fold, sales_values)
        assert _score(scores, SEASONAL_NAIVE, fold.fold_id) == BaselineScore(
            SEASONAL_NAIVE, fold.fold_id, fold.start, fold.end, 28, naive
        )
        assert _score(scores, MOVING_AVERAGE_28, fold.fold_id) == BaselineScore(
            MOVING_AVERAGE_28, fold.fold_id, fold.start, fold.end, 28, average
        )
        assert naive != average
        assert naive is not None and naive > 0


def test_wape_is_absent_when_fold_actuals_are_zero():
    folds = rolling_folds(START + timedelta(days=83))
    rows = []
    day = folds[0].start
    while day <= folds[-1].end:
        rows.append(
            {
                "item_id": "FOODS_1_001",
                "store_id": "CA_1",
                "date": day,
                "sales": 0,
                "lag_28": 1,
                "mean_28_lag28": Decimal("1.0000"),
            }
        )
        day += timedelta(days=1)

    scores = score_baselines(rows, folds)

    assert scores
    assert all(score.rows == 28 and score.wape is None for score in scores)


def test_feature_table_round_trip(tmp_path):
    rows = build_features(_spike_series(), _calendar(57, event_on=START + timedelta(days=56)))
    path = tmp_path / "sales_features.csv"
    baseline_path = tmp_path / "baseline_results.csv"
    folds = rolling_folds(max(row["date"] for row in rows))
    scores = score_baselines(rows, folds)

    assert write_feature_table(rows, path) == len(rows)
    assert read_feature_table(path) == rows
    assert write_baseline_results(scores, baseline_path) == len(scores)
    assert tuple(rows[0]) == FEATURE_COLUMNS


def test_unknown_event_type_is_rejected():
    calendar = _calendar(57)
    calendar[-1]["event_type_1"] = "FlashSale"

    with pytest.raises(ValueError, match="unknown event type"):
        build_features(_spike_series(), calendar)


def _spike_series(*, recent_sales: int = 999, recent_price: str = "9.99") -> list[dict[str, object]]:
    """57 days. Target is day 56. Day 28 is the embargo boundary."""

    rows: list[dict[str, object]] = []
    for store, state in (("CA_1", "CA"), ("TX_1", "TX")):
        for offset in range(57):
            sales = 1
            price = "2.00"
            if offset == 28:
                sales = 4
            elif offset == 29:
                sales = 888
            elif offset == 55:
                sales = recent_sales
                price = recent_price
            elif offset == 56:
                price = "2.50"
            rows.append(_sale(offset, sales, store=store, state=state, price=price))
    return rows


def _sale(
    offset: int,
    sales: int,
    *,
    store: str = "CA_1",
    state: str = "CA",
    price: str = "2.00",
) -> dict[str, object]:
    return {
        "item_id": "FOODS_1_001",
        "store_id": store,
        "state_id": state,
        "date": START + timedelta(days=offset),
        "sales": sales,
        "sell_price": price,
    }


def _calendar(days: int, *, event_on: date | None = None) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for offset in range(days):
        day = START + timedelta(days=offset)
        cultural = "Cultural" if day == event_on else ""
        sporting = "Sporting" if day == event_on else ""
        rows.append(
            {
                "date": day.isoformat(),
                "wday": str((day.weekday() + 2) % 7 + 1),
                "snap_CA": "1" if day == event_on else "0",
                "snap_TX": "0",
                "snap_WI": "0",
                "event_type_1": cultural,
                "event_type_2": sporting,
            }
        )
    return rows


def _row(rows: list[dict[str, object]], *, store_id: str, day: date) -> dict[str, object]:
    matches = [row for row in rows if row["store_id"] == store_id and row["date"] == day]
    assert len(matches) == 1
    return matches[0]


def _expected_std() -> Decimal:
    values = [Decimal(1)] * 27 + [Decimal(4)]
    total = sum(values, Decimal(0))
    square = sum((value * value for value in values), Decimal(0))
    variance = (square - (total * total) / Decimal(28)) / Decimal(27)
    population = (square - (total * total) / Decimal(28)) / Decimal(28)
    sample = variance.sqrt().quantize(RATE, rounding=ROUND_HALF_UP)
    other = population.sqrt().quantize(RATE, rounding=ROUND_HALF_UP)
    assert sample != other
    return sample


def _expected_fold_wape(fold, sales_values: list[int]) -> tuple[Decimal | None, Decimal | None]:
    actual: list[int] = []
    naive: list[int] = []
    average: list[Decimal] = []
    for offset, units in enumerate(sales_values):
        day = START + timedelta(days=offset)
        if day < fold.start or day > fold.end:
            continue
        window = sales_values[offset - 55 : offset - 27]
        assert len(window) == 28
        mean = (Decimal(sum(window)) / Decimal(28)).quantize(RATE, rounding=ROUND_HALF_UP)
        actual.append(units)
        naive.append(sales_values[offset - 28])
        average.append(mean)
    return wape(actual, naive), wape(actual, average)


def _score(scores: tuple[BaselineScore, ...], baseline: str, fold_id: int) -> BaselineScore:
    matches = [score for score in scores if score.baseline == baseline and score.fold_id == fold_id]
    assert len(matches) == 1
    return matches[0]
