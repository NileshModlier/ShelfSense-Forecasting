"""M1 long table: one item-store-day, dated, priced, and trimmed at launch."""

import csv
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest

from shelfsense.sales_long import (
    SALES_LONG_COLUMNS,
    SALES_LONG_TABLE,
    build_sales_long,
    day_columns,
    duplicate_product_days,
    index_calendar,
    index_prices,
    iter_sales_long,
    join_calendar,
    join_prices,
    melt_sales,
    price_counts,
    profile_sales_long,
    read_sales_long,
    trim_before_launch,
    write_sales_long,
)

FOODS = {
    "id": "FOODS_1_001_CA_1_evaluation",
    "item_id": "FOODS_1_001",
    "dept_id": "FOODS_1",
    "cat_id": "FOODS",
    "store_id": "CA_1",
    "state_id": "CA",
    "d_1": "0",
    "d_2": "0",
    "d_3": "4",
    "d_4": "0",
}

HOBBIES = {
    "id": "HOBBIES_1_008_CA_1_evaluation",
    "item_id": "HOBBIES_1_008",
    "dept_id": "HOBBIES_1",
    "cat_id": "HOBBIES",
    "store_id": "CA_1",
    "state_id": "CA",
    "d_1": "2",
    "d_2": "0",
    "d_3": "0",
    "d_4": "1",
}

UNSOLD = {
    "id": "HOUSEHOLD_1_001_TX_1_evaluation",
    "item_id": "HOUSEHOLD_1_001",
    "dept_id": "HOUSEHOLD_1",
    "cat_id": "HOUSEHOLD",
    "store_id": "TX_1",
    "state_id": "TX",
    "d_1": "0",
    "d_2": "0",
    "d_3": "0",
    "d_4": "0",
}

CALENDAR = [
    {"date": "2011-01-29", "wm_yr_wk": "11101", "d": "d_1", "event_name_1": "NewYear", "snap_CA": "0"},
    {"date": "2011-01-30", "wm_yr_wk": "11101", "d": "d_2", "event_name_1": "", "snap_CA": "1"},
    {"date": "2011-01-31", "wm_yr_wk": "11101", "d": "d_3", "event_name_1": "", "snap_CA": "0"},
    {"date": "2011-02-05", "wm_yr_wk": "11102", "d": "d_4", "event_name_1": "", "snap_CA": "0"},
]

PRICES = [
    {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": "11101", "sell_price": "2.00"},
    {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": "11102", "sell_price": "2.50"},
    {"store_id": "CA_2", "item_id": "FOODS_1_001", "wm_yr_wk": "11101", "sell_price": "9.99"},
    {"store_id": "CA_1", "item_id": "HOBBIES_1_008", "wm_yr_wk": "11101", "sell_price": "1.25"},
]


def _table() -> list[dict[str, object]]:
    return build_sales_long([FOODS, HOBBIES, UNSOLD], CALENDAR, PRICES)


def _row(rows: list[dict[str, object]], *, item_id: str, store_id: str, day: str) -> dict[str, object]:
    matches = [row for row in rows if row["item_id"] == item_id and row["store_id"] == store_id and row["d"] == day]
    assert len(matches) == 1
    return matches[0]


def test_day_columns_follow_the_day_number():
    scrambled = ["id", "d_3", "d_1", "d_10", "d_2", "d_4", "d_5", "d_6", "d_7", "d_8", "d_9"]
    numeric = tuple(f"d_{number}" for number in range(1, 11))

    assert day_columns(scrambled) == numeric
    assert day_columns(scrambled) != tuple(sorted(name for name in scrambled if name != "id"))

    with pytest.raises(ValueError, match="contiguous"):
        day_columns(["d_1", "d_3"])
    with pytest.raises(ValueError, match="d_1"):
        day_columns(["d_2", "d_3"])


def test_product_days_are_unique():
    rows = _table()

    assert duplicate_product_days(rows) == ()
    assert profile_sales_long(rows).duplicate_product_days == 0
    assert len(rows) == len({(row["item_id"], row["store_id"], row["date"]) for row in rows})


def test_duplicate_inputs_that_would_repeat_a_product_day_are_rejected():
    repeated_day = [*CALENDAR, {"date": "2011-03-01", "wm_yr_wk": "11105", "d": "d_1"}]
    with pytest.raises(ValueError, match="duplicate calendar day"):
        index_calendar(repeated_day)

    repeated_price = [*PRICES, {"store_id": "CA_1", "item_id": "FOODS_1_001", "wm_yr_wk": "11101", "sell_price": "3.00"}]
    with pytest.raises(ValueError, match="duplicate price"):
        index_prices(repeated_price)

    with pytest.raises(ValueError, match="duplicate sales series"):
        build_sales_long([FOODS, FOODS], CALENDAR, PRICES)


def test_spot_check_foods_launch_day_carries_its_calendar_and_store_price():
    rows = _table()
    launch = _row(rows, item_id="FOODS_1_001", store_id="CA_1", day="d_3")

    assert SALES_LONG_TABLE == "retail.ml.sales_long"
    assert tuple(launch) == SALES_LONG_COLUMNS
    assert launch["dept_id"] == "FOODS_1"
    assert launch["cat_id"] == "FOODS"
    assert launch["state_id"] == "CA"
    assert launch["date"] == date(2011, 1, 31)
    assert launch["wm_yr_wk"] == 11101
    assert launch["sales"] == 4
    assert launch["sell_price"] == Decimal("2.00")
    assert "event_name_1" not in launch
    assert "snap_CA" not in launch

    next_week = _row(rows, item_id="FOODS_1_001", store_id="CA_1", day="d_4")
    assert next_week["date"] == date(2011, 2, 5)
    assert next_week["wm_yr_wk"] == 11102
    assert next_week["sales"] == 0
    assert next_week["sell_price"] == Decimal("2.50")


def test_price_coverage_counts_only_joined_weeks_and_keeps_a_missing_week():
    rows = _table()
    hobbies = _row(rows, item_id="HOBBIES_1_008", store_id="CA_1", day="d_4")

    assert hobbies["sell_price"] is None
    assert price_counts(rows) == (5, 6)
    assert profile_sales_long(rows).price_coverage == Decimal("0.8333")
    assert all(row["sell_price"] != Decimal("9.99") for row in rows)


def test_launch_trimming_drops_leading_zeros_and_unsold_series():
    melted = melt_sales([FOODS, HOBBIES, UNSOLD])
    dated = join_calendar(melted, CALENDAR)
    priced = join_prices(dated, PRICES)
    trimmed = trim_before_launch(priced)

    assert _row(priced, item_id="FOODS_1_001", store_id="CA_1", day="d_1")["sales"] == 0
    assert [row["d"] for row in trimmed if row["item_id"] == "FOODS_1_001"] == ["d_3", "d_4"]
    assert [row["d"] for row in trimmed if row["item_id"] == "HOBBIES_1_008"] == ["d_1", "d_2", "d_3", "d_4"]
    assert [row for row in trimmed if row["item_id"] == "HOUSEHOLD_1_001"] == []
    assert trimmed == _table()


def test_csv_round_trip_matches_the_long_table(tmp_path: Path):
    sales = tmp_path / "sales_train_evaluation.csv"
    calendar = tmp_path / "calendar.csv"
    prices = tmp_path / "sell_prices.csv"
    output = tmp_path / "sales_long.csv"
    _write_dicts(sales, [FOODS, HOBBIES, UNSOLD])
    _write_dicts(calendar, CALENDAR)
    _write_dicts(prices, PRICES)

    profile = write_sales_long(iter_sales_long(sales, calendar, prices), output)
    loaded = read_sales_long(output)

    assert sorted(loaded, key=lambda row: (row["item_id"], row["store_id"], row["date"])) == _table()
    assert profile.rows == 6
    assert profile.series == 2
    assert profile.duplicate_product_days == 0
    assert profile.min_date == date(2011, 1, 29)
    assert profile.max_date == date(2011, 2, 5)
    assert profile.price_coverage == Decimal("0.8333")


def _write_dicts(path: Path, rows: list[dict[str, str]]) -> None:
    fieldnames = list(rows[0])
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
