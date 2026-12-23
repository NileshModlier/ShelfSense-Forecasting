"""Series grains stay aligned with the published RetailPulse tables."""

from shelfsense.contract import (
    DECISION_TARGET,
    HORIZONS_DAYS,
    MIN_HISTORY_DAYS,
    ORIGIN_STEP_DAYS,
    PRODUCT_DAILY,
    SERIES,
    STORE_DAILY,
    SeriesStatus,
    ready_series,
    series_by_id,
)
from shelfsense.leakage import ALLOWED_FEATURE_SOURCES, feature_source_denial


def test_ready_series_use_published_gold_tables():
    ready = ready_series()

    assert [series.series_id for series in ready] == [
        "national_daily_units",
        "product_daily_units",
    ]
    assert ready[0].source_table == "gold.daily_sales"
    assert ready[0].keys == ("sale_date",)
    assert ready[1].source_table == "gold.product_price_history"
    assert ready[1].keys == ("product_id", "sale_date")
    assert {series.target for series in ready} == {DECISION_TARGET}
    for series in ready:
        assert feature_source_denial(series.source_table) is None
        assert series.source_table in ALLOWED_FEATURE_SOURCES


def test_store_series_waits_for_the_planned_retailpulse_table():
    store = series_by_id("store_daily_units")

    assert store is STORE_DAILY
    assert store.status is SeriesStatus.BLOCKED
    assert store.source_table == "gold_store_day_sales"
    assert store.keys == ("store_identifier", "sale_date")
    assert feature_source_denial(store.source_table) is not None
    assert "gold_store_day_sales" in store.block_reason


def test_product_series_keeps_revenue_beside_units():
    assert PRODUCT_DAILY.companion_measures == ("revenue",)
    assert "average_price" not in PRODUCT_DAILY.companion_measures


def test_contract_constants_match_the_decision():
    assert HORIZONS_DAYS == (7, 28)
    assert MIN_HISTORY_DAYS == 56
    assert ORIGIN_STEP_DAYS == 7
    assert [series.series_id for series in SERIES] == [
        "national_daily_units",
        "product_daily_units",
        "store_daily_units",
    ]


def test_unknown_series_is_rejected():
    try:
        series_by_id("customer_demand")
    except KeyError as error:
        assert error.args == ("customer_demand",)
    else:
        raise AssertionError("customer demand is not a series")
