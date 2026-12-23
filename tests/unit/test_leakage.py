"""Features stop at the origin. The target starts the next day."""

from datetime import date

import pytest

from shelfsense.leakage import (
    ACCEPTANCE_PROTOCOL,
    KNOWN_REJECTIONS,
    VISIBILITY_DATE,
    cutoff_violations,
    feature_source_denial,
    feature_visible,
    pii_columns,
    protocol_permitted,
    target_window,
)

ORIGIN = date(2018, 1, 10)


def test_origin_day_is_visible_and_the_next_day_is_not():
    assert feature_visible(ORIGIN, ORIGIN) is True
    assert feature_visible(date(2018, 1, 9), ORIGIN) is True
    assert feature_visible(date(2018, 1, 11), ORIGIN) is False


def test_target_window_starts_after_the_origin():
    assert target_window(ORIGIN, 7) == (date(2018, 1, 11), date(2018, 1, 17))
    assert target_window(ORIGIN, 28) == (date(2018, 1, 11), date(2018, 2, 7))


def test_uncontracted_horizon_is_rejected():
    with pytest.raises(ValueError, match="horizon_days"):
        target_window(ORIGIN, 14)


def test_cutoff_lists_only_future_dates():
    violations = cutoff_violations(
        (date(2018, 1, 10), date(2018, 1, 11), date(2018, 1, 12)),
        ORIGIN,
    )

    assert violations == (date(2018, 1, 11), date(2018, 1, 12))


def test_published_demand_tables_are_allowed_and_traps_are_named():
    assert feature_source_denial("gold.daily_sales") is None
    assert feature_source_denial("gold.product_price_history") is None
    assert feature_source_denial("gold.review_trend") is None
    assert VISIBILITY_DATE["gold.review_trend"] == "review_date"

    assert "MAX(purchase_date)" in feature_source_denial("gold.customer_rfm")
    assert "as-of" in feature_source_denial("gold.seller_delivery")
    assert "PII" in feature_source_denial("gold.customer_geo")
    assert feature_source_denial("silver.orders_current")
    assert feature_source_denial("bronze.order_events")
    assert set(KNOWN_REJECTIONS) >= {
        "gold.customer_rfm",
        "gold.seller_delivery",
        "gold.customer_geo",
    }


def test_random_splits_are_not_a_protocol():
    assert protocol_permitted(ACCEPTANCE_PROTOCOL) is True
    assert protocol_permitted("random") is False
    assert protocol_permitted("kfold") is False
    assert protocol_permitted("holdout") is False


def test_pii_columns_stay_named():
    assert pii_columns(("sale_date", "customer_unique_id", "units", "customer_id")) == (
        "customer_unique_id",
        "customer_id",
    )
