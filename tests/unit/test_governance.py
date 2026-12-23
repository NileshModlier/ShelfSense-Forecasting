"""A forecast stays a draft until the evidence exists, and no champion is appointed."""

from shelfsense.governance import (
    CHAMPION_APPOINTMENTS_OPEN,
    CandidateRequest,
    candidate_blockers,
    champion_blockers,
)


def _request(**overrides: object) -> CandidateRequest:
    fields: dict[str, object] = {
        "series_id": "national_daily_units",
        "horizon_days": 7,
        "protocol": "rolling_origin",
        "git_sha": "abc123",
        "source_table": "gold.daily_sales",
        "source_version": "42",
        "feature_columns": ("sale_date", "units"),
        "feature_sources": ("gold.daily_sales",),
        "backtest_recorded": True,
        "leakage_attested": True,
    }
    fields.update(overrides)
    return CandidateRequest(**fields)  # type: ignore[arg-type]


def test_a_complete_national_request_has_no_candidate_blocker():
    assert candidate_blockers(_request()) == ()


def test_store_series_and_pii_and_rfm_stay_blocked():
    blockers = candidate_blockers(
        _request(
            series_id="store_daily_units",
            source_table="gold_store_day_sales",
            feature_columns=("customer_unique_id", "gold.customer_rfm"),
            feature_sources=("gold.customer_rfm", "silver.orders_current"),
            protocol="random",
            horizon_days=1,
            git_sha="",
            source_version="",
            backtest_recorded=False,
            leakage_attested=False,
        )
    )

    assert "series is blocked" in blockers
    assert "horizon is not contracted" in blockers
    assert "protocol must be rolling_origin" in blockers
    assert "git sha is required" in blockers
    assert "RetailPulse table version is required" in blockers
    assert "backtest record is required" in blockers
    assert "leakage attestation is required" in blockers
    assert any(item.startswith("blocked feature names:") for item in blockers)
    assert any("gold.customer_rfm" in item for item in blockers)
    assert any("silver.orders_current" in item for item in blockers)


def test_source_table_must_match_the_series():
    blockers = candidate_blockers(_request(source_table="gold.product_price_history"))

    assert blockers == ("source table does not match the series contract",)


def test_champion_stays_closed_after_a_clean_candidate():
    assert CHAMPION_APPOINTMENTS_OPEN is False
    blockers = champion_blockers(_request(), approver="merchandising@example.com")

    assert blockers == ("champion appointments are closed during platform setup",)
