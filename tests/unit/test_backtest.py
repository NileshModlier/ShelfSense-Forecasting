"""The origin calendar keeps a full history and a full target window."""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from shelfsense.backtest import bias, mae, rolling_origins, wape
from shelfsense.contract import MIN_HISTORY_DAYS, ORIGIN_STEP_DAYS
from shelfsense.leakage import target_window

FIRST = date(2018, 1, 1)
LAST = date(2018, 6, 30)


def test_every_origin_has_history_and_a_complete_horizon():
    origins = rolling_origins(FIRST, LAST, horizon_days=7)

    assert origins
    assert origins[0] == FIRST + timedelta(days=MIN_HISTORY_DAYS - 1)
    assert all(origin + timedelta(days=7) <= LAST for origin in origins)
    gaps = [origins[index + 1] - origins[index] for index in range(len(origins) - 1)]
    assert gaps
    assert set(gaps) == {timedelta(days=ORIGIN_STEP_DAYS)}
    for origin in origins:
        start, end = target_window(origin, 7)
        assert start == origin + timedelta(days=1)
        assert end <= LAST


def test_a_longer_horizon_drops_origins_that_would_run_past_the_sample():
    week = rolling_origins(FIRST, LAST, horizon_days=7)
    month = rolling_origins(FIRST, LAST, horizon_days=28)

    assert month
    assert month[-1] < week[-1]
    assert month[-1] + timedelta(days=28) <= LAST
    assert week[-1] + timedelta(days=28) > LAST


def test_short_history_yields_no_origin():
    assert rolling_origins(FIRST, FIRST + timedelta(days=10), horizon_days=7) == ()


def test_reversed_span_is_rejected():
    with pytest.raises(ValueError, match="last_sale"):
        rolling_origins(LAST, FIRST, horizon_days=7)


def test_scores_match_the_definitions():
    actual = [Decimal(10), Decimal(0)]
    predicted = [Decimal(8), Decimal(2)]

    assert mae(actual, predicted) == Decimal("2.0000")
    assert bias(actual, predicted) == Decimal("0.0000")
    assert wape(actual, predicted) == Decimal("0.4000")


def test_wape_is_absent_when_actuals_are_zero():
    assert wape([0, 0], [1, 2]) is None
    assert mae([], []) is None
    assert bias([], []) is None


def test_score_lengths_must_match():
    with pytest.raises(ValueError, match="same length"):
        mae([1], [1, 2])
