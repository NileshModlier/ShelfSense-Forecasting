"""Gates a lakehouse forecast must pass before a person can appoint a champion.

The manual gate is closed: ``CHAMPION_APPOINTMENTS_OPEN`` is false. M3 may
still attach an experiment alias when a model beats seasonal naive.
"""

from __future__ import annotations

from dataclasses import dataclass

from shelfsense.contract import HORIZONS_DAYS, SeriesStatus, series_by_id
from shelfsense.leakage import (
    ACCEPTANCE_PROTOCOL,
    KNOWN_REJECTIONS,
    feature_source_denial,
    pii_columns,
    protocol_permitted,
)

# A later phase opens this only after a candidate exists and a person approves it.
CHAMPION_APPOINTMENTS_OPEN = False


@dataclass(frozen=True)
class CandidateRequest:
    """Evidence required to consider a forecast version. The version itself is not stored here."""

    series_id: str
    horizon_days: int
    protocol: str
    git_sha: str
    source_table: str
    source_version: str
    feature_columns: tuple[str, ...]
    feature_sources: tuple[str, ...]
    backtest_recorded: bool
    leakage_attested: bool


def candidate_blockers(request: CandidateRequest) -> tuple[str, ...]:
    """Reasons the request stays a draft. An empty tuple means it may become a candidate."""

    blockers: list[str] = []
    series = None
    try:
        series = series_by_id(request.series_id)
    except KeyError:
        blockers.append("unknown series")

    if series is not None and series.status is not SeriesStatus.READY:
        blockers.append("series is blocked")
    if request.horizon_days not in HORIZONS_DAYS:
        blockers.append("horizon is not contracted")
    if not protocol_permitted(request.protocol):
        blockers.append(f"protocol must be {ACCEPTANCE_PROTOCOL}")
    if not request.git_sha:
        blockers.append("git sha is required")
    if not request.source_version:
        blockers.append("RetailPulse table version is required")
    if series is not None and request.source_table != series.source_table:
        blockers.append("source table does not match the series contract")
    if not request.backtest_recorded:
        blockers.append("backtest record is required")
    if not request.leakage_attested:
        blockers.append("leakage attestation is required")

    blocked_names = _blocked_names(request.feature_columns)
    if blocked_names:
        blockers.append("blocked feature names: " + ", ".join(blocked_names))

    denied_sources = [table for table in request.feature_sources if feature_source_denial(table)]
    if denied_sources:
        blockers.append("denied feature sources: " + ", ".join(denied_sources))
    return tuple(blockers)


def champion_blockers(request: CandidateRequest, approver: str | None) -> tuple[str, ...]:
    """Reasons the request cannot become the champion for its series and horizon."""

    blockers = list(candidate_blockers(request))
    if not CHAMPION_APPOINTMENTS_OPEN:
        blockers.append("champion appointments are closed during platform setup")
    if not approver:
        blockers.append("an approver is required")
    return tuple(blockers)


def _blocked_names(columns: tuple[str, ...]) -> tuple[str, ...]:
    pii = pii_columns(columns)
    denied = tuple(column for column in columns if column in KNOWN_REJECTIONS and column not in pii)
    return pii + denied
