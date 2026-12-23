"""Additive AutoETS for one demand series.

The candidate set is the additive ETS family: ANN, AAN, ANA, and AAA.
Multiplicative errors are omitted because daily demand contains zeros.
Each candidate is fit on a smoothing grid and the lowest AIC is kept.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

SEASON_LENGTH = 7
ALPHAS = (0.2, 0.4, 0.6, 0.8)
BETAS = (0.1, 0.3)
GAMMAS = (0.1, 0.3)


@dataclass(frozen=True)
class ETSForecast:
    """The selected local model and its horizon forecast."""

    spec: str
    alpha: float
    beta: float | None
    gamma: float | None
    aic: float
    values: tuple[float, ...]


def autoets_forecast(
    history: list[float],
    horizon: int,
    *,
    season_length: int = SEASON_LENGTH,
) -> ETSForecast:
    """Select an additive ETS model by AIC and forecast ``horizon`` steps."""

    if horizon < 1:
        raise ValueError("horizon must be positive")
    if not history:
        return ETSForecast("ANN", 0.2, None, None, 0.0, tuple(0.0 for _ in range(horizon)))

    candidates: list[ETSForecast] = []
    for alpha in ALPHAS:
        candidates.append(_candidate("ANN", history, horizon, alpha, None, None, 0))
        for beta in BETAS:
            candidates.append(_candidate("AAN", history, horizon, alpha, beta, None, 0))
        if len(history) >= season_length * 2:
            for gamma in GAMMAS:
                candidates.append(
                    _candidate("ANA", history, horizon, alpha, None, gamma, season_length)
                )
                for beta in BETAS:
                    candidates.append(
                        _candidate("AAA", history, horizon, alpha, beta, gamma, season_length)
                    )
    fitted = [item for item in candidates if item is not None]
    if not fitted:
        last = float(history[-1])
        return ETSForecast("ANN", 0.2, None, None, 0.0, tuple(last for _ in range(horizon)))
    return min(fitted, key=lambda item: (item.aic, _spec_rank(item.spec), item.alpha))


def _candidate(
    spec: str,
    history: list[float],
    horizon: int,
    alpha: float,
    beta: float | None,
    gamma: float | None,
    season_length: int,
) -> ETSForecast | None:
    scored = _fit(history, horizon, alpha, beta, gamma, season_length)
    if scored is None:
        return None
    sse, n_obs, forecast = scored
    parameters = 2
    if beta is not None:
        parameters += 2
    if gamma is not None:
        parameters += 1 + season_length
    aic = _aic(sse, n_obs, parameters)
    return ETSForecast(spec, alpha, beta, gamma, aic, forecast)


def _fit(
    history: list[float],
    horizon: int,
    alpha: float,
    beta: float | None,
    gamma: float | None,
    season_length: int,
) -> tuple[float, int, tuple[float, ...]] | None:
    if season_length:
        return _fit_seasonal(history, horizon, alpha, beta, gamma, season_length)
    return _fit_nonseasonal(history, horizon, alpha, beta)


def _fit_nonseasonal(
    history: list[float],
    horizon: int,
    alpha: float,
    beta: float | None,
) -> tuple[float, int, tuple[float, ...]] | None:
    if len(history) < 2:
        return None
    level = history[0]
    trend = (history[1] - history[0]) if beta is not None else 0.0
    sse = 0.0
    count = 0
    for value in history[1:]:
        fitted = level + trend
        error = value - fitted
        sse += error * error
        count += 1
        previous = level
        level = alpha * value + (1.0 - alpha) * (previous + trend)
        if beta is not None:
            trend = beta * (level - previous) + (1.0 - beta) * trend
    forecast = tuple(level + step * trend for step in range(1, horizon + 1))
    return sse, count, forecast


def _fit_seasonal(
    history: list[float],
    horizon: int,
    alpha: float,
    beta: float | None,
    gamma: float | None,
    season_length: int,
) -> tuple[float, int, tuple[float, ...]] | None:
    if gamma is None or len(history) < season_length * 2:
        return None
    first = history[:season_length]
    level = sum(first) / season_length
    second = history[season_length : season_length * 2]
    second_mean = sum(second) / season_length
    trend = ((second_mean - level) / season_length) if beta is not None else 0.0
    seasonals = [value - level for value in first]
    sse = 0.0
    count = 0
    for index in range(season_length, len(history)):
        slot = index % season_length
        old_season = seasonals[slot]
        fitted = level + trend + old_season
        value = history[index]
        error = value - fitted
        sse += error * error
        count += 1
        previous = level
        level = alpha * (value - old_season) + (1.0 - alpha) * (previous + trend)
        if beta is not None:
            trend = beta * (level - previous) + (1.0 - beta) * trend
        seasonals[slot] = gamma * (value - level) + (1.0 - gamma) * old_season
    if count < 2:
        return None
    last_index = len(history) - 1
    forecast: list[float] = []
    for step in range(1, horizon + 1):
        slot = (last_index + step) % season_length
        forecast.append(level + step * trend + seasonals[slot])
    return sse, count, tuple(forecast)


def _aic(sse: float, n_obs: int, parameters: int) -> float:
    if n_obs < 2:
        return math.inf
    if sse <= 1e-12:
        return -1e18 + parameters
    return n_obs * math.log(sse / n_obs) + 2 * parameters


def _spec_rank(spec: str) -> int:
    return {"ANN": 0, "AAN": 1, "ANA": 2, "AAA": 3}.get(spec, 9)
