"""ShelfSense forecasting contracts.

RetailPulse remains the system of record for the lakehouse. M1 builds the
Walmart M5 long sales fact. M2 builds the leak-free feature table. M3 trains
LightGBM and AutoETS and appoints a champion from the backtest matrix. M4
turns the next 7 days of forecast into safety stock and a store order.
"""

from shelfsense.backtest import bias, mae, rolling_origins, wape
from shelfsense.contract import (
    HORIZONS_DAYS,
    MIN_HISTORY_DAYS,
    ORIGIN_STEP_DAYS,
    SERIES,
    SeriesContract,
    SeriesStatus,
    ready_series,
    series_by_id,
)
from shelfsense.decisions import (
    FORECAST_ERROR_BY_ITEM_TABLE,
    FORECAST_VS_ACTUAL_TABLE,
    FORECASTS_TABLE,
    LEAD_TIME_DAYS,
    REORDER_SUGGESTIONS_TABLE,
    run_weekly_batch,
)
from shelfsense.features import FEATURE_TABLE, build_features, score_baselines
from shelfsense.governance import (
    CHAMPION_APPOINTMENTS_OPEN,
    CandidateRequest,
    candidate_blockers,
    champion_blockers,
)
from shelfsense.leakage import (
    ACCEPTANCE_PROTOCOL,
    ALLOWED_FEATURE_SOURCES,
    feature_source_denial,
    feature_visible,
    protocol_permitted,
    target_window,
)
from shelfsense.sales_long import SALES_LONG_TABLE, build_sales_long
from shelfsense.training import MODEL_AUTOETS, MODEL_LIGHTGBM, train_models

__version__ = "0.0.1"

__all__ = [
    "ACCEPTANCE_PROTOCOL",
    "ALLOWED_FEATURE_SOURCES",
    "CHAMPION_APPOINTMENTS_OPEN",
    "FEATURE_TABLE",
    "FORECASTS_TABLE",
    "FORECAST_ERROR_BY_ITEM_TABLE",
    "FORECAST_VS_ACTUAL_TABLE",
    "HORIZONS_DAYS",
    "LEAD_TIME_DAYS",
    "MIN_HISTORY_DAYS",
    "MODEL_AUTOETS",
    "MODEL_LIGHTGBM",
    "ORIGIN_STEP_DAYS",
    "REORDER_SUGGESTIONS_TABLE",
    "SALES_LONG_TABLE",
    "SERIES",
    "CandidateRequest",
    "SeriesContract",
    "SeriesStatus",
    "bias",
    "build_features",
    "build_sales_long",
    "candidate_blockers",
    "champion_blockers",
    "feature_source_denial",
    "feature_visible",
    "mae",
    "protocol_permitted",
    "ready_series",
    "rolling_origins",
    "run_weekly_batch",
    "score_baselines",
    "series_by_id",
    "target_window",
    "train_models",
    "wape",
]
