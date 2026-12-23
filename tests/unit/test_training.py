"""M3 trains inside each fold, scores the matrix, and aliases the champion."""

from datetime import date, timedelta
from decimal import Decimal

import pytest

from shelfsense.ets import autoets_forecast
from shelfsense.features import MOVING_AVERAGE_28, SEASONAL_NAIVE, Fold, rolling_folds
from shelfsense.training import (
    CANDIDATE_ALIAS,
    CHAMPION_ALIAS,
    LIGHTGBM_FEATURES,
    MODEL_AUTOETS,
    MODEL_LIGHTGBM,
    MatrixRow,
    assign_aliases,
    build_results_matrix,
    department_id,
    log_experiment,
    mover_segment,
    select_champion,
    train_models,
    wape_chart_svg,
)

START = date(2011, 1, 29)


def test_autoets_tracks_a_weekly_season():
    history = [float(1 + index % 7) for index in range(56)]
    forecast = autoets_forecast(history, 7)
    errors = [abs(forecast.values[step] - history[step]) for step in range(7)]

    assert forecast.spec in {"ANA", "AAA"}
    assert sum(errors) < 1


def test_mover_thresholds_and_department_ids():
    assert mover_segment(Decimal("0.4")) == "slow"
    assert mover_segment(Decimal(1)) == "medium"
    assert mover_segment(Decimal("4.9")) == "medium"
    assert mover_segment(Decimal(5)) == "fast"
    assert department_id({"item_id": "FOODS_1_001"}) == "FOODS_1"
    assert department_id({"item_id": "FOODS_1_001", "dept_id": "FOODS_3"}) == "FOODS_3"
    assert "sales" not in LIGHTGBM_FEATURES


def test_training_rows_stop_before_each_fold():
    rows = _panel()
    folds = rolling_folds(START + timedelta(days=139))
    seen: list[int] = []

    class Recorder:
        def fit_predict(self, train, test, fold):
            assert train
            assert all(row["date"] < fold.start for row in train)
            assert all(fold.start <= row["date"] <= fold.end for row in test)
            seen.append(fold.fold_id)
            return [float(row["sales"]) for row in test]

    outcome = train_models(
        rows,
        folds,
        models={MODEL_LIGHTGBM: Recorder(), MODEL_AUTOETS: Recorder()},
    )

    assert seen == [1, 1, 2, 2, 3, 3]
    assert outcome.champion in {MODEL_LIGHTGBM, MODEL_AUTOETS, None}


def test_department_and_mover_wape():
    fold = Fold(1, date(2011, 3, 1), date(2011, 3, 28))
    foods = {"item_id": "FOODS_1_001", "store_id": "CA_1", "sales": 10, "date": date(2011, 3, 1)}
    hobbies = {"item_id": "HOBBIES_1_001", "store_id": "CA_1", "sales": 10, "date": date(2011, 3, 2)}
    predictions = {
        MODEL_LIGHTGBM: (
            (fold, foods, 10.0),
            (fold, hobbies, 12.0),
        )
    }
    matrix = build_results_matrix(
        predictions,
        mover_of={
            ("FOODS_1_001", "CA_1"): "fast",
            ("HOBBIES_1_001", "CA_1"): "slow",
        },
    )

    assert _cell(matrix, MODEL_LIGHTGBM, "department", "FOODS_1").wape == Decimal("0.0000")
    assert _cell(matrix, MODEL_LIGHTGBM, "department", "HOBBIES_1").wape == Decimal("0.2000")
    assert _cell(matrix, MODEL_LIGHTGBM, "mover", "fast").wape == Decimal("0.0000")
    assert _cell(matrix, MODEL_LIGHTGBM, "mover", "slow").wape == Decimal("0.2000")
    assert _cell(matrix, MODEL_LIGHTGBM, "overall", "all").bias == Decimal("1.0000")
    assert _cell(matrix, MODEL_LIGHTGBM, "overall", "all").mae == Decimal("1.0000")


def test_champion_is_the_model_that_beats_seasonal_naive():
    matrix = (
        _overall(SEASONAL_NAIVE, "0.4000", "0.1000", "2.0000"),
        _overall(MOVING_AVERAGE_28, "0.3500", "0.0000", "1.5000"),
        _overall(MODEL_LIGHTGBM, "0.2000", "0.0500", "1.0000"),
        _overall(MODEL_AUTOETS, "0.2500", "0.0000", "1.2000"),
    )

    assert select_champion(matrix) == MODEL_LIGHTGBM
    aliases = assign_aliases(MODEL_LIGHTGBM)
    by_model = {item.model: item for item in aliases}
    assert by_model[MODEL_LIGHTGBM].registry_name == "retail.ml.lightgbm_global"
    assert by_model[MODEL_LIGHTGBM].aliases == (CHAMPION_ALIAS,)
    assert by_model[MODEL_AUTOETS].registry_name == "retail.ml.autoets_local"
    assert by_model[MODEL_AUTOETS].aliases == (CANDIDATE_ALIAS,)


def test_no_champion_when_both_models_lose_to_seasonal_naive():
    matrix = (
        _overall(SEASONAL_NAIVE, "0.1000", "0", "1"),
        _overall(MODEL_LIGHTGBM, "0.3000", "0", "2"),
        _overall(MODEL_AUTOETS, "0.2000", "0", "1"),
    )

    assert select_champion(matrix) is None
    assert all(item.aliases == (CANDIDATE_ALIAS,) for item in assign_aliases(None))


def test_tied_wape_breaks_on_mae():
    matrix = (
        _overall(SEASONAL_NAIVE, "0.5000", "0", "3"),
        _overall(MODEL_LIGHTGBM, "0.2000", "0", "1.5000"),
        _overall(MODEL_AUTOETS, "0.2000", "0", "1.0000"),
    )

    assert select_champion(matrix) == MODEL_AUTOETS


def test_experiment_logs_params_metrics_and_chart(tmp_path):
    rows = _panel()
    folds = rolling_folds(START + timedelta(days=139))

    class CopySales:
        def fit_predict(self, train, test, fold):
            del train, fold
            return [float(row["sales"]) for row in test]

    outcome = train_models(
        rows,
        folds,
        models={MODEL_LIGHTGBM: CopySales(), MODEL_AUTOETS: CopySales()},
    )
    chart = wape_chart_svg(outcome.matrix)
    tracking = tmp_path / "mlruns"
    run_id = log_experiment(outcome, tracking)

    assert "Pooled WAPE by model" in chart
    assert run_id
    import mlflow

    from shelfsense.training import _sqlite_uri

    mlflow.set_tracking_uri(_sqlite_uri(tracking / "mlflow.db"))
    parent = mlflow.get_run(run_id)
    assert parent.data.params["horizon_days"] == "28"
    assert parent.data.params["sales_embargo_days"] == "28"
    assert parent.data.params["autoets_criterion"] == "aic"
    assert float(parent.data.metrics[f"{MODEL_LIGHTGBM}_wape"]) == 0.0
    client = mlflow.MlflowClient()
    artifacts = [item.path for item in client.list_artifacts(run_id)]
    charts = [item.path for item in client.list_artifacts(run_id, "charts")]
    assert "results_matrix.csv" in artifacts
    assert "registry.json" in artifacts
    assert "charts/wape_by_model.svg" in charts
    assert outcome.champion == MODEL_AUTOETS
    champion = client.get_model_version_by_alias("retail.ml.autoets_local", "champion")
    candidate = client.get_model_version_by_alias("retail.ml.lightgbm_global", "candidate")
    assert champion.version
    assert candidate.version


def test_lightgbm_and_autoets_fit_on_three_folds():
    pytest.importorskip("lightgbm")
    from shelfsense.features import build_features

    rows = build_features(_wide_sales(), _calendar(140))
    outcome = train_models(rows)
    fitted = [row for row in outcome.matrix if row.fold_id == "all" and row.segment_type == "overall"]
    models = {row.model for row in fitted}

    assert {MODEL_LIGHTGBM, MODEL_AUTOETS, SEASONAL_NAIVE, MOVING_AVERAGE_28} <= models
    assert all(row.rows > 0 for row in fitted)
    mover_rows = [row for row in outcome.matrix if row.segment_type == "mover" and row.model == MODEL_LIGHTGBM]
    assert {row.segment for row in mover_rows} == {"fast", "medium", "slow"}
    departments = {row.segment for row in outcome.matrix if row.segment_type == "department"}
    assert {"FOODS_1", "HOBBIES_1", "HOUSEHOLD_2"} <= departments


def _panel() -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for offset in range(140):
        day = START + timedelta(days=offset)
        rows.append(_point("FOODS_1_001", "CA_1", day, 10 + (offset % 7), 10))
        rows.append(_point("HOBBIES_1_001", "CA_1", day, 1 if offset % 20 == 0 else 0, 0))
        rows.append(_point("HOUSEHOLD_2_001", "TX_1", day, 3, 3))
    return rows


def _point(item: str, store: str, day: date, sales: int, lag: int) -> dict[str, object]:
    return {
        "item_id": item,
        "store_id": store,
        "date": day,
        "sales": sales,
        "lag_28": lag,
        "mean_28_lag28": Decimal(lag),
    }


def _wide_sales() -> list[dict[str, object]]:
    specs = (
        ("FOODS_1_001", "CA_1", "CA", 10),
        ("HOBBIES_1_001", "CA_1", "CA", 0),
        ("HOUSEHOLD_2_001", "TX_1", "TX", 3),
    )
    rows: list[dict[str, object]] = []
    for item, store, state, level in specs:
        for offset in range(140):
            sales = level if level else (1 if offset % 20 == 0 else 0)
            rows.append(
                {
                    "item_id": item,
                    "store_id": store,
                    "state_id": state,
                    "date": START + timedelta(days=offset),
                    "sales": (level + (offset % 7)) if level >= 5 else sales,
                    "sell_price": "2.00",
                }
            )
    return rows


def _calendar(days: int) -> list[dict[str, str]]:
    rows = []
    for offset in range(days):
        day = START + timedelta(days=offset)
        rows.append(
            {
                "date": day.isoformat(),
                "wday": str((day.weekday() + 2) % 7 + 1),
                "snap_CA": "0",
                "snap_TX": "0",
                "snap_WI": "0",
                "event_type_1": "",
                "event_type_2": "",
            }
        )
    return rows


def _overall(model: str, wape: str, bias: str, mae: str) -> MatrixRow:
    return MatrixRow(model, "all", "overall", "all", 28, Decimal(wape), Decimal(bias), Decimal(mae))


def _cell(matrix: tuple[MatrixRow, ...], model: str, segment_type: str, segment: str) -> MatrixRow:
    matches = [
        row
        for row in matrix
        if row.model == model and row.fold_id == "all" and row.segment_type == segment_type and row.segment == segment
    ]
    assert len(matches) == 1
    return matches[0]
