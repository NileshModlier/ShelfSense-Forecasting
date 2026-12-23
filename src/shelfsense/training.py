"""M3 training: one global LightGBM model and local AutoETS models.

Each of the three 28-day folds is fit only on rows dated before the fold.
Reported metrics come from those folds. A model becomes champion when its
pooled WAPE is lower than the seasonal naive. The other trained model stays
the candidate. This module does not open the manual governance gate.
"""

from __future__ import annotations

import csv
import json
import os
import tempfile
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from shelfsense.backtest import bias, mae, wape
from shelfsense.ets import SEASON_LENGTH, autoets_forecast
from shelfsense.features import (
    FEATURE_COLUMNS,
    HORIZON_DAYS,
    MOVING_AVERAGE_28,
    RATE,
    SALES_EMBARGO_DAYS,
    SALES_FEATURE_COLUMNS,
    SEASONAL_NAIVE,
    Fold,
    read_feature_table,
    rolling_folds,
)

MODEL_LIGHTGBM = "lightgbm_global"
MODEL_AUTOETS = "autoets_local"
TRAINED_MODELS = (MODEL_LIGHTGBM, MODEL_AUTOETS)
CHAMPION_ALIAS = "champion"
CANDIDATE_ALIAS = "candidate"
EXPERIMENT_NAME = "shelfsense-forecasting"

# Mean daily units on the history before the first fold.
SLOW_BELOW = Decimal(1)
FAST_AT = Decimal(5)
MOVER_ORDER = ("fast", "medium", "slow")

LIGHTGBM_FEATURES = (
    *SALES_FEATURE_COLUMNS,
    "price_vs_4wk",
    "sell_price",
    "day_of_week",
    "snap",
    "event_flags",
)

DEFAULT_FEATURE_PATH = Path("data/out/sales_features.csv")
DEFAULT_MATRIX_PATH = Path("data/out/results_matrix.csv")
DEFAULT_REGISTRY_PATH = Path("data/out/registry.json")
DEFAULT_TRACKING_PATH = Path("data/out/mlruns")

MATRIX_COLUMNS = (
    "model",
    "fold_id",
    "segment_type",
    "segment",
    "rows",
    "wape",
    "bias",
    "mae",
)


@dataclass(frozen=True)
class MatrixRow:
    """One cell of the results matrix."""

    model: str
    fold_id: str
    segment_type: str
    segment: str
    rows: int
    wape: Decimal | None
    bias: Decimal | None
    mae: Decimal | None


@dataclass(frozen=True)
class AliasAssignment:
    """Unity Catalog model name and the aliases on its registered version."""

    model: str
    registry_name: str
    version: int
    aliases: tuple[str, ...]


@dataclass(frozen=True)
class TrainingOutcome:
    """Backtest matrix, champion, and registry assignments."""

    matrix: tuple[MatrixRow, ...]
    champion: str | None
    reason: str
    aliases: tuple[AliasAssignment, ...]
    approver: str
    estimators: dict[str, object] = field(default_factory=dict)


def department_id(row: Mapping[str, object]) -> str:
    """Department from ``dept_id`` or from the M5 item id ``CAT_DEPT_ITEM``."""

    if row.get("dept_id"):
        return str(row["dept_id"])
    parts = str(row["item_id"]).split("_")
    if len(parts) >= 2:
        return "_".join(parts[:2])
    return str(row["item_id"])


def mover_segment(mean_units: Decimal) -> str:
    """Classify a series by its mean daily units before the first fold."""

    if mean_units < SLOW_BELOW:
        return "slow"
    if mean_units < FAST_AT:
        return "medium"
    return "fast"


def select_champion(matrix: Sequence[MatrixRow]) -> str | None:
    """Pick the trained model with the lowest pooled WAPE, when it beats seasonal naive."""

    overall = {
        row.model: row
        for row in matrix
        if row.fold_id == "all" and row.segment_type == "overall" and row.segment == "all"
    }
    reference = overall.get(SEASONAL_NAIVE)
    eligible: list[MatrixRow] = []
    for model in TRAINED_MODELS:
        row = overall.get(model)
        if row is None or row.wape is None:
            continue
        if reference is not None and reference.wape is not None and row.wape >= reference.wape:
            continue
        eligible.append(row)
    if not eligible:
        return None
    winner = min(eligible, key=lambda row: (row.wape, row.mae or Decimal(0), abs(row.bias or 0), row.model))
    return winner.model


def assign_aliases(champion: str | None, *, version: int = 1) -> tuple[AliasAssignment, ...]:
    """Champion alias on the winner. Candidate alias on the other trained model."""

    assigned: list[AliasAssignment] = []
    for model in TRAINED_MODELS:
        if champion is None:
            aliases: tuple[str, ...] = (CANDIDATE_ALIAS,)
        elif model == champion:
            aliases = (CHAMPION_ALIAS,)
        else:
            aliases = (CANDIDATE_ALIAS,)
        assigned.append(
            AliasAssignment(
                model=model,
                registry_name=f"retail.ml.{model}",
                version=version,
                aliases=aliases,
            )
        )
    return tuple(assigned)


def train_models(
    rows: Sequence[Mapping[str, object]],
    folds: Sequence[Fold] | None = None,
    *,
    approver: str = "shelfsense-m3",
    models: Mapping[str, object] | None = None,
) -> TrainingOutcome:
    """Fit both models on the three rolling folds and build the results matrix."""

    if not rows:
        raise ValueError("feature table is empty")
    last_date = _as_date(max(rows, key=lambda row: _as_date(row["date"]))["date"])
    resolved = tuple(folds) if folds is not None else rolling_folds(last_date)
    movers = _mover_map(rows, resolved[0].start)
    predictions: dict[str, list[tuple[Fold, Mapping[str, object], float]]] = {
        MODEL_LIGHTGBM: [],
        MODEL_AUTOETS: [],
        SEASONAL_NAIVE: [],
        MOVING_AVERAGE_28: [],
    }
    fitted: dict[str, object] = {
        MODEL_LIGHTGBM: LightGBMGlobal(),
        MODEL_AUTOETS: AutoETSLocal(),
    }
    if models:
        fitted.update(models)
    lightgbm = fitted[MODEL_LIGHTGBM]
    autoets = fitted[MODEL_AUTOETS]
    for fold in resolved:
        train = [row for row in rows if _as_date(row["date"]) < fold.start]
        test = [row for row in rows if fold.start <= _as_date(row["date"]) <= fold.end]
        _guard_fold(train, test, fold)
        for row, pred in zip(test, lightgbm.fit_predict(train, test, fold), strict=True):
            predictions[MODEL_LIGHTGBM].append((fold, row, pred))
        for row, pred in zip(test, autoets.fit_predict(train, test, fold), strict=True):
            predictions[MODEL_AUTOETS].append((fold, row, pred))
        for row in test:
            if row.get("lag_28") is not None:
                predictions[SEASONAL_NAIVE].append((fold, row, float(row["lag_28"])))
            if row.get("mean_28_lag28") is not None:
                predictions[MOVING_AVERAGE_28].append((fold, row, float(row["mean_28_lag28"])))
    matrix = build_results_matrix(predictions, mover_of=movers)
    champion = select_champion(matrix)
    if champion is None:
        reason = "no trained model beat the seasonal naive pooled WAPE"
    else:
        reason = f"{champion} has the lowest pooled WAPE and beats {SEASONAL_NAIVE}"
    return TrainingOutcome(
        matrix=matrix,
        champion=champion,
        reason=reason,
        aliases=assign_aliases(champion),
        approver=approver,
        estimators=fitted,
    )


def build_results_matrix(
    predictions: Mapping[str, Sequence[tuple[Fold, Mapping[str, object], float]]],
    *,
    mover_of: Mapping[tuple[str, str], str],
) -> tuple[MatrixRow, ...]:
    """Overall metrics by fold, pooled metrics, department WAPE, and mover WAPE."""

    built: list[MatrixRow] = []
    for model in (SEASONAL_NAIVE, MOVING_AVERAGE_28, *TRAINED_MODELS):
        pairs = list(predictions.get(model, ()))
        by_fold: dict[int, list[tuple[Fold, Mapping[str, object], float]]] = defaultdict(list)
        for item in pairs:
            by_fold[item[0].fold_id].append(item)
        for fold_id in sorted(by_fold):
            built.append(_matrix_row(model, str(fold_id), "overall", "all", by_fold[fold_id]))
        built.append(_matrix_row(model, "all", "overall", "all", pairs))
        departments: dict[str, list[tuple[Fold, Mapping[str, object], float]]] = defaultdict(list)
        movers: dict[str, list[tuple[Fold, Mapping[str, object], float]]] = defaultdict(list)
        for item in pairs:
            row = item[1]
            departments[department_id(row)].append(item)
            key = (str(row["item_id"]), str(row["store_id"]))
            segment = mover_of.get(key)
            if segment is not None:
                movers[segment].append(item)
        for name in sorted(departments):
            built.append(_matrix_row(model, "all", "department", name, departments[name]))
        for name in MOVER_ORDER:
            if name in movers:
                built.append(_matrix_row(model, "all", "mover", name, movers[name]))
    return tuple(built)


def wape_chart_svg(matrix: Sequence[MatrixRow]) -> str:
    """Bar chart of pooled WAPE for every model that has a score."""

    bars = [
        row
        for row in matrix
        if row.fold_id == "all" and row.segment_type == "overall" and row.segment == "all" and row.wape is not None
    ]
    bars = sorted(bars, key=lambda row: row.model)
    width = 520
    height = 48 + 36 * max(len(bars), 1)
    peak = max((row.wape for row in bars), default=Decimal(1))
    if peak == 0:
        peak = Decimal(1)
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">',
        '<text x="16" y="22" font-size="14">Pooled WAPE by model</text>',
        '<text x="16" y="40" font-size="11">Source: three rolling 28-day folds</text>',
    ]
    for index, row in enumerate(bars):
        top = 56 + index * 36
        bar_width = int(Decimal(240) * row.wape / peak)
        lines.append(f'<text x="16" y="{top + 14}" font-size="12">{_xml(row.model)}</text>')
        lines.append(f'<rect x="180" y="{top}" width="{bar_width}" height="18" fill="#3d5a40"/>')
        lines.append(f'<text x="{190 + bar_width}" y="{top + 14}" font-size="12">{row.wape}</text>')
    lines.append("</svg>")
    return "\n".join(lines)


def write_results_matrix(matrix: Sequence[MatrixRow], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=MATRIX_COLUMNS)
        writer.writeheader()
        for row in matrix:
            writer.writerow(
                {
                    "model": row.model,
                    "fold_id": row.fold_id,
                    "segment_type": row.segment_type,
                    "segment": row.segment,
                    "rows": str(row.rows),
                    "wape": "" if row.wape is None else format(row.wape, "f"),
                    "bias": "" if row.bias is None else format(row.bias, "f"),
                    "mae": "" if row.mae is None else format(row.mae, "f"),
                }
            )


def write_registry(outcome: TrainingOutcome, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "approver": outcome.approver,
        "champion": outcome.champion,
        "reason": outcome.reason,
        "models": [
            {
                "model": item.model,
                "registry_name": item.registry_name,
                "version": item.version,
                "aliases": list(item.aliases),
            }
            for item in outcome.aliases
        ],
    }
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def log_experiment(outcome: TrainingOutcome, tracking_uri: Path) -> str:
    """Log parameters, metrics, the matrix, and the WAPE chart to MLflow.

    Returns the summary run id. Tracking is a SQLite store under ``tracking_uri``.
    The registry uses that same store, or ``MLFLOW_REGISTRY_URI`` when it is set
    to ``databricks-uc`` for Unity Catalog.
    """

    import mlflow
    from mlflow.tracking import MlflowClient

    tracking_uri.mkdir(parents=True, exist_ok=True)
    backend = _sqlite_uri(tracking_uri / "mlflow.db")
    registry_backend = os.environ.get("MLFLOW_REGISTRY_URI", backend)
    mlflow.set_tracking_uri(backend)
    mlflow.set_registry_uri(registry_backend)
    artifact_root = (tracking_uri / "artifacts").resolve()
    artifact_root.mkdir(parents=True, exist_ok=True)
    client = MlflowClient(tracking_uri=backend, registry_uri=registry_backend)
    if client.get_experiment_by_name(EXPERIMENT_NAME) is None:
        client.create_experiment(EXPERIMENT_NAME, artifact_location=artifact_root.as_uri())
    mlflow.set_experiment(EXPERIMENT_NAME)
    artifact_dir = tracking_uri / "artifacts"
    artifact_dir.mkdir(parents=True, exist_ok=True)
    matrix_path = artifact_dir / "results_matrix.csv"
    chart_path = artifact_dir / "wape_by_model.svg"
    registry_path = artifact_dir / "registry.json"
    write_results_matrix(outcome.matrix, matrix_path)
    chart_path.write_text(wape_chart_svg(outcome.matrix), encoding="utf-8")
    write_registry(outcome, registry_path)
    with mlflow.start_run(run_name="m3-results") as parent:
        mlflow.log_params(_parameters(outcome))
        mlflow.log_metrics(_metrics(outcome.matrix))
        mlflow.log_artifact(str(matrix_path))
        mlflow.log_artifact(str(chart_path), artifact_path="charts")
        mlflow.log_artifact(str(registry_path))
        parent_id = parent.info.run_id
        for assignment in outcome.aliases:
            with mlflow.start_run(run_name=assignment.model, nested=True):
                row = _overall(outcome.matrix, assignment.model)
                if row is not None:
                    mlflow.log_metrics(_row_metrics(row))
                mlflow.log_param("registry_name", assignment.registry_name)
                _log_model_artifact(assignment.model, outcome.estimators)
        _register_aliases(client, outcome, parent_id)
    return parent_id


class LightGBMGlobal:
    """One gradient-boosted tree for every series. ``sales`` is the label, not a feature."""

    def __init__(self) -> None:
        self.boosters: list[object] = []

    def fit_predict(
        self,
        train: Sequence[Mapping[str, object]],
        test: Sequence[Mapping[str, object]],
        fold: Fold,
    ) -> list[float]:
        del fold
        if not test:
            return []
        if len(train) < 2:
            fallback = float(train[0]["sales"]) if train else 0.0
            return [max(0.0, fallback) for _ in test]
        import lightgbm as lgb

        model = lgb.LGBMRegressor(
            objective="regression",
            n_estimators=40,
            learning_rate=0.1,
            num_leaves=7,
            min_child_samples=1,
            subsample=1.0,
            colsample_bytree=1.0,
            random_state=7,
            verbosity=-1,
        )
        model.fit(_frame(train), [float(row["sales"]) for row in train])
        self.boosters.append(model)
        predicted = model.predict(_frame(test))
        return [max(0.0, float(value)) for value in predicted]


class AutoETSLocal:
    """A separate AutoETS model for each item and store, fit before the fold."""

    def __init__(self) -> None:
        self.selected: list[dict[str, object]] = []

    def fit_predict(
        self,
        train: Sequence[Mapping[str, object]],
        test: Sequence[Mapping[str, object]],
        fold: Fold,
    ) -> list[float]:
        history: dict[tuple[str, str], list[tuple[date, float]]] = defaultdict(list)
        for row in train:
            history[_key(row)].append((_as_date(row["date"]), float(row["sales"])))
        forecasts: dict[tuple[str, str], tuple[float, ...]] = {}
        chosen: list[dict[str, object]] = []
        for key, series in history.items():
            ordered = [value for _, value in sorted(series)]
            fit = autoets_forecast(ordered, HORIZON_DAYS, season_length=SEASON_LENGTH)
            forecasts[key] = fit.values
            chosen.append(
                {
                    "item_id": key[0],
                    "store_id": key[1],
                    "fold_start": fold.start.isoformat(),
                    "spec": fit.spec,
                    "alpha": fit.alpha,
                    "beta": fit.beta,
                    "gamma": fit.gamma,
                    "aic": fit.aic,
                }
            )
        self.selected.append({"fold_start": fold.start.isoformat(), "series": chosen})
        predicted: list[float] = []
        for row in test:
            values = forecasts.get(_key(row))
            if not values:
                predicted.append(0.0)
                continue
            step = (_as_date(row["date"]) - fold.start).days
            if step < 0 or step >= len(values):
                predicted.append(max(0.0, values[-1]))
            else:
                predicted.append(max(0.0, values[step]))
        return predicted


def _guard_fold(
    train: Sequence[Mapping[str, object]],
    test: Sequence[Mapping[str, object]],
    fold: Fold,
) -> None:
    for row in train:
        if _as_date(row["date"]) >= fold.start:
            raise ValueError("training row is inside the fold")
    for row in test:
        day = _as_date(row["date"])
        if day < fold.start or day > fold.end:
            raise ValueError("test row is outside the fold")
    if "sales" in LIGHTGBM_FEATURES:
        raise ValueError("sales cannot be a LightGBM feature")


def _mover_map(rows: Sequence[Mapping[str, object]], first_fold: date) -> dict[tuple[str, str], str]:
    totals: dict[tuple[str, str], list[Decimal]] = defaultdict(list)
    for row in rows:
        if _as_date(row["date"]) >= first_fold:
            continue
        totals[_key(row)].append(Decimal(str(row["sales"])))
    classified: dict[tuple[str, str], str] = {}
    for key, values in totals.items():
        mean_units = sum(values, Decimal(0)) / Decimal(len(values))
        classified[key] = mover_segment(mean_units)
    return classified


def _matrix_row(
    model: str,
    fold_id: str,
    segment_type: str,
    segment: str,
    pairs: Sequence[tuple[Fold, Mapping[str, object], float]],
) -> MatrixRow:
    actual = [int(str(item[1]["sales"])) for item in pairs]
    predicted = [_score_decimal(item[2]) for item in pairs]
    return MatrixRow(
        model=model,
        fold_id=fold_id,
        segment_type=segment_type,
        segment=segment,
        rows=len(actual),
        wape=wape(actual, predicted),
        bias=bias(actual, predicted),
        mae=mae(actual, predicted),
    )


def _frame(rows: Sequence[Mapping[str, object]]) -> list[list[float]]:
    return [[_number(row.get(column)) for column in LIGHTGBM_FEATURES] for row in rows]


def _number(value: object) -> float:
    if value is None or value == "":
        return float("nan")
    return float(value)


def _score_decimal(value: float) -> Decimal:
    return Decimal(format(value, ".6f")).quantize(RATE, rounding=ROUND_HALF_UP)


def _key(row: Mapping[str, object]) -> tuple[str, str]:
    return str(row["item_id"]), str(row["store_id"])


def _as_date(value: object) -> date:
    if type(value) is date:
        return value
    return date.fromisoformat(str(value))


def _overall(matrix: Sequence[MatrixRow], model: str) -> MatrixRow | None:
    for row in matrix:
        if row.model == model and row.fold_id == "all" and row.segment_type == "overall":
            return row
    return None


def _parameters(outcome: TrainingOutcome) -> dict[str, str]:
    return {
        "sales_embargo_days": str(SALES_EMBARGO_DAYS),
        "horizon_days": str(HORIZON_DAYS),
        "fold_count": "3",
        "mover_slow_below": format(SLOW_BELOW, "f"),
        "mover_fast_at": format(FAST_AT, "f"),
        "lightgbm_features": ",".join(LIGHTGBM_FEATURES),
        "lightgbm_n_estimators": "40",
        "autoets_season_length": str(SEASON_LENGTH),
        "autoets_criterion": "aic",
        "autoets_family": "additive",
        "approver": outcome.approver,
        "champion": outcome.champion or "",
    }


def _metrics(matrix: Sequence[MatrixRow]) -> dict[str, float]:
    metrics: dict[str, float] = {}
    for row in matrix:
        if row.fold_id != "all" or row.wape is None:
            continue
        prefix = _metric_name(row)
        metrics[f"{prefix}_wape"] = float(row.wape)
        if row.segment_type == "overall" and row.bias is not None and row.mae is not None:
            metrics[f"{prefix}_bias"] = float(row.bias)
            metrics[f"{prefix}_mae"] = float(row.mae)
    return metrics


def _row_metrics(row: MatrixRow) -> dict[str, float]:
    metrics: dict[str, float] = {}
    if row.wape is not None:
        metrics["wape"] = float(row.wape)
    if row.bias is not None:
        metrics["bias"] = float(row.bias)
    if row.mae is not None:
        metrics["mae"] = float(row.mae)
    return metrics


def _metric_name(row: MatrixRow) -> str:
    if row.segment_type == "overall":
        return row.model
    return f"{row.model}_{row.segment_type}_{row.segment}"


def _log_model_artifact(model: str, models: Mapping[str, object]) -> None:
    import mlflow

    payload = {"model": model, "feature_columns": list(FEATURE_COLUMNS)}
    estimator = models.get(model)
    if isinstance(estimator, LightGBMGlobal) and estimator.boosters:
        payload["folds_fit"] = len(estimator.boosters)
    if isinstance(estimator, AutoETSLocal) and estimator.selected:
        payload["last_fold"] = estimator.selected[-1]
    with tempfile.TemporaryDirectory() as directory:
        path = Path(directory) / "model.json"
        path.write_text(json.dumps(payload), encoding="utf-8")
        mlflow.log_artifact(str(path), artifact_path="models")


def _register_aliases(client: object, outcome: TrainingOutcome, run_id: str) -> None:
    """Register ``retail.ml.<model>`` and set the champion or candidate alias.

    SQLite and Unity Catalog both accept these alias calls.
    """

    from mlflow.exceptions import MlflowException

    for assignment in outcome.aliases:
        try:
            client.create_registered_model(assignment.registry_name)  # type: ignore[attr-defined]
        except MlflowException as error:
            if getattr(error, "error_code", "") != "RESOURCE_ALREADY_EXISTS":
                raise
        version = client.create_model_version(  # type: ignore[attr-defined]
            name=assignment.registry_name,
            source=f"runs:/{run_id}/registry.json",
            run_id=run_id,
        )
        for alias in assignment.aliases:
            client.set_registered_model_alias(  # type: ignore[attr-defined]
                assignment.registry_name,
                alias,
                version.version,
            )


def _sqlite_uri(database: Path) -> str:
    """SQLite tracking and registry URI. The file store is no longer accepted."""

    return "sqlite:///" + database.resolve().as_posix()


def _xml(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Train ShelfSense models and write the results matrix.")
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument("--matrix", type=Path, default=DEFAULT_MATRIX_PATH)
    parser.add_argument("--registry", type=Path, default=DEFAULT_REGISTRY_PATH)
    parser.add_argument("--tracking-uri", type=Path, default=DEFAULT_TRACKING_PATH)
    parser.add_argument("--approver", default="shelfsense-m3")
    args = parser.parse_args(argv)
    if not args.features.is_file():
        print(f"Missing feature table: {args.features}", file=sys.stderr)
        return 2
    outcome = train_models(read_feature_table(args.features), approver=args.approver)
    write_results_matrix(outcome.matrix, args.matrix)
    write_registry(outcome, args.registry)
    (args.matrix.parent / "wape_by_model.svg").write_text(wape_chart_svg(outcome.matrix), encoding="utf-8")
    log_experiment(outcome, args.tracking_uri)
    print(f"champion={outcome.champion or 'none'} reason={outcome.reason}")
    for item in outcome.aliases:
        print(f"{item.registry_name} aliases={','.join(item.aliases)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
