"""M2 leak-free features and baseline scores for ``retail.ml.sales_long``.

Sales features on target date ``T`` use sales and reference prices from
``T - 28`` and earlier. Posted price, day of week, SNAP, and event flags are
known on ``T``. Seasonal naive and the 28-day moving average are those
embargoed sales features. This module does not fit a model.
"""

from __future__ import annotations

import csv
import itertools
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from datetime import date, timedelta
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

from shelfsense.backtest import wape

FEATURE_TABLE = "retail.ml.sales_features"
BASELINE_TABLE = "retail.ml.baseline_results"

# Item and date are the lookup. Store stays in the key because sales_long is
# one series per store: the same item on the same date is not one row.
FEATURE_PRIMARY_KEY = ("item_id", "store_id", "date")

SALES_EMBARGO_DAYS = 28
HORIZON_DAYS = 28
FOLD_COUNT = 3

SEASONAL_NAIVE = "seasonal_naive"
MOVING_AVERAGE_28 = "moving_average_28"
BASELINES = (SEASONAL_NAIVE, MOVING_AVERAGE_28)

SALES_FEATURE_COLUMNS = (
    "lag_28",
    "lag_35",
    "lag_56",
    "mean_7_lag28",
    "mean_28_lag28",
    "std_28_lag28",
)

# Bits of event_flags. M5 event types are these four names.
EVENT_BITS = {
    "Cultural": 1,
    "National": 2,
    "Religious": 4,
    "Sporting": 8,
}

FEATURE_COLUMNS = (
    *FEATURE_PRIMARY_KEY,
    "sales",
    *SALES_FEATURE_COLUMNS,
    "price_vs_4wk",
    "sell_price",
    "day_of_week",
    "snap",
    "event_flags",
)

DEFAULT_SALES_LONG_PATH = Path("data/out/sales_long.csv")
DEFAULT_CALENDAR_PATH = Path("data/m5/calendar.csv")
DEFAULT_FEATURE_PATH = Path("data/out/sales_features.csv")
DEFAULT_BASELINE_PATH = Path("data/out/baseline_results.csv")

RATE = Decimal("0.0001")
_PRICE_WINDOW = 28
_MEAN_7 = 7


@dataclass(frozen=True)
class Fold:
    """One 28-day test window. Fold 1 is the earliest."""

    fold_id: int
    start: date
    end: date


@dataclass(frozen=True)
class BaselineScore:
    """WAPE for one baseline on one fold."""

    baseline: str
    fold_id: int
    start: date
    end: date
    rows: int
    wape: Decimal | None


def sales_cutoff(target: date) -> date:
    """Newest sales date a feature for ``target`` may use."""

    return target - timedelta(days=SALES_EMBARGO_DAYS)


def sales_feature_sources(target: date) -> dict[str, tuple[date, ...]]:
    """Calendar dates read by each sales feature for ``target``."""

    cutoff = sales_cutoff(target)
    return {
        "lag_28": (cutoff,),
        "lag_35": (cutoff - timedelta(days=7),),
        "lag_56": (cutoff - timedelta(days=28),),
        "mean_7_lag28": _ending(cutoff, _MEAN_7),
        "mean_28_lag28": _ending(cutoff, SALES_EMBARGO_DAYS),
        "std_28_lag28": _ending(cutoff, SALES_EMBARGO_DAYS),
    }


def embargo_violations(target: date) -> tuple[date, ...]:
    """Source dates newer than the sales cutoff. Empty when the map is legal."""

    cutoff = sales_cutoff(target)
    violations: list[date] = []
    for days in sales_feature_sources(target).values():
        violations.extend(day for day in days if day > cutoff)
    return tuple(violations)


def build_features(
    sales_rows: Sequence[Mapping[str, object]],
    calendar_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """One feature row per sales_long row. Rows are keyed by item, store, and date."""

    calendar = index_feature_calendar(calendar_rows)
    grouped: dict[tuple[str, str], list[Mapping[str, object]]] = defaultdict(list)
    for row in sales_rows:
        grouped[(str(row["item_id"]), str(row["store_id"]))].append(row)
    output: list[dict[str, object]] = []
    for key in sorted(grouped):
        output.extend(_features_for_series(grouped[key], calendar))
    output.sort(key=lambda row: (str(row["item_id"]), str(row["store_id"]), _as_date(row["date"])))
    return output


def index_feature_calendar(
    calendar_rows: Sequence[Mapping[str, object]],
) -> dict[date, dict[str, object]]:
    """Map a calendar date to wday, SNAP flags, and event types."""

    index: dict[date, dict[str, object]] = {}
    for row in calendar_rows:
        if "date" not in row or row["date"] in ("", None):
            raise ValueError("calendar is missing date")
        day = _as_date(row["date"])
        if day in index:
            raise ValueError(f"duplicate calendar date {day.isoformat()}")
        for column in ("wday", "snap_CA", "snap_TX", "snap_WI"):
            if column not in row or row[column] in ("", None):
                raise ValueError(f"calendar is missing {column}")
        index[day] = {
            "wday": int(str(row["wday"])),
            "snap_CA": _bit(row["snap_CA"]),
            "snap_TX": _bit(row["snap_TX"]),
            "snap_WI": _bit(row["snap_WI"]),
            "event_type_1": _event_text(row.get("event_type_1")),
            "event_type_2": _event_text(row.get("event_type_2")),
        }
    return index


def rolling_folds(
    last_date: date,
    *,
    folds: int = FOLD_COUNT,
    horizon_days: int = HORIZON_DAYS,
) -> tuple[Fold, ...]:
    """``folds`` contiguous test windows of ``horizon_days``, ending on ``last_date``.

    Fold 1 is the earliest. The windows do not overlap. The newest sales date
    used by a feature inside a fold is the day before that fold starts.
    """

    if folds < 1 or horizon_days < 1:
        raise ValueError("folds and horizon_days must be positive")
    built: list[Fold] = []
    end = last_date
    for fold_id in range(folds, 0, -1):
        start = end - timedelta(days=horizon_days - 1)
        built.append(Fold(fold_id, start, end))
        end = start - timedelta(days=1)
    built.reverse()
    return tuple(built)


def fold_problems(folds: Sequence[Fold]) -> tuple[str, ...]:
    """Reasons ``folds`` is not three contiguous 28-day windows."""

    problems: list[str] = []
    if len(folds) != FOLD_COUNT:
        problems.append(f"expected {FOLD_COUNT} folds")
    identities = [fold.fold_id for fold in folds]
    if identities != list(range(1, len(folds) + 1)):
        problems.append("fold ids must be 1..N in time order")
    for fold in folds:
        length = (fold.end - fold.start).days + 1
        if length != HORIZON_DAYS:
            problems.append(f"fold {fold.fold_id} has {length} days")
        if fold.end < fold.start:
            problems.append(f"fold {fold.fold_id} ends before it starts")
    for left, right in itertools.pairwise(folds):
        if right.start != left.end + timedelta(days=1):
            problems.append(f"fold {right.fold_id} does not start the day after fold {left.fold_id}")
        if right.start <= left.end:
            problems.append(f"fold {left.fold_id} overlaps fold {right.fold_id}")
    return tuple(problems)


def score_baselines(
    feature_rows: Sequence[Mapping[str, object]],
    folds: Sequence[Fold],
) -> tuple[BaselineScore, ...]:
    """Score seasonal naive and the 28-day moving average on each fold.

    Seasonal naive predicts ``lag_28``. The moving average predicts
    ``mean_28_lag28``. Rows whose prediction is null are not scored.
    """

    problems = fold_problems(folds)
    if problems:
        raise ValueError("; ".join(problems))
    scores: list[BaselineScore] = []
    for fold in folds:
        window = [
            row
            for row in feature_rows
            if fold.start <= _as_date(row["date"]) <= fold.end
        ]
        for baseline in BASELINES:
            actual: list[int] = []
            predicted: list[Decimal] = []
            for row in window:
                forecast = _prediction(row, baseline)
                if forecast is None:
                    continue
                actual.append(int(str(row["sales"])))
                predicted.append(forecast)
            scores.append(
                BaselineScore(
                    baseline=baseline,
                    fold_id=fold.fold_id,
                    start=fold.start,
                    end=fold.end,
                    rows=len(actual),
                    wape=wape(actual, predicted),
                )
            )
    return tuple(scores)


def write_feature_table(rows: Iterable[Mapping[str, object]], path: Path) -> int:
    """Write ``retail.ml.sales_features``. A duplicate key removes the partial file."""

    return _write_rows(rows, path, FEATURE_COLUMNS, FEATURE_PRIMARY_KEY)


def write_baseline_results(scores: Sequence[BaselineScore], path: Path) -> int:
    """Write ``retail.ml.baseline_results``."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ("baseline", "fold_id", "start", "end", "rows", "wape")
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for score in scores:
            writer.writerow(
                {
                    "baseline": score.baseline,
                    "fold_id": str(score.fold_id),
                    "start": score.start.isoformat(),
                    "end": score.end.isoformat(),
                    "rows": str(score.rows),
                    "wape": "" if score.wape is None else format(score.wape, "f"),
                }
            )
    return len(scores)


def read_feature_table(path: Path) -> list[dict[str, object]]:
    """Read a CSV written by ``write_feature_table``."""

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != FEATURE_COLUMNS:
            raise ValueError("feature columns do not match the contract")
        return [_feature_from_csv(row) for row in reader]


def _features_for_series(
    rows: Sequence[Mapping[str, object]],
    calendar: Mapping[date, Mapping[str, object]],
) -> list[dict[str, object]]:
    by_date: dict[date, Mapping[str, object]] = {}
    for row in rows:
        day = _as_date(row["date"])
        if day in by_date:
            item = row["item_id"]
            store = row["store_id"]
            raise ValueError(f"duplicate product-day {item} at {store} on {day.isoformat()}")
        by_date[day] = row
    if not by_date:
        return []
    start = min(by_date)
    end = max(by_date)
    span = (end - start).days
    sales: list[int | None] = [None] * (span + 1)
    prices: list[Decimal | None] = [None] * (span + 1)
    for day, row in by_date.items():
        index = (day - start).days
        sales[index] = int(str(row["sales"]))
        prices[index] = _optional_price(row["sell_price"])
    sales_prefix = _prefix(sales)
    price_prefix = _prefix(prices)
    built: list[dict[str, object]] = []
    for day in sorted(by_date):
        index = (day - start).days
        try:
            day_calendar = calendar[day]
        except KeyError as error:
            raise ValueError(f"no calendar row for {day.isoformat()}") from error
        state = str(by_date[day]["state_id"])
        cutoff_index = index - SALES_EMBARGO_DAYS
        mean_7 = _window_mean(sales_prefix, cutoff_index, _MEAN_7)
        mean_28, std_28 = _window_mean_std(sales_prefix, cutoff_index, SALES_EMBARGO_DAYS)
        reference_price = _window_mean(price_prefix, cutoff_index, _PRICE_WINDOW)
        posted = prices[index]
        built.append(
            {
                "item_id": str(by_date[day]["item_id"]),
                "store_id": str(by_date[day]["store_id"]),
                "date": day,
                "sales": sales[index],
                "lag_28": _at(sales, cutoff_index),
                "lag_35": _at(sales, index - 35),
                "lag_56": _at(sales, index - 56),
                "mean_7_lag28": mean_7,
                "mean_28_lag28": mean_28,
                "std_28_lag28": std_28,
                "price_vs_4wk": _price_vs_4wk(posted, reference_price),
                "sell_price": posted,
                "day_of_week": day_calendar["wday"],
                "snap": _snap(day_calendar, state),
                "event_flags": _event_flags(day_calendar),
            }
        )
    return built


def _prediction(row: Mapping[str, object], baseline: str) -> Decimal | None:
    if baseline == SEASONAL_NAIVE:
        value = row["lag_28"]
    elif baseline == MOVING_AVERAGE_28:
        value = row["mean_28_lag28"]
    else:
        raise ValueError(f"unknown baseline {baseline}")
    if value is None:
        return None
    return Decimal(str(value))


def _ending(end: date, length: int) -> tuple[date, ...]:
    start = end - timedelta(days=length - 1)
    return tuple(start + timedelta(days=offset) for offset in range(length))


def _prefix(
    values: Sequence[int | Decimal | None],
) -> tuple[list[int], list[Decimal], list[Decimal]]:
    counts = [0]
    totals = [Decimal(0)]
    squares = [Decimal(0)]
    for value in values:
        if value is None:
            counts.append(counts[-1])
            totals.append(totals[-1])
            squares.append(squares[-1])
            continue
        number = value if isinstance(value, Decimal) else Decimal(value)
        counts.append(counts[-1] + 1)
        totals.append(totals[-1] + number)
        squares.append(squares[-1] + number * number)
    return counts, totals, squares


def _window_mean(
    prefix: tuple[list[int], list[Decimal], list[Decimal]],
    end_inclusive: int,
    length: int,
) -> Decimal | None:
    stats = _window_mean_std(prefix, end_inclusive, length)
    if stats == (None, None):
        return None
    return stats[0]


def _window_mean_std(
    prefix: tuple[list[int], list[Decimal], list[Decimal]],
    end_inclusive: int,
    length: int,
) -> tuple[Decimal | None, Decimal | None]:
    if length < 1 or end_inclusive < 0:
        return None, None
    start = end_inclusive - length + 1
    if start < 0:
        return None, None
    counts, totals, squares = prefix
    observed = counts[end_inclusive + 1] - counts[start]
    if observed != length:
        return None, None
    total = totals[end_inclusive + 1] - totals[start]
    mean = _quantize(total / Decimal(length))
    if length == 1:
        return mean, Decimal("0.0000")
    square = squares[end_inclusive + 1] - squares[start]
    variance = (square - (total * total) / Decimal(length)) / Decimal(length - 1)
    if variance < 0:
        variance = Decimal(0)
    return mean, _quantize(variance.sqrt())


def _price_vs_4wk(posted: Decimal | None, reference: Decimal | None) -> Decimal | None:
    """Posted price relative to the mean price on the 28 days ending at the cutoff."""

    if posted is None or reference is None or reference == 0:
        return None
    return _quantize(posted / reference - Decimal(1))


def _at(values: Sequence[int | None], index: int) -> int | None:
    if index < 0 or index >= len(values):
        return None
    return values[index]


def _snap(day_calendar: Mapping[str, object], state_id: str) -> int:
    column = f"snap_{state_id}"
    try:
        return int(str(day_calendar[column]))
    except KeyError as error:
        raise ValueError(f"no snap flag for state {state_id}") from error


def _event_flags(day_calendar: Mapping[str, object]) -> int:
    flags = 0
    for column in ("event_type_1", "event_type_2"):
        text = str(day_calendar[column])
        if not text:
            continue
        try:
            flags |= EVENT_BITS[text]
        except KeyError as error:
            raise ValueError(f"unknown event type {text}") from error
    return flags


def _event_text(value: object) -> str:
    if value is None:
        return ""
    return str(value)


def _bit(value: object) -> int:
    number = int(str(value))
    if number not in (0, 1):
        raise ValueError(f"snap flag must be 0 or 1, got {number}")
    return number


def _optional_price(value: object) -> Decimal | None:
    if value is None or value == "":
        return None
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _as_date(value: object) -> date:
    if type(value) is date:
        return value
    return date.fromisoformat(str(value))


def _quantize(value: Decimal) -> Decimal:
    return value.quantize(RATE, rounding=ROUND_HALF_UP)


def _write_rows(
    rows: Iterable[Mapping[str, object]],
    path: Path,
    columns: tuple[str, ...],
    key_columns: tuple[str, ...],
) -> int:
    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[object, ...]] = set()
    count = 0
    try:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            for row in rows:
                key = tuple(_as_date(row[column]) if column == "date" else row[column] for column in key_columns)
                if key in seen:
                    raise ValueError(f"duplicate feature key {key}")
                seen.add(key)
                writer.writerow({column: _csv_value(row[column]) for column in columns})
                count += 1
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return count


def _csv_value(value: object) -> str:
    if value is None:
        return ""
    if type(value) is date:
        return value.isoformat()
    if isinstance(value, Decimal):
        return format(value, "f")
    return str(value)


def _feature_from_csv(row: Mapping[str, str]) -> dict[str, object]:
    parsed: dict[str, object] = {
        "item_id": row["item_id"],
        "store_id": row["store_id"],
        "date": date.fromisoformat(row["date"]),
        "sales": int(row["sales"]),
        "day_of_week": int(row["day_of_week"]),
        "snap": int(row["snap"]),
        "event_flags": int(row["event_flags"]),
    }
    for column in ("lag_28", "lag_35", "lag_56"):
        parsed[column] = None if row[column] == "" else int(row[column])
    for column in ("mean_7_lag28", "mean_28_lag28", "std_28_lag28", "price_vs_4wk", "sell_price"):
        parsed[column] = None if row[column] == "" else Decimal(row[column])
    return parsed


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import sys

    from shelfsense.sales_long import read_sales_long

    parser = argparse.ArgumentParser(description="Build retail.ml.sales_features and baseline WAPE.")
    parser.add_argument("--sales-long", type=Path, default=DEFAULT_SALES_LONG_PATH)
    parser.add_argument("--calendar", type=Path, default=DEFAULT_CALENDAR_PATH)
    parser.add_argument("--features", type=Path, default=DEFAULT_FEATURE_PATH)
    parser.add_argument("--baselines", type=Path, default=DEFAULT_BASELINE_PATH)
    args = parser.parse_args(argv)
    missing = [path for path in (args.sales_long, args.calendar) if not path.is_file()]
    if missing:
        print("Missing M2 input:", ", ".join(str(path) for path in missing), file=sys.stderr)
        return 2
    with args.calendar.open(newline="", encoding="utf-8-sig") as handle:
        calendar_rows = list(csv.DictReader(handle))
    features = build_features(read_sales_long(args.sales_long), calendar_rows)
    last = max(_as_date(row["date"]) for row in features)
    folds = rolling_folds(last)
    scores = score_baselines(features, folds)
    write_feature_table(features, args.features)
    write_baseline_results(scores, args.baselines)
    print(f"{FEATURE_TABLE} rows={len(features)} key={','.join(FEATURE_PRIMARY_KEY)}")
    for score in scores:
        coverage = "n/a" if score.wape is None else format(score.wape, "f")
        print(
            f"{BASELINE_TABLE} {score.baseline} fold={score.fold_id} "
            f"rows={score.rows} wape={coverage}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
