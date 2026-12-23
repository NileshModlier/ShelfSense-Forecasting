"""M1 long sales fact for the Walmart M5 evaluation files.

``retail.ml.sales_long`` is one row per item, store, and date from the first
positive sales day forward. Calendar supplies the date and Walmart week.
``sell_prices`` supplies that week's price. This module does not build
features and does not fit a model.
"""

from __future__ import annotations

import csv
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from datetime import date
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

SALES_LONG_TABLE = "retail.ml.sales_long"

SALES_LONG_COLUMNS = (
    "item_id",
    "dept_id",
    "cat_id",
    "store_id",
    "state_id",
    "d",
    "date",
    "wm_yr_wk",
    "sales",
    "sell_price",
)

IDENTITY_COLUMNS = ("item_id", "dept_id", "cat_id", "store_id", "state_id")

DEFAULT_SALES_PATH = Path("data/m5/sales_train_evaluation.csv")
DEFAULT_CALENDAR_PATH = Path("data/m5/calendar.csv")
DEFAULT_PRICES_PATH = Path("data/m5/sell_prices.csv")
DEFAULT_OUTPUT_PATH = Path("data/out/sales_long.csv")

_DAY = re.compile(r"^d_(\d+)$")
_INT = re.compile(r"-?\d+")
_RATE = Decimal("0.0001")


@dataclass(frozen=True)
class SalesLongProfile:
    """Counts for one build of ``retail.ml.sales_long``."""

    rows: int
    series: int
    duplicate_product_days: int
    priced_rows: int
    min_date: date | None
    max_date: date | None

    @property
    def price_coverage(self) -> Decimal | None:
        """Share of rows with a sell price. ``None`` when the table is empty."""

        if self.rows == 0:
            return None
        ratio = Decimal(self.priced_rows) / Decimal(self.rows)
        return ratio.quantize(_RATE, rounding=ROUND_HALF_UP)


def day_columns(names: Iterable[str]) -> tuple[str, ...]:
    """Return ``d_1``, ``d_2``, ... in numeric order.

    Lexicographic order is wrong: ``d_10`` would sort before ``d_2``.
    """

    found: list[tuple[int, str]] = []
    for name in names:
        match = _DAY.fullmatch(name)
        if match:
            found.append((int(match.group(1)), name))
    if not found:
        raise ValueError("sales file has no d_N columns")
    found.sort()
    numbers = [number for number, _ in found]
    if len(numbers) != len(set(numbers)):
        raise ValueError("sales day columns are duplicated")
    if numbers[0] != 1:
        raise ValueError("sales day columns must start at d_1")
    expected = list(range(1, numbers[-1] + 1))
    if numbers != expected:
        raise ValueError("sales day columns must be contiguous from d_1")
    return tuple(name for _, name in found)


def build_sales_long(
    wide_rows: Sequence[Mapping[str, object]],
    calendar_rows: Sequence[Mapping[str, object]],
    price_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Melt, date, price, and trim. One row per item, store, and date."""

    calendar = index_calendar(calendar_rows)
    prices = index_prices(price_rows)
    wide = list(wide_rows)
    if not wide:
        return []
    days = day_columns(wide[0].keys())
    output: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for row in wide:
        identity = _identity(row)
        key = (str(identity["item_id"]), str(identity["store_id"]))
        if key in seen:
            raise ValueError(f"duplicate sales series {key[0]} at {key[1]}")
        seen.add(key)
        output.extend(rows_for_series(row, days, calendar, prices))
    output.sort(key=_sort_key)
    return output


def melt_sales(wide_rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """One wide item-store row becomes one row per ``d_N`` column."""

    wide = list(wide_rows)
    if not wide:
        return []
    days = day_columns(wide[0].keys())
    melted: list[dict[str, object]] = []
    seen: set[tuple[str, str]] = set()
    for row in wide:
        identity = _identity(row)
        key = (str(identity["item_id"]), str(identity["store_id"]))
        if key in seen:
            raise ValueError(f"duplicate sales series {key[0]} at {key[1]}")
        seen.add(key)
        melted.extend(_melt_one(identity, row, days))
    return melted


def join_calendar(
    long_rows: Sequence[Mapping[str, object]],
    calendar_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Attach ``date`` and ``wm_yr_wk`` by the ``d`` key."""

    calendar = index_calendar(calendar_rows)
    return [_with_calendar(dict(row), calendar) for row in long_rows]


def join_prices(
    long_rows: Sequence[Mapping[str, object]],
    price_rows: Sequence[Mapping[str, object]],
) -> list[dict[str, object]]:
    """Attach ``sell_price`` by store, item, and Walmart week.

    A week with no price stays on the row with ``sell_price`` of ``None``.
    """

    prices = index_prices(price_rows)
    return [_with_price(dict(row), prices) for row in long_rows]


def trim_before_launch(long_rows: Sequence[Mapping[str, object]]) -> list[dict[str, object]]:
    """Drop days before the first ``sales > 0`` for each item and store.

    The launch day stays. Later zero-sale days stay. A series that never
    sells has no launch date and contributes no rows.
    """

    grouped: dict[tuple[str, str], list[dict[str, object]]] = defaultdict(list)
    for row in long_rows:
        grouped[(str(row["item_id"]), str(row["store_id"]))].append(dict(row))
    kept: list[dict[str, object]] = []
    for key in sorted(grouped):
        series = sorted(grouped[key], key=_sort_key)
        launch = next((index for index, row in enumerate(series) if int(row["sales"]) > 0), None)
        if launch is None:
            continue
        kept.extend(series[launch:])
    return kept


def rows_for_series(
    wide: Mapping[str, object],
    days: Sequence[str],
    calendar: Mapping[str, tuple[date, int]],
    prices: Mapping[tuple[str, str, int], Decimal],
) -> list[dict[str, object]]:
    """Run the four steps for a single item-store row."""

    identity = _identity(wide)
    melted = _melt_one(identity, wide, days)
    dated = [_with_calendar(row, calendar) for row in melted]
    priced = [_with_price(row, prices) for row in dated]
    return trim_before_launch(priced)


def index_calendar(
    calendar_rows: Sequence[Mapping[str, object]],
) -> dict[str, tuple[date, int]]:
    """Map ``d`` to ``(date, wm_yr_wk)``. A repeated ``d`` is rejected."""

    index: dict[str, tuple[date, int]] = {}
    for row in calendar_rows:
        _require(row, "d", "date", "wm_yr_wk", source="calendar")
        key = str(row["d"])
        if key in index:
            raise ValueError(f"duplicate calendar day {key}")
        index[key] = (_as_date(row["date"]), int(str(row["wm_yr_wk"])))
    return index


def index_prices(
    price_rows: Sequence[Mapping[str, object]],
) -> dict[tuple[str, str, int], Decimal]:
    """Map ``(store_id, item_id, wm_yr_wk)`` to one price. A repeated key is rejected."""

    index: dict[tuple[str, str, int], Decimal] = {}
    for row in price_rows:
        _require(row, "store_id", "item_id", "wm_yr_wk", "sell_price", source="sell_prices")
        key = (str(row["store_id"]), str(row["item_id"]), int(str(row["wm_yr_wk"])))
        if key in index:
            raise ValueError(
                f"duplicate price for {key[1]} at {key[0]} in week {key[2]}"
            )
        index[key] = _as_price(row["sell_price"])
    return index


def duplicate_product_days(
    rows: Sequence[Mapping[str, object]],
) -> tuple[tuple[str, str, date], ...]:
    """Item, store, and date keys that appear more than once."""

    seen: set[tuple[str, str, date]] = set()
    duplicated: list[tuple[str, str, date]] = []
    for row in rows:
        key = (str(row["item_id"]), str(row["store_id"]), _as_date(row["date"]))
        if key in seen and key not in duplicated:
            duplicated.append(key)
        seen.add(key)
    return tuple(duplicated)


def price_counts(rows: Sequence[Mapping[str, object]]) -> tuple[int, int]:
    """Return ``(rows with a price, rows)``."""

    priced = sum(row["sell_price"] is not None for row in rows)
    return priced, len(rows)


def profile_sales_long(rows: Sequence[Mapping[str, object]]) -> SalesLongProfile:
    """Summarize a built long table. This does not read the M5 files."""

    seen: set[tuple[str, str, date]] = set()
    series: set[tuple[str, str]] = set()
    duplicates = 0
    priced = 0
    dates: list[date] = []
    for row in rows:
        day = _as_date(row["date"])
        key = (str(row["item_id"]), str(row["store_id"]), day)
        if key in seen:
            duplicates += 1
        seen.add(key)
        series.add((key[0], key[1]))
        if row["sell_price"] is not None:
            priced += 1
        dates.append(day)
    return SalesLongProfile(
        rows=len(rows),
        series=len(series),
        duplicate_product_days=duplicates,
        priced_rows=priced,
        min_date=min(dates) if dates else None,
        max_date=max(dates) if dates else None,
    )


def write_sales_long(rows: Iterable[Mapping[str, object]], path: Path) -> SalesLongProfile:
    """Write the long table as CSV and return its profile.

    The warehouse name of this file is ``retail.ml.sales_long``. A duplicate
    item-store-date aborts the write and removes the partial file.
    """

    path.parent.mkdir(parents=True, exist_ok=True)
    seen: set[tuple[str, str, date]] = set()
    series: set[tuple[str, str]] = set()
    duplicates = 0
    priced = 0
    count = 0
    dates: list[date] = []
    try:
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=SALES_LONG_COLUMNS)
            writer.writeheader()
            for row in rows:
                day = _as_date(row["date"])
                key = (str(row["item_id"]), str(row["store_id"]), day)
                if key in seen:
                    duplicates += 1
                    raise ValueError(
                        f"duplicate product-day {key[0]} at {key[1]} on {day.isoformat()}"
                    )
                seen.add(key)
                series.add((key[0], key[1]))
                if row["sell_price"] is not None:
                    priced += 1
                dates.append(day)
                writer.writerow(_csv_row(row))
                count += 1
    except Exception:
        path.unlink(missing_ok=True)
        raise
    return SalesLongProfile(
        rows=count,
        series=len(series),
        duplicate_product_days=duplicates,
        priced_rows=priced,
        min_date=min(dates) if dates else None,
        max_date=max(dates) if dates else None,
    )


def read_sales_long(path: Path) -> list[dict[str, object]]:
    """Read a CSV written by ``write_sales_long``."""

    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if tuple(reader.fieldnames or ()) != SALES_LONG_COLUMNS:
            raise ValueError("sales_long columns do not match the contract")
        return [_from_csv(row) for row in reader]


def iter_sales_long(
    sales_path: Path,
    calendar_path: Path,
    prices_path: Path,
) -> Iterator[dict[str, object]]:
    """Stream the long table from the three M5 CSVs, one item-store at a time."""

    calendar = index_calendar(_read_dicts(calendar_path))
    prices = index_prices(_read_dicts(prices_path))
    with sales_path.open(newline="", encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames is None:
            raise ValueError("sales file has no header")
        days = day_columns(reader.fieldnames)
        seen: set[tuple[str, str]] = set()
        for wide in reader:
            identity = _identity(wide)
            key = (str(identity["item_id"]), str(identity["store_id"]))
            if key in seen:
                raise ValueError(f"duplicate sales series {key[0]} at {key[1]}")
            seen.add(key)
            yield from rows_for_series(wide, days, calendar, prices)


def _melt_one(
    identity: Mapping[str, str],
    wide: Mapping[str, object],
    days: Sequence[str],
) -> list[dict[str, object]]:
    melted: list[dict[str, object]] = []
    for column in days:
        if column not in wide:
            raise ValueError(f"{identity['item_id']} at {identity['store_id']} is missing {column}")
        melted.append(
            {
                "item_id": identity["item_id"],
                "dept_id": identity["dept_id"],
                "cat_id": identity["cat_id"],
                "store_id": identity["store_id"],
                "state_id": identity["state_id"],
                "d": column,
                "sales": _as_sales(wide[column]),
            }
        )
    return melted


def _with_calendar(
    row: dict[str, object],
    calendar: Mapping[str, tuple[date, int]],
) -> dict[str, object]:
    key = str(row["d"])
    try:
        day, week = calendar[key]
    except KeyError as error:
        raise ValueError(f"no calendar row for {key}") from error
    row["date"] = day
    row["wm_yr_wk"] = week
    return row


def _with_price(
    row: dict[str, object],
    prices: Mapping[tuple[str, str, int], Decimal],
) -> dict[str, object]:
    if "wm_yr_wk" not in row:
        raise ValueError("price join requires wm_yr_wk from the calendar join")
    key = (str(row["store_id"]), str(row["item_id"]), int(str(row["wm_yr_wk"])))
    row["sell_price"] = prices.get(key)
    return _ordered(row)


def _ordered(row: Mapping[str, object]) -> dict[str, object]:
    return {column: row[column] for column in SALES_LONG_COLUMNS}


def _identity(row: Mapping[str, object]) -> dict[str, str]:
    _require(row, *IDENTITY_COLUMNS, source="sales")
    return {column: str(row[column]) for column in IDENTITY_COLUMNS}


def _require(row: Mapping[str, object], *keys: str, source: str) -> None:
    missing = [key for key in keys if key not in row or row[key] is None or str(row[key]) == ""]
    if missing:
        raise ValueError(f"{source} is missing {', '.join(missing)}")


def _as_date(value: object) -> date:
    if type(value) is date:
        return value
    return date.fromisoformat(str(value))


def _as_sales(value: object) -> int:
    if isinstance(value, bool):
        raise TypeError("sales must be an integer")
    if isinstance(value, int):
        return value
    text = str(value)
    if _INT.fullmatch(text) is None:
        raise ValueError(f"sales must be an integer, got {text}")
    return int(text)


def _as_price(value: object) -> Decimal:
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value))


def _sort_key(row: Mapping[str, object]) -> tuple[str, str, date]:
    return (str(row["item_id"]), str(row["store_id"]), _as_date(row["date"]))


def _csv_row(row: Mapping[str, object]) -> dict[str, str]:
    price = row["sell_price"]
    return {
        "item_id": str(row["item_id"]),
        "dept_id": str(row["dept_id"]),
        "cat_id": str(row["cat_id"]),
        "store_id": str(row["store_id"]),
        "state_id": str(row["state_id"]),
        "d": str(row["d"]),
        "date": _as_date(row["date"]).isoformat(),
        "wm_yr_wk": str(row["wm_yr_wk"]),
        "sales": str(row["sales"]),
        "sell_price": "" if price is None else format(_as_price(price), "f"),
    }


def _from_csv(row: Mapping[str, str]) -> dict[str, object]:
    price = row["sell_price"]
    return {
        "item_id": row["item_id"],
        "dept_id": row["dept_id"],
        "cat_id": row["cat_id"],
        "store_id": row["store_id"],
        "state_id": row["state_id"],
        "d": row["d"],
        "date": date.fromisoformat(row["date"]),
        "wm_yr_wk": int(row["wm_yr_wk"]),
        "sales": int(row["sales"]),
        "sell_price": None if price == "" else Decimal(price),
    }


def _read_dicts(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _main(argv: Sequence[str] | None = None) -> int:
    import argparse
    import sys

    parser = argparse.ArgumentParser(description="Build retail.ml.sales_long from the M5 files.")
    parser.add_argument("--sales", type=Path, default=DEFAULT_SALES_PATH)
    parser.add_argument("--calendar", type=Path, default=DEFAULT_CALENDAR_PATH)
    parser.add_argument("--prices", type=Path, default=DEFAULT_PRICES_PATH)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH)
    args = parser.parse_args(argv)
    missing = [path for path in (args.sales, args.calendar, args.prices) if not path.is_file()]
    if missing:
        print("Missing M5 input:", ", ".join(str(path) for path in missing), file=sys.stderr)
        print("Expected calendar.csv, sell_prices.csv, and sales_train_evaluation.csv.", file=sys.stderr)
        return 2
    profile = write_sales_long(
        iter_sales_long(args.sales, args.calendar, args.prices),
        args.output,
    )
    coverage = "n/a" if profile.price_coverage is None else format(profile.price_coverage, "f")
    print(
        f"{SALES_LONG_TABLE} rows={profile.rows} series={profile.series} "
        f"priced={profile.priced_rows} coverage={coverage} "
        f"duplicates={profile.duplicate_product_days}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())
