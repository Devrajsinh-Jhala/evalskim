"""Read Inspect AI ``.eval`` logs as tables, quickly and without loading whole samples.

    import evalskim

    calls = evalskim.tool_calls("logs/", columns=["sample_id", "function"])
    calls.to_pandas()
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, NamedTuple, Union

from . import _native
from ._native import LogError

if TYPE_CHECKING:
    import pandas
    import polars
    import pyarrow

__all__ = [
    "LogError",
    "Table",
    "Tables",
    "column_names",
    "header",
    "iter_tables",
    "messages",
    "read",
    "samples",
    "scores",
    "tool_calls",
]

Logs = Union[str, "os.PathLike[str]", Iterable[Union[str, "os.PathLike[str]"]]]
"""A log file, a folder of logs (searched recursively), or several of either."""

TableName = Literal["samples", "messages", "tool_calls", "scores"]
_TABLES: tuple[TableName, ...] = ("samples", "messages", "tool_calls", "scores")


class Table:
    """Rows read from logs, held in Arrow memory.

    Anything that accepts Arrow data takes one directly, such as ``polars.DataFrame(table)``,
    ``pyarrow.table(table)`` or a DuckDB query.
    """

    __slots__ = ("_batches",)

    def __init__(self, batches: _native.Batches) -> None:
        self._batches = batches

    @property
    def column_names(self) -> list[str]:
        return self._batches.column_names

    @property
    def nbytes(self) -> int:
        """Memory the rows take up, in bytes."""
        return self._batches.nbytes

    def __len__(self) -> int:
        return self._batches.num_rows

    def __repr__(self) -> str:
        return f"<evalskim.Table: {len(self)} rows, columns {', '.join(self.column_names)}>"

    def __arrow_c_stream__(self, requested_schema: Any = None) -> Any:
        return self._batches.__arrow_c_stream__(requested_schema)

    def __arrow_c_schema__(self) -> Any:
        return self._batches.__arrow_c_schema__()

    def to_pyarrow(self) -> pyarrow.Table:
        import pyarrow

        # pyarrow.table(self) does the same but imports pandas first, which can take seconds.
        return pyarrow.RecordBatchReader.from_stream(self).read_all()

    def to_pandas(self) -> pandas.DataFrame:
        """Needs both pandas and pyarrow installed."""
        return self.to_pyarrow().to_pandas()

    def to_polars(self) -> polars.DataFrame:
        import polars

        return polars.DataFrame(self)


class Tables(NamedTuple):
    """Every table of the logs, from one pass over them."""

    samples: Table
    messages: Table
    tool_calls: Table
    scores: Table


def samples(logs: Logs, columns: Sequence[str] | None = None, *, threads: int | None = None) -> Table:
    """One row per sample: input, target, token totals, times, error and metadata."""
    return _read_one("samples", logs, columns, threads)


def messages(logs: Logs, columns: Sequence[str] | None = None, *, threads: int | None = None) -> Table:
    """One row per message in each sample's final conversation."""
    return _read_one("messages", logs, columns, threads)


def tool_calls(logs: Logs, columns: Sequence[str] | None = None, *, threads: int | None = None) -> Table:
    """One row per tool call the model made. ``arguments`` is JSON text."""
    return _read_one("tool_calls", logs, columns, threads)


def scores(logs: Logs, columns: Sequence[str] | None = None, *, threads: int | None = None) -> Table:
    """One row per scorer per sample. ``value_number`` holds numeric and true/false scores."""
    return _read_one("scores", logs, columns, threads)


def read(logs: Logs, *, threads: int | None = None) -> Tables:
    """Read all four tables in one pass, which is quicker than reading them one by one."""
    scan = _native.Scan(_find(logs))
    tables = [(name, None) for name in _TABLES]
    return Tables(*map(Table, scan.read(tables, 0, scan.units, _threads(threads))))


def iter_tables(
    table: TableName, logs: Logs, columns: Sequence[str] | None = None, *, threads: int | None = None
) -> Iterator[Table]:
    """Read one table a piece at a time, for logs whose text doesn't fit in memory.

    Pieces come in order, and a sample is never split between two.
    """
    _check(table, columns)
    scan = _native.Scan(_find(logs))
    count = _threads(threads)

    def pieces() -> Iterator[Table]:
        for start in range(0, scan.units, count):
            (batches,) = scan.read([(table, _list(columns))], start, start + count, count)
            if batches.num_rows:
                yield Table(batches)

    return pieces()


def header(log: str | os.PathLike[str]) -> dict[str, Any]:
    """The log's header: the task, model, settings, status and results. Reads no samples."""
    return json.loads(_native.header(Path(log)))


def column_names(table: TableName) -> list[str]:
    """The columns a table has."""
    return _native.column_names(table)


def _read_one(table: TableName, logs: Logs, columns: Sequence[str] | None, threads: int | None) -> Table:
    _check(table, columns)
    scan = _native.Scan(_find(logs))
    (batches,) = scan.read([(table, _list(columns))], 0, scan.units, _threads(threads))
    return Table(batches)


def _check(table: str, columns: Sequence[str] | None) -> None:
    """Reject a bad request before touching any file."""
    if isinstance(columns, str):
        raise TypeError(f"columns must be a list of names: use [{columns!r}]")
    known = _native.column_names(table)
    for name in columns or ():
        if name not in known:
            raise ValueError(f"no column {name!r}. The columns are: {', '.join(known)}")


def _list(columns: Sequence[str] | None) -> list[str] | None:
    return None if columns is None else list(columns)


def _threads(threads: int | None) -> int:
    if threads is None:
        return os.cpu_count() or 1
    if threads < 1:
        raise ValueError("threads must be 1 or more")
    return threads


def _find(logs: Logs) -> list[Path]:
    items = [logs] if isinstance(logs, (str, os.PathLike)) else logs
    files: list[Path] = []
    for item in map(Path, items):
        if item.is_dir():
            files.extend(sorted(p for p in item.rglob("*.eval") if p.is_file()))
        elif item.suffix == ".json":
            raise LogError(
                f"{item}: evalskim reads .eval logs only. "
                "Convert it with: inspect log convert --to eval --output-dir <folder> <log>"
            )
        else:
            files.append(item)
    return files
