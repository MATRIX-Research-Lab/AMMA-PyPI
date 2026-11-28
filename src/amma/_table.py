"""A column-oriented table of equal-length NumPy arrays."""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any

import numpy as np


class Table(Mapping[str, np.ndarray]):
    """Read-only mapping from column names to one-dimensional arrays.

    The table is the return type of the tabular results of the package.  It
    behaves as a mapping, reports its number of rows with ``len(table.index)``
    or ``table.nrow``, and converts to a ``pandas.DataFrame`` with
    :meth:`to_pandas` when pandas is installed.
    """

    def __init__(self, columns: Mapping[str, Any]) -> None:
        self._columns: dict[str, np.ndarray] = {}
        nrow: int | None = None
        for name, values in columns.items():
            arr = np.asarray(values)
            if arr.ndim != 1:
                raise ValueError(f"column {name!r} is not one-dimensional")
            if nrow is None:
                nrow = arr.shape[0]
            elif arr.shape[0] != nrow:
                raise ValueError("columns have different lengths")
            self._columns[name] = arr
        self._nrow = 0 if nrow is None else nrow

    def __getitem__(self, key: str) -> np.ndarray:
        return self._columns[key]

    def __iter__(self) -> Iterator[str]:
        return iter(self._columns)

    def __len__(self) -> int:
        return len(self._columns)

    @property
    def nrow(self) -> int:
        """Number of rows."""
        return self._nrow

    @property
    def columns(self) -> list[str]:
        """Column names in order."""
        return list(self._columns)

    def subset(self, rows: Any) -> Table:
        """Return the table restricted to ``rows`` (a mask or an index array)."""
        return Table({name: col[rows] for name, col in self._columns.items()})

    def with_columns(self, **columns: Any) -> Table:
        """Return a copy with the given columns added or replaced."""
        merged: dict[str, Any] = dict(self._columns)
        merged.update(columns)
        return Table(merged)

    def to_dict(self) -> dict[str, list[Any]]:
        """Return the columns as lists."""
        return {name: col.tolist() for name, col in self._columns.items()}

    def to_pandas(self) -> Any:
        """Return the table as a ``pandas.DataFrame`` (requires pandas)."""
        import pandas as pd

        return pd.DataFrame({name: col for name, col in self._columns.items()})

    def __repr__(self) -> str:
        return format_table(self, max_rows=20)


def _cell(value: Any) -> str:
    if value is None:
        return "NA"
    if isinstance(value, (bool, np.bool_)):
        return "True" if value else "False"
    if isinstance(value, (float, np.floating)):
        if np.isnan(value):
            return "NA"
        return f"{float(value):.4g}"
    return str(value)


def format_table(table: Table, max_rows: int | None = None) -> str:
    """Text rendering of a table, one line per row."""
    names = table.columns
    nrow = table.nrow
    shown = nrow if max_rows is None else min(nrow, max_rows)
    cells = [[_cell(table[name][i]) for name in names] for i in range(shown)]
    widths = [max([len(name)] + [len(row[k]) for row in cells]) for k, name in enumerate(names)]
    lines = ["  ".join(name.rjust(w) for name, w in zip(names, widths))]
    for row in cells:
        lines.append("  ".join(c.rjust(w) for c, w in zip(row, widths)))
    if shown < nrow:
        lines.append(f"... {nrow - shown} more rows")
    if not names:
        lines = [f"Table with {nrow} rows and no columns"]
    return "\n".join(lines)
