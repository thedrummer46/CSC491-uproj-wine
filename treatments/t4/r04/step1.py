"""step1.py -- memory and profile helpers for the winemaker's assistant.

Two questions from the cellar, two functions:

  remember(rows) -> the handful of truly exceptional past batches
                    (never more than 5% of the data rows)
  summary(rows)  -> what a normal batch looks like, column by column

Rows always arrive as a list of lists: rows[0] is the header of column
names, rows[1:] are numeric batches.  A column name ending in '+' is a
goal to maximize, one ending in '-' is a goal to minimize, and the rest
are ordinary lab readings.

Everything here is O(n log n) over a few hundred rows, so a split costs
milliseconds, well inside the 90 second budget.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

# "A handful": never label more than this share of the batches exceptional.
MAX_REMEMBER_FRACTION = 0.05


def _header_and_data(rows: Sequence[Sequence[Any]]) -> Tuple[List[str], List[Sequence[Any]]]:
    """Split the incoming table into its header names and its data rows."""
    if not rows:
        return [], []
    header = [str(name).strip() for name in rows[0]]
    return header, list(rows[1:])


def _goal_columns(header: Sequence[str]) -> List[Tuple[int, float]]:
    """Return (column index, direction) for every goal column.

    direction is +1.0 for a '+' goal (maximize) and -1.0 for a '-' goal
    (minimize).  Lab readings have no suffix and are not goals.
    """
    goals: List[Tuple[int, float]] = []
    for i, name in enumerate(header):
        if name.endswith("+"):
            goals.append((i, 1.0))
        elif name.endswith("-"):
            goals.append((i, -1.0))
    return goals


def _column(data_rows: Sequence[Sequence[Any]], index: int) -> np.ndarray:
    """Pull one column out as floats; anything unreadable becomes NaN."""
    values = np.full(len(data_rows), np.nan, dtype=float)
    for r, row in enumerate(data_rows):
        if index < len(row):
            try:
                values[r] = float(row[index])
            except (TypeError, ValueError):
                pass  # leave it NaN
    return values


def _normalized_ranks(values: np.ndarray) -> np.ndarray:
    """Rank a column into [0, 1], 0 = worst value, 1 = best value.

    Ties share an averaged rank.  Ranks (rather than z-scores) keep the
    goals comparable with each other no matter their units, and keep a
    single freak reading from dominating the verdict.  Missing values sit
    in the middle at 0.5 so they neither help nor hurt a batch.
    """
    n = values.size
    out = np.full(n, 0.5, dtype=float)
    if n == 0:
        return out

    usable = np.flatnonzero(np.isfinite(values))
    m = usable.size
    if m < 2:
        return out

    present = values[usable]
    order = np.argsort(present, kind="mergesort")
    ordered = present[order]

    ranks = np.empty(m, dtype=float)
    start = 0
    while start < m:
        stop = start
        while stop + 1 < m and ordered[stop + 1] == ordered[start]:
            stop += 1
        ranks[start:stop + 1] = 0.5 * (start + stop)  # average rank for ties
        start = stop + 1

    restored = np.empty(m, dtype=float)
    restored[order] = ranks / (m - 1)
    out[usable] = restored
    return out


def _exceptional_scores(header: Sequence[str], data_rows: Sequence[Sequence[Any]]) -> np.ndarray:
    """One score per batch: the mean of its goal ranks, higher is better."""
    goals = _goal_columns(header)
    if not goals or not data_rows:
        return np.zeros(len(data_rows), dtype=float)

    total = np.zeros(len(data_rows), dtype=float)
    for index, direction in goals:
        ranks = _normalized_ranks(_column(data_rows, index))
        total += ranks if direction > 0 else 1.0 - ranks
    return total / len(goals)


def remember(rows: Sequence[Sequence[Any]]) -> List[Sequence[Any]]:
    """The exceptional batches, best first, at most 5% of the data rows.

    A batch is exceptional when it scores high across *all* the goal
    columns at once (high '+' goals, low '-' goals), so a batch that wins
    on one goal while failing another does not sneak in.  Rows come back
    as the original row objects, without the header.
    """
    header, data_rows = _header_and_data(rows)
    n = len(data_rows)
    if n == 0:
        return []
    if not _goal_columns(header):
        # Nothing marks what "exceptional" would mean here.
        return []

    keep = int(math.floor(n * MAX_REMEMBER_FRACTION))
    if keep < 1:
        keep = 1  # the cap only bites once there are 20+ batches

    scores = _exceptional_scores(header, data_rows)
    # Stable sort on the negated score: best score first, original order
    # breaking ties.
    ordering = np.argsort(-scores, kind="mergesort")[:keep]
    return [data_rows[i] for i in ordering]


def summary(rows: Sequence[Sequence[Any]]) -> Dict[str, float]:
    """A quick picture of a normal batch: typical value per column.

    The typical value is the median, which describes the middle of the
    cellar rather than being pulled around by the rare extreme batch.
    Every column in the header gets an entry, lab readings and goals
    alike, keyed by its name exactly as it appears in the header.
    """
    header, data_rows = _header_and_data(rows)
    profile: Dict[str, float] = {}
    for index, name in enumerate(header):
        values = _column(data_rows, index)
        values = values[np.isfinite(values)]
        typical = float(np.median(values)) if values.size else 0.0
        profile[name] = round(typical, 6)
    return profile
