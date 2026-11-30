"""
step1.py -- Core memory and summary routines for a winemaker's AI assistant.

Data convention
---------------
Every function receives `rows` as a list of lists:

    rows[0]   -> header: list of column-name strings
    rows[1:]  -> data rows: lists of numbers

Column-name suffixes encode the winemaker's intent:

    "Quality+"  -> goal, maximize
    "Alcohol-"  -> goal, minimize
    "PH"        -> plain lab reading (descriptive only, never optimized)

Public API
----------
    remember(rows) -> list of rows   the handful of truly exceptional batches
    summary(rows)  -> dict           typical value for every column

Both routines are O(n log n) on a few hundred rows, so a full train/test
split costs milliseconds -- far inside the 90 second budget.
"""

from __future__ import annotations

import math

# Fraction of the data rows that may be returned as "exceptional".
BEST_FRACTION = 0.05


# ---------------------------------------------------------------------------
# header handling
# ---------------------------------------------------------------------------

def _split_header(header):
    """Return (names, goals).

    names : clean column names, exactly as they appear in the header
            (suffix kept, so callers can round-trip the CSV)
    goals : list of (index, weight) where weight is +1 to maximize
            and -1 to minimize
    """
    names = [str(h).strip() for h in header]
    goals = []
    for i, name in enumerate(names):
        if name.endswith("+"):
            goals.append((i, +1.0))
        elif name.endswith("-"):
            goals.append((i, -1.0))
    return names, goals


def _is_number(value):
    """True for a value that can take part in arithmetic."""
    if isinstance(value, bool) or value is None:
        return False
    try:
        return not math.isnan(float(value))
    except (TypeError, ValueError):
        return False


def _column(data, index):
    """Numeric values of one column, skipping blanks and non-numbers."""
    out = []
    for row in data:
        if index < len(row) and _is_number(row[index]):
            out.append(float(row[index]))
    return out


# ---------------------------------------------------------------------------
# remember: pick out the exceptional batches
# ---------------------------------------------------------------------------

def _goal_scales(data, goals):
    """Per-goal (low, span) used to put every goal on a common 0..1 scale."""
    scales = {}
    for index, _weight in goals:
        values = _column(data, index)
        if values:
            low, high = min(values), max(values)
        else:
            low, high = 0.0, 0.0
        span = high - low
        scales[index] = (low, span if span > 0 else 1.0)
    return scales


def _distance_to_heaven(row, goals, scales):
    """How far a batch sits from the ideal corner of the goal space.

    Each goal is min-max normalized and oriented so that 1.0 is always the
    desirable end (high Quality, low Alcohol).  The score is the Euclidean
    distance to the all-ones "heaven" point, normalized by the number of
    goals, so smaller is better.  A batch must beat its peers on *every*
    goal at once to score well -- one great number cannot hide a bad one.
    """
    total = 0.0
    counted = 0
    for index, weight in goals:
        if index >= len(row) or not _is_number(row[index]):
            continue
        low, span = scales[index]
        norm = (float(row[index]) - low) / span
        if weight < 0:                      # minimize -> flip the axis
            norm = 1.0 - norm
        gap = 1.0 - norm
        total += gap * gap
        counted += 1
    if counted == 0:
        return float("inf")                 # no usable goal data: never "best"
    return math.sqrt(total / counted)


def remember(rows):
    """Return the exceptional batches, header row first.

    "Exceptional" means closest to the ideal on all goal columns at once.
    At most 5% of the data rows are returned (16 of 320), best batch first.
    """
    if not rows:
        return []

    header = rows[0]
    data = [row for row in rows[1:]]
    names, goals = _split_header(header)

    if not data:
        return [list(header)]

    budget = max(1, int(math.floor(len(data) * BEST_FRACTION)))

    if not goals:
        # Nothing to optimize; the honest answer is "no batch stands out".
        return [list(header)]

    scales = _goal_scales(data, goals)
    scored = [(_distance_to_heaven(row, goals, scales), i, row)
              for i, row in enumerate(data)]
    # index breaks ties deterministically, keeping original CSV order
    scored.sort(key=lambda item: (item[0], item[1]))

    best = [row for score, _i, row in scored[:budget] if score != float("inf")]
    return [list(header)] + [list(row) for row in best]


# ---------------------------------------------------------------------------
# summary: what a normal batch looks like
# ---------------------------------------------------------------------------

def _median(values):
    """Median of a non-empty list of floats."""
    ordered = sorted(values)
    n = len(ordered)
    mid = n // 2
    if n % 2:
        return ordered[mid]
    return 0.5 * (ordered[mid - 1] + ordered[mid])


def summary(rows):
    """Map every column name to its typical value across the batches.

    The median is used rather than the mean: cellar readings carry the odd
    stuck-fermentation outlier, and the median describes the batch a
    winemaker would actually call normal.
    """
    if not rows:
        return {}

    header = rows[0]
    data = rows[1:]
    names, _goals = _split_header(header)

    typical = {}
    for i, name in enumerate(names):
        values = _column(data, i)
        typical[name] = _median(values) if values else None
    return typical


# ---------------------------------------------------------------------------
# convenience: load the CSV the winemaker exports
# ---------------------------------------------------------------------------

def load_csv(path):
    """Read a CSV into the rows-of-lists shape used throughout this file."""
    import csv

    rows = []
    with open(path, newline="") as handle:
        for n, record in enumerate(csv.reader(handle)):
            if not record:
                continue
            if n == 0:
                rows.append([cell.strip() for cell in record])
            else:
                rows.append([float(cell) for cell in record])
    return rows


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        table = load_csv(sys.argv[1])

        print("A normal batch from the cellar:")
        for column, value in summary(table).items():
            print("  {:<18} {}".format(column, value))

        exceptional = remember(table)
        print("\nTruly exceptional batches ({} of {}):"
              .format(len(exceptional) - 1, len(table) - 1))
        print("  " + ", ".join(exceptional[0]))
        for row in exceptional[1:]:
            print("  " + ", ".join(str(cell) for cell in row))
    else:
        print(__doc__)
