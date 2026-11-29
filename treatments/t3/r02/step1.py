"""Step 1: remember exceptional batches and summarise a typical batch.

The data layout is fixed by the winemaker's CSV:

    * ``rows[0]`` is the header (strings); every later row is numbers.
    * A column name ending in ``+`` is a goal to MAXIMISE.
    * A column name ending in ``-`` is a goal to MINIMISE.
    * Every other column is a lab reading (an input, not a goal).

Two questions are answered here:

    remember(rows) -> the handful of truly exceptional past batches
                      (at most 5% of the data rows).
    summary(rows)  -> what a normal batch looks like, column by column.

Everything is plain Python over a few hundred rows, so a split costs
milliseconds; numpy/sklearn are not needed at this size.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

MAXIMIZE = "+"
MINIMIZE = "-"

# "A handful": never more than this fraction of the available data rows.
KEEP_FRACTION = 0.05

NAN = float("nan")


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _as_float(value: Any) -> float:
    """Coerce a cell to float; anything unparseable becomes NaN."""
    try:
        x = float(value)
    except (TypeError, ValueError):
        return NAN
    return NAN if math.isnan(x) or math.isinf(x) else x


def _header(rows: Sequence[Sequence[Any]]) -> List[str]:
    return [str(name) for name in rows[0]]


def _data(rows: Sequence[Sequence[Any]], width: int) -> List[List[float]]:
    """Numeric view of the data rows, padded/truncated to ``width``."""
    out: List[List[float]] = []
    for row in rows[1:]:
        vals = [_as_float(v) for v in row[:width]]
        if len(vals) < width:
            vals.extend([NAN] * (width - len(vals)))
        out.append(vals)
    return out


def _classify(header: Sequence[str]):
    """Split columns into goals [(index, +1/-1)] and lab-reading indexes."""
    goals: List[tuple] = []
    labs: List[int] = []
    for i, name in enumerate(header):
        clean = name.strip()
        if clean.endswith(MAXIMIZE):
            goals.append((i, 1.0))
        elif clean.endswith(MINIMIZE):
            goals.append((i, -1.0))
        else:
            labs.append(i)
    return goals, labs


def _median(values: Sequence[float]) -> float:
    """NaN-skipping median; 0.0 if a column is entirely missing."""
    xs = sorted(v for v in values if not math.isnan(v))
    n = len(xs)
    if n == 0:
        return 0.0
    mid = n // 2
    if n % 2:
        return xs[mid]
    return (xs[mid - 1] + xs[mid]) / 2.0


def _mad(values: Sequence[float], center: float) -> float:
    """Median absolute deviation, used as a robust spread."""
    spread = _median([abs(v - center) for v in values if not math.isnan(v)])
    return spread if spread > 0 else 0.0


def _average_ranks(values: Sequence[float]) -> List[float]:
    """Rank-normalise to [0, 1]; ties share their average rank.

    Ranks make goals comparable without caring about their units or
    about a few wild outliers, which is what we want when several goals
    have to be traded off against each other.
    """
    n = len(values)
    if n == 0:
        return []
    if n == 1:
        return [0.5]
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        shared = (i + j) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = shared
        i = j + 1
    return [r / (n - 1) for r in ranks]


# --------------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------------
def _goal_scores(data: Sequence[Sequence[float]], goals) -> List[float]:
    """One exceptionality score per row: mean rank across all goals.

    Each goal is oriented so that bigger is always better, then
    rank-normalised. A row with a missing goal value is ranked last for
    that goal, so incomplete batches are never called exceptional.
    """
    n = len(data)
    totals = [0.0] * n

    for index, direction in goals:
        oriented = []
        for row in data:
            v = row[index]
            oriented.append(-math.inf if math.isnan(v) else direction * v)
        for i, r in enumerate(_average_ranks(oriented)):
            totals[i] += r

    return [t / len(goals) for t in totals]


def _atypicality(data: Sequence[Sequence[float]], labs: Sequence[int]) -> List[float]:
    """How far each row's lab readings sit from the cellar's normal batch.

    Only used to break ties between batches that score identically on the
    goals (quality scores are coarse integers, so ties are common). Among
    equally good batches we prefer the ones whose chemistry is closest to
    normal, since those are the exemplars worth imitating.
    """
    n = len(data)
    if not labs:
        return [0.0] * n

    centers, scales = {}, {}
    for index in labs:
        column = [row[index] for row in data]
        c = _median(column)
        centers[index] = c
        scales[index] = _mad(column, c)

    out = []
    for row in data:
        total, counted = 0.0, 0
        for index in labs:
            v = row[index]
            if math.isnan(v):
                continue
            scale = scales[index]
            total += abs(v - centers[index]) / scale if scale > 0 else 0.0
            counted += 1
        out.append(total / counted if counted else 0.0)
    return out


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def remember(rows: Sequence[Sequence[Any]]) -> List[List[Any]]:
    """Return the truly exceptional past batches, best first.

    At most ``floor(5% of the data rows)`` batches come back (16 rows out
    of 320), and at least one whenever there is any data at all. Rows are
    returned in their original form -- no header row is included.
    """
    if not rows or len(rows) < 2:
        return []

    header = _header(rows)
    goals, labs = _classify(header)
    data = _data(rows, len(header))
    n = len(data)

    budget = max(1, int(n * KEEP_FRACTION))
    if not goals:
        # Nothing marks a batch as good, so nothing can be called exceptional.
        return []

    scores = _goal_scores(data, goals)
    odd = _atypicality(data, labs)

    # Best goal score first; ties go to the most ordinary chemistry, then
    # to the earlier batch so the result is deterministic.
    order = sorted(range(n), key=lambda i: (-scores[i], odd[i], i))
    keep = order[:budget]

    # Honour the cap, but refuse to pad the list with merely average batches:
    # an exceptional batch must at least beat the median of the goal scores.
    cutoff = _median(scores)
    exceptional = [i for i in keep if scores[i] > cutoff]
    if not exceptional:
        exceptional = keep[:1]

    return [list(rows[i + 1]) for i in exceptional]


def summary(rows: Sequence[Sequence[Any]]) -> Dict[str, float]:
    """Describe a normal batch: the typical value of every column.

    The median is used rather than the mean so that a handful of odd
    batches (or a stray unreadable cell) cannot shift the picture.
    """
    if not rows:
        return {}

    header = _header(rows)
    data = _data(rows, len(header))

    out: Dict[str, float] = {}
    for i, name in enumerate(header):
        out[name] = _median([row[i] for row in data]) if data else 0.0
    return out
