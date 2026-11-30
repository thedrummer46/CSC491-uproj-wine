"""Step 1: memory and summary for the winemaker's assistant.

A "rows" object is a list of lists whose first element is the header (strings)
and whose remaining elements are numeric lab records.  Column names ending in
"+" are goals to maximize, names ending in "-" are goals to minimize, and the
rest are plain lab readings.

Both entry points are cheap (a few hundred rows, pure arithmetic), so a split
finishes in well under a second.
"""

from __future__ import annotations

import math

MAXIMIZE_SUFFIX = "+"
MINIMIZE_SUFFIX = "-"

# "the handful that were truly exceptional" -- never more than this share of
# the data rows.
EXCEPTIONAL_FRACTION = 0.05


def _header(rows):
    if not rows:
        return []
    return [str(name) for name in rows[0]]


def _data_rows(rows):
    if not rows or len(rows) < 2:
        return []
    return [list(row) for row in rows[1:]]


def _goal_columns(header):
    """[(column index, +1 for maximize / -1 for minimize), ...]."""
    goals = []
    for index, name in enumerate(header):
        clean = name.strip()
        if clean.endswith(MAXIMIZE_SUFFIX):
            goals.append((index, 1.0))
        elif clean.endswith(MINIMIZE_SUFFIX):
            goals.append((index, -1.0))
    return goals


def _as_float(value):
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _median(values):
    ordered = sorted(values)
    count = len(ordered)
    if count == 0:
        return None
    middle = count // 2
    if count % 2:
        return float(ordered[middle])
    return (float(ordered[middle - 1]) + float(ordered[middle])) / 2.0


def _objective_vectors(data, goals):
    """Sign-corrected objective vectors (higher is always better).

    Returns (candidate row positions, their objective vectors); rows with a
    missing or non-numeric goal reading are not eligible to be remembered.
    """
    positions = []
    vectors = []
    for position, row in enumerate(data):
        vector = []
        usable = True
        for index, sign in goals:
            value = _as_float(row[index]) if index < len(row) else None
            if value is None:
                usable = False
                break
            vector.append(sign * value)
        if usable:
            positions.append(position)
            vectors.append(vector)
    return positions, vectors


def _dominates(left, right):
    better_somewhere = False
    for a, b in zip(left, right):
        if a < b:
            return False
        if a > b:
            better_somewhere = True
    return better_somewhere


def _pareto_fronts(vectors):
    """Successive non-dominated layers, best layer first."""
    remaining = list(range(len(vectors)))
    fronts = []
    while remaining:
        front = [
            i
            for i in remaining
            if not any(_dominates(vectors[j], vectors[i]) for j in remaining if j != i)
        ]
        if not front:  # pathological (e.g. NaN leaked through) -- stop cleanly
            fronts.append(remaining)
            break
        fronts.append(front)
        front_set = set(front)
        remaining = [i for i in remaining if i not in front_set]
    return fronts


def _scalar_scores(vectors):
    """Sum of per-objective min-max normalized values; higher is better."""
    if not vectors:
        return []
    width = len(vectors[0])
    lows = [min(v[k] for v in vectors) for k in range(width)]
    highs = [max(v[k] for v in vectors) for k in range(width)]
    scores = []
    for vector in vectors:
        total = 0.0
        for k in range(width):
            span = highs[k] - lows[k]
            total += 1.0 if span <= 0.0 else (vector[k] - lows[k]) / span
        scores.append(total)
    return scores


def remember(rows):
    """The exceptional past batches, at most 5% of the data rows.

    Exceptional means best on the winemaker's goal columns: batches that no
    other batch beats on every goal at once (the Pareto front), filled out
    from the next-best layers if the front is smaller than the budget and
    trimmed by overall goal strength if it is larger.  The returned list keeps
    the input shape: header first, then the selected batches.
    """
    header = _header(rows)
    data = _data_rows(rows)
    if not header:
        return []
    if not data:
        return [list(header)]

    budget = max(1, int(len(data) * EXCEPTIONAL_FRACTION))

    goals = _goal_columns(header)
    if not goals:
        return [list(header)]

    positions, vectors = _objective_vectors(data, goals)
    if not positions:
        return [list(header)]

    scores = _scalar_scores(vectors)

    chosen = []
    for front in _pareto_fronts(vectors):
        if len(chosen) + len(front) <= budget:
            chosen.extend(front)
        else:
            front.sort(key=lambda i: (-scores[i], i))
            chosen.extend(front[: budget - len(chosen)])
        if len(chosen) >= budget:
            break

    # Report strongest first, but keep each original row untouched.
    chosen.sort(key=lambda i: (-scores[i], i))
    selected = [list(data[positions[i]]) for i in chosen[:budget]]
    return [list(header)] + selected


def summary(rows):
    """A normal batch from the cellar: the typical value of every column.

    The median is used rather than the mean so a few odd batches (or a skewed
    reading such as residual sugar) cannot drag the picture away from what the
    winemaker actually sees day to day.
    """
    header = _header(rows)
    data = _data_rows(rows)

    typical = {}
    for index, name in enumerate(header):
        values = []
        for row in data:
            if index < len(row):
                value = _as_float(row[index])
                if value is not None:
                    values.append(value)
        middle = _median(values)
        typical[name] = 0.0 if middle is None else middle
    return typical
