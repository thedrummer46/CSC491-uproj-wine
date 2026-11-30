"""Step 1: summarise a cellar's past batches for the winemaker's assistant.

Data layout (shared by every function here):

    rows[0]  -> header, a list of column-name strings
    rows[1:] -> one list of numbers per batch

A column name ending in ``+`` is a goal to maximise, one ending in ``-`` is a
goal to minimise; every other column is a plain lab reading.

Two questions are answered:

* ``remember(rows)`` -- the handful of truly exceptional batches
  (at most 5% of the data rows).
* ``summary(rows)``  -- what a normal batch looks like, column by column.

Both are O(n^2) at worst on the number of batches (the Pareto pass), which is
microseconds for the 320-row splits this is used on.
"""

MAXIMISE = "+"
MINIMISE = "-"

#: Fraction of the data rows that ``remember`` is allowed to keep.
KEEP_FRACTION = 0.05


# ---------------------------------------------------------------- helpers


def _split(rows):
    """Return ``(header, data)`` with the header as plain strings."""
    if not rows:
        return [], []
    header = [str(name) for name in rows[0]]
    data = [row for row in rows[1:] if row is not None]
    return header, data


def _goals(header):
    """Return ``[(index, +1 or -1), ...]`` for the goal columns.

    The sign is the direction that counts as *better*, so a minimised column
    gets ``-1`` and can then be treated exactly like a maximised one.
    """
    goals = []
    for i, name in enumerate(header):
        name = name.strip()
        if name.endswith(MAXIMISE):
            goals.append((i, 1.0))
        elif name.endswith(MINIMISE):
            goals.append((i, -1.0))
    return goals


def _value(row, index):
    """Numeric value of ``row[index]``, or ``None`` if it is unusable."""
    if index >= len(row):
        return None
    try:
        value = float(row[index])
    except (TypeError, ValueError):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None  # NaN / infinity
    return value


def _median(values):
    """Median of a non-empty list of numbers."""
    ordered = sorted(values)
    n = len(ordered)
    middle = n // 2
    if n % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _goal_vectors(data, goals):
    """Per-row goal values, flipped so that larger is always better.

    Rows whose goal readings are missing get ``None`` and are ranked last.
    """
    vectors = []
    for row in data:
        vector = []
        for index, sign in goals:
            value = _value(row, index)
            if value is None:
                vector = None
                break
            vector.append(sign * value)
        vectors.append(vector)
    return vectors


def _scores(vectors, goal_count):
    """Min-max normalise each goal, then average -> one score per row.

    A goal that is constant across the cellar carries no information, so it
    contributes a neutral 0.5 instead of dividing by zero.
    """
    lows = []
    highs = []
    for k in range(goal_count):
        column = [v[k] for v in vectors if v is not None]
        if column:
            lows.append(min(column))
            highs.append(max(column))
        else:
            lows.append(0.0)
            highs.append(0.0)

    scores = []
    for vector in vectors:
        if vector is None:
            scores.append(float("-inf"))
            continue
        total = 0.0
        for k in range(goal_count):
            span = highs[k] - lows[k]
            total += 0.5 if span == 0 else (vector[k] - lows[k]) / span
        scores.append(total / goal_count if goal_count else 0.0)
    return scores


def _dominates(a, b):
    """True if goal vector ``a`` is at least as good everywhere and better once."""
    strictly_better = False
    for x, y in zip(a, b):
        if x < y:
            return False
        if x > y:
            strictly_better = True
    return strictly_better


def _non_dominated(vectors):
    """Indices of the Pareto-optimal rows (best possible trade-offs)."""
    front = []
    for i, vi in enumerate(vectors):
        if vi is None:
            continue
        if not any(
            vj is not None and _dominates(vj, vi)
            for j, vj in enumerate(vectors)
            if j != i
        ):
            front.append(i)
    return front


# ---------------------------------------------------------------- answers


def remember(rows):
    """The exceptional batches: at most 5% of the data rows, best first.

    "Exceptional" means best on the goal columns -- high ``Quality+`` and low
    ``Alcohol-`` here. Batches that no other batch beats on every goal at once
    (the Pareto front) come first, since those are the genuinely unbeatable
    trade-offs; the remaining slots go to the next-highest overall scores.
    """
    header, data = _split(rows)
    if not data:
        return []

    quota = int(len(data) * KEEP_FRACTION)
    if quota < 1:
        quota = 1  # a "handful" of at least one, for very small cellars
    if quota > len(data):
        quota = len(data)

    goals = _goals(header)
    if not goals:
        # No goal columns flagged: nothing marks a batch as exceptional.
        return [list(row) for row in data[:quota]]

    vectors = _goal_vectors(data, goals)
    scores = _scores(vectors, len(goals))
    front = set(_non_dominated(vectors))

    # Pareto front first, then by score, then by original order (stable ties).
    order = sorted(
        range(len(data)),
        key=lambda i: (0 if i in front else 1, -scores[i], i),
    )
    return [list(data[i]) for i in order[:quota]]


def summary(rows):
    """A normal batch: the typical value of every column, keyed by its name.

    The median is used rather than the mean -- a couple of odd batches (a
    stuck fermentation, a mis-keyed reading) should not move the picture of
    what a normal batch looks like. Goal columns are included too, so the
    winemaker sees typical quality and alcohol alongside the lab readings.
    """
    header, data = _split(rows)
    typical = {}
    for i, name in enumerate(header):
        values = [v for v in (_value(row, i) for row in data) if v is not None]
        typical[name] = _median(values) if values else 0.0
    return typical
