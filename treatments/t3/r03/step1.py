"""step1.py -- memory and summarisation for the winemaker's assistant.

Two questions from the winemaker are answered here:

  * "Out of all our past batches, show me the handful that were truly
    exceptional."        ->  remember(rows)
  * "Give me a quick picture of a normal batch from our cellar: what each
    lab reading usually looks like."  ->  summary(rows)

Column naming convention of the incoming CSV header:
    "Name+"   goal, higher is better   (e.g. Quality+)
    "Name-"   goal, lower is better    (e.g. Alcohol-)
    "Name"    ordinary lab reading

Every public function takes ``rows``: a list of lists whose first element is
the header row of strings and whose remaining elements are numbers.
Both functions are O(n^2) at worst on the handful of goal columns, which for
320 rows is a few milliseconds -- far inside the 90 second budget.
"""

from __future__ import annotations

import math

MAXIMIZE_SUFFIX = "+"
MINIMIZE_SUFFIX = "-"

# The winemaker asked for "a handful"; never hand back more than this share
# of the cellar's history.
KEEP_FRACTION = 0.05


# --------------------------------------------------------------------------
# header / table helpers
# --------------------------------------------------------------------------

def _split_table(rows):
    """Return (header, data_rows). Tolerates an empty or header-only table."""
    if not rows:
        return [], []
    header = [str(name) for name in rows[0]]
    return header, [list(row) for row in rows[1:]]


def column_name(name):
    """The bare column name with any goal marker stripped off."""
    name = str(name)
    if name.endswith(MAXIMIZE_SUFFIX) or name.endswith(MINIMIZE_SUFFIX):
        return name[:-1]
    return name


def goal_columns(header):
    """Goal columns as [(index, weight)], weight +1 maximise / -1 minimise."""
    goals = []
    for i, name in enumerate(header):
        name = str(name)
        if name.endswith(MAXIMIZE_SUFFIX):
            goals.append((i, 1.0))
        elif name.endswith(MINIMIZE_SUFFIX):
            goals.append((i, -1.0))
    return goals


def reading_columns(header):
    """Indices of the plain lab-reading columns (no goal marker)."""
    goal_idx = {i for i, _ in goal_columns(header)}
    return [i for i in range(len(header)) if i not in goal_idx]


def _as_float(value):
    """Best-effort numeric conversion; returns None for blanks/garbage."""
    if value is None:
        return None
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return None if isinstance(value, float) and math.isnan(value) else float(value)
    text = str(value).strip()
    if not text:
        return None
    try:
        return float(text)
    except ValueError:
        return None


def _column_values(data, index):
    """Every usable numeric value in one column."""
    values = []
    for row in data:
        if index < len(row):
            value = _as_float(row[index])
            if value is not None:
                values.append(value)
    return values


def _median(values):
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    middle = n // 2
    if n % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


# --------------------------------------------------------------------------
# "show me the handful that were truly exceptional"
# --------------------------------------------------------------------------

def _goal_scores(data, goals):
    """One 0..1 score per row: 1.0 is best on the goals, 0.0 is worst.

    Each goal column is min-max scaled over the batches we actually have and
    flipped so that larger always means better, then averaged.  Scaling keeps
    a wide-ranging goal (alcohol) from drowning out a narrow one (quality).
    """
    n = len(data)
    if not goals:
        return [0.0] * n

    scaled = []
    for index, weight in goals:
        raw = []
        for row in data:
            value = _as_float(row[index]) if index < len(row) else None
            raw.append(value)

        known = [v for v in raw if v is not None]
        if not known:
            continue
        low, high = min(known), max(known)
        fallback = _median(known)
        span = high - low

        column = []
        for value in raw:
            if value is None:
                value = fallback
            unit = 0.5 if span == 0.0 else (value - low) / span
            column.append(unit if weight > 0 else 1.0 - unit)
        scaled.append(column)

    if not scaled:
        return [0.0] * n
    return [sum(col[i] for col in scaled) / len(scaled) for i in range(n)]


def _pareto_front(data, goals):
    """Row indices not beaten on every goal at once by some other batch.

    A batch is dropped only if another batch is at least as good on all goals
    and strictly better on one -- so a batch that trades a little alcohol for
    a lot of quality survives, which is the trade-off the winemaker cares
    about.
    """
    n = len(data)
    if not goals or n == 0:
        return list(range(n))

    # Oriented so that lower is always better, with gaps filled by the median.
    oriented = []
    for index, weight in goals:
        values = _column_values(data, index)
        fallback = _median(values) if values else 0.0
        column = []
        for row in data:
            value = _as_float(row[index]) if index < len(row) else None
            if value is None:
                value = fallback
            column.append(-value if weight > 0 else value)
        oriented.append(column)

    points = [tuple(col[i] for col in oriented) for i in range(n)]
    front = []
    for i, a in enumerate(points):
        dominated = False
        for j, b in enumerate(points):
            if i == j:
                continue
            if all(bv <= av for bv, av in zip(b, a)) and any(
                bv < av for bv, av in zip(b, a)
            ):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front


def _budget(n):
    """How many batches may be called exceptional: at most 5%, at least 1."""
    if n <= 0:
        return 0
    return max(1, int(math.floor(n * KEEP_FRACTION)))


def remember(rows):
    """The exceptional past batches -- at most 5% of the data rows.

    Returns the chosen data rows (no header), best first.  Selection takes
    the Pareto-best batches on the goal columns and, if that set is bigger or
    smaller than the 5% budget, trims or tops it up using the averaged goal
    score.
    """
    header, data = _split_table(rows)
    if not data:
        return []

    keep = _budget(len(data))
    goals = goal_columns(header)
    scores = _goal_scores(data, goals)

    # Best first; row order breaks ties so the result is deterministic.
    by_score = sorted(range(len(data)), key=lambda i: (-scores[i], i))

    front = set(_pareto_front(data, goals))
    chosen = [i for i in by_score if i in front][:keep]
    if len(chosen) < keep:
        picked = set(chosen)
        for i in by_score:
            if len(chosen) >= keep:
                break
            if i not in picked:
                chosen.append(i)
                picked.add(i)

    return [list(data[i]) for i in chosen]


# --------------------------------------------------------------------------
# "a quick picture of a normal batch from our cellar"
# --------------------------------------------------------------------------

def summary(rows):
    """Typical value of every column, keyed by its header name as given.

    The median is used rather than the mean: wine panels throw the odd wild
    reading (a stuck fermentation, a mis-keyed SO2), and the median describes
    a *normal* batch without being dragged around by them.  Columns with no
    usable numbers fall back to 0.0 so the shape of the dict is stable.
    """
    header, data = _split_table(rows)
    picture = {}
    for i, name in enumerate(header):
        picture[str(name)] = _median(_column_values(data, i))
    return picture


def summary_readings(rows):
    """Same picture, restricted to the plain lab readings (no goal columns)."""
    header, _ = _split_table(rows)
    full = summary(rows)
    return {str(header[i]): full[str(header[i])] for i in reading_columns(header)}
