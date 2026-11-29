"""Step 1 of the winemaker's assistant.

Two questions are answered here:

* ``remember(rows)`` -> the handful of past batches that were truly
  exceptional (never more than 5% of the data rows).
* ``summary(rows)``  -> a quick picture of a normal batch: the typical
  value of every column in the cellar log.

Column naming convention (taken from the CSV header):
  ``Name+``  goal, higher is better
  ``Name-``  goal, lower is better
  ``Name``   plain lab reading
"""

from __future__ import annotations

import math

# A batch is only "exceptional" if it is in the top slice of the cellar.
MAX_FRACTION = 0.05


# ---------------------------------------------------------------- helpers

def _split_rows(rows):
    """Return (header, data_rows). Tolerates an empty or header-only table."""
    if not rows:
        return [], []
    return [str(c).strip() for c in rows[0]], list(rows[1:])


def _classify(header):
    """Split header indices into (maximize, minimize, lab readings)."""
    maximize, minimize, readings = [], [], []
    for i, name in enumerate(header):
        if name.endswith("+"):
            maximize.append(i)
        elif name.endswith("-"):
            minimize.append(i)
        else:
            readings.append(i)
    return maximize, minimize, readings


def _number(value):
    """Coerce a cell to float, or None if it is not a usable number."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(out) or math.isinf(out):
        return None
    return out


def _benefit_vectors(data, maximize, minimize):
    """One vector per row where *larger is always better*.

    Rows with a missing/garbled goal value get ``None`` and are never
    considered exceptional.
    """
    vectors = []
    for row in data:
        vec = []
        ok = True
        for idx in maximize:
            v = _number(row[idx]) if idx < len(row) else None
            if v is None:
                ok = False
                break
            vec.append(v)
        if ok:
            for idx in minimize:
                v = _number(row[idx]) if idx < len(row) else None
                if v is None:
                    ok = False
                    break
                vec.append(-v)  # flip so bigger is better
        vectors.append(vec if ok else None)
    return vectors


def _scores(vectors):
    """Min-max each goal, then average: one overall quality score per row."""
    valid = [v for v in vectors if v is not None]
    if not valid:
        return [None] * len(vectors)

    width = len(valid[0])
    lows, highs = [], []
    for j in range(width):
        column = [v[j] for v in valid]
        lows.append(min(column))
        highs.append(max(column))

    scores = []
    for vec in vectors:
        if vec is None:
            scores.append(None)
            continue
        if width == 0:
            scores.append(0.0)
            continue
        total = 0.0
        for j, value in enumerate(vec):
            span = highs[j] - lows[j]
            total += 0.5 if span <= 0.0 else (value - lows[j]) / span
        scores.append(total / width)
    return scores


def _pareto_front(vectors):
    """Indices of rows not dominated by any other row (320 rows: instant)."""
    live = [i for i, v in enumerate(vectors) if v is not None]
    front = []
    for i in live:
        a = vectors[i]
        dominated = False
        for j in live:
            if i == j:
                continue
            b = vectors[j]
            if all(y >= x for x, y in zip(a, b)) and any(y > x for x, y in zip(a, b)):
                dominated = True
                break
        if not dominated:
            front.append(i)
    return front


# ------------------------------------------------------------------- API

def remember(rows):
    """The exceptional past batches, best first, at most 5% of the data rows.

    Batches are judged on the goal columns only (``+`` maximized, ``-``
    minimized). The trade-off-optimal batches (Pareto front) come first;
    if the front is bigger than the 5% allowance it is trimmed to the
    highest overall scores, and if it is smaller the remaining slots go
    to the next-best batches.
    """
    header, data = _split_rows(rows)
    if not header or not data:
        return []

    maximize, minimize, _ = _classify(header)
    if not maximize and not minimize:
        return []

    keep = int(math.floor(len(data) * MAX_FRACTION))
    keep = max(1, min(keep, len(data)))

    vectors = _benefit_vectors(data, maximize, minimize)
    scores = _scores(vectors)
    ranked = sorted(
        (i for i, s in enumerate(scores) if s is not None),
        key=lambda i: (-scores[i], i),
    )
    if not ranked:
        return []

    front = set(_pareto_front(vectors))
    chosen = [i for i in ranked if i in front][:keep]
    if len(chosen) < keep:
        picked = set(chosen)
        for i in ranked:
            if len(chosen) >= keep:
                break
            if i not in picked:
                chosen.append(i)
                picked.add(i)

    chosen.sort(key=lambda i: (-scores[i], i))
    return [list(data[i]) for i in chosen]


def summary(rows):
    """Map every column name to the value a normal batch shows.

    The median is used rather than the mean: wine logs carry the odd
    outlier batch, and the median still describes the *usual* reading.
    Columns with no usable numbers are reported as ``None``.
    """
    header, data = _split_rows(rows)
    typical = {}
    for i, name in enumerate(header):
        values = sorted(
            v for v in (_number(row[i]) if i < len(row) else None for row in data)
            if v is not None
        )
        if not values:
            typical[name] = None
            continue
        mid = len(values) // 2
        if len(values) % 2:
            typical[name] = values[mid]
        else:
            typical[name] = (values[mid - 1] + values[mid]) / 2.0
    return typical
