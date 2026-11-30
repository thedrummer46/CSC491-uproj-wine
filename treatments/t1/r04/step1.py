"""Step 1: memory and summary helpers for the winemaker's assistant.

Rows are always given as a list of lists whose first element is the header
row of column-name strings and whose remaining elements are numeric readings.

Column naming convention:
    "Name+"  -> objective to maximize
    "Name-"  -> objective to minimize
    "Name"   -> plain lab reading (neither)
"""

MAX_REMEMBER_FRACTION = 0.05

# Fractions used to rescale objectives; trimming the extremes keeps a single
# freak batch from flattening the rest of the scale.
LOW_Q = 0.05
HIGH_Q = 0.95


def _header(rows):
    return [str(name) for name in rows[0]]


def _data(rows):
    return [row for row in rows[1:]]


def _objectives(header):
    """Return [(index, direction)] where direction is +1 to maximize."""
    objs = []
    for i, name in enumerate(header):
        if name.endswith("+"):
            objs.append((i, 1.0))
        elif name.endswith("-"):
            objs.append((i, -1.0))
    return objs


def _column(data, index):
    values = []
    for row in data:
        try:
            values.append(float(row[index]))
        except (TypeError, ValueError, IndexError):
            continue
    return values


def _median(values):
    n = len(values)
    if n == 0:
        return 0.0
    ordered = sorted(values)
    mid = n // 2
    if n % 2:
        return float(ordered[mid])
    return (float(ordered[mid - 1]) + float(ordered[mid])) / 2.0


def _quantile(ordered, q):
    """Linear-interpolated quantile of an already sorted list."""
    n = len(ordered)
    if n == 0:
        return 0.0
    if n == 1:
        return float(ordered[0])
    pos = q * (n - 1)
    low = int(pos)
    high = min(low + 1, n - 1)
    frac = pos - low
    return float(ordered[low]) * (1.0 - frac) + float(ordered[high]) * frac


def _scaler(values):
    """Build a 0..1 rescaler for one objective column."""
    ordered = sorted(values)
    lo = _quantile(ordered, LOW_Q)
    hi = _quantile(ordered, HIGH_Q)
    if hi <= lo:
        lo = float(ordered[0])
        hi = float(ordered[-1])
    span = hi - lo
    if span <= 0:
        return lambda v: 0.5

    def scale(v):
        x = (v - lo) / span
        if x < 0.0:
            return 0.0
        if x > 1.0:
            return 1.0
        return x

    return scale


def _score_rows(rows):
    """Score every data row in 0..1; higher is better on the stated goals."""
    header = _header(rows)
    data = _data(rows)
    objs = _objectives(header)
    if not data:
        return [], []
    if not objs:
        # Nothing declared as a goal: no batch can be called exceptional.
        return data, [0.0] * len(data)

    scalers = []
    for index, direction in objs:
        scalers.append((index, direction, _scaler(_column(data, index))))

    scores = []
    for row in data:
        total = 0.0
        used = 0
        for index, direction, scale in scalers:
            try:
                value = float(row[index])
            except (TypeError, ValueError, IndexError):
                continue
            s = scale(value)
            total += s if direction > 0 else (1.0 - s)
            used += 1
        scores.append(total / used if used else 0.0)
    return data, scores


def remember(rows):
    """Return the exceptional past batches, at most 5% of the data rows.

    Batches are ranked by their average rescaled standing across every
    declared goal column, then the best ones are kept.  A row only counts as
    exceptional if it also beats the bulk of the cellar, so a flat set of
    batches yields a short list rather than a padded one.
    """
    if not rows or len(rows) < 2:
        return []

    data, scores = _score_rows(rows)
    if not data:
        return []

    n = len(data)
    budget = int(n * MAX_REMEMBER_FRACTION)
    if budget < 1:
        budget = 1
    if budget > n:
        budget = n

    order = sorted(range(n), key=lambda i: (-scores[i], i))

    # Floor at the upper end of the pack: keep only genuinely top batches.
    floor = _quantile(sorted(scores), 1.0 - MAX_REMEMBER_FRACTION)
    kept = [i for i in order[:budget] if scores[i] >= floor]
    if not kept:
        kept = order[:1]

    return [list(data[i]) for i in kept]


def summary(rows):
    """Return {column name: typical value} for the whole cellar.

    The median is used as the typical value: it is the reading a normal batch
    sits at and it is not dragged around by the occasional odd batch.
    """
    if not rows:
        return {}

    header = _header(rows)
    data = _data(rows)

    out = {}
    for i, name in enumerate(header):
        values = _column(data, i)
        out[name] = _median(values) if values else None
    return out
