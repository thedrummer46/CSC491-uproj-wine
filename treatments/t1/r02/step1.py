"""step1.py -- memory and profile for the winemaker's AI assistant.

Two questions from the winemaker are answered here:

  * "Out of all our past batches, show me the handful that were truly
    exceptional."                                      -> remember(rows)
  * "Give me a quick picture of a normal batch from our cellar: what each
    lab reading usually looks like."                    -> summary(rows)

Rows always arrive as a list of lists whose first element is the header row
of strings; the remaining rows hold numbers.  A column name ending in "+" is
a goal to maximize, one ending in "-" is a goal to minimize, and every other
column is an ordinary lab reading.

Plain Python 3 / standard library only.  Both functions are O(n^2) in the
worst case on a few hundred rows, i.e. milliseconds.
"""

MAXIMIZE = "+"
MINIMIZE = "-"

# Fraction of the data rows that may be reported as "truly exceptional".
KEEP_FRACTION = 0.05


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _header_and_data(rows):
    """Split the incoming table into a header (strings) and the data rows."""
    if not rows:
        return [], []
    header = [str(name).strip() for name in rows[0]]
    data = [row for row in rows[1:] if row]
    return header, data


def _as_number(value):
    """Return value as a float, or None when it is not a usable number."""
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None  # drop NaN / infinities
    return number


def _column(data, index):
    """All usable numeric values of one column."""
    values = []
    for row in data:
        if index < len(row):
            number = _as_number(row[index])
            if number is not None:
                values.append(number)
    return values


def _median(values):
    """Median of a non-empty list of numbers."""
    ordered = sorted(values)
    size = len(ordered)
    middle = size // 2
    if size % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _goal_columns(header):
    """[(column index, +1 for maximize / -1 for minimize), ...]."""
    goals = []
    for index, name in enumerate(header):
        if name.endswith(MAXIMIZE):
            goals.append((index, 1))
        elif name.endswith(MINIMIZE):
            goals.append((index, -1))
    return goals


# --------------------------------------------------------------------------
# "show me the handful that were truly exceptional"
# --------------------------------------------------------------------------

def _goal_vectors(data, goals):
    """Oriented, 0..1-scaled goal values plus one overall score per row.

    Every goal is rewritten so that bigger is always better, then scaled by
    the observed range of that goal so that goals with different units (say
    alcohol in percent and quality on a 0-10 scale) carry equal weight.
    Rows with a missing goal reading get the worst possible value for it.
    """
    vectors = [[] for _ in data]
    for index, direction in goals:
        values = _column(data, index)
        if values:
            low, high = min(values), max(values)
        else:
            low, high = 0.0, 0.0
        span = high - low
        for position, row in enumerate(data):
            number = _as_number(row[index]) if index < len(row) else None
            if number is None:
                scaled = 0.0  # unknown goal reading: assume not exceptional
            elif span <= 0:
                scaled = 0.5  # column is constant, so it separates nothing
            else:
                scaled = (number - low) / span
                if direction < 0:
                    scaled = 1.0 - scaled
            vectors[position].append(scaled)

    width = len(goals)
    scores = [
        (sum(vector) / width) if width else 0.0
        for vector in vectors
    ]
    return vectors, scores


def _dominates(left, right):
    """True when `left` is at least as good on every goal and better on one."""
    strictly_better = False
    for a, b in zip(left, right):
        if a < b:
            return False
        if a > b:
            strictly_better = True
    return strictly_better


def remember(rows):
    """The exceptional past batches: at most 5% of the data rows.

    Batches are ranked the way a winemaker would argue about them: a batch is
    only beaten by one that is no worse on *every* goal and better on at
    least one.  Those unbeaten batches form the first group, the unbeaten
    rows of what is left form the second, and so on, until the 5% budget is
    full.  Inside a group the overall goal score breaks ties, so the returned
    list is ordered best-first.
    """
    header, data = _header_and_data(rows)
    if not data:
        return []

    total = len(data)
    budget = int(total * KEEP_FRACTION)
    if budget < 1:
        budget = 1
    budget = min(budget, total)

    goals = _goal_columns(header)
    vectors, scores = _goal_vectors(data, goals)

    chosen = []
    remaining = list(range(total))
    while remaining and len(chosen) < budget:
        front = []
        for i in remaining:
            for j in remaining:
                if j != i and _dominates(vectors[j], vectors[i]):
                    break
            else:
                front.append(i)
        if not front:  # no goals at all -> nothing dominates anything
            front = list(remaining)

        front.sort(key=lambda i: -scores[i])
        for i in front:
            if len(chosen) >= budget:
                break
            chosen.append(i)

        peeled = set(front)
        remaining = [i for i in remaining if i not in peeled]

    chosen.sort(key=lambda i: -scores[i])
    return [data[i] for i in chosen]


# --------------------------------------------------------------------------
# "what each lab reading usually looks like"
# --------------------------------------------------------------------------

def summary(rows):
    """Typical value of every column, keyed by its name from the header.

    The median is used rather than the mean: wine panels and lab readings
    both throw the odd outlier, and the median keeps the picture of a
    "normal batch" from being dragged around by one strange barrel.  A column
    with no usable numbers maps to None.
    """
    header, data = _header_and_data(rows)
    typical = {}
    for index, name in enumerate(header):
        values = _column(data, index)
        typical[name] = _median(values) if values else None
    return typical
