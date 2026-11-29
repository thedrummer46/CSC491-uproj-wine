"""step1.py -- memory and summary helpers for the winemaker's AI assistant.

Data layout
-----------
Every public function takes `rows`: a list of lists whose first element is the
header (strings) and whose remaining elements are numeric rows.

Column name conventions:
    "Name+"  -> goal, higher is better (maximize)
    "Name-"  -> goal, lower is better  (minimize)
    "Name"   -> lab reading (an input measurement, not a goal)

Both functions are O(n log n) on a few hundred rows, so a split finishes in
milliseconds.
"""

from statistics import median

MAX_REMEMBER_FRACTION = 0.05  # "a handful": never more than 5% of the batches


# ---------------------------------------------------------------- header utils

def column_names(rows):
    """Header row as a list of strings (names kept exactly as given)."""
    if not rows:
        return []
    return [str(name) for name in rows[0]]


def data_rows(rows):
    """Everything below the header, coerced to floats."""
    out = []
    for row in rows[1:]:
        out.append([float(value) for value in row])
    return out


def goal_columns(names):
    """[(index, name, weight)] for goal columns; weight +1 maximize, -1 minimize."""
    goals = []
    for index, name in enumerate(names):
        if name.endswith("+"):
            goals.append((index, name, 1.0))
        elif name.endswith("-"):
            goals.append((index, name, -1.0))
    return goals


def lab_columns(names):
    """[(index, name)] for the plain lab readings (no +/- suffix)."""
    return [
        (index, name)
        for index, name in enumerate(names)
        if not (name.endswith("+") or name.endswith("-"))
    ]


# ------------------------------------------------------------------- scoring

def _column_range(data, index):
    values = [row[index] for row in data]
    return min(values), max(values)


def _goal_score(row, goals, ranges):
    """Mean of the per-goal scores, each mapped to 0 (worst) .. 1 (best).

    Min-max scaling per goal column puts every goal on the same 0..1 footing,
    so no single goal dominates just because its units are larger.  A goal
    column with no spread carries no information, so it scores a neutral 0.5.
    """
    total = 0.0
    for index, _name, weight in goals:
        low, high = ranges[index]
        span = high - low
        if span <= 0:
            total += 0.5
            continue
        scaled = (row[index] - low) / span       # 0..1, higher = larger value
        total += scaled if weight > 0 else 1.0 - scaled
    return total / len(goals)


def _dominates(a, b, goals):
    """True if row `a` is at least as good as `b` on every goal and better on one."""
    strictly_better = False
    for index, _name, weight in goals:
        da = a[index] * weight
        db = b[index] * weight
        if da < db:
            return False
        if da > db:
            strictly_better = True
    return strictly_better


def _pareto_front(data, goals):
    """Rows that nothing else beats outright on all goals at once."""
    front = []
    for candidate in data:
        if not any(_dominates(other, candidate, goals) for other in data):
            front.append(candidate)
    return front


# ------------------------------------------------------------- public: remember

def remember(rows):
    """Return the truly exceptional past batches (at most 5% of the data rows).

    "Exceptional" means best on the goal columns: high `Quality+` while keeping
    `Alcohol-` low.  Batches on the Pareto front -- those no other batch beats
    on every goal simultaneously -- are preferred, then the best overall goal
    score breaks the tie down to the handful we keep.
    """
    names = column_names(rows)
    data = data_rows(rows)
    if not data:
        return [list(rows[0])] if rows else []

    budget = int(len(data) * MAX_REMEMBER_FRACTION)
    if budget < 1:
        budget = 1  # a single best batch is still "a handful" for tiny cellars
    budget = min(budget, len(data))

    goals = goal_columns(names)
    if not goals:
        # Nothing marked as a goal: nothing can be called exceptional.
        return [list(names)]

    ranges = {index: _column_range(data, index) for index, _n, _w in goals}
    scored = [(_goal_score(row, goals, ranges), position, row)
              for position, row in enumerate(data)]

    front_ids = {id(row) for row in _pareto_front(data, goals)}
    # Sort: Pareto-front rows first, then best score, then original order
    # (the position keeps the result deterministic when scores tie).
    scored.sort(key=lambda item: (0 if id(item[2]) in front_ids else 1,
                                  -item[0],
                                  item[1]))

    return [list(names)] + [list(item[2]) for item in scored[:budget]]


# -------------------------------------------------------------- public: summary

def summary(rows):
    """A quick picture of a normal batch: each column name -> its typical value.

    The median is used rather than the mean: a handful of odd batches (a very
    high residual sugar, say) would drag a mean away from what the cellar
    actually looks like, while the median stays on the typical batch.
    """
    names = column_names(rows)
    data = data_rows(rows)

    typical = {}
    for index, name in enumerate(names):
        if data:
            typical[name] = median(row[index] for row in data)
        else:
            typical[name] = None
    return typical


def lab_summary(rows):
    """Same as `summary` but restricted to the lab readings (no goal columns)."""
    whole = summary(rows)
    return {name: whole[name] for _index, name in lab_columns(column_names(rows))}


# ------------------------------------------------------------------ convenience

def load_csv(path):
    """Read a data file into the `rows` shape used above (header + float rows)."""
    import csv

    with open(path, newline="") as handle:
        reader = csv.reader(handle)
        raw = [row for row in reader if row and any(cell.strip() for cell in row)]

    if not raw:
        return []
    header = [cell.strip() for cell in raw[0]]
    return [header] + [[float(cell) for cell in row] for row in raw[1:]]
