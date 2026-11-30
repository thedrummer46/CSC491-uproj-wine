"""step1.py -- baseline helpers for the winemaker's AI assistant.

Data model: every function receives `rows`, a list of lists where rows[0] is
the header (strings) and rows[1:] are batches (numbers).  A column whose name
ends in "+" is a goal to maximize, one ending in "-" is a goal to minimize;
all other columns are lab readings.

Everything here is O(n log n) over a few hundred rows, so a split costs
milliseconds.
"""

from statistics import median

# "the handful that were truly exceptional" -- never more than this share.
EXCEPTIONAL_FRACTION = 0.05


def goal_columns(header):
    """Return [(index, direction)] for goal columns: +1 maximize, -1 minimize."""
    goals = []
    for i, name in enumerate(header):
        name = str(name).strip()
        if name.endswith("+"):
            goals.append((i, 1))
        elif name.endswith("-"):
            goals.append((i, -1))
    return goals


def _goal_bounds(data, goals):
    """Observed (lo, hi) per goal column, used to put goals on a 0..1 scale."""
    bounds = {}
    for i, _direction in goals:
        col = [row[i] for row in data]
        bounds[i] = (min(col), max(col))
    return bounds


def distance_to_heaven(row, goals, bounds):
    """How far a batch sits from the ideal corner of goal space.

    Each goal is min-max normalized to 0..1, then compared against its best
    possible value (1 for "+", 0 for "-").  0.0 means perfect on every goal,
    1.0 means worst on every goal.  Normalizing first keeps a wide-ranged
    goal from drowning out a narrow one.
    """
    gap = 0.0
    for i, direction in goals:
        lo, hi = bounds[i]
        span = hi - lo
        x = 0.5 if span == 0 else (row[i] - lo) / span
        best = 1.0 if direction > 0 else 0.0
        gap += (best - x) ** 2
    return (gap / len(goals)) ** 0.5


def remember(rows):
    """The exceptional past batches: at most 5% of the data rows.

    Batches are ranked by their combined standing on every goal column
    (here: high Quality+, low Alcohol-) and the best few are returned, as
    data rows without the header.
    """
    if not rows or len(rows) < 2:
        return []

    header = rows[0]
    data = [list(row) for row in rows[1:]]

    # Integer math so the cap is never nudged over 5% by float rounding.
    keep = max(1, (len(data) * 5) // 100)

    goals = goal_columns(header)
    if not goals:
        # No goals declared: nothing distinguishes the batches.
        return data[:keep]

    bounds = _goal_bounds(data, goals)
    ranked = sorted(data, key=lambda row: distance_to_heaven(row, goals, bounds))
    return ranked[:keep]


def summary(rows):
    """A quick picture of a normal batch: {column name: typical value}.

    The median is the typical value, not the mean: several readings
    (chlorides, sulphates, residual sugar) carry a long right tail, and one
    freak barrel should not move the picture of a normal one.
    """
    if not rows:
        return {}

    header = [str(name).strip() for name in rows[0]]
    data = rows[1:]

    typical = {}
    for i, name in enumerate(header):
        column = [row[i] for row in data if i < len(row) and row[i] is not None]
        typical[name] = float(median(column)) if column else None
    return typical


def _load_csv(path):
    """Read a CSV into the rows format: header strings, then numeric rows."""
    import csv

    with open(path, newline="", encoding="utf-8") as handle:
        raw = [line for line in csv.reader(handle) if line]
    return [raw[0]] + [[float(cell) for cell in line] for line in raw[1:]]


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        rows = _load_csv(sys.argv[1])

        print("typical batch:")
        for name, value in summary(rows).items():
            print("  %-16s %s" % (name, value))

        best = remember(rows)
        print("\nexceptional batches (%d of %d):" % (len(best), len(rows) - 1))
        print("  " + ", ".join(str(name).strip() for name in rows[0]))
        for row in best:
            print("  " + ", ".join(str(cell) for cell in row))
    else:
        print("usage: python step1.py <data.csv>")
