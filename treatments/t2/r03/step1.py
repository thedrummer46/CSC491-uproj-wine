"""Step 1 helpers for the winemaker's AI assistant.

Two questions are answered here:

  * ``remember(rows)``  -> the handful of truly exceptional past batches
                           (never more than 5% of the data rows).
  * ``summary(rows)``   -> what a normal batch looks like, column by column.

Rows always arrive as a list of lists whose first element is the header row
of strings; every later row holds numbers.  Column names ending in ``+`` are
goals to maximize, names ending in ``-`` are goals to minimize, and the rest
are ordinary lab readings.

Plain Python 3, standard library only.
"""

from math import floor

MAX_REMEMBER_FRACTION = 0.05


# ---------------------------------------------------------------- header info

def _clean_name(name):
    """Column name without its goal marker."""
    name = str(name).strip()
    return name[:-1] if name.endswith(("+", "-")) else name


def _goal_weights(header):
    """Map column index -> +1 (maximize) or -1 (minimize) for goal columns."""
    weights = {}
    for i, name in enumerate(header):
        name = str(name).strip()
        if name.endswith("+"):
            weights[i] = 1.0
        elif name.endswith("-"):
            weights[i] = -1.0
    return weights


def _split(rows):
    """Return (header, data_rows); tolerates an empty or header-only table."""
    if not rows:
        return [], []
    return list(rows[0]), [r for r in rows[1:] if r is not None]


def _numbers(data, i):
    """Numeric values of column ``i``, skipping anything unusable."""
    out = []
    for row in data:
        if i < len(row):
            v = row[i]
            if isinstance(v, bool):
                continue
            if isinstance(v, (int, float)):
                out.append(float(v))
            else:
                try:
                    out.append(float(v))
                except (TypeError, ValueError):
                    pass
    return out


def _value(row, i):
    """Numeric value at ``row[i]`` or ``None`` when it cannot be read."""
    if i >= len(row):
        return None
    v = row[i]
    if isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return float(v)
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


# -------------------------------------------------------------------- scoring

def _desirability(row, weights, ranges):
    """How good one batch is: mean of its normalized goal scores, 0..1.

    Each goal column is min-max normalized over the data rows, then flipped
    for columns we want to minimize, so 1.0 is always "best seen".  Columns
    with no spread (or a missing value) carry no information and are skipped.
    """
    total = 0.0
    seen = 0
    for i, w in weights.items():
        lo, hi = ranges[i]
        if lo is None or hi <= lo:
            continue
        v = _value(row, i)
        if v is None:
            continue
        norm = (v - lo) / (hi - lo)
        total += norm if w > 0 else 1.0 - norm
        seen += 1
    if not seen:
        return 0.0
    return total / seen


def remember(rows):
    """The exceptional batches: best overall on the goal columns.

    At most 5% of the data rows are returned (16 of 320), ordered best first.
    The rows themselves are handed back unchanged, without the header.
    """
    header, data = _split(rows)
    if not data:
        return []

    keep = min(floor(len(data) * MAX_REMEMBER_FRACTION), len(data))
    if keep < 1:
        keep = 1  # "a handful" is never empty when batches exist

    weights = _goal_weights(header)
    if not weights:
        return [list(r) for r in data[:keep]]

    ranges = {}
    for i in weights:
        vals = _numbers(data, i)
        ranges[i] = (min(vals), max(vals)) if vals else (None, None)

    # Sort by desirability, keeping the original order as a stable tie-break.
    scored = sorted(
        ((-_desirability(row, weights, ranges), pos, row)
         for pos, row in enumerate(data)),
        key=lambda t: (t[0], t[1]),
    )
    return [row for _, _, row in scored[:keep]]


# -------------------------------------------------------------------- summary

def _median(vals):
    vals = sorted(vals)
    n = len(vals)
    if n == 0:
        return None
    mid = n // 2
    if n % 2:
        return vals[mid]
    return (vals[mid - 1] + vals[mid]) / 2.0


def summary(rows):
    """A quick picture of a normal batch: each column's typical value.

    The median is used rather than the mean so that a few odd batches do not
    drag the picture away from what the cellar usually produces.  Keys are the
    column names with their ``+``/``-`` goal markers stripped; a column with no
    usable numbers maps to ``None``.
    """
    header, data = _split(rows)
    out = {}
    for i, name in enumerate(header):
        out[_clean_name(name)] = _median(_numbers(data, i))
    return out


# ------------------------------------------------------------------- csv load

def read_csv(path):
    """Read a data file into the list-of-lists shape used above."""
    import csv

    with open(path, newline="") as handle:
        raw = [r for r in csv.reader(handle) if r and any(c.strip() for c in r)]
    if not raw:
        return []

    rows = [[c.strip() for c in raw[0]]]
    for line in raw[1:]:
        row = []
        for cell in line:
            cell = cell.strip()
            try:
                row.append(float(cell))
            except ValueError:
                row.append(cell)
        rows.append(row)
    return rows


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        table = read_csv(sys.argv[1])
        print("typical batch:")
        for col, val in summary(table).items():
            print("  %-16s %s" % (col, val))
        best = remember(table)
        print("\nexceptional batches (%d of %d):" % (len(best), len(table) - 1))
        for row in best:
            print("  %s" % (row,))
