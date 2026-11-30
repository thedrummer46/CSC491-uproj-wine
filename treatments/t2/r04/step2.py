"""step2.py -- predicting the panel's score from the lab sheet.

Two requests from the winemaker, two public functions:

  guess(train, row)  "Before the panel sits, estimate what score this new
                      batch will get from its lab sheet alone."
  kinds(train)       "Group our batches into a few kinds, and tell me what
                      score to expect from each kind."

Both lean on step1 for the data model (which columns are goals, which way
each goal points, what a typical batch looks like).

Why nearest-neighbours rather than a fitted curve
-------------------------------------------------
The lab readings are few hundred rows wide at most and the relationship
between, say, volatile acidity and the panel's score is neither monotonic nor
linear -- it is "fine until it isn't".  A local average sidesteps that: find
the handful of past batches whose lab sheet looks most like this one and
average what the panel gave them.  No fitting, no assumptions about shape,
and it degrades gracefully when a new batch lands somewhere we have little
history.

The one thing a distance-based method cannot survive is raw units.  Total SO2
runs in the hundreds, density sits at 0.99; untreated, SO2 would decide every
neighbour by itself.  So every reading is divided by its own spread before
distances are taken, which is the only real preparation step here.

Cost
----
Scaling and the group centres are computed once per train set and cached
(keyed by the identity of the train list), so the 320 guesses of a split share
one preparation pass.  Each guess is then a single sweep over the train rows:
a few hundred rows times a dozen columns, well under a millisecond.
"""

from statistics import median, mean

import step1

# Neighbours averaged per guess.  Small enough to stay local, large enough
# that one oddly-labelled barrel cannot carry a prediction on its own.
NEIGHBOURS = 7

# "a few kinds" -- the winemaker wants names for them, not a spreadsheet.
MAX_KINDS = 5

# Rounds of centre-shuffling before we accept the grouping.  Convergence on
# this data is quick; this is an upper bound, not a target.
KINDS_ROUNDS = 12


def quality_column(header):
    """Index of the column the panel scores: the maximized goal.

    The header marks goals with + and -, so the panel's score is the + one
    ("Quality+").  Falling back to the last column keeps this usable on a
    header that forgot its mark.
    """
    for i, direction in step1.goal_columns(header):
        if direction > 0:
            return i
    return len(header) - 1


def reading_columns(header):
    """Indices of the lab readings: everything that is not a goal.

    The goals are what the panel tells us afterwards (and Alcohol-, which the
    winemaker is also steering), so none of them may feed a prediction made
    "from its lab sheet alone".
    """
    goals = set(i for i, _d in step1.goal_columns(header))
    return [i for i in range(len(header)) if i not in goals]


def _spread(column):
    """A robust stand-in for the standard deviation of one reading.

    Median absolute deviation, rescaled so a normal-ish column lands near its
    own sigma.  Chlorides and residual sugar both carry a long right tail
    (step1 chose the median for the same reason); a plain standard deviation
    would let those tails inflate the divisor and squash the column flat.
    Zero spread -- a constant reading -- becomes 1.0 so it simply contributes
    nothing instead of dividing by zero.
    """
    mid = median(column)
    deviation = median([abs(x - mid) for x in column])
    if deviation > 0:
        return deviation * 1.4826
    # Constant under MAD but not actually constant: fall back to the range.
    span = max(column) - min(column)
    return span if span > 0 else 1.0


class _Prepared:
    """Everything derived from one train set, computed once.

    Holds the scaled lab-sheet vectors, the matching panel scores, and the
    group centres, so that 320 guesses and one kinds() call over the same
    train rows pay for the preparation a single time.
    """

    def __init__(self, train):
        self.header = [str(name).strip() for name in train[0]]
        self.data = [list(row) for row in train[1:]]
        self.y_index = quality_column(train[0])
        self.x_indices = reading_columns(train[0])

        self.scores = [float(row[self.y_index]) for row in self.data]
        self.fallback = float(median(self.scores)) if self.scores else 0.0

        # One divisor per reading, from the train rows only.
        self.scales = []
        for i in self.x_indices:
            column = [float(row[i]) for row in self.data]
            self.scales.append(_spread(column) if column else 1.0)

        self.points = [self._vector(row) for row in self.data]
        self._groups = None

    def _vector(self, row):
        """One batch's lab sheet as a scaled vector, readings only."""
        out = []
        for slot, i in enumerate(self.x_indices):
            value = row[i] if i < len(row) and row[i] is not None else None
            if value is None:
                # An unrecorded reading sits at the train median, i.e. it
                # neither attracts nor repels any neighbour.
                out.append(0.0)
            else:
                out.append(float(value) / self.scales[slot])
        return out

    def groups(self):
        """Lazily build the groupings, so guess() never pays for them."""
        if self._groups is None:
            self._groups = _build_groups(self)
        return self._groups


# Cache keyed by the identity of the train list.  The harness hands the same
# list object to all 320 guesses of a split, so this is a hit every time
# after the first; the value is kept alive by the key's own reference.
_cache = {}


def _prepare(train):
    key = id(train)
    entry = _cache.get(key)
    if entry is not None and entry[0] is train:
        return entry[1]
    prepared = _Prepared(train)
    _cache[key] = (train, prepared)
    return prepared


def _squared_distance(a, b):
    total = 0.0
    for x, y in zip(a, b):
        d = x - y
        total += d * d
    return total


def guess(train, row):
    """Predicted Quality+ for one batch, from its lab readings alone.

    Finds the NEIGHBOURS most similar past batches and returns their average
    score, weighted so closer matches count for more.  With no train rows to
    learn from there is nothing honest to say, so 0.0; with a train set but an
    unusable row, the median past score is the safest single number.
    """
    if not train or len(train) < 2:
        return 0.0

    prepared = _prepare(train)
    if not prepared.points:
        return 0.0

    target = prepared._vector(list(row))

    # One sweep, keeping only the k best seen so far.  Cheaper than sorting
    # the whole train set for every one of the 320 test batches.
    best = []  # (distance, score), kept sorted, length <= NEIGHBOURS
    worst = float("inf")
    k = min(NEIGHBOURS, len(prepared.points))
    for point, score in zip(prepared.points, prepared.scores):
        d = _squared_distance(target, point)
        if len(best) < k:
            best.append((d, score))
            best.sort()
            worst = best[-1][0]
        elif d < worst:
            best[-1] = (d, score)
            best.sort()
            worst = best[-1][0]

    if not best:
        return prepared.fallback

    # Inverse-distance weighting: a batch that matches the lab sheet almost
    # exactly should dominate one that merely matches roughly.  An exact
    # match (distance 0) is returned as-is rather than being blended away.
    total_weight = 0.0
    total = 0.0
    for d, score in best:
        if d <= 0.0:
            return float(score)
        weight = 1.0 / d
        total += weight * score
        total_weight += weight

    if total_weight == 0.0:
        return float(mean([score for _d, score in best]))
    return float(total / total_weight)


def _initial_centres(prepared, count):
    """Spread the starting centres out instead of picking at random.

    Start from the most typical batch, then repeatedly take the batch
    furthest from everything chosen so far.  Deterministic (the winemaker
    gets the same kinds from the same data twice) and it avoids two centres
    landing in the same corner of the cellar.
    """
    points = prepared.points
    middle = [mean(column) for column in zip(*points)]

    first = min(range(len(points)), key=lambda j: _squared_distance(points[j], middle))
    chosen = [first]
    nearest = [_squared_distance(p, points[first]) for p in points]

    while len(chosen) < count:
        far = max(range(len(points)), key=lambda j: nearest[j])
        if nearest[far] <= 0.0:
            break  # every remaining batch duplicates a chosen one
        chosen.append(far)
        for j, p in enumerate(points):
            d = _squared_distance(p, points[far])
            if d < nearest[j]:
                nearest[j] = d

    return [list(points[j]) for j in chosen]


def _assign(prepared, centres):
    """Put each batch with its closest centre."""
    buckets = [[] for _ in centres]
    for j, point in enumerate(prepared.points):
        best = 0
        best_d = _squared_distance(point, centres[0])
        for c in range(1, len(centres)):
            d = _squared_distance(point, centres[c])
            if d < best_d:
                best_d = d
                best = c
        buckets[best].append(j)
    return buckets


def _build_groups(prepared):
    """Group the train batches by how their lab sheets look.

    Plain k-means over the scaled readings: assign, recentre, repeat until
    nothing moves.  Grouping on readings only -- not on the score -- is the
    point: the winemaker wants kinds of wine they can recognize on the bench
    before the panel sits, and then be told what each kind tends to score.

    How many kinds: roughly the square root of the batch count, capped at
    MAX_KINDS, because "a few kinds" was the request.  A few hundred rows
    gives 4 or 5.
    """
    points = prepared.points
    if not points:
        return []

    count = max(1, min(MAX_KINDS, int(len(points) ** 0.5)))
    centres = _initial_centres(prepared, count)
    if not centres:
        return [list(range(len(points)))]

    buckets = _assign(prepared, centres)
    for _round in range(KINDS_ROUNDS):
        moved = False
        new_centres = []
        for c, members in enumerate(buckets):
            if members:
                new_centres.append([mean(column)
                                    for column in zip(*[points[j] for j in members])])
            else:
                # Keep an orphaned centre where it was; the next assignment
                # either claims batches for it or it stays empty and is
                # dropped below.
                new_centres.append(centres[c])
        for old, new in zip(centres, new_centres):
            if _squared_distance(old, new) > 1e-12:
                moved = True
        centres = new_centres
        if not moved:
            break
        buckets = _assign(prepared, centres)

    return [members for members in buckets if members]


def kinds(train):
    """The batch kinds, each with the score to expect from it.

    Returns [(group_rows, expected_quality)]: the batches of that kind as
    data rows (no header, matching step1.remember), and the median Quality+
    of that kind.  Median again, so one badly-received barrel does not drag
    down the number the winemaker plans against.

    Sorted best-expected-score first, so the kinds worth making more of are
    at the top of the list.
    """
    if not train or len(train) < 2:
        return []

    prepared = _prepare(train)
    out = []
    for members in prepared.groups():
        rows = [prepared.data[j] for j in members]
        scores = [prepared.scores[j] for j in members]
        expected = float(median(scores)) if scores else prepared.fallback
        out.append((rows, expected))

    out.sort(key=lambda pair: -pair[1])
    return out


def _split(rows, every=5):
    """Hold out every nth data row as test, keep the rest as train."""
    header = rows[0]
    data = rows[1:]
    train = [header] + [row for j, row in enumerate(data) if j % every]
    test = [row for j, row in enumerate(data) if j % every == 0]
    return train, test


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        rows = step1._load_csv(sys.argv[1])
        train, test = _split(rows)
        y_index = quality_column(rows[0])

        errors = []
        for row in test:
            errors.append(abs(guess(train, row) - float(row[y_index])))

        print("predicting %s from %d train batches, %d held out" %
              (str(rows[0][y_index]).strip(), len(train) - 1, len(test)))
        print("  mean error    %.3f" % mean(errors))
        print("  median error  %.3f" % median(errors))

        baseline = float(median([float(r[y_index]) for r in train[1:]]))
        flat = [abs(baseline - float(row[y_index])) for row in test]
        print("  always-guess-%.1f mean error %.3f" % (baseline, mean(flat)))

        print("\nkinds of batch:")
        names = [str(name).strip() for name in rows[0]]
        for n, (group, expected) in enumerate(kinds(train), 1):
            print("  kind %d: %3d batches, expect %s = %.2f"
                  % (n, len(group), names[y_index], expected))
            typical = step1.summary([rows[0]] + group)
            readings = [names[i] for i in reading_columns(rows[0])]
            print("    " + ", ".join("%s %.3g" % (name, typical[name])
                                     for name in readings[:5]))
    else:
        print("usage: python step2.py <data.csv>")
