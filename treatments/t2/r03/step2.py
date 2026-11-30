"""Step 2 helpers for the winemaker's AI assistant.

Two more questions are answered here:

  * ``guess(train, row)`` -> the score the panel is likely to give one new
                            batch, worked out from its lab sheet alone.
  * ``kinds(train)``      -> a few kinds of batch the cellar produces, each
                            with the score to expect from that kind.

Both lean on :mod:`step1` for reading the header (which columns are goals,
which are plain lab readings), for pulling numbers safely out of a row, and
for the robust "typical value" median.

Rows arrive in the same shape as in step 1: a list of lists whose first
element is the header row of strings, every later row holding numbers.
Column names ending in ``+`` are goals to maximize, ``-`` goals to minimize.
``Quality+`` is what the panel decides, so it is the thing being predicted;
everything else on the sheet (including ``Alcohol-``, which the lab measures)
is usable as evidence.

Plain Python 3, standard library only.
"""

from heapq import nsmallest
from math import sqrt

import step1

# How many similar past batches vote on a new one.  Small enough to stay
# local, large enough that one odd neighbour cannot swing the answer.
K_NEIGHBOURS = 8

# "A few kinds": never more than this many groups, and never groups so small
# that their expected score is just noise.
MAX_KINDS = 6
MIN_KIND_SIZE = 8

_EPS = 1e-12


# ---------------------------------------------------------------- header info

def _target_column(header):
    """Index of the column the panel decides (``Quality+``)."""
    if not header:
        return None
    fallback = None
    for i, name in enumerate(header):
        name = str(name).strip()
        if name.endswith("+"):
            if step1._clean_name(name).lower().startswith("quality"):
                return i
            if fallback is None:
                fallback = i
    if fallback is not None:
        return fallback
    return len(header) - 1


# ------------------------------------------------------------------- the model

class _Model(object):
    """Everything derived from the train rows, computed once and reused.

    ``guess`` is called 320 times with the same train rows, so the per-column
    min/max and the normalized train vectors are built on the first call and
    kept for the rest.
    """

    def __init__(self, train):
        header, data = step1._split(train)
        self.header = header
        self.target = _target_column(header)

        # Features: every column except the one being predicted, but only
        # those with some spread -- a constant column says nothing.
        self.features = []
        self.ranges = []
        for i in range(len(header)):
            if i == self.target:
                continue
            vals = step1._numbers(data, i)
            if not vals:
                continue
            lo, hi = min(vals), max(vals)
            if hi <= lo:
                continue
            self.features.append(i)
            self.ranges.append((lo, hi))

        # Normalized train vectors paired with the score actually awarded.
        self.vectors = []
        self.scores = []
        for row in data:
            y = step1._value(row, self.target) if self.target is not None else None
            if y is None:
                continue
            self.vectors.append(self.vector(row))
            self.scores.append(y)

        self.baseline = step1._median(self.scores)
        if self.baseline is None:
            self.baseline = 0.0

    def vector(self, row):
        """One batch as a list of 0..1 readings (``None`` where unreadable)."""
        out = []
        for i, (lo, hi) in zip(self.features, self.ranges):
            v = step1._value(row, i)
            out.append(None if v is None else (v - lo) / (hi - lo))
        return out

    def dense(self, vec):
        """Same vector with gaps filled by the mid-range, for clustering."""
        return [0.5 if v is None else v for v in vec]


_CACHE = {}


def _model(train):
    """The model for these train rows, built once per table."""
    key = (id(train), len(train))
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is train:
        return hit[1]
    model = _Model(train)
    _CACHE[key] = (train, model)
    return model


# ------------------------------------------------------------------- distance

def _distance(a, b):
    """Euclidean distance over the readings both batches actually have.

    Scaled back up by the number compared, so a batch with a missing reading
    is not flattered by having fewer terms in the sum.
    """
    total = 0.0
    seen = 0
    for x, y in zip(a, b):
        if x is None or y is None:
            continue
        d = x - y
        total += d * d
        seen += 1
    if not seen:
        return None
    return sqrt(total * len(a) / seen)


# ----------------------------------------------------------------- prediction

def guess(train, row):
    """Predict the panel's ``Quality+`` score for one batch, as a float.

    The lab sheet is matched against past batches: the closest handful vote,
    each weighted by how close it is, so a near-identical past batch counts
    for much more than a vaguely similar one.  Readings are min-max
    normalized first, so no single wide-ranging column (total SO2, say) can
    drown out the rest.  With nothing to go on, the typical past score is
    returned.
    """
    model = _model(train)
    if not model.scores:
        return 0.0
    if not model.features:
        return float(model.baseline)

    target = model.vector(row)
    pairs = []
    for vec, score in zip(model.vectors, model.scores):
        d = _distance(target, vec)
        if d is not None:
            pairs.append((d, score))
    if not pairs:
        return float(model.baseline)

    k = min(K_NEIGHBOURS, len(pairs))
    near = nsmallest(k, pairs, key=lambda p: p[0])

    # An exact match settles it outright; otherwise weight by 1/distance^2.
    for d, score in near:
        if d <= _EPS:
            exact = [s for dd, s in near if dd <= _EPS]
            return float(sum(exact) / len(exact))

    total_w = 0.0
    total = 0.0
    for d, score in near:
        w = 1.0 / (d * d)
        total += w * score
        total_w += w
    if total_w <= 0.0:
        return float(model.baseline)
    return float(total / total_w)


# ----------------------------------------------------------------- clustering

def _sq(a, b):
    total = 0.0
    for x, y in zip(a, b):
        d = x - y
        total += d * d
    return total


def _seed_centres(points, k, rnd):
    """k-means++ starting centres (deterministic: fixed seed)."""
    centres = [list(points[rnd.randrange(len(points))])]
    while len(centres) < k:
        far = [min(_sq(p, c) for c in centres) for p in points]
        total = sum(far)
        if total <= _EPS:
            break
        mark = rnd.random() * total
        acc = 0.0
        pick = points[-1]
        for p, w in zip(points, far):
            acc += w
            if acc >= mark:
                pick = p
                break
        centres.append(list(pick))
    return centres


def _kmeans(points, k, iters=40, seed=1):
    """Plain Lloyd's algorithm; returns one cluster label per point."""
    import random

    rnd = random.Random(seed)
    centres = _seed_centres(points, k, rnd)
    labels = [0] * len(points)

    for _ in range(iters):
        moved = False
        for idx, p in enumerate(points):
            best, best_d = 0, None
            for c_idx, c in enumerate(centres):
                d = _sq(p, c)
                if best_d is None or d < best_d:
                    best, best_d = c_idx, d
            if labels[idx] != best:
                labels[idx] = best
                moved = True

        sums = [[0.0] * len(points[0]) for _ in centres]
        counts = [0] * len(centres)
        for p, lab in zip(points, labels):
            counts[lab] += 1
            row = sums[lab]
            for j, v in enumerate(p):
                row[j] += v
        for c_idx, n in enumerate(counts):
            if n:
                centres[c_idx] = [v / n for v in sums[c_idx]]
        if not moved:
            break

    return labels


def kinds(train):
    """Group the batches into a few kinds, each with its expected score.

    Returns a list of ``(group_rows, expected_quality)`` pairs, best kind
    first.  ``group_rows`` holds the train data rows themselves (no header,
    unchanged, as :func:`step1.remember` does) and ``expected_quality`` is the
    median ``Quality+`` of that group -- the score to expect from a batch of
    that kind.  Groups are found on the lab readings only, so a new batch can
    be placed in its kind before the panel ever sits.
    """
    model = _model(train)
    _, data = step1._split(train)
    if not data:
        return []
    if not model.features:
        return [([list(r) for r in data], float(model.baseline))]

    points = [model.dense(model.vector(row)) for row in data]

    # "A few": enough kinds to be informative, each big enough to trust.
    k = max(1, min(MAX_KINDS, len(points) // MIN_KIND_SIZE))
    if k == 1:
        return [([list(r) for r in data], float(model.baseline))]

    labels = _kmeans(points, k)

    groups = {}
    for row, lab in zip(data, labels):
        groups.setdefault(lab, []).append(row)

    out = []
    for lab in sorted(groups):
        members = groups[lab]
        scores = [step1._value(r, model.target) for r in members]
        scores = [s for s in scores if s is not None]
        expected = step1._median(scores)
        if expected is None:
            expected = model.baseline
        out.append(([list(r) for r in members], float(expected)))

    out.sort(key=lambda pair: (-pair[1], -len(pair[0])))
    return out


# ------------------------------------------------------------------ self-check

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        table = step1.read_csv(sys.argv[1])
        header, data = step1._split(table)

        # Alternate rows into train and test for a quick honest check.
        train = [header] + data[0::2]
        test = data[1::2]
        tgt = _target_column(header)

        errors = []
        flat = []
        base = _model(train).baseline
        for row in test:
            truth = step1._value(row, tgt)
            if truth is None:
                continue
            errors.append(abs(guess(train, row) - truth))
            flat.append(abs(base - truth))

        if errors:
            print("batches scored : %d" % len(errors))
            print("mean error     : %.3f" % (sum(errors) / len(errors)))
            print("always-typical : %.3f  (what we beat)"
                  % (sum(flat) / len(flat)))

        print("\nkinds of batch:")
        for group, expected in kinds(train):
            print("  %4d batches  expect %s = %.2f"
                  % (len(group), step1._clean_name(header[tgt]), expected))
