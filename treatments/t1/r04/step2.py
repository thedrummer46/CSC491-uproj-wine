"""Step 2: prediction and grouping helpers for the winemaker's assistant.

Two requests are answered here:

    guess(train, row) -> float
        "Before the panel sits, estimate what score this new batch will get
        from its lab sheet alone."  The goal column (Quality+) is predicted
        from the lab readings only.

    kinds(train) -> [(group_rows, expected_quality)]
        "Group our batches into a few kinds, and tell me what score to
        expect from each kind."

The method is deliberately plain: lab readings are standardised so that no
single column dominates on account of its units, then a batch is predicted
from the handful of past batches whose sheets look most like it, weighted by
closeness.  Nearest-neighbour regression is used because the relationship
between the lab sheet and the panel's score is neither linear nor monotone,
and because it costs nothing to train -- which matters, since the groups in
``kinds`` are built from the same prepared training set.

Everything is prepared once per training set and cached, so the 320 calls to
``guess`` for one split share a single pass over the data.
"""

import math
import random

import step1

# Neighbourhood size for guess().  Small enough to follow real structure in
# the cellar, large enough that one odd batch cannot carry a prediction.
NEIGHBOURS = 12

# Number of kinds to split the cellar into, and how hard k-means works.
N_KINDS = 5
KMEANS_RESTARTS = 5
KMEANS_ITERS = 40
KMEANS_SEED = 20261129

# Guard against division by a vanishing distance.
EPS = 1e-12


def _goal_index(header):
    """Index of the column the panel scores: prefer a maximize goal."""
    for i, name in enumerate(header):
        if name.endswith("+"):
            return i, 1.0
    for i, name in enumerate(header):
        if name.endswith("-"):
            return i, -1.0
    return None, 0.0


def _feature_indices(header, goal_index):
    """Lab-reading columns: everything that is not a declared goal."""
    keep = []
    for i, name in enumerate(header):
        if i == goal_index:
            continue
        if name.endswith("+") or name.endswith("-"):
            continue
        keep.append(i)
    if keep:
        return keep
    # Degenerate sheet: every column is a goal.  Fall back to the other
    # goals rather than predicting from nothing.
    return [i for i in range(len(header)) if i != goal_index]


def _to_float(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _stdev(values, mean):
    n = len(values)
    if n < 2:
        return 0.0
    total = 0.0
    for v in values:
        d = v - mean
        total += d * d
    return math.sqrt(total / (n - 1))


class _Model(object):
    """Prepared training set: standardised feature vectors plus their scores."""

    def __init__(self, rows):
        self.ok = False
        self.header = step1._header(rows) if rows else []
        self.goal_index, self.direction = _goal_index(self.header)
        self.features = []
        self.targets = []
        self.raw = []
        self.centre = []
        self.spread = []
        self.fallback = 0.0

        if not rows or len(rows) < 2 or self.goal_index is None:
            return

        self.cols = _feature_indices(self.header, self.goal_index)
        data = step1._data(rows)

        # Keep only rows with a usable panel score and a complete sheet; the
        # training set is what every answer rests on, so patchy rows are not
        # worth repairing with invented numbers.
        clean = []
        scores = []
        for row in data:
            target = _to_float(row[self.goal_index]) if len(row) > self.goal_index else None
            if target is None:
                continue
            vector = []
            good = True
            for i in self.cols:
                v = _to_float(row[i]) if len(row) > i else None
                if v is None:
                    good = False
                    break
                vector.append(v)
            if not good:
                continue
            clean.append(vector)
            scores.append(target)
            self.raw.append(list(row))

        if not clean:
            return

        self.targets = scores
        self.fallback = _mean(scores)

        # Standardise each reading: without this, a column measured in
        # hundreds (total SO2) would drown out one measured in tenths.
        width = len(self.cols)
        for j in range(width):
            column = [vector[j] for vector in clean]
            m = _mean(column)
            s = _stdev(column, m)
            self.centre.append(m)
            self.spread.append(s if s > EPS else 1.0)

        for vector in clean:
            self.features.append(
                [(vector[j] - self.centre[j]) / self.spread[j] for j in range(width)]
            )

        self.ok = True

    def encode(self, row):
        """Standardise one incoming lab sheet; None if it cannot be read."""
        vector = []
        for pos, i in enumerate(self.cols):
            v = _to_float(row[i]) if len(row) > i else None
            if v is None:
                # A missing reading sits at the cellar's typical value, which
                # keeps it from pulling the batch toward any extreme.
                vector.append(0.0)
            else:
                vector.append((v - self.centre[pos]) / self.spread[pos])
        return vector

    def predict(self, vector):
        """Distance-weighted average over the closest past batches."""
        n = len(self.features)
        k = NEIGHBOURS if NEIGHBOURS < n else n

        distances = []
        for idx in range(n):
            point = self.features[idx]
            total = 0.0
            for j, x in enumerate(vector):
                d = x - point[j]
                total += d * d
            distances.append((total, idx))

        distances.sort(key=lambda pair: pair[0])
        near = distances[:k]

        # An exact match on the sheet answers the question on its own.
        if near[0][0] <= EPS:
            exact = [self.targets[idx] for dist, idx in near if dist <= EPS]
            return _mean(exact)

        weight_total = 0.0
        value_total = 0.0
        for dist, idx in near:
            w = 1.0 / (math.sqrt(dist) + EPS)
            weight_total += w
            value_total += w * self.targets[idx]
        if weight_total <= 0.0:
            return self.fallback
        return value_total / weight_total


_CACHE = {}
_CACHE_LIMIT = 4


def _model_for(train):
    """Build the prepared model once per training set and reuse it.

    guess() is called 320 times with the same train rows, so the standardising
    pass is done once rather than per call.
    """
    key = id(train)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] is train and cached[1] == len(train):
        return cached[2]

    model = _Model(train)
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = (train, len(train), model)
    return model


def guess(train, row):
    """Predicted Quality+ for one batch, from its lab sheet alone."""
    model = _model_for(train)
    if not model.ok:
        if model.targets:
            return float(model.fallback)
        # Nothing to learn from: report the batch's own score if it carries
        # one, otherwise 0.0.
        if row and model.goal_index is not None:
            own = _to_float(row[model.goal_index]) if len(row) > model.goal_index else None
            if own is not None:
                return float(own)
        return 0.0
    return float(model.predict(model.encode(row)))


def _squared(a, b):
    total = 0.0
    for j, x in enumerate(a):
        d = x - b[j]
        total += d * d
    return total


def _kmeans_pass(points, k, rng):
    """One k-means run; returns (labels, inertia)."""
    n = len(points)

    # k-means++ seeding: spread the starting centres out so a restart does
    # not waste itself on two centres landing in the same corner.
    centres = [list(points[rng.randrange(n)])]
    while len(centres) < k:
        best = [_squared(p, centres[0]) for p in points]
        for c in centres[1:]:
            for i, p in enumerate(points):
                d = _squared(p, c)
                if d < best[i]:
                    best[i] = d
        total = sum(best)
        if total <= EPS:
            centres.append(list(points[rng.randrange(n)]))
            continue
        target = rng.random() * total
        running = 0.0
        pick = n - 1
        for i, d in enumerate(best):
            running += d
            if running >= target:
                pick = i
                break
        centres.append(list(points[pick]))

    width = len(points[0])
    labels = [0] * n
    inertia = 0.0

    for _ in range(KMEANS_ITERS):
        moved = False
        inertia = 0.0
        for i, p in enumerate(points):
            best_c = 0
            best_d = _squared(p, centres[0])
            for c in range(1, k):
                d = _squared(p, centres[c])
                if d < best_d:
                    best_d = d
                    best_c = c
            inertia += best_d
            if labels[i] != best_c:
                labels[i] = best_c
                moved = True

        sums = [[0.0] * width for _ in range(k)]
        counts = [0] * k
        for i, p in enumerate(points):
            c = labels[i]
            counts[c] += 1
            target = sums[c]
            for j in range(width):
                target[j] += p[j]
        for c in range(k):
            if counts[c]:
                centres[c] = [value / counts[c] for value in sums[c]]
            else:
                # Empty cluster: restart it on a random batch rather than
                # leaving a dead centre that groups nothing.
                centres[c] = list(points[rng.randrange(n)])
                moved = True

        if not moved:
            break

    return labels, inertia


def kinds(train):
    """Group the cellar into a few kinds of batch with an expected score.

    Returns [(group_rows, expected_quality)] ordered best-expected first.
    Each group_rows is the list of original training rows in that kind, and
    expected_quality is the mean panel score of those batches -- the score to
    expect from the next batch of that kind.
    """
    model = _model_for(train)
    if not model.ok:
        return []

    points = model.features
    n = len(points)
    if n == 1:
        return [([list(model.raw[0])], float(model.targets[0]))]

    k = N_KINDS if N_KINDS < n else n
    rng = random.Random(KMEANS_SEED)

    best_labels = None
    best_inertia = None
    for _ in range(KMEANS_RESTARTS):
        labels, inertia = _kmeans_pass(points, k, rng)
        if best_inertia is None or inertia < best_inertia:
            best_inertia = inertia
            best_labels = labels

    buckets = {}
    for i, label in enumerate(best_labels):
        buckets.setdefault(label, []).append(i)

    groups = []
    for label in sorted(buckets):
        members = buckets[label]
        rows = [list(model.raw[i]) for i in members]
        expected = _mean([model.targets[i] for i in members])
        groups.append((rows, float(expected)))

    # Best kinds first, so the winemaker reads the groups worth chasing at
    # the top.  A minimize goal is ranked the other way round.
    groups.sort(key=lambda pair: pair[1], reverse=model.direction >= 0)
    return groups
