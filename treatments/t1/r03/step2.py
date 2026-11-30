"""Step 2: predict a batch's panel score, and sort the cellar into kinds.

Data layout (the same as step 1):

    rows[0]  -> header, a list of column-name strings
    rows[1:] -> one list of numbers per batch

A column name ending in ``+`` is a goal to maximise, one ending in ``-`` a
goal to minimise; every other column is a plain lab reading.

Two requests are answered:

* ``guess(train, row)`` -- the score the panel is likely to give one new
  batch, worked out from the past batches in ``train`` alone.
* ``kinds(train)``      -- the cellar split into a few kinds of batch, each
  with the score to expect from that kind.

What counts as a usable input
-----------------------------
The target is the panel's verdict, ``Quality+``.  Everything else on the
sheet is treated as an input, *including the other goal column*
(``Alcohol-``): alcohol is a lab reading taken before the panel ever sits, so
it is fair game for a pre-panel estimate, and it is one of the strongest
clues to quality there is.  Only the panel score itself is withheld.  If that
is not wanted -- e.g. a goal column that is itself a panel verdict --
set ``USE_OTHER_GOALS_AS_INPUTS = False`` below and only the plain lab
readings are used; nothing else needs to change.

Cost
----
``guess`` is called once per test batch with the same ``train`` list, so the
model is built once, cached against that list, and reused.  Building it means
a 5-fold cross-validation over a handful of nearest-neighbour and ridge
settings: a few million float operations for a 320-row cellar, well under a
second.  ``kinds`` precomputes one distance matrix and is O(n^2).
"""

import math
import random

MAXIMISE = "+"
MINIMISE = "-"

#: Preferred name of the panel score, matched before any other ``+`` column.
TARGET_NAME = "Quality"

#: Treat other goal columns (e.g. ``Alcohol-``) as inputs -- see module docs.
USE_OTHER_GOALS_AS_INPUTS = True

#: Neighbourhood sizes and ridge penalties offered to cross-validation.
K_CANDIDATES = (1, 3, 5, 7, 10, 15, 25)
LAMBDAS = (0.01, 0.1, 1.0, 10.0, 100.0)
FOLDS = 5

#: ``kinds`` tries this many groups and keeps the clearest split.
MIN_KINDS = 2
MAX_KINDS = 6
KMEANS_RESTARTS = 4
KMEANS_ITERS = 50
#: Above this many batches, skip the O(n^2) silhouette and take DEFAULT_KINDS.
SILHOUETTE_LIMIT = 1500
DEFAULT_KINDS = 4

SEED = 1234
_TINY = 1e-12


# ---------------------------------------------------------------- helpers


def _split(rows):
    """Return ``(header, data)`` with the header as plain strings."""
    if not rows:
        return [], []
    header = [str(name) for name in rows[0]]
    data = [row for row in rows[1:] if row is not None]
    return header, data


def _value(row, index):
    """Numeric value of ``row[index]``, or ``None`` if it is unusable."""
    if index >= len(row):
        return None
    try:
        value = float(row[index])
    except (TypeError, ValueError):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None  # NaN / infinity
    return value


def _median(values):
    """Median of a non-empty list of numbers."""
    ordered = sorted(values)
    n = len(ordered)
    middle = n // 2
    if n % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _mean(values):
    return sum(values) / float(len(values)) if values else 0.0


def _target_index(header):
    """Index of the panel score: ``Quality+`` if present, else any ``+``."""
    for i, name in enumerate(header):
        clean = name.strip()
        if clean.endswith(MAXIMISE) and clean[:-1].strip().lower() == TARGET_NAME.lower():
            return i
    for i, name in enumerate(header):
        if name.strip().endswith(MAXIMISE):
            return i
    return None


def _input_indices(header, target):
    """Columns usable as inputs, in header order (see module docs)."""
    plain, goals = [], []
    for i, name in enumerate(header):
        if i == target:
            continue
        clean = name.strip()
        if clean.endswith(MAXIMISE) or clean.endswith(MINIMISE):
            goals.append(i)
        else:
            plain.append(i)
    if USE_OTHER_GOALS_AS_INPUTS:
        return sorted(plain + goals)
    return plain


def _solve(matrix, rhs):
    """Solve ``matrix . x = rhs`` by Gaussian elimination; ``None`` if singular."""
    n = len(matrix)
    work = [list(matrix[i]) + [rhs[i]] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(work[r][col]))
        if abs(work[pivot][col]) < _TINY:
            return None
        work[col], work[pivot] = work[pivot], work[col]
        pivot_value = work[col][col]
        for r in range(col + 1, n):
            factor = work[r][col] / pivot_value
            if factor:
                prow = work[col]
                row = work[r]
                for c in range(col, n + 1):
                    row[c] -= factor * prow[c]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        total = work[r][n] - sum(work[r][c] * x[c] for c in range(r + 1, n))
        x[r] = total / work[r][r]
    return x


# ---------------------------------------------------------------- the model


class _Model(object):
    """Everything learned from one ``train`` list, built once and cached.

    Two very different learners are tried, because which one wins depends on
    the cellar: distance-weighted nearest neighbours (good when similar lab
    sheets really do score alike) and ridge regression (good when the score
    drifts smoothly with the readings).  Their average is tried too, since
    averaging two honest guesses usually beats both.  Five-fold
    cross-validation on the training batches alone picks the winner, so the
    choice costs no test data.
    """

    def __init__(self, train):
        self.train = train  # keeps the list alive, so id() stays meaningful
        header, data = _split(train)
        self.header = header
        self.target = _target_index(header)
        self.columns = _input_indices(header, self.target) if self.target is not None else []
        self.fallback = 0.0
        self.ready = False

        if self.target is None:
            return

        # Rows with a readable panel score are the only ones we can learn from.
        raw, y = [], []
        for row in data:
            score = _value(row, self.target)
            if score is None:
                continue
            raw.append([_value(row, i) for i in self.columns])
            y.append(score)
        if not y:
            return

        self.fallback = _median(y)
        self.low, self.high = min(y), max(y)
        self.y = y

        # Missing readings become the column median; then z-score each column
        # so no single wide-ranging reading dominates the distance.
        self.centres, self.scales = [], []
        for k in range(len(self.columns)):
            seen = [r[k] for r in raw if r[k] is not None]
            self.centres.append(_median(seen) if seen else 0.0)
        for k in range(len(self.columns)):
            column = [r[k] if r[k] is not None else self.centres[k] for r in raw]
            mean = _mean(column)
            var = _mean([(v - mean) ** 2 for v in column])
            self.scales.append(math.sqrt(var) if var > _TINY else 1.0)
            self.centres[k] = mean if column else self.centres[k]

        # Impute with the median but standardise about the mean: recompute the
        # medians for imputation separately from the scaling centres.
        self.fills = []
        for k in range(len(self.columns)):
            seen = [r[k] for r in raw if r[k] is not None]
            self.fills.append(_median(seen) if seen else self.centres[k])

        self.X = [self._encode_raw(r) for r in raw]
        if not self.X or not self.X[0]:
            return  # no usable inputs: fall back to the typical score

        self.choice = self._choose()
        self.weights, self.intercept = (None, self.fallback)
        if self.choice[0] in ("ridge", "blend"):
            self.weights, self.intercept = self._ridge(self.X, y, self.choice[2])
        self.points = list(zip(self.X, y))
        self.ready = True

    # ------------------------------------------------------------ encoding

    def _encode_raw(self, raw_row):
        out = []
        for k, value in enumerate(raw_row):
            if value is None:
                value = self.fills[k]
            out.append((value - self.centres[k]) / self.scales[k])
        return out

    def encode(self, row):
        """Turn a batch (a list of numbers) into a standardised input vector."""
        return self._encode_raw([_value(row, i) for i in self.columns])

    # ------------------------------------------------------------ learners

    def _ridge(self, X, y, lam):
        """Least squares with an L2 penalty; returns ``(weights, intercept)``.

        The inputs are already centred and scaled, so the intercept is just
        the mean score and the penalty treats every column alike.
        """
        d = len(X[0])
        mean_y = _mean(y)
        gram = [[0.0] * d for _ in range(d)]
        rhs = [0.0] * d
        for xi, yi in zip(X, y):
            dy = yi - mean_y
            for a in range(d):
                xa = xi[a]
                if xa:
                    rhs[a] += xa * dy
                    row = gram[a]
                    for b in range(a, d):
                        row[b] += xa * xi[b]
        for a in range(d):
            for b in range(a + 1, d):
                gram[b][a] = gram[a][b]
            gram[a][a] += lam
        weights = _solve(gram, rhs)
        if weights is None:
            weights = [0.0] * d
        return weights, mean_y

    def _ridge_predict(self, weights, intercept, vector):
        return intercept + sum(w * v for w, v in zip(weights, vector))

    def _neighbour_predictions(self, points, query):
        """Distance-weighted neighbour averages, one per candidate ``k``."""
        distances = []
        for vector, score in points:
            total = 0.0
            for a, b in zip(vector, query):
                diff = a - b
                total += diff * diff
            distances.append((total, score))
        distances.sort(key=lambda pair: pair[0])
        out = {}
        weight_sum = 0.0
        value_sum = 0.0
        taken = 0
        limit = len(distances)
        for k in K_CANDIDATES:
            k = min(k, limit)
            while taken < k:
                d2, score = distances[taken]
                weight = 1.0 / (math.sqrt(d2) + 1e-6)
                weight_sum += weight
                value_sum += weight * score
                taken += 1
            out[k if k == taken else taken] = value_sum / weight_sum if weight_sum else self.fallback
            out_key = k
            out[out_key] = value_sum / weight_sum if weight_sum else self.fallback
        return out

    # --------------------------------------------------------- model choice

    def _choose(self):
        """Five-fold cross-validation over the candidate settings.

        Returns ``("knn", k, lam)``, ``("ridge", k, lam)`` or
        ``("blend", k, lam)`` -- the setting with the lowest mean absolute
        error on held-out training batches.
        """
        n = len(self.X)
        if n < 2 * FOLDS:
            # Too few batches to cross-validate honestly: a mildly penalised
            # ridge is the safe default.
            return ("ridge", K_CANDIDATES[0], 1.0)

        folds = [i % FOLDS for i in range(n)]
        knn_pred = dict((k, [None] * n) for k in K_CANDIDATES)
        ridge_pred = dict((lam, [None] * n) for lam in LAMBDAS)

        for fold in range(FOLDS):
            inside = [i for i in range(n) if folds[i] != fold]
            outside = [i for i in range(n) if folds[i] == fold]
            if not inside or not outside:
                continue
            points = [(self.X[i], self.y[i]) for i in inside]
            fits = {}
            for lam in LAMBDAS:
                fits[lam] = self._ridge(
                    [self.X[i] for i in inside], [self.y[i] for i in inside], lam
                )
            for i in outside:
                query = self.X[i]
                near = self._neighbour_predictions(points, query)
                for k in K_CANDIDATES:
                    knn_pred[k][i] = near.get(min(k, len(points)), self.fallback)
                for lam in LAMBDAS:
                    weights, intercept = fits[lam]
                    ridge_pred[lam][i] = self._ridge_predict(weights, intercept, query)

        def error(predictions):
            total, count = 0.0, 0
            for i, p in enumerate(predictions):
                if p is not None:
                    total += abs(p - self.y[i])
                    count += 1
            return total / count if count else float("inf")

        best_k = min(K_CANDIDATES, key=lambda k: error(knn_pred[k]))
        best_lam = min(LAMBDAS, key=lambda lam: error(ridge_pred[lam]))
        knn_error = error(knn_pred[best_k])
        ridge_error = error(ridge_pred[best_lam])

        blend = []
        for i in range(n):
            a, b = knn_pred[best_k][i], ridge_pred[best_lam][i]
            blend.append(None if a is None or b is None else (a + b) / 2.0)
        blend_error = error(blend)

        scored = [
            (blend_error, "blend"),
            (ridge_error, "ridge"),
            (knn_error, "knn"),
        ]
        scored.sort(key=lambda pair: pair[0])
        return (scored[0][1], best_k, best_lam)

    # ------------------------------------------------------------ predicting

    def predict(self, row):
        """Predicted panel score for one batch, clipped to the seen range."""
        if not self.ready:
            return float(self.fallback)
        query = self.encode(row)
        name, k, _lam = self.choice
        if name == "knn":
            near = self._neighbour_predictions(self.points, query)
            value = near.get(min(k, len(self.points)), self.fallback)
        elif name == "ridge":
            value = self._ridge_predict(self.weights, self.intercept, query)
        else:
            near = self._neighbour_predictions(self.points, query)
            value = (
                near.get(min(k, len(self.points)), self.fallback)
                + self._ridge_predict(self.weights, self.intercept, query)
            ) / 2.0
        # The panel cannot score outside the range it has ever used.
        if value < self.low:
            value = self.low
        elif value > self.high:
            value = self.high
        return float(value)


# ------------------------------------------------------- one-slot cache

_CACHED = None


def _model(train):
    """Build (or reuse) the model for ``train``.

    ``guess`` is called 320 times with the very same list, so the model is
    cached against that list's identity; holding a reference to it keeps the
    identity from being recycled.
    """
    global _CACHED
    if _CACHED is not None and _CACHED.train is train and len(_CACHED.train) == len(train):
        return _CACHED
    _CACHED = _Model(train)
    return _CACHED


# ---------------------------------------------------------------- answers


def guess(train, row):
    """Estimate ``Quality+`` for one new batch from its lab sheet alone.

    Only ``train`` is consulted -- never the batch's own score, which is what
    the panel has yet to decide.
    """
    if row is None:
        return 0.0
    return _model(train).predict(row)


# ------------------------------------------------------------- clustering


def _distance2(a, b):
    total = 0.0
    for x, y in zip(a, b):
        diff = x - y
        total += diff * diff
    return total


def _kmeans(vectors, k, rng):
    """k-means with k-means++ seeding; returns ``(labels, inertia)``."""
    n = len(vectors)
    centres = [list(vectors[rng.randrange(n)])]
    while len(centres) < k:
        gaps = [min(_distance2(v, c) for c in centres) for v in vectors]
        total = sum(gaps)
        if total <= _TINY:
            centres.append(list(vectors[rng.randrange(n)]))
            continue
        cut = rng.random() * total
        running = 0.0
        for i, gap in enumerate(gaps):
            running += gap
            if running >= cut:
                centres.append(list(vectors[i]))
                break
        else:
            centres.append(list(vectors[-1]))

    labels = [0] * n
    for _ in range(KMEANS_ITERS):
        moved = False
        for i, vector in enumerate(vectors):
            best, best_d = 0, None
            for c, centre in enumerate(centres):
                d = _distance2(vector, centre)
                if best_d is None or d < best_d:
                    best, best_d = c, d
            if labels[i] != best:
                labels[i] = best
                moved = True

        # An empty kind is no kind at all: give it the most isolated batch.
        for c in range(k):
            if c not in labels:
                far_i, far_d = 0, -1.0
                for i, vector in enumerate(vectors):
                    d = _distance2(vector, centres[labels[i]])
                    if d > far_d and labels.count(labels[i]) > 1:
                        far_i, far_d = i, d
                labels[far_i] = c
                moved = True

        new_centres = []
        for c in range(k):
            members = [vectors[i] for i in range(n) if labels[i] == c]
            if members:
                new_centres.append(
                    [sum(m[d] for m in members) / float(len(members)) for d in range(len(members[0]))]
                )
            else:
                new_centres.append(centres[c])
        centres = new_centres
        if not moved:
            break

    inertia = sum(_distance2(vectors[i], centres[labels[i]]) for i in range(n))
    return labels, inertia


def _silhouette(labels, k, dist):
    """Mean silhouette: how much tighter a kind is than its nearest rival."""
    n = len(labels)
    members = [[] for _ in range(k)]
    for i, label in enumerate(labels):
        members[label].append(i)
    total = 0.0
    for i in range(n):
        own = members[labels[i]]
        if len(own) < 2:
            continue  # a kind of one tells us nothing
        inside = sum(dist[i][j] for j in own if j != i) / float(len(own) - 1)
        outside = None
        for c in range(k):
            if c == labels[i] or not members[c]:
                continue
            mean = sum(dist[i][j] for j in members[c]) / float(len(members[c]))
            if outside is None or mean < outside:
                outside = mean
        if outside is None:
            continue
        spread = max(inside, outside)
        if spread > _TINY:
            total += (outside - inside) / spread
    return total / n if n else -1.0


def kinds(train):
    """Split the cellar into a few kinds of batch, best-scoring kind first.

    Returns ``[(group_rows, expected_quality), ...]`` where ``group_rows`` is
    the batches of that kind -- data rows only, no header, matching step 1's
    ``remember`` -- and ``expected_quality`` is the median ``Quality+`` of the
    kind.  The median again, so one freak batch cannot make a whole kind look
    better or worse than it is.

    Grouping is on the standardised lab readings, so kinds are "batches whose
    sheets look alike"; k-means is run for 2..6 kinds and the split with the
    clearest separation (highest mean silhouette) wins, which is what "a few
    kinds" should mean rather than a number picked in advance.
    """
    model = _model(train)
    header, data = _split(train)
    if not data:
        return []

    target = model.target
    if target is None or not model.columns:
        # Nothing to group on, or no score to report: one kind, the whole cellar.
        scores = [s for s in (_value(r, target) for r in data) if s is not None] if target is not None else []
        return [([list(row) for row in data], _median(scores) if scores else 0.0)]

    usable = [row for row in data if _value(row, target) is not None]
    if not usable:
        return [([list(row) for row in data], 0.0)]

    vectors = [model.encode(row) for row in usable]
    n = len(vectors)
    top = min(MAX_KINDS, n)
    if top < MIN_KINDS:
        return [([list(row) for row in usable], _median([_value(r, target) for r in usable]))]

    rng = random.Random(SEED)
    runs = {}
    for k in range(MIN_KINDS, top + 1):
        best = None
        for _ in range(KMEANS_RESTARTS):
            labels, inertia = _kmeans(vectors, k, rng)
            if best is None or inertia < best[1]:
                best = (labels, inertia)
        runs[k] = best[0]

    if n <= SILHOUETTE_LIMIT:
        dist = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1, n):
                d = math.sqrt(_distance2(vectors[i], vectors[j]))
                dist[i][j] = d
                dist[j][i] = d
        chosen = max(runs, key=lambda k: _silhouette(runs[k], k, dist))
    else:
        chosen = min(max(DEFAULT_KINDS, MIN_KINDS), top)

    labels = runs[chosen]
    groups = [[] for _ in range(chosen)]
    for row, label in zip(usable, labels):
        groups[label].append(list(row))

    out = []
    for group in groups:
        if not group:
            continue
        scores = [s for s in (_value(r, target) for r in group) if s is not None]
        out.append((group, float(_median(scores)) if scores else float(model.fallback)))
    out.sort(key=lambda pair: -pair[1])  # the kinds worth making, first
    return out
