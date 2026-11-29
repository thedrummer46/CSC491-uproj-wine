"""step2.py -- prediction and grouping for the winemaker's AI assistant.

Two requests are answered here.

    "Before the panel sits, estimate what score this new batch will get
     from its lab sheet alone."
        -> guess(train, row) -> float

    "Group our batches into a few kinds, and tell me what score to
     expect from each kind."
        -> kinds(train) -> [(group_rows, expected_quality), ...]

Data layout is exactly step1's: `rows` is a list of lists whose first element
is the header (strings) and whose remaining elements are numeric rows, with
"Name+" meaning maximize, "Name-" meaning minimize and a bare "Name" being a
lab reading.  Header parsing, goal/lab column lookup and CSV loading are all
imported from step1 rather than rewritten.

How `guess` works
-----------------
A blend of two cheap, well-behaved learners:

  * distance-weighted k-nearest-neighbours over standardized readings, with
    each reading weighted by how strongly it correlates with the score (so
    uninformative readings stop diluting the distance), and
  * ridge regression (least squares with a small penalty), which captures the
    broad linear trend that nearest-neighbours alone smooths away.

The neighbour count, the ridge penalty and the blend weight are chosen once by
5-fold cross-validation *inside the training rows only*; the test batch never
takes part.  All of that fitting is cached against the identity of the `train`
list, so the 320 calls on one split share a single fit: the first call does the
work (a couple of seconds on a few thousand rows) and the rest are a single
pass over the training rows each.  Nothing here is worse than O(n) per call
after the one-off fit, so a split finishes far inside the 90 second budget.

Only pre-panel numbers are used as inputs: every column except the predicted
`Quality+` itself.  `Alcohol-` is a goal we would like to keep low, but it is
still measured in the lab before anyone tastes anything, so it is fair game as
a predictor; `kinds` groups on the same footing.  If a caller hands `guess` a
row holding just the plain lab readings, that shorter shape is detected and a
lab-readings-only model is fitted instead.
"""

import heapq
import math
import random
from statistics import median

import step1

# --- hyper-parameter grids searched by cross-validation (all small on purpose:
# --- the point is a robust default, not a long hunt).
K_CANDIDATES = (1, 3, 5, 7, 10, 15, 20, 30)
RIDGE_PENALTIES = (0.03, 0.3, 3.0, 30.0)
BLEND_WEIGHTS = (0.0, 0.2, 0.35, 0.5, 0.65, 0.8, 1.0)  # weight on the kNN part
CV_FOLDS = 5
MIN_FEATURE_WEIGHT = 0.05  # a reading never counts for *nothing* in distances

# --- clustering settings for `kinds`
KIND_CANDIDATES = (2, 3, 4, 5, 6)   # "a few kinds"
KMEANS_RESTARTS = 4
KMEANS_ITERATIONS = 15
KMEANS_SEED = 20240501

_MODEL_CACHE = {}


# ------------------------------------------------------------- small math bits

def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _pearson(xs, ys):
    """Correlation of two equal-length sequences; 0.0 when either is flat."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx = _mean(xs)
    my = _mean(ys)
    sxy = sxx = syy = 0.0
    for x, y in zip(xs, ys):
        dx = x - mx
        dy = y - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy
    if sxx <= 0.0 or syy <= 0.0:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def _solve(matrix, vector):
    """Gaussian elimination with partial pivoting; None if singular.

    The systems here are (features + 1) square -- a dozen rows at most -- so a
    textbook solve is both exact enough and instant.
    """
    size = len(vector)
    aug = [list(matrix[r]) + [vector[r]] for r in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-12:
            return None
        aug[col], aug[pivot] = aug[pivot], aug[col]
        pivot_row = aug[col]
        inv = 1.0 / pivot_row[col]
        for r in range(col + 1, size):
            factor = aug[r][col] * inv
            if factor == 0.0:
                continue
            row = aug[r]
            for c in range(col, size + 1):
                row[c] -= factor * pivot_row[c]
    out = [0.0] * size
    for r in range(size - 1, -1, -1):
        total = aug[r][size] - sum(aug[r][c] * out[c] for c in range(r + 1, size))
        out[r] = total / aug[r][r]
    return out


# ------------------------------------------------------------- column plumbing

def _target_index(names):
    """Index of the score we predict: `Quality+` if present, else a maximize goal."""
    for index, name in enumerate(names):
        if name.endswith("+") and name[:-1].strip().lower() == "quality":
            return index
    goals = step1.goal_columns(names)
    for index, _name, weight in goals:
        if weight > 0:
            return index
    if goals:
        return goals[0][0]
    return len(names) - 1 if names else 0


def _feature_indices(names, mode):
    """Columns used as inputs: everything but the target, or just the lab readings."""
    target = _target_index(names)
    if mode == "lab":
        return [index for index, _name in step1.lab_columns(names) if index != target]
    return [index for index in range(len(names)) if index != target]


# ---------------------------------------------------------------- ridge fitting

def _gram(rows, indices, size):
    """X'X and X'y pieces for the given subset of training rows (with intercept)."""
    dim = size + 1
    a = [[0.0] * dim for _ in range(dim)]
    b = [0.0] * dim
    return a, b, dim, rows, indices, size


def _fit_ridge(xs, ys, subset, size, penalty):
    """Least squares with an L2 penalty on the slopes (intercept left free).

    Returns [intercept, slope_0, ...]; falls back to the plain mean of the
    scores if the system is degenerate (e.g. duplicated readings).
    """
    dim = size + 1
    a = [[0.0] * dim for _ in range(dim)]
    b = [0.0] * dim
    for i in subset:
        row = xs[i]
        y = ys[i]
        # design vector is [1, features...]
        b[0] += y
        a[0][0] += 1.0
        for c in range(size):
            vc = row[c]
            a[0][c + 1] += vc
            b[c + 1] += vc * y
        for c in range(size):
            vc = row[c]
            target_row = a[c + 1]
            for d in range(c, size):
                target_row[d + 1] += vc * row[d]
    for c in range(1, dim):
        a[c][0] = a[0][c]
        for d in range(1, c):
            a[c][d] = a[d][c]
        a[c][c] += penalty  # penalize slopes only
    coef = _solve(a, b)
    if coef is None:
        return [_mean([ys[i] for i in subset])] + [0.0] * size
    return coef


def _ridge_predict(coef, features):
    total = coef[0]
    for value, weight in zip(features, coef[1:]):
        total += value * weight
    return total


# ----------------------------------------------------------- nearest neighbours

def _neighbours(xs, ys, subset, point, weights, size, keep):
    """`keep` closest (squared distance, score) pairs from `subset`."""
    pairs = []
    append = pairs.append
    for i in subset:
        row = xs[i]
        dist = 0.0
        for c in range(size):
            diff = row[c] - point[c]
            dist += weights[c] * diff * diff
        append((dist, ys[i]))
    if len(pairs) <= keep:
        pairs.sort()
        return pairs
    return heapq.nsmallest(keep, pairs)


def _knn_value(neighbours, k, fallback):
    """Inverse-distance weighted mean of the k closest scores."""
    total = 0.0
    weight_sum = 0.0
    for dist, score in neighbours[:k]:
        weight = 1.0 / (math.sqrt(dist) + 1e-9)
        total += weight * score
        weight_sum += weight
    if weight_sum <= 0.0:
        return fallback
    return total / weight_sum


# ------------------------------------------------------------- model assembly

def _build_model(train, mode):
    """Standardize, weight the readings, then cross-validate the few settings."""
    names = step1.column_names(train)
    data = step1.data_rows(train)
    target = _target_index(names)
    indices = _feature_indices(names, mode)

    model = {
        "names": names,
        "ncols": len(names),
        "target": target,
        "indices": indices,
        "size": len(indices),
        "mode": mode,
    }

    if not data or not indices:
        # Nothing to learn from: answer with the typical score (or 0.0).
        fallback = median(row[target] for row in data) if data else 0.0
        model.update(fallback=fallback, usable=False)
        return model

    ys = [row[target] for row in data]
    raw = [[row[i] for i in indices] for row in data]
    size = len(indices)

    means = []
    scales = []
    for c in range(size):
        column = [row[c] for row in raw]
        mu = _mean(column)
        var = _mean([(v - mu) ** 2 for v in column])
        sd = math.sqrt(var)
        means.append(mu)
        scales.append(sd if sd > 1e-12 else 1.0)
    xs = [[(row[c] - means[c]) / scales[c] for c in range(size)] for row in raw]

    # Readings that track the score matter more when judging "nearby" batches.
    weights = [
        max(abs(_pearson([row[c] for row in xs], ys)), MIN_FEATURE_WEIGHT)
        for c in range(size)
    ]

    model.update(
        xs=xs,
        ys=ys,
        means=means,
        scales=scales,
        weights=weights,
        fallback=median(ys),
        low=min(ys),
        high=max(ys),
        usable=True,
    )

    n = len(xs)
    all_rows = list(range(n))
    if n < 2 * CV_FOLDS or n < 10:
        # Too small to validate anything; sensible defaults instead.
        model["k"] = min(5, n)
        model["penalty"] = 1.0
        model["blend"] = 1.0
        model["coef"] = _fit_ridge(xs, ys, all_rows, size, 1.0)
        return model

    folds = CV_FOLDS
    max_k = min(max(K_CANDIDATES), n - n // folds)
    ks = [k for k in K_CANDIDATES if k <= max_k] or [1]

    knn_out = {k: [0.0] * n for k in ks}
    ridge_out = {p: [0.0] * n for p in RIDGE_PENALTIES}

    for fold in range(folds):
        validate = [i for i in all_rows if i % folds == fold]
        learn = [i for i in all_rows if i % folds != fold]
        if not validate or not learn:
            continue
        fold_fallback = median([ys[i] for i in learn])
        keep = min(max(ks), len(learn))
        for j in validate:
            close = _neighbours(xs, ys, learn, xs[j], weights, size, keep)
            for k in ks:
                knn_out[k][j] = _knn_value(close, k, fold_fallback)
        for penalty in RIDGE_PENALTIES:
            coef = _fit_ridge(xs, ys, learn, size, penalty)
            for j in validate:
                ridge_out[penalty][j] = _ridge_predict(coef, xs[j])

    def error(predictions):
        return sum(abs(p - t) for p, t in zip(predictions, ys)) / n

    best_k = min(ks, key=lambda k: error(knn_out[k]))
    best_penalty = min(RIDGE_PENALTIES, key=lambda p: error(ridge_out[p]))

    knn_best = knn_out[best_k]
    ridge_best = ridge_out[best_penalty]
    best_blend = min(
        BLEND_WEIGHTS,
        key=lambda a: error([a * kv + (1.0 - a) * rv
                             for kv, rv in zip(knn_best, ridge_best)]),
    )

    model["k"] = best_k
    model["penalty"] = best_penalty
    model["blend"] = best_blend
    model["coef"] = _fit_ridge(xs, ys, all_rows, size, best_penalty)
    return model


def _model_for(train, mode):
    """Fitted model for this exact `train` list, built at most once per split.

    The cache holds a reference to `train`, which both keeps the fit alive for
    the 320 calls of a split and stops the id() key from ever being recycled.
    """
    key = (id(train), len(train), mode)
    hit = _MODEL_CACHE.get(key)
    if hit is not None:
        return hit[1]
    model = _build_model(train, mode)
    _MODEL_CACHE[key] = (train, model)
    return model


def _mode_for_row(names, row):
    """Pick the model shape that matches the width of the row we were handed."""
    ncols = len(names)
    if len(row) in (ncols, ncols - 1):
        return "full"
    if len(row) == len(_feature_indices(names, "lab")):
        return "lab"
    return "full"


def _features(row, model):
    """Standardized input vector for one batch, whatever width it arrives in."""
    indices = model["indices"]
    ncols = model["ncols"]
    target = model["target"]
    if len(row) == ncols:
        raw = [float(row[i]) for i in indices]
    elif len(row) == len(indices):
        raw = [float(value) for value in row]
    elif len(row) == ncols - 1:
        # The score column has already been dropped; shift the later indices.
        raw = [float(row[i if i < target else i - 1]) for i in indices]
    else:
        usable = min(len(row), len(indices))
        raw = [float(row[i]) for i in range(usable)]
        raw += [model["means"][c] for c in range(usable, len(indices))]
    means = model["means"]
    scales = model["scales"]
    return [(raw[c] - means[c]) / scales[c] for c in range(len(indices))]


# ------------------------------------------------------------- public: guess

def guess(train, row):
    """Predicted `Quality+` for one batch, learned from `train` alone.

    `row` may be a full data row (its score column is ignored) or just the lab
    readings.  The returned value is clamped to the range of scores actually
    seen in training: the panel has never awarded anything outside it, so
    neither should we.
    """
    names = step1.column_names(train)
    if not names:
        return 0.0
    model = _model_for(train, _mode_for_row(names, row))
    if not model.get("usable"):
        return float(model["fallback"])

    point = _features(row, model)
    size = model["size"]
    blend = model["blend"]

    prediction = 0.0
    if blend > 0.0:
        close = _neighbours(
            model["xs"], model["ys"], range(len(model["xs"])), point,
            model["weights"], size, min(model["k"], len(model["xs"])),
        )
        prediction += blend * _knn_value(close, model["k"], model["fallback"])
    if blend < 1.0:
        prediction += (1.0 - blend) * _ridge_predict(model["coef"], point)

    return float(min(max(prediction, model["low"]), model["high"]))


# -------------------------------------------------------------- public: kinds

def _kmeans(xs, k, weights, size, rng):
    """k-means++ start, then Lloyd iterations; best of a few restarts by SSE."""
    n = len(xs)
    best = None
    for _restart in range(KMEANS_RESTARTS):
        centers = [list(xs[rng.randrange(n)])]
        while len(centers) < k:
            gaps = []
            total = 0.0
            for row in xs:
                nearest = min(
                    sum(weights[c] * (row[c] - center[c]) ** 2 for c in range(size))
                    for center in centers
                )
                gaps.append(nearest)
                total += nearest
            if total <= 0.0:
                centers.append(list(xs[rng.randrange(n)]))
                continue
            cut = rng.random() * total
            running = 0.0
            chosen = n - 1
            for index, gap in enumerate(gaps):
                running += gap
                if running >= cut:
                    chosen = index
                    break
            centers.append(list(xs[chosen]))

        labels = [0] * n
        sse = 0.0
        for _step in range(KMEANS_ITERATIONS):
            moved = False
            sse = 0.0
            for i, row in enumerate(xs):
                best_label = 0
                best_dist = None
                for label, center in enumerate(centers):
                    dist = 0.0
                    for c in range(size):
                        diff = row[c] - center[c]
                        dist += weights[c] * diff * diff
                    if best_dist is None or dist < best_dist:
                        best_dist = dist
                        best_label = label
                if labels[i] != best_label:
                    labels[i] = best_label
                    moved = True
                sse += best_dist
            sums = [[0.0] * size for _ in range(k)]
            counts = [0] * k
            for i, row in enumerate(xs):
                label = labels[i]
                counts[label] += 1
                bucket = sums[label]
                for c in range(size):
                    bucket[c] += row[c]
            for label in range(k):
                if counts[label]:
                    centers[label] = [v / counts[label] for v in sums[label]]
                else:
                    centers[label] = list(xs[rng.randrange(n)])
            if not moved:
                break
        if best is None or sse < best[0]:
            best = (sse, list(labels), [list(c) for c in centers])
    return best[1], best[2], best[0]


def _davies_bouldin(xs, labels, centers, weights, size):
    """Lower is better: cluster spread relative to the gaps between clusters."""
    used = sorted({label for label in labels})
    if len(used) < 2:
        return float("inf")

    spread = {}
    counts = {}
    for i, row in enumerate(xs):
        label = labels[i]
        center = centers[label]
        dist = math.sqrt(sum(weights[c] * (row[c] - center[c]) ** 2
                             for c in range(size)))
        spread[label] = spread.get(label, 0.0) + dist
        counts[label] = counts.get(label, 0) + 1
    for label in used:
        spread[label] /= counts[label]

    total = 0.0
    for a in used:
        worst = 0.0
        for b in used:
            if a == b:
                continue
            gap = math.sqrt(sum(weights[c] * (centers[a][c] - centers[b][c]) ** 2
                                for c in range(size)))
            if gap <= 1e-12:
                continue
            worst = max(worst, (spread[a] + spread[b]) / gap)
        total += worst
    return total / len(used)


def kinds(train):
    """Group the batches into a few kinds and say what score each kind earns.

    Returns a list of `(group_rows, expected_quality)` pairs, best-scoring kind
    first.  `group_rows` holds the original data rows (no header) that fell into
    that kind; `expected_quality` is the median `Quality+` of the kind -- the
    median rather than the mean so one freak batch cannot move what the
    winemaker should expect, matching step1's choice for `summary`.

    Grouping uses the pre-panel readings only, standardized and weighted the
    same way `guess` weights them, so the kinds are told apart by the
    measurements that actually bear on the score.  The number of kinds is
    picked from 2..6 by the Davies-Bouldin index, with a single group returned
    when the cellar is too small to split meaningfully.
    """
    data = step1.data_rows(train)
    if not data:
        return []

    model = _model_for(train, "full")
    target = model["target"]
    if not model.get("usable") or len(data) < 4:
        return [([list(row) for row in data], float(median(r[target] for r in data)))]

    xs = model["xs"]
    weights = model["weights"]
    size = model["size"]
    rng = random.Random(KMEANS_SEED)

    best = None
    for k in KIND_CANDIDATES:
        if k > len(xs) // 2:
            break
        labels, centers, _sse = _kmeans(xs, k, weights, size, rng)
        if len({label for label in labels}) < k:
            continue  # a kind came out empty -- that k does not really fit
        score = _davies_bouldin(xs, labels, centers, weights, size)
        if best is None or score < best[0]:
            best = (score, labels, k)

    if best is None:
        return [([list(row) for row in data], float(median(r[target] for r in data)))]

    labels = best[1]
    buckets = {}
    for i, row in enumerate(data):
        buckets.setdefault(labels[i], []).append(row)

    groups = []
    for label in sorted(buckets):
        members = buckets[label]
        expected = float(median(row[target] for row in members))
        groups.append(([list(row) for row in members], expected))

    groups.sort(key=lambda pair: -pair[1])
    return groups
