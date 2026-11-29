"""step6.py -- explaining the panel's scores for the winemaker's AI assistant.

Two questions about *why* batches score the way they do are answered here:

  * "Our low-scoring batches: which lab readings are dragging them down?"
                                                      -> dragging(train)
  * "Which two or three readings matter most for whether a batch scores
    well?"                                            -> blame(train, k=3)

Rows always arrive as a list of lists whose first element is the header row
of strings; the remaining rows hold numbers.  A column name ending in "+" is
a goal to maximize, one ending in "-" is a goal to minimize, and every other
column is an ordinary lab reading.  The column being explained is the panel
score ("Quality+").

Only lab readings are ever named
--------------------------------
Both answers are drawn from the lab readings alone -- the columns with no
goal marker.  "Alcohol-" is excluded on purpose even though it is the single
strongest signal in a wine table: it is a goal the cellar is already trying
to hold down, so naming it would answer with the question.  What the
winemaker wants back is the knobs on the cellar floor, not the scoreboard.

How "which readings matter most" is measured
--------------------------------------------
By scrambling them.  Two cheap models are fitted on part of the history --
ridge regression for the broad "more of this, less of that" trend, and a
small forest of shallow regression trees for the bends and interactions a
straight line cannot see.  Each model is then asked to score batches it was
not fitted on, once honestly and once with a single reading's column shuffled
between batches.  A reading whose shuffling wrecks the predictions is one the
panel's score really depends on; a reading that can be shuffled for free is
along for the ride.  The two models' verdicts are normalised and averaged, so
a reading has to convince both the trend and the trees to come out on top.
This is deliberately *not* the same as reading coefficients off a regression:
with correlated readings (density, acidity and sugar all move together) a
coefficient tells you about the model, whereas scrambling tells you about the
score.

How "dragging them down" is measured
------------------------------------
The batches are split at the score the winemaker cares about -- poor is below
6 -- and every lab reading is compared between the poor batches and the rest.
The gap is reported in standard deviations (an effect size), so readings in
hundreds and readings in tenths can be ranked against each other, and only
gaps big enough and steady enough to survive a Welch t check are reported at
all.  "high" means the poor batches run hotter on that reading than the good
ones, "low" means they run colder.

Cost
----
One blame() is three folds, each fitting one ridge system and 25 trees of
depth 4, plus one scrambled replay per reading: a second or so on 1279 rows.
dragging() is a single pass over the table.

Plain Python 3 / standard library only.
"""

import bisect
import math
import random

MAXIMIZE = "+"
MINIMIZE = "-"

# "A poor batch": a panel score below 6.
POOR_SCORE = 6.0

# How many readings blame() names unless asked otherwise.
BLAME_K = 3

# Ridge penalties the inner check chooses between.
PENALTY_CHOICES = (0.1, 1.0, 10.0, 100.0)

# Folds used for the honest replay, and how many times each reading is
# scrambled within a fold (more shuffles, steadier ranking).
FOLDS = 3
REPEATS = 2

# The little forest: small and shallow on purpose, since it only has to
# expose which readings matter, not win a prediction contest.
TREES = 25
DEPTH = 4
LEAF_MIN = 8
BINS = 16

# Below this many scored batches there is nothing to replay honestly, so
# blame() falls back on plain correlation with the score.
MIN_ROWS = 30

# A reading is only called "dragging" if the poor batches differ from the
# rest by at least this much, and the difference clears a Welch t check.
MIN_EFFECT = 0.1
MIN_T = 2.0

_TINY = 1e-12
_SEED = 20240815


# --------------------------------------------------------------------------
# small helpers (kept local so this file stands on its own)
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


def _mean(values):
    return sum(values) / float(len(values))


def _mse(guesses, truth):
    if not truth:
        return 0.0
    total = 0.0
    for guess, actual in zip(guesses, truth):
        gap = guess - actual
        total += gap * gap
    return total / float(len(truth))


def _target_index(header):
    """Which column holds the panel score we must explain.

    A column literally called "quality" and marked as a goal wins; failing
    that the first maximized goal; failing that the last column, so that a
    table with no goal markers at all still produces something sensible.
    """
    goals = [
        index for index, name in enumerate(header)
        if name.endswith(MAXIMIZE) or name.endswith(MINIMIZE)
    ]
    for index in goals:
        if header[index][:-1].strip().lower().startswith("quality"):
            return index
    for index, name in enumerate(header):
        if name.endswith(MAXIMIZE):
            return index
    if goals:
        return goals[0]
    return len(header) - 1 if header else None


def _reading_columns(header, target):
    """The plain lab readings: no goal column, and never the score itself."""
    readings = []
    for index, name in enumerate(header):
        if index == target:
            continue
        if name.endswith(MAXIMIZE) or name.endswith(MINIMIZE):
            continue  # a goal, not a knob on the cellar floor
        readings.append(index)
    return readings


def _prepare(train):
    """Lab readings and panel scores, as plain numbers ready to work with.

    Batches with no recorded score are dropped (there is nothing to explain
    about them) and an unreadable cell becomes that column's own average, so
    one missing lab value does not throw a whole batch away.
    """
    header, data = _header_and_data(train)
    target = _target_index(header)
    features = _reading_columns(header, target)
    width = len(features)

    scores = []
    cells = []
    for row in data:
        score = None
        if target is not None and target < len(row):
            score = _as_number(row[target])
        if score is None:
            continue
        scores.append(score)
        cells.append([
            _as_number(row[index]) if index < len(row) else None
            for index in features
        ])

    means = []
    scales = []
    for j in range(width):
        values = [cell[j] for cell in cells if cell[j] is not None]
        if values:
            average = _mean(values)
            variance = sum((v - average) ** 2 for v in values) / float(len(values))
            spread = math.sqrt(variance)
        else:
            average, spread = 0.0, 0.0
        means.append(average)
        scales.append(spread if spread > _TINY else 1.0)

    points = [
        tuple(means[j] if cell[j] is None else cell[j] for j in range(width))
        for cell in cells
    ]
    return header, target, features, points, scores, means, scales


def _standardized(points, means, scales):
    """The same readings put on a comparable footing."""
    width = len(means)
    return [
        tuple((point[j] - means[j]) / scales[j] for j in range(width))
        for point in points
    ]


def _abs_correlation(points, scores, j):
    """|Pearson correlation| between one reading and the panel score."""
    count = len(scores)
    if count < 2:
        return 0.0
    column = [point[j] for point in points]
    mx = _mean(column)
    my = _mean(scores)
    sxy = sxx = syy = 0.0
    for value, score in zip(column, scores):
        dx = value - mx
        dy = score - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy
    if sxx <= _TINY or syy <= _TINY:
        return 0.0
    return abs(sxy / math.sqrt(sxx * syy))


# --------------------------------------------------------------------------
# linear algebra: ridge regression on a handful of columns
# --------------------------------------------------------------------------

def _solve(matrix, vector):
    """Gaussian elimination with partial pivoting; tiny systems only."""
    size = len(vector)
    rows = [list(matrix[i]) + [vector[i]] for i in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < _TINY:
            continue  # column carries no information; its weight stays 0
        rows[col], rows[pivot] = rows[pivot], rows[col]
        pivot_row = rows[col]
        inverse = 1.0 / pivot_row[col]
        for other in range(size):
            if other == col:
                continue
            factor = rows[other][col] * inverse
            if factor:
                target_row = rows[other]
                for c in range(col, size + 1):
                    target_row[c] -= factor * pivot_row[c]
    weights = []
    for i in range(size):
        diagonal = rows[i][i]
        weights.append(rows[i][size] / diagonal if abs(diagonal) > _TINY else 0.0)
    return weights


def _gram(points, targets):
    """Centred cross-products of a design matrix: reused for every penalty."""
    count = len(targets)
    width = len(points[0]) if points else 0
    if not count or not width:
        return [], [], [], (_mean(targets) if count else 0.0)

    centres = [
        sum(point[j] for point in points) / float(count)
        for j in range(width)
    ]
    average = _mean(targets)

    matrix = [[0.0] * width for _ in range(width)]
    vector = [0.0] * width
    for point, target in zip(points, targets):
        centred = [point[j] - centres[j] for j in range(width)]
        offset = target - average
        for i in range(width):
            value = centred[i]
            if value:
                row = matrix[i]
                for j in range(i, width):
                    row[j] += value * centred[j]
                vector[i] += value * offset
    for i in range(width):
        for j in range(i):
            matrix[i][j] = matrix[j][i]
    return matrix, vector, centres, average


def _ridge(matrix, vector, penalty):
    """Solve (X'X + penalty*I) w = X'y for one penalty."""
    width = len(vector)
    if not width:
        return []
    penalised = [list(row) for row in matrix]
    for i in range(width):
        penalised[i][i] += penalty
    return _solve(penalised, vector)


def _linear_predict(point, weights, centres, average):
    total = average
    for value, weight, centre in zip(point, weights, centres):
        if weight:
            total += weight * (value - centre)
    return total


def _pick_penalty(standard, scores):
    """Choose the ridge penalty by a quick fold check, not by taste."""
    total = len(scores)
    if total < 2 * FOLDS:
        return 1.0
    errors = dict((penalty, 0.0) for penalty in PENALTY_CHOICES)
    for fold in range(FOLDS):
        fit_points, fit_scores, held = [], [], []
        for i in range(total):
            if i % FOLDS == fold:
                held.append(i)
            else:
                fit_points.append(standard[i])
                fit_scores.append(scores[i])
        if not fit_points or not held:
            continue
        matrix, vector, centres, average = _gram(fit_points, fit_scores)
        for penalty in PENALTY_CHOICES:
            weights = _ridge(matrix, vector, penalty)
            for i in held:
                gap = _linear_predict(standard[i], weights, centres, average) - scores[i]
                errors[penalty] += gap * gap
    return min(PENALTY_CHOICES, key=lambda penalty: errors[penalty])


# --------------------------------------------------------------------------
# a small forest, for the bends a straight line cannot see
# --------------------------------------------------------------------------

def _edges(points, j):
    """Quantile cut points for one reading, so splits are cheap to search."""
    ordered = sorted(point[j] for point in points)
    count = len(ordered)
    if count < 2 or ordered[0] >= ordered[-1]:
        return []
    cuts = []
    for b in range(1, BINS):
        value = ordered[(count * b) // BINS]
        if value < ordered[-1] and (not cuts or value > cuts[-1]):
            cuts.append(value)
    return cuts


def _best_split(indices, bins_rows, scores, subset, nbins):
    """The split of these batches that best separates their scores."""
    size = len(indices)
    total = 0.0
    for i in indices:
        total += scores[i]

    best = None
    for j in subset:
        width = nbins[j]
        if width < 2:
            continue
        tally = [0] * width
        sums = [0.0] * width
        for i in indices:
            b = bins_rows[i][j]
            tally[b] += 1
            sums[b] += scores[i]
        left_n = 0
        left_s = 0.0
        for b in range(width - 1):
            left_n += tally[b]
            left_s += sums[b]
            right_n = size - left_n
            if left_n < LEAF_MIN or right_n < LEAF_MIN:
                continue
            right_s = total - left_s
            # Maximising this is the same as minimising the squared error of
            # the two leaf means.
            gain = left_s * left_s / left_n + right_s * right_s / right_n
            if best is None or gain > best[0]:
                best = (gain, j, b)
    return best


def _build(indices, bins_rows, scores, edges, nbins, rng, subset_size):
    """One shallow regression tree, as a flat list of nodes.

    A node is [reading, threshold, left, right]; a leaf is [-1, score, -1, -1].
    """
    nodes = []
    pool = [j for j in range(len(nbins)) if nbins[j] >= 2]

    def leaf(idx):
        value = (sum(scores[i] for i in idx) / float(len(idx))) if idx else 0.0
        nodes.append([-1, value, -1, -1])
        return len(nodes) - 1

    def grow(idx, depth):
        if depth >= DEPTH or len(idx) < 2 * LEAF_MIN or not pool:
            return leaf(idx)
        subset = rng.sample(pool, min(len(pool), subset_size))
        found = _best_split(idx, bins_rows, scores, subset, nbins)
        if found is None:
            return leaf(idx)
        _, j, b = found
        left = [i for i in idx if bins_rows[i][j] <= b]
        right = [i for i in idx if bins_rows[i][j] > b]
        if not left or not right:
            return leaf(idx)
        here = len(nodes)
        nodes.append([j, edges[j][b], -1, -1])
        nodes[here][2] = grow(left, depth + 1)
        nodes[here][3] = grow(right, depth + 1)
        return here

    grow(indices, 0)
    return nodes


def _tree_predict(nodes, point):
    node = 0
    while True:
        reading, threshold, left, right = nodes[node]
        if reading < 0:
            return threshold
        node = left if point[reading] <= threshold else right


def _forest(points, scores, rng):
    """A bagged handful of shallow trees, fitted on these batches only."""
    width = len(points[0]) if points else 0
    count = len(points)
    if not width or not count:
        return []

    edges = [_edges(points, j) for j in range(width)]
    nbins = [len(cuts) + 1 for cuts in edges]
    bins_rows = [
        tuple(bisect.bisect_right(edges[j], point[j]) for j in range(width))
        for point in points
    ]
    # Random-forest style: each node sees only a slice of the readings, which
    # stops one strong reading from masking its correlated neighbours.
    subset_size = max(1, int(round(width / 3.0)))

    trees = []
    for _ in range(TREES):
        sample = [rng.randrange(count) for _ in range(count)]
        trees.append(_build(sample, bins_rows, scores, edges, nbins,
                            rng, subset_size))
    return trees


def _forest_predict(trees, point):
    if not trees:
        return 0.0
    return sum(_tree_predict(nodes, point) for nodes in trees) / float(len(trees))


# --------------------------------------------------------------------------
# "which readings matter most?" -- measured by scrambling them
# --------------------------------------------------------------------------

def _share(gains):
    """Turn raw error increases into a 0..1 share of the damage done."""
    positive = [gain if gain > 0.0 else 0.0 for gain in gains]
    total = sum(positive)
    if total <= 0.0:
        return [0.0] * len(gains)
    return [gain / total for gain in positive]


def _importance(points, standard, scores, scales):
    """How much each reading is worth, by how much its scrambling costs."""
    width = len(scales)
    total = len(scores)
    if not width or total < MIN_ROWS:
        return None

    rng = random.Random(_SEED)
    penalty = _pick_penalty(standard, scores)
    line_gain = [0.0] * width
    tree_gain = [0.0] * width

    for fold in range(FOLDS):
        fit, held = [], []
        for i in range(total):
            if i % FOLDS == fold:
                held.append(i)
            else:
                fit.append(i)
        if not fit or not held:
            continue

        matrix, vector, centres, average = _gram(
            [standard[i] for i in fit], [scores[i] for i in fit]
        )
        weights = _ridge(matrix, vector, penalty)
        forest = _forest([points[i] for i in fit], [scores[i] for i in fit], rng)

        truth = [scores[i] for i in held]
        line_base = [
            _linear_predict(standard[i], weights, centres, average) for i in held
        ]
        tree_base = [_forest_predict(forest, points[i]) for i in held]
        line_error = _mse(line_base, truth)
        tree_error = _mse(tree_base, truth)

        for j in range(width):
            original = [points[i][j] for i in held]
            line_sum = 0.0
            tree_sum = 0.0
            for _ in range(REPEATS):
                shuffled = list(original)
                rng.shuffle(shuffled)

                # The trend is linear, so a scrambled column just shifts each
                # prediction -- no need to re-run the whole model.
                weight = weights[j]
                scale = scales[j]
                guesses = [
                    line_base[slot] + weight * (value - original[slot]) / scale
                    for slot, value in enumerate(shuffled)
                ]
                line_sum += _mse(guesses, truth)

                guesses = []
                for slot, i in enumerate(held):
                    row = list(points[i])
                    row[j] = shuffled[slot]
                    guesses.append(_forest_predict(forest, row))
                tree_sum += _mse(guesses, truth)

            line_gain[j] += line_sum / REPEATS - line_error
            tree_gain[j] += tree_sum / REPEATS - tree_error

    line_share = _share(line_gain)
    tree_share = _share(tree_gain)
    if not any(line_share) and not any(tree_share):
        return None
    return [(a + b) / 2.0 for a, b in zip(line_share, tree_share)]


def blame(train, k=3):
    """The `k` lab readings that matter most for the panel score.

    Most important first.  Goal columns are never named: "Quality+" is what
    is being explained and "Alcohol-" is already a goal the cellar is
    steering, so the answer is made of the plain lab readings only.

    Importance is how much the score predictions degrade when that one
    reading is scrambled between batches, averaged over a linear trend and a
    small forest and measured on batches neither model was fitted on.  With
    too little history to replay honestly, plain correlation with the score
    is used instead.
    """
    try:
        want = int(k)
    except (TypeError, ValueError):
        want = BLAME_K
    if want < 0:
        want = 0

    header, _, features, points, scores, means, scales = _prepare(train)
    if not features or not scores or not want:
        return []

    width = len(features)
    standard = _standardized(points, means, scales)
    ranking = _importance(points, standard, scores, scales)

    # Correlation is both the fallback and the tie-breaker: it never decides
    # the order on its own when the scrambling had something to say.
    plain = [_abs_correlation(points, scores, j) for j in range(width)]
    if ranking is None:
        ranking = plain

    order = sorted(
        range(width),
        key=lambda j: (-ranking[j], -plain[j], j),
    )
    return [header[features[j]] for j in order[:min(want, width)]]


# --------------------------------------------------------------------------
# "which readings are dragging the poor batches down?"
# --------------------------------------------------------------------------

def _poor_mask(scores, minimizing):
    """True for each batch the winemaker would call poor.

    Poor means a score below 6.  If that line happens to leave one side
    empty (a cellar where nothing clears 6, or everything does), the batches
    are split at their own median instead, so the question still gets an
    answer about this cellar's worse half.
    """
    if minimizing:
        mask = [score > POOR_SCORE for score in scores]
    else:
        mask = [score < POOR_SCORE for score in scores]
    if any(mask) and not all(mask):
        return mask

    ordered = sorted(scores)
    middle = len(ordered) // 2
    if len(ordered) % 2:
        cut = ordered[middle]
    else:
        cut = (ordered[middle - 1] + ordered[middle]) / 2.0
    if minimizing:
        mask = [score > cut for score in scores]
    else:
        mask = [score < cut for score in scores]
    if any(mask) and not all(mask):
        return mask
    return None


def dragging(train):
    """Lab readings that sit wrong in the poor batches, worst first.

    Each pair is (column name, 'high' or 'low'): 'high' when the poor
    batches run hotter on that reading than the rest of the cellar, 'low'
    when they run colder.  Only the plain lab readings are considered -- the
    goal columns are the symptom, not the cause.

    The size of the gap is measured in standard deviations, so readings in
    hundreds (total SO2) and readings in tenths (volatile acidity) can be
    ranked against one another, and a reading is only reported when its gap
    also clears a Welch t check -- otherwise the list would fill up with
    differences that are really just tasting noise.  An empty list means the
    poor batches' lab sheets look no different from anyone else's.
    """
    header, target, features, points, scores, _, _ = _prepare(train)
    if not features or not scores:
        return []

    minimizing = bool(
        target is not None and target < len(header)
        and header[target].endswith(MINIMIZE)
    )
    mask = _poor_mask(scores, minimizing)
    if mask is None:
        return []

    poor_rows = [point for point, bad in zip(points, mask) if bad]
    good_rows = [point for point, bad in zip(points, mask) if not bad]
    poor_n = len(poor_rows)
    good_n = len(good_rows)
    if poor_n < 2 or good_n < 2:
        return []

    found = []
    for j in range(len(features)):
        poor = [point[j] for point in poor_rows]
        good = [point[j] for point in good_rows]
        poor_mean = _mean(poor)
        good_mean = _mean(good)
        poor_var = sum((v - poor_mean) ** 2 for v in poor) / float(poor_n - 1)
        good_var = sum((v - good_mean) ** 2 for v in good) / float(good_n - 1)

        pooled = ((poor_n - 1) * poor_var + (good_n - 1) * good_var) \
            / float(poor_n + good_n - 2)
        if pooled <= _TINY:
            continue  # every batch agrees on this reading
        difference = poor_mean - good_mean
        effect = difference / math.sqrt(pooled)

        spread = poor_var / poor_n + good_var / good_n
        if spread <= _TINY:
            continue
        t = difference / math.sqrt(spread)

        if abs(effect) < MIN_EFFECT or abs(t) < MIN_T:
            continue  # too small, or too shaky, to blame
        found.append((abs(effect), j, "high" if difference > 0.0 else "low"))

    found.sort(key=lambda item: (-item[0], item[1]))
    return [(header[features[j]], side) for _, j, side in found]
