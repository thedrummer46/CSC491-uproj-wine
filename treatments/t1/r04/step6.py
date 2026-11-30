"""Step 6: explaining the panel's scores back to the winemaker.

Two requests are answered here:

    blame(train, k=3) -> [column name, ...]
        "Which two or three readings matter most for whether a batch scores
        well?"

    dragging(train) -> [(column name, 'high' or 'low'), ...]
        "Our low-scoring batches: which lab readings are dragging them
        down?"

Both answers name lab readings only.  Quality+ is the thing being explained,
and Alcohol- is a declared goal in its own right -- telling the winemaker
that alcohol explains quality, or that their poor batches are low in
alcohol, answers a question they did not ask with a column they already
treat as an outcome.  So goal columns are never returned by either function,
and never used as inputs.  What is left is the eleven bench readings, which
are what the cellar can actually act on.

How blame measures "matters most".  A single number per reading has to
survive two things about this data: the readings are correlated with each
other (free and total SO2, acidity and pH), and the relationship with the
score is not always a straight line.  So importance is measured by
permutation: fit a model of Quality+ on all the readings, then shuffle one
reading's column across the batches and see how much worse the model's
predictions get.  A reading whose values can be scrambled without hurting
the fit was not carrying the score, whatever its raw correlation says.

The model permuted against is a small bagged regression tree ensemble built
on the training readings.  Trees are used because they pick up the sweet
spots and thresholds the panel seems to respond to -- too much volatile
acidity is bad at any sugar level -- which a line through the readings
cannot see, and because permutation importance against a model that cannot
represent a reading's real effect would report that reading as unimportant.
The damage is scored out-of-bag: each tree judges only the batches it was
not built from, so a reading cannot earn importance by helping the ensemble
memorise batches it already saw.  Permutations are repeated a few times with
a fixed seed and averaged, because one shuffle of 1279 values is itself
noisy, and the whole thing is deterministic so the winemaker gets the same
answer twice.

How dragging reads 'high' or 'low'.  The poor batches (Quality+ below 6) are
compared with the good ones reading by reading.  Two things have to agree
before a reading is reported:

    * the poor batches really do sit apart from the good ones on it, by
      enough to see -- measured as a standardised gap (Cohen's d), which is
      the difference in typical value expressed in units of how much the
      reading varies, so a column measured in hundreds is judged on the same
      footing as one measured in tenths; and
    * the reading matters at all, per blame's importance above.

The two are multiplied, so a reading that is wildly different in poor
batches but irrelevant to the score is not reported as dragging them down,
and neither is a reading that matters enormously but looks the same in good
and poor batches.  The direction is simply which side the poor batches sit
on: higher than the good batches means 'high' -- the reading is too high in
poor batches and wants bringing down.  Worst first is by that combined
strength.

Cost: one ensemble of 40 trees on 1279 rows and 11 readings, plus 11
readings x 5 permutations of out-of-bag scoring.  Tree depth is capped and
the ensemble is built once and shared by both functions, so a split costs
well under a second -- far inside the 90-second limit.
"""

import math
import random

import step1
import step2

# How many readings blame reports when it is not told.
DEFAULT_K = 3

# The score the winemaker calls poor: anything below this is a bad batch.
POOR_BELOW = 6.0

# Ensemble shape.  Enough trees that out-of-bag damage is stable, shallow
# enough that each one is quick and none of them memorises single batches.
N_TREES = 40
MAX_DEPTH = 8
MIN_LEAF = 8
# Readings considered per split: the usual square-root rule, which keeps two
# correlated readings (free and total SO2) from being permanently masked by
# whichever of them splits marginally better.
FEATURE_FRACTION = 0.5
BAG_FRACTION = 0.8

# Permutation repeats, and the seed that makes every answer reproducible.
N_PERMUTATIONS = 5
SEED = 20261129

# A standardised gap smaller than this is not worth calling out: the poor
# and good batches overlap too much for the winemaker to act on it.
MIN_EFFECT = 0.2

# A reading must carry at least this share of the most important reading's
# importance before it can be blamed for dragging batches down.
MIN_RELATIVE_IMPORTANCE = 0.05

EPS = 1e-12


# -- reading the sheet -----------------------------------------------------


def _reading_indices(header):
    """Lab-reading columns: everything not declared a goal.

    Goals are excluded both as inputs and as answers.  Quality+ is what is
    being explained; Alcohol- is an outcome the winemaker already tracks, so
    naming it would dodge the question rather than answer it.
    """
    return [
        i
        for i, name in enumerate(header)
        if not (str(name).endswith("+") or str(name).endswith("-"))
    ]


def _prepare(train):
    """Pull (names, feature rows, scores) out of a training set.

    Rows without a usable panel score cannot teach anything about what drives
    the score, so they are dropped.  A missing reading is filled with that
    column's mean, which leaves it pulling toward neither extreme.
    """
    if not train or len(train) < 2:
        return [], [], []

    header = step1._header(train)
    goal_index, _direction = step2._goal_index(header)
    if goal_index is None:
        return [], [], []

    cols = _reading_indices(header)
    if not cols:
        return [], [], []

    data = step1._data(train)

    kept = []
    scores = []
    for row in data:
        target = step2._to_float(row[goal_index]) if len(row) > goal_index else None
        if target is None:
            continue
        values = []
        for i in cols:
            values.append(step2._to_float(row[i]) if len(row) > i else None)
        kept.append(values)
        scores.append(target)

    if not kept:
        return [], [], []

    # Column means, over the readings that are actually present.
    width = len(cols)
    means = []
    for j in range(width):
        present = [v[j] for v in kept if v[j] is not None]
        means.append(sum(present) / len(present) if present else 0.0)

    features = []
    for values in kept:
        features.append(
            [means[j] if values[j] is None else values[j] for j in range(width)]
        )

    names = [str(header[i]) for i in cols]
    return names, features, scores


# -- regression trees ------------------------------------------------------


def _variance_gain_split(features, indices, targets, cols, rng):
    """Best (column, threshold) split of one node, or None if none helps.

    Splits are scored by the reduction in squared error, which for a mean-
    valued leaf is the usual variance criterion.
    """
    n = len(indices)
    if n < 2 * MIN_LEAF:
        return None

    n_try = int(round(len(cols) * FEATURE_FRACTION))
    if n_try < 1:
        n_try = 1
    if n_try > len(cols):
        n_try = len(cols)
    tried = rng.sample(cols, n_try)

    total = 0.0
    for i in indices:
        total += targets[i]
    parent_sse_base = total * total / n

    best_col = None
    best_threshold = 0.0
    best_score = parent_sse_base

    for col in tried:
        # Sort this node's batches by the reading, then sweep every split
        # point in one pass, carrying running sums.
        ordered = sorted(indices, key=lambda i: features[i][col])
        values = [features[i][col] for i in ordered]
        if values[0] == values[-1]:
            continue

        left_sum = 0.0
        for pos in range(n - 1):
            left_sum += targets[ordered[pos]]
            left_n = pos + 1
            right_n = n - left_n
            if left_n < MIN_LEAF or right_n < MIN_LEAF:
                continue
            if values[pos] == values[pos + 1]:
                # Identical readings cannot be separated by a threshold.
                continue
            right_sum = total - left_sum
            score = left_sum * left_sum / left_n + right_sum * right_sum / right_n
            if score > best_score + EPS:
                best_score = score
                best_col = col
                best_threshold = (values[pos] + values[pos + 1]) / 2.0

    if best_col is None:
        return None
    return best_col, best_threshold


def _build_tree(features, indices, targets, cols, rng, depth=0):
    """Grow one regression tree.

    A node is ('leaf', value) or ('split', column, threshold, left, right).
    """
    n = len(indices)
    mean = sum(targets[i] for i in indices) / n if n else 0.0

    if depth >= MAX_DEPTH or n < 2 * MIN_LEAF:
        return ("leaf", mean)

    split = _variance_gain_split(features, indices, targets, cols, rng)
    if split is None:
        return ("leaf", mean)

    col, threshold = split
    left = [i for i in indices if features[i][col] <= threshold]
    right = [i for i in indices if features[i][col] > threshold]
    if not left or not right:
        return ("leaf", mean)

    return (
        "split",
        col,
        threshold,
        _build_tree(features, left, targets, cols, rng, depth + 1),
        _build_tree(features, right, targets, cols, rng, depth + 1),
    )


def _tree_predict(node, vector):
    while node[0] == "split":
        if vector[node[1]] <= node[2]:
            node = node[3]
        else:
            node = node[4]
    return node[1]


class _Forest(object):
    """A small bagged ensemble, kept with the batches each tree left out.

    The out-of-bag lists are the point of holding this object: permutation
    damage is measured only on batches a tree never saw, so a reading cannot
    look important merely by helping the trees memorise their own data.
    """

    def __init__(self, features, targets, width):
        self.features = features
        self.targets = targets
        self.width = width
        self.trees = []
        self.oob = []
        self.ok = False

        n = len(features)
        if n < 2 * MIN_LEAF or width == 0:
            return

        cols = list(range(width))
        bag_size = int(round(n * BAG_FRACTION))
        if bag_size < 2 * MIN_LEAF:
            bag_size = n

        rng = random.Random(SEED)
        for _ in range(N_TREES):
            bag = [rng.randrange(n) for _ in range(bag_size)]
            in_bag = set(bag)
            out = [i for i in range(n) if i not in in_bag]
            if not out:
                continue
            tree = _build_tree(features, bag, targets, cols, rng)
            self.trees.append(tree)
            self.oob.append(out)

        self.ok = bool(self.trees)

    def _oob_error(self, permuted_col=None, order=None):
        """Mean squared out-of-bag error, optionally with one column shuffled.

        ``order`` maps each batch to the batch whose reading it borrows, so
        the permuted column keeps its own distribution exactly -- only its
        link to the batch is broken.
        """
        total = 0.0
        count = 0
        features = self.features
        targets = self.targets

        for tree, out in zip(self.trees, self.oob):
            for i in out:
                vector = features[i]
                if permuted_col is not None:
                    # Copy only to swap the one reading under test.
                    vector = list(vector)
                    vector[permuted_col] = features[order[i]][permuted_col]
                d = _tree_predict(tree, vector) - targets[i]
                total += d * d
                count += 1

        if not count:
            return None
        return total / count

    def importances(self):
        """Permutation importance per reading, in the ensemble's own units.

        Each reading is shuffled across the batches a few times and the rise
        in out-of-bag squared error is averaged.  Negative results (shuffling
        helped, which happens by chance for a reading carrying nothing) are
        clipped to zero: a reading cannot matter less than not at all.
        """
        if not self.ok:
            return [0.0] * self.width

        baseline = self._oob_error()
        if baseline is None:
            return [0.0] * self.width

        n = len(self.features)
        rng = random.Random(SEED + 1)

        # The same set of shuffles is used for every reading, so the readings
        # are compared under identical conditions rather than each against
        # its own luck.
        orders = []
        for _ in range(N_PERMUTATIONS):
            order = list(range(n))
            rng.shuffle(order)
            orders.append(order)

        out = []
        for col in range(self.width):
            total = 0.0
            used = 0
            for order in orders:
                error = self._oob_error(permuted_col=col, order=order)
                if error is None:
                    continue
                total += error - baseline
                used += 1
            value = total / used if used else 0.0
            out.append(value if value > 0.0 else 0.0)
        return out


# -- shared work -----------------------------------------------------------

_CACHE = {}
_CACHE_LIMIT = 4


def _analysis(train):
    """Names, rows, scores and importances for one training set, once.

    blame and dragging are each called once per split but both need the same
    ensemble, so it is built on the first call and reused on the second.
    """
    key = id(train)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] is train and cached[1] == len(train):
        return cached[2]

    names, features, scores = _prepare(train)
    if names and features:
        forest = _Forest(features, scores, len(names))
        importances = forest.importances()
    else:
        importances = []

    result = (names, features, scores, importances)
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = (train, len(train), result)
    return result


def _fallback_importances(features, scores, width):
    """Absolute correlation of each reading with the score.

    Used only when there are too few batches to grow trees on.  It is a
    weaker measure -- blind to sweet spots and confused by correlated
    readings -- but it beats reporting that nothing matters.
    """
    n = len(features)
    if n < 2:
        return [0.0] * width

    mean_y = sum(scores) / n
    var_y = sum((v - mean_y) ** 2 for v in scores) / n
    if var_y <= EPS:
        return [0.0] * width
    sd_y = math.sqrt(var_y)

    out = []
    for j in range(width):
        column = [row[j] for row in features]
        mean_x = sum(column) / n
        var_x = sum((v - mean_x) ** 2 for v in column) / n
        if var_x <= EPS:
            out.append(0.0)
            continue
        sd_x = math.sqrt(var_x)
        cov = sum((column[i] - mean_x) * (scores[i] - mean_y) for i in range(n)) / n
        out.append(abs(cov / (sd_x * sd_y)))
    return out


# -- the two answers -------------------------------------------------------


def blame(train, k=DEFAULT_K):
    """The readings that matter most for Quality+, most important first.

    Importance is how much worse the ensemble predicts unseen batches once a
    reading's values are shuffled between them: a reading that can be
    scrambled harmlessly was not driving the score.  Goal columns are never
    returned -- Quality+ is the thing being explained and Alcohol- is its
    own objective.
    """
    names, features, scores, importances = _analysis(train)
    if not names:
        return []

    try:
        k = int(k)
    except (TypeError, ValueError):
        k = DEFAULT_K
    if k < 0:
        k = 0
    if k > len(names):
        k = len(names)
    if k == 0:
        return []

    if not importances or max(importances) <= 0.0:
        importances = _fallback_importances(features, scores, len(names))

    order = sorted(range(len(names)), key=lambda j: (-importances[j], j))
    return [names[j] for j in order[:k]]


def dragging(train):
    """Readings that are too high or too low in poor batches, worst first.

    Poor batches are those scoring below 6.  A reading is reported only when
    the poor batches genuinely sit apart from the good ones on it -- by a
    standardised gap, so every column is judged on the same footing -- and
    when that reading also matters to the score.  The two are multiplied, so
    neither a large but irrelevant difference nor an important reading that
    looks identical in poor batches is reported as dragging anything down.

    'high' means the poor batches run higher than the good ones on that
    reading, and so want bringing down; 'low' means the reverse.
    """
    names, features, scores, importances = _analysis(train)
    if not names or not features:
        return []

    poor = [j for j, v in enumerate(scores) if v < POOR_BELOW]
    good = [j for j, v in enumerate(scores) if v >= POOR_BELOW]
    if len(poor) < 2 or len(good) < 2:
        # Without both kinds of batch there is nothing to compare, and a
        # one-sided answer would be invented rather than measured.
        return []

    if not importances or max(importances) <= 0.0:
        importances = _fallback_importances(features, scores, len(names))
    top = max(importances) if importances else 0.0

    findings = []
    for j, name in enumerate(names):
        poor_values = [features[i][j] for i in poor]
        good_values = [features[i][j] for i in good]

        poor_mean = sum(poor_values) / len(poor_values)
        good_mean = sum(good_values) / len(good_values)

        poor_var = sum((v - poor_mean) ** 2 for v in poor_values) / (len(poor_values) - 1)
        good_var = sum((v - good_mean) ** 2 for v in good_values) / (len(good_values) - 1)

        # Pooled spread: the gap is read in units of how much this reading
        # varies within batches of a given standing.
        pooled_n = len(poor_values) + len(good_values) - 2
        pooled = (
            (poor_var * (len(poor_values) - 1) + good_var * (len(good_values) - 1))
            / pooled_n
        )
        if pooled <= EPS:
            continue
        effect = (poor_mean - good_mean) / math.sqrt(pooled)

        if abs(effect) < MIN_EFFECT:
            continue

        weight = importances[j] / top if top > 0.0 else 0.0
        if weight < MIN_RELATIVE_IMPORTANCE:
            # Different in poor batches, but shuffling it does not hurt the
            # prediction: it is a symptom of those batches, not a cause the
            # cellar should chase.
            continue

        strength = abs(effect) * weight
        findings.append((strength, j, name, "high" if effect > 0 else "low"))

    findings.sort(key=lambda item: (-item[0], item[1]))
    return [(name, direction) for _strength, _j, name, direction in findings]
