"""step2.py -- prediction and grouping for the winemaker's AI assistant.

Two more questions from the winemaker are answered here:

  * "Before the panel sits, estimate what score this new batch will get from
    its lab sheet alone."                           -> guess(train, row)
  * "Group our batches into a few kinds, and tell me what score to expect
    from each kind."                                -> kinds(train)

Rows always arrive as a list of lists whose first element is the header row
of strings; the remaining rows hold numbers.  A column name ending in "+" is
a goal to maximize, one ending in "-" is a goal to minimize, and every other
column is an ordinary lab reading.

The column being predicted is the panel score ("Quality+").  Everything else
in the table is treated as something the cellar can measure before the panel
sits -- that includes "Alcohol-", which is a goal the winemaker would like
kept low but is still a number printed on the lab sheet, so it is fair game
as a predictor.

How the guess is made
---------------------
Two cheap, well-behaved models are fitted on the training rows and mixed:

  * ridge regression, which captures the broad "more of this, less of that"
    trend across the whole cellar, and
  * distance-weighted nearest neighbours, which says "batches whose lab sheet
    looked like this one scored about so".

The neighbour count, the ridge penalty and the mixing weight are all picked
by 5-fold cross-validation inside the training rows, so nothing is hand-tuned
to one particular cellar.  The fit happens once (it is cached on the train
list) and is then reused for every test batch.

Plain Python 3 / standard library only.  A full train/test split -- one fit
plus a few hundred guesses plus the grouping -- takes a few seconds on an
ordinary laptop.
"""

import heapq
import math
import random

MAXIMIZE = "+"
MINIMIZE = "-"

# Candidate neighbour counts, ridge penalties and mixing weights.
NEIGHBOUR_CHOICES = (1, 2, 3, 4, 6, 8, 12, 16, 24, 32)
PENALTY_CHOICES = (0.01, 0.1, 1.0, 10.0, 100.0)
FOLDS = 5

# "A few kinds": how many groups kinds() is allowed to consider.
MIN_KINDS = 2
MAX_KINDS = 6

_SEED = 20240521
_TINY = 1e-12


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


def _target_index(header):
    """Which column holds the panel score we must predict.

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


def _feature_indexes(header, target):
    """Every column except the one being predicted."""
    return [index for index in range(len(header)) if index != target]


def _mean(values):
    return sum(values) / float(len(values))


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


def _ridge_weights(matrix, vector, penalty):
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
        total += weight * (value - centre)
    return total


# --------------------------------------------------------------------------
# nearest neighbours
# --------------------------------------------------------------------------

def _nearest(points, targets, query, count):
    """The `count` closest (squared distance, score) pairs to `query`."""
    return heapq.nsmallest(
        count,
        (
            (sum((a - b) * (a - b) for a, b in zip(point, query)), target)
            for point, target in zip(points, targets)
        ),
    )


def _neighbour_average(neighbours):
    """Distance-weighted mean score of some neighbours."""
    total = 0.0
    weight_sum = 0.0
    for distance2, target in neighbours:
        weight = 1.0 / (math.sqrt(distance2) + 1e-6)
        total += weight * target
        weight_sum += weight
    if weight_sum <= 0.0:
        return None
    return total / weight_sum


# --------------------------------------------------------------------------
# the fitted model, cached per train list
# --------------------------------------------------------------------------

class _Model(object):
    """Everything learned from one set of training rows."""

    def __init__(self, train):
        header, data = _header_and_data(train)
        self.header = header
        self.data = data
        self.target = _target_index(header)
        self.features = _feature_indexes(header, self.target)

        labelled = []
        scores = []
        for row in data:
            score = None
            if self.target is not None and self.target < len(row):
                score = _as_number(row[self.target])
            if score is None:
                continue  # no panel score: useless for learning the mapping
            labelled.append(row)
            scores.append(score)

        self.scores = scores
        self.ready = bool(labelled) and bool(self.features)
        if not scores:
            # Nothing to learn from; every guess falls back to this.
            self.average = 0.0
            self.low = self.high = 0.0
            self.means = []
            self.scales = []
            self.points = []
            return

        self.average = _mean(scores)
        self.low = min(scores)
        self.high = max(scores)

        # Scale every lab reading onto a comparable footing, otherwise a
        # column measured in hundreds (total SO2) would drown out one
        # measured in tenths (volatile acidity).
        self.means, self.scales = self._column_stats(data)
        self.points = [self.vector(row) for row in labelled]

        if not self.ready:
            return

        self.neighbours, self.penalty, self.mix = self._tune()
        matrix, vector, centres, average = _gram(self.points, scores)
        self.weights = _ridge_weights(matrix, vector, self.penalty)
        self.centres = centres
        self.linear_average = average

    # -- preparation -------------------------------------------------------

    def _column_stats(self, data):
        """Mean and spread of each feature column, over all data rows."""
        means = []
        scales = []
        for index in self.features:
            values = []
            for row in data:
                if index < len(row):
                    number = _as_number(row[index])
                    if number is not None:
                        values.append(number)
            if values:
                average = _mean(values)
                variance = sum((v - average) ** 2 for v in values) / float(len(values))
                spread = math.sqrt(variance)
            else:
                average, spread = 0.0, 0.0
            means.append(average)
            scales.append(spread if spread > _TINY else 1.0)
        return means, scales

    def vector(self, row):
        """One row as a scaled feature point; unreadable cells become typical."""
        point = []
        for position, index in enumerate(self.features):
            number = _as_number(row[index]) if index < len(row) else None
            if number is None:
                point.append(0.0)  # i.e. this column's own average
            else:
                point.append((number - self.means[position]) / self.scales[position])
        return tuple(point)

    # -- choosing the knobs ------------------------------------------------

    def _tune(self):
        """Cross-validate the neighbour count, penalty and mixing weight."""
        total = len(self.points)
        if total < 2 * FOLDS:
            # Too few batches to validate anything; use middle-of-the-road
            # settings rather than pretending to measure.
            return min(5, total), 1.0, 0.5

        folds = FOLDS
        neighbour_choices = [k for k in NEIGHBOUR_CHOICES
                             if k <= total - total // folds]
        if not neighbour_choices:
            neighbour_choices = [1]
        widest = max(neighbour_choices)

        truth = []
        knn_guess = dict((k, []) for k in neighbour_choices)
        ridge_guess = dict((p, []) for p in PENALTY_CHOICES)

        for fold in range(folds):
            fit_points = []
            fit_scores = []
            for i in range(total):
                if i % folds != fold:
                    fit_points.append(self.points[i])
                    fit_scores.append(self.scores[i])
            if not fit_points:
                continue
            matrix, vector, centres, average = _gram(fit_points, fit_scores)
            models = dict(
                (penalty, _ridge_weights(matrix, vector, penalty))
                for penalty in PENALTY_CHOICES
            )
            room = min(widest, len(fit_points))

            for i in range(fold, total, folds):
                query = self.points[i]
                truth.append(self.scores[i])
                found = _nearest(fit_points, fit_scores, query, room)
                for k in neighbour_choices:
                    estimate = _neighbour_average(found[:k])
                    knn_guess[k].append(average if estimate is None else estimate)
                for penalty, weights in models.items():
                    ridge_guess[penalty].append(
                        _linear_predict(query, weights, centres, average)
                    )

        if not truth:
            return min(5, total), 1.0, 0.5

        def error(guesses):
            return sum((g - t) ** 2 for g, t in zip(guesses, truth))

        best_k = min(neighbour_choices, key=lambda k: error(knn_guess[k]))
        best_penalty = min(PENALTY_CHOICES, key=lambda p: error(ridge_guess[p]))

        near = knn_guess[best_k]
        line = ridge_guess[best_penalty]
        best_mix, best_error = 0.5, None
        for step in range(21):
            mix = step / 20.0
            blended = [mix * a + (1.0 - mix) * b for a, b in zip(near, line)]
            score = error(blended)
            if best_error is None or score < best_error:
                best_error, best_mix = score, mix
        return best_k, best_penalty, best_mix

    # -- using it ----------------------------------------------------------

    def predict(self, row):
        if not self.scores:
            return 0.0
        if not self.ready:
            return self.average

        query = self.vector(row)
        found = _nearest(self.points, self.scores,
                         query, min(self.neighbours, len(self.points)))
        near = _neighbour_average(found)
        if near is None:
            near = self.average
        line = _linear_predict(query, self.weights,
                               self.centres, self.linear_average)
        estimate = self.mix * near + (1.0 - self.mix) * line

        # The panel works on a bounded scale, so never promise a score the
        # cellar has never seen awarded.
        if estimate < self.low:
            return self.low
        if estimate > self.high:
            return self.high
        return estimate


_CACHE = {}


def _model_for(train):
    """Fit once per train list; the test batches then come almost free.

    The train list itself is held in the cache, so its id() cannot be reused
    by another object while the entry is alive.
    """
    key = (id(train), len(train) if train else 0)
    entry = _CACHE.get(key)
    if entry is not None and entry[0] is train:
        return entry[1]
    model = _Model(train)
    _CACHE.clear()
    _CACHE[key] = (train, model)
    return model


# --------------------------------------------------------------------------
# "estimate what score this new batch will get from its lab sheet alone"
# --------------------------------------------------------------------------

def guess(train, row):
    """Predicted panel score for one batch, learned only from `train`.

    `row` may be a full table row (its own score column, if present, is
    simply ignored) or just the lab readings padded out to the same width.
    """
    model = _model_for(train)
    if row is None:
        return float(model.average)
    return float(model.predict(row))


# --------------------------------------------------------------------------
# "group our batches into a few kinds"
# --------------------------------------------------------------------------

def _plus_plus(points, count, rng):
    """k-means++ seeding: spread the first centres out."""
    centres = [points[rng.randrange(len(points))]]
    while len(centres) < count:
        gaps = []
        for point in points:
            best = None
            for centre in centres:
                distance = sum((a - b) * (a - b) for a, b in zip(point, centre))
                if best is None or distance < best:
                    best = distance
            gaps.append(best or 0.0)
        total = sum(gaps)
        if total <= 0.0:
            centres.append(points[rng.randrange(len(points))])
            continue
        cut = rng.random() * total
        running = 0.0
        pick = points[-1]
        for point, gap in zip(points, gaps):
            running += gap
            if running >= cut:
                pick = point
                break
        centres.append(pick)
    return centres


def _kmeans(points, count, rng, restarts=3, rounds=25):
    """Plain Lloyd's algorithm, best of a few seedings."""
    width = len(points[0])
    best = None
    for _ in range(restarts):
        centres = [list(c) for c in _plus_plus(points, count, rng)]
        labels = [-1] * len(points)
        for _ in range(rounds):
            moved = False
            for i, point in enumerate(points):
                choice, closest = 0, None
                for j, centre in enumerate(centres):
                    distance = sum((a - b) * (a - b) for a, b in zip(point, centre))
                    if closest is None or distance < closest:
                        closest, choice = distance, j
                if labels[i] != choice:
                    labels[i] = choice
                    moved = True
            sums = [[0.0] * width for _ in range(count)]
            tally = [0] * count
            for point, label in zip(points, labels):
                tally[label] += 1
                row = sums[label]
                for j, value in enumerate(point):
                    row[j] += value
            for j in range(count):
                if tally[j]:
                    centres[j] = [value / tally[j] for value in sums[j]]
            if not moved:
                break
        spread = 0.0
        for point, label in zip(points, labels):
            centre = centres[label]
            spread += sum((a - b) * (a - b) for a, b in zip(point, centre))
        if best is None or spread < best[0]:
            best = (spread, list(labels), [tuple(c) for c in centres])
    return best


def _group_quality(model, members):
    """Score to expect from a group: the mean of its own panel scores."""
    scores = []
    for row in members:
        number = None
        if model.target is not None and model.target < len(row):
            number = _as_number(row[model.target])
        if number is not None:
            scores.append(number)
    if scores:
        return _mean(scores)
    return model.average


def kinds(train):
    """A few kinds of batch, each with the score to expect from it.

    The lab readings are scaled and clustered (k-means); the number of kinds
    is chosen between 2 and 6 by asking the question the winemaker actually
    cares about: which grouping explains the most variation in the panel
    scores, once the extra groups have been paid for.  Each kind's expected
    score is the mean of the scores its own batches were given.

    Returns [(rows of that kind, expected score), ...], best kind first.
    Every data row lands in exactly one kind.
    """
    model = _model_for(train)
    data = model.data
    if not data:
        return []
    if not model.features or len(data) < MIN_KINDS:
        return [(list(data), _group_quality(model, data))]

    points = [model.vector(row) for row in data]
    total = len(points)
    known = []
    for row in data:
        number = None
        if model.target is not None and model.target < len(row):
            number = _as_number(row[model.target])
        known.append(number)
    overall = [n for n in known if n is not None]
    overall_mean = _mean(overall) if overall else 0.0
    overall_spread = sum((n - overall_mean) ** 2 for n in overall) if overall else 0.0

    rng = random.Random(_SEED)
    upper = min(MAX_KINDS, total)
    best = None
    for count in range(MIN_KINDS, upper + 1):
        attempt = _kmeans(points, count, rng)
        if attempt is None:
            continue
        spread, labels, centres = attempt
        used = sorted(set(labels))
        if len(used) < 2:
            continue

        if overall_spread > 0.0:
            # How much of the score variation the group means account for,
            # adjusted for the number of groups spent on it.
            sums = dict((label, [0.0, 0]) for label in used)
            for label, number in zip(labels, known):
                if number is not None:
                    bucket = sums[label]
                    bucket[0] += number
                    bucket[1] += 1
            leftover = 0.0
            for label, number in zip(labels, known):
                if number is None:
                    continue
                bucket = sums[label]
                mean = bucket[0] / bucket[1] if bucket[1] else overall_mean
                leftover += (number - mean) ** 2
            explained = 1.0 - leftover / overall_spread
            groups = len(used)
            if total > groups:
                merit = 1.0 - (1.0 - explained) * (total - 1.0) / (total - groups)
            else:
                merit = explained
        else:
            # No scores to explain: fall back on how tight the groups are.
            between = 0.0
            tally = dict((label, 0) for label in used)
            for label in labels:
                tally[label] += 1
            for label in used:
                centre = centres[label]
                between += tally[label] * sum(v * v for v in centre)
            groups = len(used)
            if spread > 0.0 and total > groups:
                merit = (between / (groups - 1.0)) / (spread / (total - groups))
            else:
                merit = 0.0

        if best is None or merit > best[0]:
            best = (merit, labels)

    if best is None:
        return [(list(data), _group_quality(model, data))]

    buckets = {}
    for row, label in zip(data, best[1]):
        buckets.setdefault(label, []).append(row)

    answer = [(members, _group_quality(model, members))
              for members in buckets.values()]
    answer.sort(key=lambda pair: -pair[1])
    return answer
