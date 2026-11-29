"""step4.py -- streaming judgement for the winemaker's AI assistant.

The last two requests from the winemaker are answered here:

  * "As each new batch comes off the line, tell me right away whether it's
    worth sending to the panel."        -> worth(model, row)
  * "Keep sharpening your sense of what makes a good batch as this season's
    scores come in, without starting over."
                                        -> start(names) / learn(model, row)

Rows always arrive as a list of lists whose first element is the header row
of strings; the remaining rows hold numbers.  A column name ending in "+" is
a goal to maximize, one ending in "-" is a goal to minimize, and every other
column is an ordinary lab reading.  The column being predicted is the panel
score ("Quality+"); every other column -- including "Alcohol-", which is a
goal the cellar would like kept low but is still printed on the lab sheet --
is treated as something measurable before the panel sits.

How the model learns without starting over
------------------------------------------
Nothing is ever refitted from the raw history.  Each scored batch updates a
handful of running sums:

  * counts, sums and cross-products of the lab readings (and of the score),
    which are all that ridge regression needs -- the 11x11 system is solved
    from those sums on demand, never from the rows themselves;
  * a running mean and spread per column (Welford), used to put columns with
    different units on a comparable footing;
  * a pool of past batches, appended to, for the "batches whose lab sheet
    looked like this scored about so" half of the prediction.

The two halves are mixed, and the neighbour count is chosen, by *prequential*
validation: every incoming batch is first predicted, then the error of that
prediction is folded into running tallies, and only then is the batch
learned.  So the knobs are tuned on batches the model had genuinely not seen,
at no extra cost beyond one prediction per batch.

Cost
----
learn() is O(d^2 + pool) per call and predict() is O(pool); with a dozen
lab readings and a season of a few thousand batches, the whole workload
(1279 learns plus ~4000 predictions) runs in a few seconds.

Plain Python 3 / standard library only.
"""

import heapq
import math
import random

MAXIMIZE = "+"
MINIMIZE = "-"

# "Worth sending to the panel": a predicted panel score of 6 or better.
WORTH_SCORE = 6.0

# Neighbour counts the prequential tally chooses between.
NEIGHBOUR_CHOICES = (1, 2, 3, 5, 8, 12, 16, 24, 32)
_WIDEST = max(NEIGHBOUR_CHOICES)

# Safety belt for cellars far larger than one season: past this many batches
# the neighbour pool becomes a reservoir sample instead of growing forever,
# so predict() stays fast no matter how long the line runs.
POOL_LIMIT = 4000

# How many batches must have passed through before the tuned knobs are
# trusted over middle-of-the-road defaults.
WARMUP_K = 5
WARMUP_MIX = 12

_TINY = 1e-12
_SEED = 20240704


# --------------------------------------------------------------------------
# small helpers (kept local so this file stands on its own)
# --------------------------------------------------------------------------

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


def _header_row(names):
    """Accept a header row, or a whole table whose first row is the header."""
    if not names:
        return []
    first = names[0]
    if isinstance(first, (list, tuple)):
        names = first
    return [str(name).strip() for name in names]


# --------------------------------------------------------------------------
# the model that grows one batch at a time
# --------------------------------------------------------------------------

class _Online(object):
    """A predictor held entirely in running sums, so it never refits."""

    def __init__(self, names):
        self.header = _header_row(names)
        self.target = _target_index(self.header)
        self.features = [
            index for index in range(len(self.header)) if index != self.target
        ]
        width = len(self.features)
        self.width = width

        # "Better" normally means a higher score, but if the column being
        # predicted is itself a minimized goal, better means lower.
        self.direction = 1
        if (self.target is not None and self.target < len(self.header)
                and self.header[self.target].endswith(MINIMIZE)):
            self.direction = -1

        # --- sufficient statistics for ridge regression -------------------
        self.n = 0
        self.sum_y = 0.0
        self.sx = [0.0] * width
        self.sxy = [0.0] * width
        self.sxx = [[0.0] * width for _ in range(width)]

        # --- running mean / spread per lab reading (Welford) --------------
        self.cnt = [0] * width
        self.mean = [0.0] * width
        self.m2 = [0.0] * width

        # --- the lowest and highest score the panel has ever awarded -----
        self.low = None
        self.high = None

        # --- neighbour pool ----------------------------------------------
        # `raw` keeps the readings as given, `pool` the same batches scaled
        # by `pool_means` / `pool_scales`.  Those two frozen copies of the
        # column statistics are refreshed only now and then (on a geometric
        # schedule), which keeps every stored point and every query on one
        # consistent footing without rescaling the pool on every batch.
        self.raw = []
        self.pool = []
        self.pool_scores = []
        self.pool_means = [0.0] * width
        self.pool_scales = [1.0] * width
        self.next_rescale = 16
        self.rng = random.Random(_SEED)
        self.seen = 0

        # --- prequentially tuned knobs -----------------------------------
        self.k_error = dict((k, 0.0) for k in NEIGHBOUR_CHOICES)
        self.k_count = 0
        self.best_k = 1
        self.mix_dd = 0.0
        self.mix_de = 0.0
        self.mix_count = 0
        self.mix = 0.5

        # --- lazily solved linear part ------------------------------------
        self.dirty = True
        self.weights = [0.0] * width
        self.lin_means = [0.0] * width
        self.lin_scales = [1.0] * width
        self.lin_average = 0.0

    # -- reading a row -----------------------------------------------------

    def readings(self, row):
        """One row's lab readings; an unreadable cell becomes its own mean."""
        point = []
        mean = self.mean
        cnt = self.cnt
        length = len(row)
        for position, index in enumerate(self.features):
            number = _as_number(row[index]) if index < length else None
            if number is None:
                point.append(mean[position] if cnt[position] else 0.0)
            else:
                point.append(number)
        return point

    def score_of(self, row):
        """The panel score recorded on a row, or None when it has none."""
        if self.target is None or self.target >= len(row):
            return None
        return _as_number(row[self.target])

    def scaled(self, point):
        """A raw reading vector on the pool's footing."""
        means = self.pool_means
        scales = self.pool_scales
        return tuple(
            (value - means[j]) / scales[j] for j, value in enumerate(point)
        )

    # -- the linear half, solved from the running sums ---------------------

    def _refresh(self):
        """Solve the ridge system from the sums, at most once per update."""
        if not self.dirty:
            return
        self.dirty = False
        width = self.width
        count = self.n
        self.lin_average = self.sum_y / count if count else 0.0
        if count < 2 or not width:
            self.weights = [0.0] * width
            self.lin_means = [0.0] * width
            self.lin_scales = [1.0] * width
            return

        total = float(count)
        average = self.lin_average
        means = [self.sx[j] / total for j in range(width)]
        scales = []
        for j in range(width):
            variance = (self.sxx[j][j] - total * means[j] * means[j]) / total
            spread = math.sqrt(variance) if variance > 0.0 else 0.0
            scales.append(spread if spread > _TINY else 1.0)

        # Centred, standardized cross-products: every reading now carries
        # the same weight, so one penalty suits them all.
        matrix = [[0.0] * width for _ in range(width)]
        vector = [0.0] * width
        for i in range(width):
            row = matrix[i]
            for j in range(i, width):
                value = (self.sxx[i][j] - total * means[i] * means[j]) \
                    / (scales[i] * scales[j])
                row[j] = value
                matrix[j][i] = value
            vector[i] = (self.sxy[i] - total * means[i] * average) / scales[i]

        # The diagonal of that matrix is about `count`, so a penalty that
        # grows with the data keeps the shrinkage gentle but always present.
        penalty = 1.0 + 0.01 * total
        for i in range(width):
            matrix[i][i] += penalty

        self.weights = _solve(matrix, vector)
        self.lin_means = means
        self.lin_scales = scales

    def linear(self, point):
        """The broad "more of this, less of that" trend at one point."""
        self._refresh()
        total = self.lin_average
        if not self.n:
            return total
        weights = self.weights
        means = self.lin_means
        scales = self.lin_scales
        for j, value in enumerate(point):
            weight = weights[j]
            if weight:
                total += weight * (value - means[j]) / scales[j]
        return total

    # -- the neighbour half ------------------------------------------------

    def _ladder(self, query, room):
        """Distance-weighted means over the 1st, 2nd, ... closest batches."""
        pool = self.pool
        if not pool or room <= 0:
            return []
        found = heapq.nsmallest(
            room,
            (
                (sum((a - b) * (a - b) for a, b in zip(point, query)), score)
                for point, score in zip(pool, self.pool_scores)
            ),
        )
        ladder = []
        total = 0.0
        weight_sum = 0.0
        for distance2, score in found:
            weight = 1.0 / (math.sqrt(distance2) + 1e-6)
            total += weight * score
            weight_sum += weight
            ladder.append(total / weight_sum if weight_sum > 0.0 else score)
        return ladder

    def neighbour_estimate(self, query, count):
        """What batches with a similar lab sheet scored."""
        room = min(count, len(self.pool))
        ladder = self._ladder(query, room)
        if not ladder:
            return None
        return ladder[-1]

    # -- putting the two halves together -----------------------------------

    def _blend(self, near, line):
        estimate = line if near is None else self.mix * near + (1.0 - self.mix) * line
        if self.low is not None and estimate < self.low:
            return self.low
        if self.high is not None and estimate > self.high:
            return self.high
        return estimate

    def estimate(self, point):
        """Predicted panel score for one raw reading vector."""
        if not self.n:
            return 0.0
        line = self.linear(point)
        if not self.pool:
            return self._blend(None, line)
        near = self.neighbour_estimate(self.scaled(point), self.best_k)
        return self._blend(near, line)

    # -- learning one batch ------------------------------------------------

    def observe(self, row):
        """Fold one scored batch into the running sums."""
        score = self.score_of(row)
        if score is None:
            return  # no panel score: nothing to learn from this batch
        point = self.readings(row)

        # Mark our own homework on this batch *before* learning it: that is
        # what makes the tuning honest and keeps it free of a second fit.
        self._tune(point, score)

        width = self.width
        self.n += 1
        self.sum_y += score
        if self.low is None or score < self.low:
            self.low = score
        if self.high is None or score > self.high:
            self.high = score

        sx = self.sx
        sxy = self.sxy
        sxx = self.sxx
        for i in range(width):
            value = point[i]
            sx[i] += value
            sxy[i] += value * score
            if value:
                row_i = sxx[i]
                for j in range(i, width):
                    row_i[j] += value * point[j]

        # Welford, over the readings that were actually legible.
        length = len(row)
        for position, index in enumerate(self.features):
            number = _as_number(row[index]) if index < length else None
            if number is None:
                continue
            self.cnt[position] += 1
            delta = number - self.mean[position]
            self.mean[position] += delta / self.cnt[position]
            self.m2[position] += delta * (number - self.mean[position])

        self._stash(point, score)
        self.dirty = True

    def _tune(self, point, score)        :
        """Fold this batch's prediction error into the knob tallies."""
        if not self.n or not self.pool:
            return
        query = self.scaled(point)
        room = min(_WIDEST, len(self.pool))
        ladder = self._ladder(query, room)
        if not ladder:
            return

        for k in NEIGHBOUR_CHOICES:
            estimate = ladder[k - 1] if k <= len(ladder) else ladder[-1]
            gap = estimate - score
            self.k_error[k] += gap * gap
        self.k_count += 1
        if self.k_count >= WARMUP_K:
            self.best_k = min(NEIGHBOUR_CHOICES, key=lambda k: self.k_error[k])
        else:
            self.best_k = min(5, max(1, len(self.pool)))

        # The mixing weight that would have minimised the squared error so
        # far has a closed form, so there is no grid to search.
        near = ladder[self.best_k - 1] if self.best_k <= len(ladder) else ladder[-1]
        line = self.linear(point)
        difference = near - line
        offset = line - score
        self.mix_dd += difference * difference
        self.mix_de += difference * offset
        self.mix_count += 1
        if self.mix_count >= WARMUP_MIX and self.mix_dd > _TINY:
            mix = -self.mix_de / self.mix_dd
            if mix < 0.0:
                mix = 0.0
            elif mix > 1.0:
                mix = 1.0
            self.mix = mix

    def _stash(self, point, score):
        """Add this batch to the neighbour pool, rescaling now and then."""
        self.seen += 1
        if len(self.pool) < POOL_LIMIT:
            self.raw.append(point)
            self.pool_scores.append(score)
            self.pool.append(self.scaled(point))
        else:
            # Reservoir sampling: a bounded, even-handed sample of the whole
            # season rather than only its most recent corner.
            spot = self.rng.randrange(self.seen)
            if spot < POOL_LIMIT:
                self.raw[spot] = point
                self.pool_scores[spot] = score
                self.pool[spot] = self.scaled(point)

        if self.n >= self.next_rescale:
            self._rescale()

    def _rescale(self):
        """Re-freeze the column statistics and restate the stored points."""
        width = self.width
        means = []
        scales = []
        for j in range(width):
            count = self.cnt[j]
            means.append(self.mean[j] if count else 0.0)
            if count > 1:
                variance = self.m2[j] / count
                spread = math.sqrt(variance) if variance > 0.0 else 0.0
            else:
                spread = 0.0
            scales.append(spread if spread > _TINY else 1.0)
        self.pool_means = means
        self.pool_scales = scales
        self.pool = [
            tuple((value - means[j]) / scales[j] for j, value in enumerate(point))
            for point in self.raw
        ]
        # Geometric schedule: a couple of dozen rescales over a whole season.
        self.next_rescale = max(32, int(self.n * 1.5))


# --------------------------------------------------------------------------
# "an empty model that knows only the header row"
# --------------------------------------------------------------------------

def start(names):
    """A model that has seen no batches yet, only the column names.

    `names` may be the header row itself or a whole table whose first row is
    the header.  Until the first scored batch arrives the model predicts 0
    and calls nothing worth sending to the panel.
    """
    return _Online(names)


# --------------------------------------------------------------------------
# "keep sharpening your sense as this season's scores come in"
# --------------------------------------------------------------------------

def learn(model, row):
    """The model after one more scored batch; updated in place, never refitted.

    Only running sums and a growing pool of past batches are touched, so the
    cost of a call does not depend on how long the season has been running.
    A row with no recorded panel score teaches nothing and is passed over.
    Returns the same model object, so `model = learn(model, row)` reads
    naturally either way.
    """
    if model is None:
        return model
    if row:
        model.observe(row)
    return model


# --------------------------------------------------------------------------
# "estimate the score from the lab sheet"
# --------------------------------------------------------------------------

def predict(model, row):
    """Predicted panel score for one batch, from what the model has seen.

    `row` may be a full table row -- its own score column, if it has one, is
    never read -- or just the lab readings padded to the same width.
    """
    if model is None or not row:
        return 0.0
    return float(model.estimate(model.readings(row)))


# --------------------------------------------------------------------------
# "is this one worth sending to the panel?"
# --------------------------------------------------------------------------

def worth(model, row):
    """True when the batch is predicted to score 6 or better.

    This is the call made as each batch comes off the line: it reads the lab
    sheet only, so it can be answered long before a panel sits.
    """
    if model is None or not row:
        return False
    estimate = predict(model, row)
    if model.direction < 0:
        return bool(estimate <= WORTH_SCORE)
    return bool(estimate >= WORTH_SCORE)
