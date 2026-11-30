"""Step 4: an online model for the batch coming off the line right now.

Two requests are answered here:

    start(names) -> model
    learn(model, row) -> model
    predict(model, row) -> float
    worth(model, row) -> bool

        "As each new batch comes off the line, tell me right away whether
        it's worth sending to the panel."

        "Keep sharpening your sense of what makes a good batch as this
        season's scores come in, without starting over."

The second request is the one that shapes the method.  Steps 2 and 3 keep
the whole cellar in memory and look at it again for every answer; that is
fine for a finished season, but here scores arrive one at a time and the
model is asked to improve on each one without rebuilding.  So this step
keeps no batches at all.  It keeps running *sufficient statistics* -- the
counts, sums, and cross-products of the lab readings and the panel score --
and one scored batch updates them in a fixed amount of work that does not
grow with how much the model has already seen:

    learn():   O(width^2) arithmetic, no pass over past batches, no stored rows
    predict(): O(width) arithmetic once the coefficients are solved

From those statistics a ridge-regularised linear fit of Quality+ on the lab
sheet is recovered exactly, as if it had been fitted on every batch seen so
far.  The fit is solved lazily: the solve is a single 22x22 linear system,
done once after a run of learn() calls and then reused by every predict()
until the next score arrives.  That is what makes the workload cheap -- the
1279 learn() calls and ~4,000 predict() calls of one split cost a small
fraction of a second, because the thirteen solves are over a matrix whose
size depends on the number of columns, never on the number of batches.

Why linear rather than the nearest-neighbour model of step 2: nearest
neighbours cannot answer "without starting over" honestly.  It has to hold
every past batch and re-measure distances to all of them on every
prediction, so its cost per answer grows all season.  A linear fit in
centred, standardised coordinates, with each reading's square added so a
reading can have a sweet spot rather than only a direction, carries the same
information in a fixed-size summary.

Which columns are inputs: every column except the one being predicted.
Alcohol- is a declared objective, but it is still a measurement off the lab
bench and it is on the sheet the moment the batch comes off the line.  Only
Quality+ comes from the panel, so only Quality+ is withheld from the inputs.
Nothing a predict() sees about a batch comes from the panel, so there is no
leak.
"""

import math

import step2

# A batch is worth sending to the panel at a predicted score of 6 or more.
WORTH_THRESHOLD = 6.0

# Ridge penalty, applied in standardised (correlation) coordinates so it
# means the same thing for every column.  The floor is a mild steady
# shrinkage; the width/n term is what carries the early season, when there
# are more coefficients than useful batches and an unpenalised fit would
# chase noise.
RIDGE_FLOOR = 0.01

# Below this many scored batches, report the running average score instead of
# a fit: a line through a handful of points says more about the handful than
# about the cellar.
MIN_FIT_ROWS = 8

EPS = 1e-12


def _header_of(names):
    """Accept either a header row or a full rows list for start()."""
    if names is None:
        return []
    if names and isinstance(names[0], (list, tuple)):
        names = names[0]
    return [str(name) for name in names]


def _cholesky_solve(matrix, rhs):
    """Solve a symmetric positive-definite system; None if it is not PD.

    The ridge penalty makes the system positive-definite, so a failure here
    means the statistics are degenerate and the caller should fall back to
    the running average rather than trust a solve.
    """
    n = len(rhs)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = lower[i]
        for j in range(i + 1):
            total = matrix[i][j]
            row_j = lower[j]
            for k in range(j):
                total -= row_i[k] * row_j[k]
            if i == j:
                if total <= 1e-10:
                    return None
                row_i[i] = math.sqrt(total)
            else:
                row_i[j] = total / lower[j][j]

    y = [0.0] * n
    for i in range(n):
        total = rhs[i]
        row_i = lower[i]
        for k in range(i):
            total -= row_i[k] * y[k]
        y[i] = total / row_i[i]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = y[i]
        for k in range(i + 1, n):
            total -= lower[k][i] * x[k]
        x[i] = total / lower[i][i]
    return x


class _Model(object):
    """Running summary of every scored batch seen so far.

    Holds no batches.  The state is:

        n                   batches learned
        sum_x, sum_xx       first and second moments of the expanded sheet
        sum_xy, sum_y       cross-moments with the panel score
        lo_y, hi_y          the range of scores the panel has actually given

    ``sum_xx`` is kept as a lower triangle, since it is symmetric.
    """

    def __init__(self, names):
        self.names = _header_of(names)
        self.goal_index, self.direction = step2._goal_index(self.names)

        # Input columns: the whole sheet except the score being predicted.
        if self.goal_index is None:
            self.cols = list(range(len(self.names)))
        else:
            self.cols = [i for i in range(len(self.names)) if i != self.goal_index]

        # Each reading contributes itself and its square, so the fit can
        # prefer a middling value instead of only "more" or "less".
        self.width = 2 * len(self.cols)

        self.n = 0
        self.sum_y = 0.0
        self.lo_y = None
        self.hi_y = None
        self.sum_x = [0.0] * self.width
        self.sum_xy = [0.0] * self.width
        self.sum_xx = [[0.0] * (i + 1) for i in range(self.width)]

        # Lazily solved fit, and the batch count it was solved at.
        self.coef = None
        self.base = None
        self.solved_at = -1

    # -- reading a sheet ----------------------------------------------------

    def _raw_mean(self, pos):
        """Running average of one reading, used only to fill a gap."""
        if self.n <= 0:
            return 0.0
        return self.sum_x[2 * pos] / self.n

    def expand(self, row):
        """Turn one sheet into the fit's input vector.

        A missing reading is filled with the running average of that column,
        which is the one value that pushes the prediction toward neither
        extreme.  The panel score is never read here.
        """
        vector = [0.0] * self.width
        for pos, i in enumerate(self.cols):
            value = None
            if row is not None and len(row) > i:
                value = step2._to_float(row[i])
            if value is None:
                value = self._raw_mean(pos)
            j = 2 * pos
            vector[j] = value
            vector[j + 1] = value * value
        return vector

    def own_score(self, row):
        """The panel score carried by a sheet, if it has one."""
        if row is None or self.goal_index is None:
            return None
        if len(row) <= self.goal_index:
            return None
        return step2._to_float(row[self.goal_index])

    # -- learning -----------------------------------------------------------

    def update(self, row):
        """Fold one scored batch into the running statistics."""
        target = self.own_score(row)
        if target is None:
            # Nothing to learn from an unscored sheet, and inventing a score
            # for it would teach the model its own guesses.
            return

        vector = self.expand(row)

        self.n += 1
        self.sum_y += target
        if self.lo_y is None or target < self.lo_y:
            self.lo_y = target
        if self.hi_y is None or target > self.hi_y:
            self.hi_y = target

        sum_x = self.sum_x
        sum_xy = self.sum_xy
        sum_xx = self.sum_xx
        for i in range(self.width):
            xi = vector[i]
            sum_x[i] += xi
            sum_xy[i] += xi * target
            row_i = sum_xx[i]
            for j in range(i + 1):
                row_i[j] += xi * vector[j]

        # The fit is now stale; it is re-solved on the next prediction.
        self.solved_at = -1

    # -- fitting ------------------------------------------------------------

    def _solve(self):
        """Recover the ridge fit from the running statistics.

        This is not a refit over past batches -- no batch is stored and none
        is revisited.  It is one linear solve over a matrix whose size is set
        by the number of columns, which is why it is affordable to redo
        whenever a new score has arrived.
        """
        self.solved_at = self.n
        self.coef = None
        self.base = self.sum_y / self.n if self.n else 0.0

        if self.n < MIN_FIT_ROWS or self.width == 0:
            return

        n = float(self.n)
        mean_y = self.sum_y / n
        means = [s / n for s in self.sum_x]

        # Centred scatter, then the standard deviation of each input.  Working
        # in standardised coordinates keeps total SO2 (hundreds) from
        # swamping density (about one) and makes one ridge value fair to all.
        spread = []
        for i in range(self.width):
            var = self.sum_xx[i][i] / n - means[i] * means[i]
            spread.append(math.sqrt(var) if var > EPS else 0.0)

        # A reading that has not varied yet carries no information; leave it
        # out of the system instead of dividing by its zero spread.
        active = [i for i in range(self.width) if spread[i] > 0.0]
        if not active:
            return

        size = len(active)
        matrix = [[0.0] * size for _ in range(size)]
        rhs = [0.0] * size
        for a, i in enumerate(active):
            si = spread[i]
            rhs[a] = (self.sum_xy[i] / n - means[i] * mean_y) / si
            for b in range(a + 1):
                j = active[b]
                hi, lo = (i, j) if i >= j else (j, i)
                cov = self.sum_xx[hi][lo] / n - means[i] * means[j]
                value = cov / (si * spread[j])
                matrix[a][b] = value
                matrix[b][a] = value

        penalty = RIDGE_FLOOR + self.width / n
        for a in range(size):
            matrix[a][a] += penalty

        weights = _cholesky_solve(matrix, rhs)
        if weights is None:
            return

        # Fold the standardising back into the coefficients so predict() is a
        # plain dot product on the raw sheet.
        coef = [0.0] * self.width
        shift = mean_y
        for a, i in enumerate(active):
            w = weights[a] / spread[i]
            coef[i] = w
            shift -= w * means[i]
        self.coef = coef
        self.base = shift

    def guess(self, row):
        """Predicted panel score for one sheet."""
        if self.n <= 0:
            # Nothing seen yet: the model has no opinion to offer, and an
            # invented one would be worse than admitting that.
            return 0.0
        if self.solved_at != self.n:
            self._solve()
        if self.coef is None:
            return float(self.base)

        vector = self.expand(row)
        total = self.base
        coef = self.coef
        for i in range(self.width):
            w = coef[i]
            if w:
                total += w * vector[i]

        # Hold the answer inside the range the panel has actually used.  A
        # line extended past the readings it was fitted on can return a 9 or
        # a 2 for a batch that is merely unusual, and the winemaker would be
        # acting on an extrapolation, not an estimate.
        if self.lo_y is not None and total < self.lo_y:
            return float(self.lo_y)
        if self.hi_y is not None and total > self.hi_y:
            return float(self.hi_y)
        return float(total)


def start(names):
    """An empty model that knows only the header row."""
    return _Model(names)


def learn(model, row):
    """Fold one newly scored batch into the model and return it.

    The model is updated in place in constant work: the running statistics
    absorb the batch, nothing is stored, and nothing earlier is revisited.
    The same object is returned so callers can write ``model = learn(...)``.
    """
    if model is None:
        return model
    model.update(row)
    return model


def predict(model, row):
    """Predicted Quality+ for one batch, from what the model has seen so far."""
    if model is None:
        return 0.0
    return float(model.guess(row))


def worth(model, row):
    """True if this batch looks worth the panel's time.

    The rule the winemaker gave: send it if the predicted score is 6 or
    better.  Because the prediction is held inside the range of scores the
    panel has really awarded, an early-season model with no 6 on record
    says no to everything -- which is the right answer while it still has
    nothing to go on.
    """
    return bool(predict(model, row) >= WORTH_THRESHOLD)
