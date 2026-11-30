"""Step 6: explain the scores -- what matters, and what is going wrong.

Data layout (the same as steps 1-5):

    rows[0]  -> header, a list of column-name strings
    rows[1:] -> one list of numbers per batch

A column name ending in ``+`` is a goal to maximise, one ending in ``-`` a
goal to minimise; every other column is a plain lab reading.

Two requests are answered:

* ``blame(train, k=3)`` -- the two or three lab readings that matter most for
  whether a batch scores well, most important first.
* ``dragging(train)``   -- for the poor batches (``Quality+`` below 6), the
  readings that sit too high or too low, worst first.

Only lab readings are ever named
--------------------------------
A goal column is never an answer and never an input here.  ``Quality+`` is
the thing being explained, and ``Alcohol-`` is the winemaker's *other* goal,
not a knob on the bench: naming it would be answering a different question,
and feeding it to the model would mask the readings that are being asked
about (alcohol is the strongest single correlate of quality in a cellar like
this, so it would soak up the credit).  So every model below is fitted on the
plain lab readings alone.

How "matters most" is decided
-----------------------------
No single importance measure is trustworthy on its own: a correlation misses
threshold effects, a regression coefficient misreads two readings that move
together, and a permutation test is noisy.  Four cheap and deliberately
different measures are taken, each column is ranked by each of them, and the
average rank decides the order:

1. *Spearman* |rho| against ``Quality+`` -- any monotone relationship,
   immune to outliers and to the units of the reading.
2. *Best single split* -- the share of the score's spread that one cut in
   this reading explains, which catches "fine until it crosses a line"
   effects that no correlation sees.
3. *Ridge coefficient* on standardised readings, penalty chosen by 5-fold
   cross-validation -- a multivariate view, so a reading that is merely a
   stand-in for another is not credited twice.
4. *Permutation importance* -- shuffle one reading among held-out batches and
   measure how much worse a ridge-plus-nearest-neighbour model predicts.
   This is the only measure that asks what the reading is worth *given* all
   the others, including through interactions.

Agreement across four such different views is what makes a top-three worth
reporting; a reading that only one of them likes falls down the list.

How "dragging them down" is decided
-----------------------------------
The poor batches (``Quality+`` < 6) are compared with the rest of the cellar,
reading by reading, using Cliff's delta: the chance that a poor batch reads
higher than a good one, minus the chance it reads lower.  That is a rank
statistic, so it needs no assumption about the shape of the readings and
cannot be swung by one mis-keyed cell, and its sign says which way the
reading is out of place -- ``'high'`` or ``'low'``.  Readings closer than a
small effect (``MIN_EFFECT``) are not reported at all: they are not out of
place, and listing them would bury the ones that are.

The ones that are out of place are then ordered by that displacement
weighted by the reading's importance from ``blame``, because a reading that
differs between poor and good batches but has no bearing on the score is a
symptom, not a cause.  The two answers therefore tell one consistent story.

Cost
----
``blame`` and ``dragging`` share one cached build per ``train`` list.  That
build is: four ranking passes and one stump scan per reading (O(n log n)
each), 25 small cross-validation fits read out of pre-computed normal
equations, and a permutation test capped at ``EVAL_CAP`` held-out batches
against ``REF_CAP`` neighbours.  For the 1279-row cellar that is a few
seconds all told, and the second of the two calls is free.
"""

import heapq
import math
import random

import step2

MAXIMISE = "+"
MINIMISE = "-"

#: A batch scoring below this is a "poor" batch (the winemaker's own line).
POOR_BELOW = 6.0

#: Ridge penalties offered to cross-validation (on standardised readings,
#: with the normal equations divided by the row count, so these are
#: comparable across cellars of different sizes).
LAMBDAS = (0.001, 0.01, 0.1, 1.0, 10.0)
CV_FOLDS = 5

#: The nearest-neighbour half of the permutation model.
KNN_K = 10
#: Weight of that half; the rest is the ridge.
BLEND = 0.5

#: Permutation test: skipped below this many scored batches (too noisy to
#: mean anything), and capped above these sizes so the cost stays bounded.
PERM_MIN_ROWS = 40
PERM_REPEATS = 2
PERM_HOLDOUT = 0.3
EVAL_CAP = 250
REF_CAP = 300

#: A single split must leave at least this much on each side to count.
MIN_LEAF_FRACTION = 0.05
MIN_LEAF = 5

#: Cliff's delta below this counts as "not out of place" -- a small effect by
#: the usual convention, and the point where reporting a reading stops
#: helping anyone.
MIN_EFFECT = 0.10

#: Floor on the importance weight in ``dragging``, so that a reading which is
#: badly displaced still gets reported even if it is not a top driver.
WEIGHT_FLOOR = 0.25

SEED = 606
_TINY = 1e-12


# ---------------------------------------------------------------- helpers


def _split(rows):
    """Return ``(header, data)`` with the header as plain strings."""
    if not rows:
        return [], []
    header = [str(name) for name in rows[0]]
    data = [row for row in rows[1:] if row is not None]
    return header, data


def _mean(values):
    return sum(values) / float(len(values)) if values else 0.0


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return 0.0
    middle = n // 2
    if n % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _lab_indices(header):
    """Columns that are plain lab readings: not a ``+`` goal, not a ``-`` goal."""
    out = []
    for i, name in enumerate(header):
        clean = name.strip()
        if clean.endswith(MAXIMISE) or clean.endswith(MINIMISE):
            continue
        out.append(i)
    return out


def _ranks(values):
    """Ranks of ``values`` from 1 up, tied values sharing their average rank."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        shared = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = shared
        i = j + 1
    return ranks


def _pearson(xs, ys):
    """Pearson correlation; 0.0 when either side never varies."""
    n = len(xs)
    if n < 2:
        return 0.0
    mx, my = _mean(xs), _mean(ys)
    sxy = sxx = syy = 0.0
    for x, y in zip(xs, ys):
        dx, dy = x - mx, y - my
        sxy += dx * dy
        sxx += dx * dx
        syy += dy * dy
    if sxx <= _TINY or syy <= _TINY:
        return 0.0
    return sxy / math.sqrt(sxx * syy)


def _spearman(xs, ys):
    """Rank correlation -- any monotone relationship, whatever its shape."""
    return _pearson(_ranks(xs), _ranks(ys))


def _stump_gain(xs, ys):
    """Share of the score's spread explained by the best single cut in ``xs``.

    One pass over the readings in sorted order, with running sums, so this is
    O(n log n) per reading and catches "fine until it crosses a line"
    behaviour that a correlation cannot see.
    """
    n = len(xs)
    if n < 2:
        return 0.0
    pairs = sorted(zip(xs, ys))
    total = 0.0
    total_sq = 0.0
    for _x, y in pairs:
        total += y
        total_sq += y * y
    whole = total_sq - total * total / float(n)
    if whole <= _TINY:
        return 0.0  # every batch scored the same: nothing to explain

    min_leaf = max(MIN_LEAF, int(n * MIN_LEAF_FRACTION))
    if n < 2 * min_leaf:
        return 0.0

    left = 0.0
    left_sq = 0.0
    best = None
    for i in range(n - 1):
        x, y = pairs[i]
        left += y
        left_sq += y * y
        count = i + 1
        if count < min_leaf or n - count < min_leaf:
            continue
        if pairs[i + 1][0] == x:
            continue  # a cut has to fall between two different readings
        right = total - left
        right_sq = total_sq - left_sq
        error = (left_sq - left * left / float(count)) + (
            right_sq - right * right / float(n - count)
        )
        if best is None or error < best:
            best = error
    if best is None:
        return 0.0
    gain = (whole - best) / whole
    return gain if gain > 0.0 else 0.0


def _cliffs_delta(poor_values, good_values):
    """P(poor reads higher) - P(poor reads lower), ties counted as half.

    A rank statistic in -1..1: positive means the poor batches read high on
    this bench, negative means they read low.
    """
    np_ = len(poor_values)
    ng = len(good_values)
    if not np_ or not ng:
        return 0.0
    combined = list(poor_values) + list(good_values)
    ranks = _ranks(combined)
    rank_sum = sum(ranks[:np_])
    u = rank_sum - np_ * (np_ + 1) / 2.0
    return 2.0 * u / float(np_ * ng) - 1.0


def _rank_positions(scores):
    """Competition ranks (1 = best) over a list of scores, ties averaged."""
    n = len(scores)
    order = sorted(range(n), key=lambda i: -scores[i])
    out = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        shared = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            out[order[t]] = shared
        i = j + 1
    return out


# ------------------------------------------------------------- the analysis


class _Explainer(object):
    """Everything steps 6 learns from one ``train`` list, built once.

    Reuses step 2's reading of the header (which column the panel score is)
    and of a single cell, so the six steps can never disagree about what is
    being explained.
    """

    def __init__(self, train):
        self.train = train  # keeps the list alive, so id() stays meaningful
        header, data = _split(train)
        self.header = header
        self.labs = _lab_indices(header)
        self.target = step2._target_index(header) if header else None
        self.order = list(self.labs)
        self.weights = dict((c, 1.0) for c in self.labs)
        self.ready = False

        if self.target is None or not self.labs:
            return  # no panel score, or no lab readings: nothing to explain

        # Only batches with a readable panel score can teach us anything.
        raw = []
        y = []
        for row in data:
            score = step2._value(row, self.target)
            if score is None:
                continue
            raw.append([step2._value(row, i) for i in self.labs])
            y.append(score)
        if len(y) < 2:
            return

        self.y = y
        self.m = len(self.labs)
        self.X = self._standardise(raw)
        self.ready = True

        self._rank_readings()
        self._split_cellar()

    # ------------------------------------------------------------ readings

    def _standardise(self, raw):
        """Readings z-scored column by column, missing ones filled with the median.

        Standardising matters twice over: it puts the ridge coefficients on
        one scale so they can be compared, and it stops a single wide-ranging
        reading from deciding which batches count as similar.
        """
        m = self.m
        n = len(raw)
        fills = []
        for k in range(m):
            seen = [r[k] for r in raw if r[k] is not None]
            fills.append(_median(seen) if seen else 0.0)
        centres = []
        scales = []
        columns = []
        for k in range(m):
            column = [r[k] if r[k] is not None else fills[k] for r in raw]
            mean = _mean(column)
            var = _mean([(v - mean) ** 2 for v in column])
            centres.append(mean)
            scales.append(math.sqrt(var) if var > _TINY else 1.0)
            columns.append(column)
        self.fills, self.centres, self.scales = fills, centres, scales
        return [
            [(columns[k][i] - centres[k]) / scales[k] for k in range(m)]
            for i in range(n)
        ]

    def _column(self, a, positions=None):
        if positions is None:
            return [row[a] for row in self.X]
        return [self.X[i][a] for i in positions]

    # ------------------------------------------------------- ridge plumbing

    def _normal_equations(self, X, y):
        """Centred, row-count-normalised normal equations for a ridge fit.

        Built once per training subset and reused for every penalty, which is
        what makes the cross-validation below cheap.
        """
        n = len(y)
        d = len(X[0]) if X else 0
        mean_y = _mean(y)
        if not n or not d:
            return [], [], [0.0] * d, mean_y
        mu = [0.0] * d
        for xi in X:
            for a in range(d):
                mu[a] += xi[a]
        mu = [v / float(n) for v in mu]

        gram = [[0.0] * d for _ in range(d)]
        rhs = [0.0] * d
        for xi, yi in zip(X, y):
            dy = yi - mean_y
            centred = [xi[a] - mu[a] for a in range(d)]
            for a in range(d):
                xa = centred[a]
                if xa:
                    rhs[a] += xa * dy
                    row = gram[a]
                    for b in range(a, d):
                        row[b] += xa * centred[b]
        for a in range(d):
            for b in range(a + 1, d):
                gram[a][b] /= float(n)
                gram[b][a] = gram[a][b]
            gram[a][a] /= float(n)
            rhs[a] /= float(n)
        return gram, rhs, mu, mean_y

    def _fit(self, equations, lam):
        """Solve one penalised system; ``(weights, intercept, means)``."""
        gram, rhs, mu, mean_y = equations
        d = len(rhs)
        if not d:
            return [], mean_y, mu
        penalised = [list(row) for row in gram]
        for a in range(d):
            penalised[a][a] += lam
        weights = step2._solve(penalised, rhs)
        if weights is None:
            weights = [0.0] * d
        return weights, mean_y, mu

    def _ridge_predict(self, weights, intercept, mu, vector):
        total = intercept
        for a in range(len(weights)):
            w = weights[a]
            if w:
                total += w * (vector[a] - mu[a])
        return total

    def _pick_lam(self, X, y):
        """Cross-validated penalty: how hard to shrink is the real choice here."""
        n = len(y)
        if n < 2 * CV_FOLDS:
            return LAMBDAS[-1]  # too little to judge on: shrink hard
        folds = [i % CV_FOLDS for i in range(n)]
        prepared = []
        for fold in range(CV_FOLDS):
            inside = [i for i in range(n) if folds[i] != fold]
            outside = [i for i in range(n) if folds[i] == fold]
            if not inside or not outside:
                continue
            equations = self._normal_equations(
                [X[i] for i in inside], [y[i] for i in inside]
            )
            prepared.append((equations, outside))
        if not prepared:
            return LAMBDAS[-1]

        best, best_error = LAMBDAS[-1], None
        for lam in LAMBDAS:
            total = 0.0
            count = 0
            for equations, outside in prepared:
                weights, intercept, mu = self._fit(equations, lam)
                for i in outside:
                    guess = self._ridge_predict(weights, intercept, mu, X[i])
                    total += abs(guess - y[i])
                    count += 1
            error = total / count if count else float("inf")
            if best_error is None or error < best_error - _TINY:
                best, best_error = lam, error
        return best

    def _knn_value(self, squared, y_ref, fallback):
        """Distance-weighted average of the nearest tasted-and-scored batches."""
        limit = len(y_ref)
        k = KNN_K if KNN_K < limit else limit
        if k <= 0:
            return fallback
        weight_sum = 0.0
        value_sum = 0.0
        for d2, score in heapq.nsmallest(k, zip(squared, y_ref)):
            if d2 < 0.0:
                d2 = 0.0  # rounding, not geometry
            weight = 1.0 / (math.sqrt(d2) + 1e-6)
            weight_sum += weight
            value_sum += weight * score
        return value_sum / weight_sum if weight_sum > 0.0 else fallback

    # -------------------------------------------------------- the measures

    def _permutation_scores(self):
        """How much worse predictions get when one reading is shuffled.

        The model is a ridge blended with distance-weighted neighbours, fitted
        on one part of the cellar and scored on a held-out part, so a reading
        is credited only for what it adds *given* the others -- interactions
        included.  Distances to the reference batches are computed once and
        then corrected one dimension at a time, which is what keeps the test
        affordable in plain Python.
        """
        n = len(self.y)
        if n < PERM_MIN_ROWS or not self.m:
            return None

        rng = random.Random(SEED)
        shuffled = list(range(n))
        rng.shuffle(shuffled)
        cut = int(round(n * (1.0 - PERM_HOLDOUT)))
        cut = max(self.m + 2, min(n - 5, cut))
        if cut <= 1 or cut >= n:
            return None

        fit_rows = shuffled[:cut]
        hold_rows = shuffled[cut:]
        if len(hold_rows) > EVAL_CAP:
            hold_rows = hold_rows[:EVAL_CAP]
        ref_rows = fit_rows if len(fit_rows) <= REF_CAP else fit_rows[:REF_CAP]

        Xf = [self.X[i] for i in fit_rows]
        yf = [self.y[i] for i in fit_rows]
        lam = self._pick_lam(Xf, yf)
        weights, intercept, mu = self._fit(self._normal_equations(Xf, yf), lam)

        Xe = [self.X[i] for i in hold_rows]
        ye = [self.y[i] for i in hold_rows]
        Xr = [self.X[i] for i in ref_rows]
        yr = [self.y[i] for i in ref_rows]
        fallback = _mean(yf)
        m = self.m
        rounds = len(Xe)
        refs = len(Xr)

        ridge_base = [self._ridge_predict(weights, intercept, mu, x) for x in Xe]
        base_d2 = []
        for xi in Xe:
            row = []
            for xj in Xr:
                total = 0.0
                for a in range(m):
                    diff = xi[a] - xj[a]
                    total += diff * diff
                row.append(total)
            base_d2.append(row)

        base_error = 0.0
        for i in range(rounds):
            local = self._knn_value(base_d2[i], yr, fallback)
            blended = BLEND * local + (1.0 - BLEND) * ridge_base[i]
            base_error += abs(blended - ye[i])
        base_error = base_error / rounds if rounds else 0.0

        scores = [0.0] * m
        for a in range(m):
            ref_column = [xj[a] for xj in Xr]
            own_column = [xi[a] for xi in Xe]
            lift = 0.0
            for _repeat in range(PERM_REPEATS):
                permuted = list(own_column)
                rng.shuffle(permuted)
                error = 0.0
                for i in range(rounds):
                    swapped = permuted[i]
                    original = own_column[i]
                    row = base_d2[i]
                    if swapped == original:
                        squared = row
                    else:
                        squared = [
                            row[j]
                            - (original - ref_column[j]) ** 2
                            + (swapped - ref_column[j]) ** 2
                            for j in range(refs)
                        ]
                    local = self._knn_value(squared, yr, fallback)
                    straight = ridge_base[i] + weights[a] * (swapped - original)
                    blended = BLEND * local + (1.0 - BLEND) * straight
                    error += abs(blended - ye[i])
                lift += (error / rounds if rounds else 0.0) - base_error
            value = lift / float(PERM_REPEATS)
            scores[a] = value if value > 0.0 else 0.0
        return scores

    def _rank_readings(self):
        """Average the four measures' rankings into one order of importance."""
        m = self.m
        y = self.y

        monotone = []
        splits = []
        for a in range(m):
            column = self._column(a)
            monotone.append(abs(_spearman(column, y)))
            splits.append(_stump_gain(column, y))

        equations = self._normal_equations(self.X, y)
        lam = self._pick_lam(self.X, y)
        weights, _intercept, _mu = self._fit(equations, lam)
        coefficients = [abs(w) for w in weights] if weights else [0.0] * m

        measures = [monotone, splits, coefficients]
        permuted = self._permutation_scores()
        if permuted is not None:
            measures.append(permuted)

        ranks = [_rank_positions(measure) for measure in measures]
        shares = []
        for measure in measures:
            top = max(measure) if measure else 0.0
            if top <= _TINY:
                shares.append([0.0] * m)
            else:
                shares.append([v / top for v in measure])

        composite_rank = [
            _mean([table[a] for table in ranks]) for a in range(m)
        ]
        composite_score = [
            _mean([table[a] for table in shares]) for a in range(m)
        ]

        # Average rank first; the averaged normalised score breaks ties, then
        # header order, so the answer is stable run to run.
        positions = sorted(
            range(m),
            key=lambda a: (composite_rank[a], -composite_score[a], a),
        )
        self.order = [self.labs[a] for a in positions]

        low = min(composite_score)
        high = max(composite_score)
        span = high - low
        for a in range(m):
            if span <= _TINY:
                self.weights[self.labs[a]] = 1.0
            else:
                self.weights[self.labs[a]] = (composite_score[a] - low) / span

    # ----------------------------------------------------- poor vs the rest

    def _split_cellar(self):
        self.poor = [i for i, score in enumerate(self.y) if score < POOR_BELOW]
        self.good = [i for i, score in enumerate(self.y) if score >= POOR_BELOW]


# ------------------------------------------------------- one-slot cache


_CACHED = None


def _explainer(train):
    """Build (or reuse) the analysis for ``train``.

    ``blame`` and ``dragging`` are each called once on the same list, so the
    second of the two is free.  Cached against the list's identity, exactly as
    the earlier steps cache theirs; holding a reference keeps that identity
    from being recycled.
    """
    global _CACHED
    if _CACHED is not None and _CACHED.train is train and len(_CACHED.train) == len(train):
        return _CACHED
    _CACHED = _Explainer(train)
    return _CACHED


# ---------------------------------------------------------------- answers


def blame(train, k=3):
    """The ``k`` lab readings that matter most for ``Quality+``, best first.

    Never a goal column: the answer is always a bench reading the winemaker
    can act on, which is what the question asks for.  The order is the
    average of four independent importance rankings (rank correlation, best
    single split, cross-validated ridge coefficient, held-out permutation
    importance), so a reading has to look important from more than one angle
    to reach the top.
    """
    explainer = _explainer(train)
    try:
        k = int(k)
    except (TypeError, ValueError):
        k = 3
    if k <= 0:
        return []
    names = [explainer.header[c] for c in explainer.order]
    return names[:k]


def dragging(train):
    """Readings that are out of place in the poor batches, worst first.

    Returns ``[(column name, 'high'), (column name, 'low'), ...]`` where
    ``'high'`` means the poor batches (``Quality+`` below 6) read higher on
    that bench than the rest of the cellar, and ``'low'`` that they read
    lower.  Only readings displaced by at least a small effect appear, and
    the order weights that displacement by the reading's importance from
    ``blame`` -- a reading that differs but does not move the score is a
    coincidence, not a cause.
    """
    explainer = _explainer(train)
    if not explainer.ready:
        return []
    poor = explainer.poor
    if not poor:
        return []  # no poor batches: nothing is dragging anything down

    good = explainer.good
    out = []
    for a, column_index in enumerate(explainer.labs):
        if good:
            effect = _cliffs_delta(
                explainer._column(a, poor), explainer._column(a, good)
            )
        else:
            # Every batch is a poor one, so there is nothing to compare
            # against: fall back to which way the reading tracks the score
            # inside the poor group.  A reading that rises as quality falls
            # is reading high.
            effect = -_spearman(
                explainer._column(a, poor), [explainer.y[i] for i in poor]
            )
        size = abs(effect)
        if size < MIN_EFFECT:
            continue
        weight = explainer.weights.get(column_index, 1.0)
        strength = size * (WEIGHT_FLOOR + (1.0 - WEIGHT_FLOOR) * weight)
        direction = "high" if effect > 0.0 else "low"
        out.append((strength, size, column_index, direction))

    out.sort(key=lambda item: (-item[0], -item[1], item[2]))
    return [(explainer.header[c], direction) for _s, _z, c, direction in out]
