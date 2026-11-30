"""Step 5: spend a tiny tasting budget well.

Data layout (the same as steps 1-4), with one difference that changes
everything:

    rows[0]  -> header, a list of column-name strings
    rows[1:] -> one list per batch, where the *goal* cells are ``'?'``

A column name ending in ``+`` is a goal to maximise, one ending in ``-`` a
goal to minimise; every other column is a plain lab reading.  Here the goals
(``Quality+``, ``Alcohol-``) are unknown until the panel tastes the batch:
``label(row)`` returns the same batch with its goals filled in, and each call
costs one tasting out of a budget of twenty.

Two requests are answered:

* ``taste(rows, label, budget)``  -- the batches to put in front of the panel
  this month, in the order they should be tasted.
* ``choose(rows, label, budget)`` -- the best batch found (high ``Quality+``,
  low ``Alcohol-``) for the same money.

Both are the same search; ``choose`` just reports its winner.

How twenty tastings are spent
-----------------------------
The lab readings of all 1279 batches are free -- only the panel's verdict
costs anything -- so the search leans on them hard:

1. *Look around first.*  About a third of the budget goes on a deliberately
   spread-out sample: the most representative batch (nearest the cellar's
   centre in standardised readings), then repeatedly whichever batch sits
   furthest from everything tasted so far.  No model can be trusted before
   this, and a spread sample is the cheapest way to meet every style of wine
   in the cellar once.
2. *Then follow the model, with a shrinking appetite for surprise.*  Each
   remaining tasting fits a small surrogate -- ridge regression blended with
   distance-weighted nearest neighbours, one pair per goal -- on the batches
   tasted so far, scores every untasted batch, and picks the most promising
   one, discounted by how far it sits from what has already been tasted.
   That exploration discount starts large and falls to zero, so the last few
   tastings are spent purely on the batches that look best.

"Promising" means close to the ideal corner: each goal is normalised against
the range the panel has actually produced (flipped so larger is better for
both), and the batch's distance to "all goals perfect" is minimised.  One
scalar covers both goals at once, which is what "scores high but stays low in
alcohol" asks for, and it needs no weights invented on the winemaker's
behalf.

Honesty
-------
A batch's own goals are never read before it is tasted -- they are ``'?'``,
so they cannot be.  The surrogate is fitted only on tasted batches, and the
goal ranges used for normalisation are the tasted ones too.

Cost
----
Per guided tasting: leave-one-out selection of the ridge penalty over at most
twenty tasted batches (a few hundred 11x11 solves) plus one scoring pass over
the ~1260 untasted batches.  Distances to the tasted set are kept as a
running minimum, so no pass is ever repeated.  A whole run is well under a
second; ``taste`` and ``choose`` together finish in a couple.
"""

import math

import step2

MAXIMISE = "+"
MINIMISE = "-"

#: Default tastings available.
BUDGET = 20

#: Share of the budget spent on the spread-out first look, and its floor.
INIT_FRACTION = 0.35
MIN_INIT = 4

#: Ridge penalties offered to leave-one-out selection.
LAMBDAS = (0.1, 1.0, 10.0, 100.0)

#: Weight of the nearest-neighbour half of the surrogate.
NEIGHBOUR_WEIGHT = 0.5
NEIGHBOURS = 3

#: How much novelty is worth at the start of the guided phase, in units of
#: the scalarised objective (which lives in 0..1).  It falls to zero.
EXPLORE_START = 0.45

_TINY = 1e-12


# ---------------------------------------------------------------- helpers


def _split(rows):
    """Return ``(header, data)`` with the header as plain strings."""
    if not rows:
        return [], []
    header = [str(name) for name in rows[0]]
    data = [row for row in rows[1:] if row is not None]
    return header, data


def _goals(header):
    """Return ``[(index, +1 or -1), ...]`` for the goal columns.

    The sign is the direction that counts as better, so a minimised goal can
    be treated exactly like a maximised one once multiplied through.
    """
    goals = []
    for i, name in enumerate(header):
        clean = name.strip()
        if clean.endswith(MAXIMISE):
            goals.append((i, 1.0))
        elif clean.endswith(MINIMISE):
            goals.append((i, -1.0))
    return goals


def _inputs(header, goals):
    """Columns usable as inputs: every column that is not a hidden goal."""
    hidden = set(index for index, _sign in goals)
    return [i for i in range(len(header)) if i not in hidden]


def _mean(values):
    return sum(values) / float(len(values)) if values else 0.0


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    middle = n // 2
    if not n:
        return 0.0
    if n % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


# ---------------------------------------------------------------- the search


class _Search(object):
    """One budgeted hunt through a cellar of untasted batches."""

    def __init__(self, rows):
        header, data = _split(rows)
        self.header = header
        self.data = data
        self.goals = _goals(header)
        self.columns = _inputs(header, self.goals)
        self.d = len(self.columns)
        self.X = self._standardise()

    # ------------------------------------------------------------ readings

    def _standardise(self):
        """Every batch's lab readings, z-scored over the whole cellar.

        The readings of untasted batches are free, so the scaling can use all
        1279 of them: no single wide-ranging reading then decides who counts
        as similar to whom.  A missing reading becomes that column's median.
        """
        raw = [[step2._value(row, i) for i in self.columns] for row in self.data]
        fills, centres, scales = [], [], []
        for k in range(self.d):
            seen = [r[k] for r in raw if r[k] is not None]
            fills.append(_median(seen) if seen else 0.0)
        for k in range(self.d):
            column = [r[k] if r[k] is not None else fills[k] for r in raw]
            mean = _mean(column)
            var = _mean([(v - mean) ** 2 for v in column])
            centres.append(mean)
            scales.append(math.sqrt(var) if var > _TINY else 1.0)
        self.fills, self.centres, self.scales = fills, centres, scales

        out = []
        for r in raw:
            out.append(
                [
                    ((r[k] if r[k] is not None else fills[k]) - centres[k]) / scales[k]
                    for k in range(self.d)
                ]
            )
        return out

    def _goal_values(self, row):
        """A tasted batch's goals, flipped so larger is always better.

        ``None`` if the panel's verdict is still unreadable, in which case the
        batch teaches the surrogate nothing.
        """
        values = []
        for index, sign in self.goals:
            value = step2._value(row, index)
            if value is None:
                return None
            values.append(sign * value)
        return values

    # ------------------------------------------------------- the objective

    def _ranges(self, tasted):
        """Per-goal (low, high) over the batches tasted so far."""
        lows, highs = [], []
        for g in range(len(self.goals)):
            column = [values[g] for _index, values in tasted]
            if column:
                lows.append(min(column))
                highs.append(max(column))
            else:
                lows.append(0.0)
                highs.append(0.0)
        return lows, highs

    def _distance_to_ideal(self, values, lows, highs):
        """How far a batch sits from "every goal perfect"; lower is better.

        Each goal is normalised against the range the panel has produced, so
        the two goals are comparable without inventing weights, and a batch
        only wins by being good on both at once.
        """
        if not self.goals:
            return 0.0
        total = 0.0
        for g in range(len(self.goals)):
            span = highs[g] - lows[g]
            if span <= _TINY:
                norm = 0.5  # a goal that never varies carries no information
            else:
                norm = (values[g] - lows[g]) / span
                if norm < 0.0:
                    norm = 0.0
                elif norm > 1.0:
                    norm = 1.0
            total += (1.0 - norm) ** 2
        return math.sqrt(total / len(self.goals))

    # ------------------------------------------------------- the surrogate

    def _ridge(self, X, y, lam, centre):
        """Penalised least squares on centred inputs; ``(weights, intercept)``."""
        d = len(centre)
        mean_y = _mean(y)
        if not d:
            return [], mean_y
        gram = [[0.0] * d for _ in range(d)]
        rhs = [0.0] * d
        for xi, yi in zip(X, y):
            dy = yi - mean_y
            for a in range(d):
                xa = xi[a] - centre[a]
                if xa:
                    rhs[a] += xa * dy
                    row = gram[a]
                    for b in range(a, d):
                        row[b] += xa * (xi[b] - centre[b])
        for a in range(d):
            for b in range(a + 1, d):
                gram[b][a] = gram[a][b]
            gram[a][a] += lam
        weights = step2._solve(gram, rhs)
        if weights is None:
            weights = [0.0] * d
        return weights, mean_y

    def _pick_lam(self, X, y):
        """Leave-one-out choice of penalty.

        With a dozen readings and a handful of tastings the fit is wildly
        under-determined, so how hard to shrink it matters more than anything
        else in the surrogate.  Leave-one-out is affordable at this size and
        spends no tastings.
        """
        n = len(y)
        if n < 5 or not self.d:
            return LAMBDAS[-1]  # too little to judge on: shrink hard
        best, best_error = LAMBDAS[-1], None
        for lam in LAMBDAS:
            total = 0.0
            for h in range(n):
                others_x = X[:h] + X[h + 1 :]
                others_y = y[:h] + y[h + 1 :]
                centre = [_mean([r[k] for r in others_x]) for k in range(self.d)]
                weights, intercept = self._ridge(others_x, others_y, lam, centre)
                guess = intercept + sum(
                    weights[k] * (X[h][k] - centre[k]) for k in range(self.d)
                )
                total += abs(guess - y[h])
            if best_error is None or total < best_error - _TINY:
                best, best_error = lam, total
        return best

    def _fit(self, tasted):
        """One ridge per goal, fitted on the tasted batches only."""
        X = [self.X[index] for index, _values in tasted]
        models = []
        for g in range(len(self.goals)):
            y = [values[g] for _index, values in tasted]
            if not self.d:
                models.append(([], _mean(y), []))
                continue
            lam = self._pick_lam(X, y)
            centre = [_mean([r[k] for r in X]) for k in range(self.d)]
            weights, intercept = self._ridge(X, y, lam, centre)
            models.append((weights, intercept, centre))
        return models

    def _ridge_values(self, models, vector):
        out = []
        for weights, intercept, centre in models:
            total = intercept
            for k in range(len(weights)):
                w = weights[k]
                if w:
                    total += w * (vector[k] - centre[k])
            out.append(total)
        return out

    def _neighbour_values(self, tasted, vector):
        """Distance-weighted goals of the nearest tasted batches.

        The straight-line half of the surrogate misses the local lumps that
        decide a cellar; neighbours catch them, so the two are averaged.
        """
        count = len(self.goals)
        if not tasted or not count:
            return [0.0] * count
        distances = []
        for index, values in tasted:
            xi = self.X[index]
            total = 0.0
            for a, b in zip(xi, vector):
                diff = a - b
                total += diff * diff
            distances.append((total, values))
        distances.sort(key=lambda pair: pair[0])
        out = [0.0] * count
        weight_sum = 0.0
        for d2, values in distances[: min(NEIGHBOURS, len(distances))]:
            weight = 1.0 / (math.sqrt(d2) + 1e-6)
            weight_sum += weight
            for g in range(count):
                out[g] += weight * values[g]
        if weight_sum:
            out = [v / weight_sum for v in out]
        return out

    # ------------------------------------------------------------- picking

    def _distance(self, i, j):
        total = 0.0
        for a, b in zip(self.X[i], self.X[j]):
            diff = a - b
            total += diff * diff
        return math.sqrt(total)

    def _update_near(self, near, index):
        """Refresh every batch's distance to the nearest tasted batch."""
        for i in range(len(near)):
            d = self._distance(i, index)
            if d < near[i]:
                near[i] = d

    def _spread_pick(self, is_tasted, near, any_tasted):
        """The first look: the most typical batch, then the most unlike-anything."""
        best, best_key = None, None
        for i in range(len(self.data)):
            if is_tasted[i]:
                continue
            if any_tasted:
                key = -near[i]  # furthest from everything tasted so far
            else:
                key = sum(v * v for v in self.X[i])  # nearest the cellar's centre
            if best_key is None or key < best_key:
                best, best_key = i, key
        return best

    def _guided_pick(self, is_tasted, near, tasted, done, budget, n_init):
        """The most promising untasted batch, with a fading taste for novelty."""
        lows, highs = self._ranges(tasted)
        models = self._fit(tasted)

        guided_total = max(1, budget - n_init)
        guided_done = done - n_init
        share = 1.0 - (guided_done / float(guided_total))
        if share < 0.0:
            share = 0.0
        beta = EXPLORE_START * share

        far = 0.0
        for i in range(len(self.data)):
            if not is_tasted[i] and near[i] > far:
                far = near[i]
        if far <= _TINY:
            far = 1.0

        best, best_key = None, None
        for i in range(len(self.data)):
            if is_tasted[i]:
                continue
            vector = self.X[i]
            straight = self._ridge_values(models, vector)
            if NEIGHBOUR_WEIGHT > 0.0:
                local = self._neighbour_values(tasted, vector)
                values = [
                    (1.0 - NEIGHBOUR_WEIGHT) * straight[g] + NEIGHBOUR_WEIGHT * local[g]
                    for g in range(len(self.goals))
                ]
            else:
                values = straight
            key = self._distance_to_ideal(values, lows, highs) - beta * (near[i] / far)
            if best_key is None or key < best_key:
                best, best_key = i, key
        return best

    # --------------------------------------------------------------- the run

    def run(self, label, budget):
        """Taste up to ``budget`` batches; return them in the order tasted."""
        n = len(self.data)
        if n == 0 or label is None:
            return []
        try:
            budget = int(budget)
        except (TypeError, ValueError):
            budget = BUDGET
        if budget <= 0:
            return []
        if budget > n:
            budget = n

        n_init = max(MIN_INIT, int(round(budget * INIT_FRACTION)))
        if n_init > budget:
            n_init = budget

        is_tasted = [False] * n
        near = [float("inf")] * n
        tasted = []   # (row index, signed goal values) -- the surrogate's data
        out = []      # the labelled rows, in tasting order

        for done in range(budget):
            if done < n_init or not tasted or not self.goals:
                index = self._spread_pick(is_tasted, near, done > 0)
            else:
                index = self._guided_pick(is_tasted, near, tasted, done, budget, n_init)
            if index is None:
                break

            row = self.data[index]
            got = label(row)                      # one tasting, the only cost
            if not isinstance(got, (list, tuple)):
                got = row
            got = list(got)

            is_tasted[index] = True
            out.append(got)
            values = self._goal_values(got)
            if values is not None:
                tasted.append((index, values))
            self._update_near(near, index)

        self.tasted = tasted
        return out

    def best(self, rows_out):
        """The tasted batch closest to the ideal corner, earliest wins ties."""
        if not rows_out:
            return None
        scored = []
        for row in rows_out:
            values = self._goal_values(row)
            if values is not None:
                scored.append((row, values))
        if not scored:
            return rows_out[0]
        lows, highs = self._ranges([(0, values) for _row, values in scored])
        best_row, best_key = None, None
        for row, values in scored:
            key = self._distance_to_ideal(values, lows, highs)
            if best_key is None or key < best_key:
                best_row, best_key = row, key
        return best_row


# ---------------------------------------------------------------- answers


def taste(rows, label, budget=BUDGET):
    """The batches to put in front of the panel, in the order to taste them.

    At most ``budget`` tastings are spent: a spread-out first look so no
    style of wine in the cellar goes unseen, then model-guided picks that
    chase high ``Quality+`` and low ``Alcohol-`` together, growing greedier
    as the budget runs down.  The returned rows are the labelled ones, so the
    panel's verdicts come back with them.
    """
    return _Search(rows).run(label, budget)


def choose(rows, label, budget=BUDGET):
    """The best batch found -- high ``Quality+``, low ``Alcohol-`` -- on ``budget`` tastings.

    The same search as ``taste``; what comes back is its winner, the tasted
    batch sitting closest to "both goals as good as the panel has ever shown
    them".  ``None`` only if there was nothing to taste.
    """
    search = _Search(rows)
    return search.best(search.run(label, budget))
