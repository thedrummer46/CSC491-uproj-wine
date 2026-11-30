"""Step 5: choosing what to taste, for the winemaker's assistant.

The last two requests from the cellar, and the first ones where the assistant
spends something real:

* "The panel can only taste 20 batches this month.  Which 20 should they
  taste to find our best wine?"  -> ``taste(rows, label, budget=20)``
* "Find me a batch that scores high but stays low in alcohol, while tasting
  as few batches as possible."  -> ``choose(rows, label, budget=20)``

In this step the goal cells (``Alcohol-``, ``Quality+``) of every data row
read ``'?'`` until the batch is tasted.  ``label(row)`` hands back the same
batch with its goals filled in, and every call is one of the panel's tastings,
so the budget is the whole problem: the lab readings are free, the goals are
not.

How the budget is spent
-----------------------
First a handful of batches that between them cover the cellar -- the row
nearest each k-means centre of the standardised lab sheets -- because with
nothing tasted there is nothing to be clever with, and tasting five similar
batches teaches almost as little as tasting one.

After that, one batch at a time.  A Gaussian process per goal column is
fitted to the tastings so far (a few points, so this is instant) and asked for
a mean and an honest uncertainty on every untasted batch.  The two goals are
sign-corrected so higher is always better, normalised against what has been
tasted, and combined the way the winemaker asks for them -- not by adding them
up, which would happily return the strongest wine in the cellar at fifteen
percent, but by an augmented Chebyshev scalarisation, whose best batch is one
that is good on *both* counts at once.  The next tasting is the batch with the
largest Monte-Carlo expected improvement on that score: the batch whose
tasting is most likely to beat the best we already hold, which naturally
tastes an uncertain batch when uncertainty is where the gain is and a
promising one when it is not.

The two requests differ only in which part of the trade-off the budget buys:

* ``taste`` re-draws the goal weights each round, so the panel's 20 batches
  sweep the whole frontier -- the best wine outright, the best low-alcohol
  wine, and the ground in between -- which is what "find our best wine" asks
  of a month of tastings.
* ``choose`` keeps the weights balanced and fixed, spending every tasting on
  the one question asked, and returns the best batch it actually tasted
  (never an untasted guess).

Cost: 20 tastings, each costing two Gaussian process fits on at most 20 points
and one posterior over the 1,279 candidates.  A whole split is well under a
second of our own time, far inside the 90 second budget; what it is really
spending is the panel's palate, and it never calls ``label`` more than
``budget`` times.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.cluster import KMeans
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.preprocessing import StandardScaler

import step1
import step2

# The panel's month, as the winemaker stated it.
BUDGET = 20

# Tastings spent covering the cellar before any modelling starts.
WARMUP_SHARE = 0.25
MIN_WARMUP = 3
MAX_WARMUP = 6

# Draws behind the expected-improvement estimate.  Cheap and plenty: we only
# need the ranking of candidates, not a precise figure.
MC_DRAWS = 64

# The sum term that keeps a Chebyshev tie from being decided arbitrarily; small
# enough that it never outvotes the weakest goal.
CHEBYSHEV_RHO = 0.05

EPS = 1e-12
RANDOM_STATE = step2.RANDOM_STATE


def _header(rows):
    return step1._header(rows)


def _data_rows(rows):
    return step1._data_rows(rows)


def _as_float(value):
    return step1._as_float(value)


def _goal_columns(header):
    """[(column index, +1 maximize / -1 minimize), ...] -- what we are after."""
    return step1._goal_columns(header)


def _lab_readings(header, goals):
    """The columns the cellar can measure before the panel sits."""
    goal_set = {index for index, _ in goals}
    return [index for index in range(len(header)) if index not in goal_set]


def _standardised(data, feature_indices):
    """Lab sheets as a rows x readings matrix, median-filled and standardised.

    Standardising matters here: both the distances used to cover the cellar
    and the Gaussian process length scale would otherwise be dominated by
    whichever reading happens to be recorded in large numbers.
    """
    if not feature_indices:
        return np.zeros((len(data), 0), dtype=float)
    matrix = step2._design_matrix(data, feature_indices)
    filled = step2._fill(matrix, step2._column_medians(matrix))
    try:
        return StandardScaler().fit_transform(filled)
    except Exception:
        return filled


def _warmup_count(budget, available):
    count = int(round(budget * WARMUP_SHARE))
    count = max(MIN_WARMUP, min(MAX_WARMUP, count))
    return max(1, min(count, budget, available))


def _spread_out(Z, count, taken):
    """Greedy farthest-point picks: batches as unlike each other as possible."""
    chosen = []
    pool = [i for i in range(Z.shape[0]) if i not in taken]
    if not pool or Z.shape[1] == 0:
        return pool[:count]
    centre = Z.mean(axis=0)
    distance = np.linalg.norm(Z[pool] - centre, axis=1)
    while pool and len(chosen) < count:
        pick = int(np.argmin(distance)) if not chosen else int(np.argmax(distance))
        index = pool[pick]
        chosen.append(index)
        pool.pop(pick)
        distance = np.delete(distance, pick)
        if not pool:
            break
        fresh = np.linalg.norm(Z[pool] - Z[index], axis=1)
        distance = fresh if len(chosen) == 1 else np.minimum(distance, fresh)
    return chosen


def _cover_cellar(Z, count):
    """Representative batches: the row nearest each k-means centre.

    A centre is an imaginary average batch, so we taste the real batch closest
    to it -- a typical member of each corner of the cellar rather than the odd
    extremes that pure spread would pick first.
    """
    rows = Z.shape[0]
    count = max(1, min(count, rows))
    if count == 1:
        if Z.shape[1] == 0:
            return [0]
        return [int(np.argmin(np.linalg.norm(Z - Z.mean(axis=0), axis=1)))]
    if Z.shape[1] == 0:
        step = max(1, rows // count)
        return list(range(0, rows, step))[:count]
    try:
        model = KMeans(n_clusters=count, n_init=10, random_state=RANDOM_STATE)
        labels = model.fit_predict(Z)
        chosen = []
        for centre_index, centre in enumerate(model.cluster_centers_):
            members = np.nonzero(labels == centre_index)[0]
            if members.size == 0:
                continue
            nearest = members[
                int(np.argmin(np.linalg.norm(Z[members] - centre, axis=1)))
            ]
            if nearest not in chosen:
                chosen.append(int(nearest))
    except Exception:
        return _spread_out(Z, count, set())
    if len(chosen) < count:
        chosen.extend(_spread_out(Z, count - len(chosen), set(chosen)))
    return chosen[:count]


def _fit_surrogate(Z, y):
    """A Gaussian process over one goal, or None if it will not fit.

    A Matern kernel (rough enough for real wine, not the implausibly smooth
    surface a squared-exponential assumes) plus a white noise term, because the
    panel does not repeat itself exactly.  One shared length scale rather than
    one per reading: with a dozen tastings, per-reading scales would be fitted
    to noise.
    """
    if Z.shape[0] < 2 or Z.shape[1] == 0:
        return None
    spread = float(np.std(y))
    if not math.isfinite(spread) or spread <= EPS:
        return None
    kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
        length_scale=1.0, length_scale_bounds=(1e-2, 1e3), nu=2.5
    ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-6, 1e1))
    model = GaussianProcessRegressor(
        kernel=kernel,
        normalize_y=True,
        n_restarts_optimizer=2,
        random_state=RANDOM_STATE,
    )
    try:
        model.fit(Z, y)
    except Exception:
        return None
    return model


def _posterior(models, observed, Z):
    """Mean and uncertainty for every candidate, one column per goal.

    Where a goal could not be modelled yet we say so honestly: the tasted
    average, with the tasted spread as the uncertainty, so such a goal
    contributes exploration rather than a fake trend.
    """
    rows = Z.shape[0]
    goals = observed.shape[1]
    mu = np.zeros((rows, goals), dtype=float)
    sd = np.zeros((rows, goals), dtype=float)
    for k in range(goals):
        column = observed[:, k]
        model = models[k]
        if model is None:
            mu[:, k] = float(np.mean(column))
            spread = float(np.std(column))
            sd[:, k] = spread if spread > EPS else 1.0
            continue
        try:
            mean, deviation = model.predict(Z, return_std=True)
        except Exception:
            mu[:, k] = float(np.mean(column))
            spread = float(np.std(column))
            sd[:, k] = spread if spread > EPS else 1.0
            continue
        mu[:, k] = np.nan_to_num(mean, nan=float(np.mean(column)))
        deviation = np.nan_to_num(deviation, nan=0.0)
        mu[:, k] = np.clip(mu[:, k], -1e9, 1e9)
        sd[:, k] = np.clip(deviation, 0.0, 1e9)
    return mu, sd


def _bounds(observed):
    """Per-goal range of what has been tasted, used to put goals on one scale."""
    lows = observed.min(axis=0)
    highs = observed.max(axis=0)
    spans = highs - lows
    spans = np.where(spans > EPS, spans, 1.0)
    return lows, spans


def _scalarise(values, lows, spans, weights):
    """Augmented weighted Chebyshev score; higher is better.

    The weakest goal sets the score, so a batch cannot buy its way to the top
    on quality alone while being poor on the other goal -- which is exactly the
    winemaker's "high score *but* low alcohol".
    """
    normalised = (values - lows) / spans
    weighted = normalised * weights
    return weighted.min(axis=-1) + CHEBYSHEV_RHO * weighted.sum(axis=-1)


class _Session:
    """One month of tastings: what has been spent and what it taught us."""

    def __init__(self, rows, label, budget):
        self.header = _header(rows)
        self.data = _data_rows(rows)
        self.label = label
        self.budget = max(0, int(budget))
        self.goals = _goal_columns(self.header)
        self.feature_indices = _lab_readings(self.header, self.goals)
        self.Z = _standardised(self.data, self.feature_indices)

        self.spent = 0
        self.order = []          # labelled rows, in the order tasted
        self.untasted = set(range(len(self.data)))
        self.labelled = {}       # row position -> labelled row
        self.known = []          # row positions with usable goal readings
        self.values = []         # their sign-corrected goal vectors
        self.rng = np.random.default_rng(RANDOM_STATE)

    # -- spending --------------------------------------------------------

    def exhausted(self):
        return self.spent >= self.budget or not self.untasted

    def _goal_vector(self, row):
        vector = []
        for index, sign in self.goals:
            value = _as_float(row[index]) if index < len(row) else None
            if value is None:
                return None
            vector.append(sign * value)
        return vector

    def pour(self, index):
        """Taste one batch: the single place ``label`` is ever called."""
        if index not in self.untasted or self.spent >= self.budget:
            return None
        self.untasted.discard(index)
        self.spent += 1
        try:
            labelled = self.label(self.data[index])
        except Exception:
            labelled = None
        labelled = list(self.data[index] if labelled is None else labelled)
        self.order.append(labelled)
        self.labelled[index] = labelled
        vector = self._goal_vector(labelled)
        if vector is not None:
            self.known.append(index)
            self.values.append(vector)
        return labelled

    # -- deciding --------------------------------------------------------

    def observed(self):
        if not self.values:
            return None
        return np.asarray(self.values, dtype=float)

    def _weights(self, goals, sweep):
        if goals <= 1:
            return np.ones(1, dtype=float)
        if not sweep:
            return np.full(goals, 1.0 / goals, dtype=float)
        # A fresh direction each round: over twenty tastings these cover the
        # whole trade-off, so the panel's month is not spent in one corner.
        draw = self.rng.random(goals) + EPS
        return draw / draw.sum()

    def next_batch(self, sweep):
        """The most informative batch left to taste, or None if we cannot tell."""
        observed = self.observed()
        candidates = sorted(self.untasted)
        if observed is None or not candidates:
            return None

        goals = observed.shape[1]
        Z_known = self.Z[self.known]
        models = [_fit_surrogate(Z_known, observed[:, k]) for k in range(goals)]

        Z_pool = self.Z[candidates]
        mu, sd = _posterior(models, observed, Z_pool)

        lows, spans = _bounds(observed)
        weights = self._weights(goals, sweep)
        best = float(np.max(_scalarise(observed, lows, spans, weights)))

        draws = self.rng.standard_normal((MC_DRAWS, mu.shape[0], goals))
        samples = mu[None, :, :] + sd[None, :, :] * draws
        scores = _scalarise(samples, lows, spans, weights)
        gain = np.maximum(scores - best, 0.0).mean(axis=0)

        if float(np.max(gain)) <= EPS:
            # Nothing looks likely to beat what we hold; keep looking where the
            # cellar is most plausibly good rather than stopping early.
            gain = _scalarise(mu + sd, lows, spans, weights)
        return candidates[int(np.argmax(gain))]

    def run(self, sweep):
        """Cover the cellar, then taste the most promising batch each round."""
        if self.budget <= 0 or not self.data:
            return self.order

        for index in _cover_cellar(self.Z, _warmup_count(self.budget, len(self.data))):
            if self.exhausted():
                return self.order
            self.pour(index)

        while not self.exhausted():
            index = self.next_batch(sweep)
            if index is None:
                # No usable goal readings came back (or no goal columns at all):
                # spend what is left on batches unlike the ones already tasted.
                for spare in _spread_out(
                    self.Z, self.budget - self.spent, set(self.labelled)
                ):
                    if self.exhausted():
                        break
                    self.pour(spare)
                return self.order
            self.pour(index)
        return self.order

    def best_tasted(self):
        """The batch that best answers "high score, low alcohol", as tasted."""
        observed = self.observed()
        if observed is None:
            return self.order[-1] if self.order else None
        lows, spans = _bounds(observed)
        weights = self._weights(observed.shape[1], sweep=False)
        scores = _scalarise(observed, lows, spans, weights)
        winner = self.known[int(np.argmax(scores))]
        return self.labelled.get(winner)


def taste(rows, label, budget=BUDGET):
    """The batches to send the panel, in the order they should be tasted.

    Spends the month as described in the module docstring: a few batches to
    cover the cellar, then one at a time where a tasting is most likely to turn
    up a better wine, re-aiming each round so the twenty together sweep the
    whole quality/alcohol trade-off instead of crowding one corner of it.
    ``label`` is called at most ``budget`` times and never twice on the same
    batch; the returned list is the labelled batches, in tasting order.
    """
    return _Session(rows, label, budget).run(sweep=True)


def choose(rows, label, budget=BUDGET):
    """The best batch found: high Quality+, low Alcohol-, few tastings.

    Same search, but aimed squarely at the balance the winemaker asked for
    rather than spread across the trade-off, so the budget buys depth on the
    one question.  Returns a batch that was actually tasted -- its goal cells
    are filled in and measured, not guessed -- or None if nothing could be
    tasted at all.
    """
    session = _Session(rows, label, budget)
    session.run(sweep=False)
    return session.best_tasted()


def report(rows, label, budget=BUDGET):
    """Plain-language note on a month of tastings.

    Not required by the cellar, but it is what the winemaker will ask next:
    how many tastings were spent, and how the best batch found compares with
    the typical one.  Runs its own month, so it costs its own ``budget``.
    """
    session = _Session(rows, label, budget)
    session.run(sweep=False)
    winner = session.best_tasted()
    observed = session.observed()
    note = {"tastings_spent": session.spent, "best_batch": winner}
    if observed is not None:
        for position, (index, sign) in enumerate(session.goals):
            name = session.header[index]
            column = sign * observed[:, position]
            note[name] = {
                "best_found": float(column[int(np.argmax(sign * column))])
                if column.size
                else None,
                "typical_tasted": float(np.median(column)),
            }
    return note
