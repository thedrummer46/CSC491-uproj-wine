"""Step 5 of the winemaker's assistant.

Up to now every past batch arrived with its goal columns already filled
in. Here they do not: the cellar log holds 1279 lab sheets whose
``Quality+`` and ``Alcohol-`` cells read ``'?'`` until somebody actually
tastes the batch, and tasting is the scarce thing -- the panel sits once
a month and can manage twenty glasses.

Two requests are answered:

* ``taste(rows, label, budget=20)``  -> the twenty batches the panel
  should spend the month on, in the order they were poured.
* ``choose(rows, label, budget=20)`` -> one batch that scores high while
  staying low in alcohol, found with as few tastings as possible.

Both are the same search, run with different priorities, and both obey
the same rule: ``label`` is called at most ``budget`` times, because each
call *is* a tasting.

How the twenty are spent
------------------------

A tasting is only worth pouring if it tells us something, so the budget
is split:

* the first ~40% are **spread out**. The lab sheets are standardised and
  clustered, and one representative batch is taken from each cluster, so
  the opening pours cover the cellar instead of crowding one corner of
  it.
* the rest are **chased**. After every tasting a Gaussian process is
  re-fitted -- one per goal, on the lab-sheet columns only -- and the
  next pour is the unlabelled batch with the highest upper confidence
  bound: predicted goal value plus ``beta`` times the model's own
  uncertainty. Early on ``beta`` is generous (go and look where the model
  is ignorant); it decays to zero so the last pours are pure
  exploitation and the batch finally handed over is one the model is
  confident about rather than merely curious about.

The two goals are combined the way :mod:`step1` combines them -- flipped
so bigger is always better, divided by the spread seen so far so neither
goal drowns the other -- with one difference in emphasis. ``taste`` is
asked for "our best wine", so the panel's own score leads and alcohol is
a tie-breaker; ``choose`` is asked for high score *and* low alcohol, so
the two carry equal weight.

Column naming convention, the table helpers, the choice of the panel's
score column and the definition of the lab sheet all come from
:mod:`step1` / :mod:`step2` and are reused rather than rewritten. As in
every earlier step the inputs are the plain lab readings only: a goal
column is what we are steering towards, never a predictor -- and here it
is unreadable anyway until the batch has been tasted.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

import step1
import step2

# One month of the panel's time.
BUDGET = 20

# Share of the budget spent covering the cellar before chasing the best.
SEED_FRACTION = 0.4
MIN_SEEDS = 3

# Below this many usable tastings there is nothing to fit: keep looking
# at the parts of the cellar nobody has tasted yet.
MIN_FOR_MODEL = 4

# Appetite for uncertainty, first chased pour to last.
BETA_START = 2.0
BETA_END = 0.0

# Weight of the non-leading goals when the request is "our best wine".
SECONDARY_WEIGHT = 0.35

RANDOM_STATE = step2.RANDOM_STATE

# Trees used when the Gaussian process will not fit.
N_TREES = 200


# ------------------------------------------------------------- surrogate

def _fit_predict(Xl, y, Xc):
    """Mean and uncertainty for every candidate, from the tastings so far.

    A Gaussian process (Matern, plus a white-noise term for the panel's
    own disagreement with itself) is the natural fit for a handful of
    points in a dozen dimensions. A random forest stands in if it
    refuses, and a flat guess if that fails too.
    """
    n = len(y)
    if n == 0 or len(Xc) == 0:
        return np.zeros(len(Xc)), np.ones(len(Xc))

    y = np.asarray(y, dtype=float)
    if float(np.max(y) - np.min(y)) <= 1e-12:
        # Every tasting agreed; nothing to learn, nothing to be unsure of.
        return np.full(len(Xc), float(y[0])), np.zeros(len(Xc))

    width = max(1, Xl.shape[1])
    try:
        kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
            length_scale=math.sqrt(width),
            length_scale_bounds=(1e-1, 1e3),
            nu=2.5,
        ) + WhiteKernel(noise_level=1e-2, noise_level_bounds=(1e-5, 1e1))
        gp = GaussianProcessRegressor(
            kernel=kernel,
            normalize_y=True,
            n_restarts_optimizer=2,
            random_state=RANDOM_STATE,
        )
        gp.fit(Xl, y)
        mean, std = gp.predict(Xc, return_std=True)
        mean = np.asarray(mean, dtype=float).ravel()
        std = np.asarray(std, dtype=float).ravel()
        if np.all(np.isfinite(mean)) and np.all(np.isfinite(std)):
            return mean, np.maximum(std, 0.0)
    except Exception:
        pass

    try:
        forest = RandomForestRegressor(
            n_estimators=N_TREES, random_state=RANDOM_STATE, n_jobs=-1
        )
        forest.fit(Xl, y)
        votes = np.stack([tree.predict(Xc) for tree in forest.estimators_])
        mean = votes.mean(axis=0)
        std = votes.std(axis=0)
        if np.all(np.isfinite(mean)) and np.all(np.isfinite(std)):
            return mean, np.maximum(std, 0.0)
    except Exception:
        pass

    return np.full(len(Xc), float(np.mean(y))), np.ones(len(Xc))


# ---------------------------------------------------------- the search

class _Search:
    """One month of tasting: which glass next, and what it taught us."""

    def __init__(self, rows, lead_weight=1.0, other_weight=1.0):
        self.header, data = step1._split_rows(rows)
        self.raw = list(data)                    # handed to ``label`` as-is
        self.data = [list(row) for row in data]  # our own copies

        if self.header:
            maximize, minimize, readings = step1._classify(self.header)
            target = step2._target_index(self.header)
        else:
            maximize, minimize, readings, target = [], [], [], None

        # Goals, oriented so that bigger is always better.
        self.goals = [(i, 1.0) for i in maximize] + [(i, -1.0) for i in minimize]
        self.weights = np.asarray(
            [lead_weight if idx == target else other_weight for idx, _ in self.goals],
            dtype=float,
        )
        self.features = list(readings)
        self.X = self._matrix()

        self.tasted = {}       # row index -> the labelled row
        self.goal_values = {}  # row index -> oriented goal vector
        self.order = []        # row indices, in the order poured
        self.spent = 0

    # ------------------------------------------------------ lab sheets

    def _matrix(self):
        """Standardised lab sheets for the whole cellar (no goals in sight)."""
        n = len(self.data)
        if n == 0:
            return np.zeros((0, 1), dtype=float)
        if not self.features:
            return np.zeros((n, 1), dtype=float)
        raw = step2._matrix(self.data, self.features)
        X = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(raw)
        X = StandardScaler().fit_transform(X)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def _min_dist(self, indices):
        """Distance from every batch to the nearest already-tasted one."""
        indices = [int(i) for i in indices]
        if not indices or len(self.X) == 0:
            return np.zeros(len(self.X), dtype=float)
        base = self.X[indices]
        d2 = (
            (self.X ** 2).sum(axis=1)[:, None]
            - 2.0 * (self.X @ base.T)
            + (base ** 2).sum(axis=1)[None, :]
        )
        return np.sqrt(np.maximum(d2.min(axis=1), 0.0))

    # ---------------------------------------------------------- tasting

    def _goals_of(self, row):
        """Goal vector of a labelled row, or None while a cell still reads '?'."""
        out = []
        for idx, sense in self.goals:
            value = step1._number(row[idx]) if idx < len(row) else None
            if value is None:
                return None
            out.append(sense * value)
        return np.asarray(out, dtype=float)

    def _pour(self, index, label):
        """Spend one tasting on this batch and remember what came back."""
        index = int(index)
        if index in self.tasted or not (0 <= index < len(self.data)):
            return False

        self.spent += 1
        try:
            answer = label(self.raw[index])
        except Exception:
            answer = None
        # A ``label`` that fills the row in place and returns nothing is
        # just as welcome as one that hands a new row back.
        row = list(answer) if answer is not None else list(self.raw[index])

        self.tasted[index] = row
        self.order.append(index)
        values = self._goals_of(row)
        if values is not None:
            self.goal_values[index] = values
        return True

    # ------------------------------------------------------- the choice

    def _seeds(self, count):
        """A spread-out opening flight: one batch per cluster of lab sheets."""
        n = len(self.data)
        count = max(1, min(int(count), n))
        if count >= n:
            return list(range(n))

        picks = []
        try:
            km = KMeans(n_clusters=count, n_init=10, random_state=RANDOM_STATE).fit(self.X)
            for c in range(count):
                members = np.flatnonzero(km.labels_ == c)
                if members.size == 0:
                    continue
                gap = np.linalg.norm(self.X[members] - km.cluster_centers_[c], axis=1)
                picks.append(int(members[int(np.argmin(gap))]))
        except Exception:
            picks = []

        picks = list(dict.fromkeys(picks))
        while len(picks) < count:
            # Top up with whatever lies furthest from everything picked.
            if picks:
                far = self._min_dist(picks)
                far[np.asarray(picks, dtype=int)] = -1.0
                nxt = int(np.argmax(far))
            else:
                nxt = 0
            if nxt in picks:
                break
            picks.append(nxt)
        return picks

    def _scales(self):
        """Spread of each goal over the tastings so far, for fair weighting."""
        if not self.goal_values:
            return np.ones(max(1, len(self.goals)), dtype=float)
        seen = np.vstack([self.goal_values[i] for i in sorted(self.goal_values)])
        spread = seen.max(axis=0) - seen.min(axis=0)
        return np.where(spread > 1e-12, spread, 1.0)

    def _next(self, beta):
        """The next glass: highest upper confidence bound on the goals."""
        untasted = [i for i in range(len(self.data)) if i not in self.tasted]
        if not untasted:
            return None

        if not self.goals or len(self.goal_values) < MIN_FOR_MODEL:
            # Not enough tastings to model anything yet: keep covering ground.
            far = self._min_dist(list(self.tasted))
            candidates = np.asarray(untasted, dtype=int)
            return int(candidates[int(np.argmax(far[candidates]))])

        known = sorted(self.goal_values)
        Xl = self.X[np.asarray(known, dtype=int)]
        Xc = self.X[np.asarray(untasted, dtype=int)]
        scales = self._scales()

        bound = np.zeros(len(untasted), dtype=float)
        for g in range(len(self.goals)):
            y = np.asarray([self.goal_values[i][g] for i in known], dtype=float)
            mean, std = _fit_predict(Xl, y, Xc)
            weight = self.weights[g] / scales[g]
            bound += weight * (mean + beta * std)

        bound = np.where(np.isfinite(bound), bound, -np.inf)
        return int(untasted[int(np.argmax(bound))])

    def run(self, label, budget):
        """Spend the budget, best guess first-things-first, and report the order."""
        try:
            budget = int(budget)
        except (TypeError, ValueError):
            budget = BUDGET
        if budget <= 0 or label is None or not self.data:
            return []
        budget = min(budget, len(self.data))

        n_seed = min(budget, max(MIN_SEEDS, int(round(budget * SEED_FRACTION))))
        for index in self._seeds(n_seed):
            if self.spent >= budget:
                break
            self._pour(index, label)

        chases = budget - self.spent
        for t in range(chases):
            if chases > 1:
                beta = BETA_START + (BETA_END - BETA_START) * t / (chases - 1)
            else:
                beta = BETA_END
            index = self._next(beta)
            if index is None or not self._pour(index, label):
                break

        return list(self.order)

    def score(self, index):
        """How good a tasted batch turned out to be, goals weighed together."""
        values = self.goal_values.get(index)
        if values is None:
            return -math.inf
        total = float(((self.weights / self._scales()) * values).sum())
        return total if math.isfinite(total) else -math.inf


# ------------------------------------------------------------------- API

def taste(rows, label, budget=BUDGET):
    """The batches the panel should taste this month, in the order poured.

    At most ``budget`` tastings are spent. The flight opens spread across
    the cellar and then homes in on the batches that look like the best
    wine, so the month's twenty glasses are the twenty most likely to
    turn up something exceptional rather than twenty near-duplicates.

    Returns the chosen rows with their goal cells filled in.
    """
    search = _Search(rows, lead_weight=1.0, other_weight=SECONDARY_WEIGHT)
    order = search.run(label, budget)
    return [list(search.tasted[i]) for i in order]


def choose(rows, label, budget=BUDGET):
    """One batch that scores high and stays low in alcohol.

    The same search, with the two goals weighed equally, and then the
    best of what was actually tasted is handed back -- so the answer is a
    measured batch, not a hopeful prediction. No more than ``budget``
    tastings are used, and the decaying appetite for uncertainty means
    the last few are spent confirming rather than exploring.

    ``None`` comes back only if there is no batch to taste at all.
    """
    search = _Search(rows, lead_weight=1.0, other_weight=1.0)
    order = search.run(label, budget)
    if not order:
        return list(search.data[0]) if search.data else None

    best, best_score = order[0], -math.inf
    for index in order:
        value = search.score(index)
        if value > best_score:
            best, best_score = index, value
    return list(search.tasted[best])
