"""step5.py -- active tasting for the winemaker's assistant.

The last two requests from the winemaker are answered here:

  * "The panel can only taste 20 batches this month.  Which 20 should they
    taste to find our best wine?"            ->  taste(rows, label, 20)
  * "Find me a batch that scores high but stays low in alcohol, while
    tasting as few batches as possible."     ->  choose(rows, label, 20)

Column naming convention is the same as in the earlier steps:

    "Name+"   goal, higher is better   (e.g. Quality+)
    "Name-"   goal, lower is better    (e.g. Alcohol-)
    "Name"    ordinary lab reading

In this step the goal cells of every data row read ``'?'``: nobody has
tasted anything yet.  ``label(row)`` hands back that same batch with its
goals filled in, and *one call is one tasting* -- so the whole job is to
spend a tiny tasting budget (20 out of 1279 batches) where it will teach us
the most about where the good wine is.

How the tasting plan is built
-----------------------------
Only the lab sheet is known for all 1279 batches, so the lab sheet is all we
can steer by.  The budget is spent in two phases:

1. **Spread out first.**  About a third of the budget goes on a
   farthest-first sweep of the cellar: start at the most typical batch, then
   repeatedly taste whichever untasted batch sits furthest from everything
   tasted so far.  That buys a cheap map of the whole range of wines rather
   than six near-identical ones.

2. **Then close in.**  After every tasting, one surrogate per goal (a
   Gaussian process on the standardised lab readings, fitted to the handful
   of batches tasted so far) predicts that goal -- and its own uncertainty --
   for every untasted batch.  The next batch tasted is the one that looks
   best under an *optimistic* reading of those predictions, i.e. the usual
   upper-confidence-bound bargain: a batch is attractive either because it
   is predicted to be good or because we know too little about its corner of
   the cellar to rule it out.  The optimism ``kappa`` is wound down from 2.0
   to 0.5 across the remaining budget, so the plan explores early and
   commits late.

"Best" always means the goals as the header declares them: high ``Quality+``
*and* low ``Alcohol-``.  Batches are ranked by distance to heaven -- the
root-mean-square gap between a batch and the perfect batch (best possible on
every goal), with each goal min-max scaled over what has actually been seen
so the wide-ranging alcohol column cannot drown out the narrow quality one.
Treating the two goals this way is what makes ``choose`` answer the
"high score, low alcohol" question rather than chasing score alone.

Cost
----
Each function is called once and performs at most ``budget`` tastings.  Per
tasting: two Gaussian-process fits on at most 20 rows (milliseconds) and two
predictions over 1279 rows.  The farthest-first seeding is O(n * seeds).
Total well under a second, far inside the 90 second budget.
"""

from __future__ import annotations

import numpy as np

import step1

try:
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import (
        ConstantKernel,
        Matern,
        WhiteKernel,
    )

    _HAVE_GP = True
except Exception:  # pragma: no cover - scikit-learn is expected to be present
    _HAVE_GP = False

RANDOM_STATE = 0

# "The panel can only taste 20 batches this month."
BUDGET = 20

# Share of the budget spent mapping the cellar before closing in.
SEED_FRACTION = 0.3
MIN_SEED = 4

# Optimism in the acquisition: generous early, hard-nosed late.
KAPPA_START = 2.0
KAPPA_END = 0.5

# A standardised reading further out than this is a mis-keyed cell far more
# often than a real wine, and is pulled back so it cannot dominate distances.
Z_CLIP = 8.0


# --------------------------------------------------------------------------
# reading the table
# --------------------------------------------------------------------------

def _value(row, index, fallback):
    """One numeric cell, with blanks, ``'?'``, garbage and short rows filled."""
    if 0 <= index < len(row):
        value = step1._as_float(row[index])
        if value is not None:
            return value
    return fallback


def _lab_sheet(header, data):
    """The lab readings of every batch as a standardised matrix.

    Only the plain (unmarked) columns are used: the goal columns are ``'?'``
    for everything untasted, so they carry no information to steer by.
    Centring uses the median and scaling the inter-quartile spread, both of
    which shrug off the odd wild reading.
    """
    indices = step1.reading_columns(header)
    if not indices or not data:
        return np.zeros((len(data), 0), dtype=float)

    fills = {j: step1._median(step1._column_values(data, j)) for j in indices}
    X = np.asarray(
        [[_value(row, j, fills[j]) for j in indices] for row in data],
        dtype=float,
    )
    X = np.where(np.isfinite(X), X, 0.0)

    center = np.median(X, axis=0)
    q25, q75 = np.percentile(X, [25, 75], axis=0)
    spread = (q75 - q25) / 1.349
    weak = ~np.isfinite(spread) | (spread <= 1e-9)
    if np.any(weak):
        fallback = X.std(axis=0)
        spread = np.where(weak, fallback, spread)
        spread = np.where(np.isfinite(spread) & (spread > 1e-9), spread, 1.0)

    return np.clip((X - center) / spread, -Z_CLIP, Z_CLIP)


# --------------------------------------------------------------------------
# phase 1: spread the first tastings over the whole cellar
# --------------------------------------------------------------------------

def _seed_order(Z, k):
    """Farthest-first batches: the most typical one, then the most unlike it.

    Deterministic, O(n * k), and it guarantees the first few tastings span
    the cellar instead of clustering in whatever corner is most crowded.
    """
    n = Z.shape[0]
    k = min(k, n)
    if k <= 0:
        return []
    if Z.shape[1] == 0:
        return list(range(k))

    centroid = Z.mean(axis=0)
    first = int(np.argmin(((Z - centroid) ** 2).sum(axis=1)))
    chosen = [first]
    taken = {first}
    distance = ((Z - Z[first]) ** 2).sum(axis=1)

    while len(chosen) < k:
        candidate = int(np.argmax(distance))
        if candidate in taken or distance[candidate] <= 0.0:
            # Everything left is a duplicate of something tasted; just take
            # the next unused row so the budget is not wasted on nothing.
            candidate = next((i for i in range(n) if i not in taken), None)
            if candidate is None:
                break
        chosen.append(candidate)
        taken.add(candidate)
        distance = np.minimum(distance, ((Z - Z[candidate]) ** 2).sum(axis=1))
        distance[candidate] = 0.0

    return chosen


# --------------------------------------------------------------------------
# phase 2: a surrogate per goal, fitted to the few batches tasted so far
# --------------------------------------------------------------------------

class _Surrogate:
    """Predicts one goal, and says how unsure it is, from the lab sheet.

    A Gaussian process is used where it can be fitted; on fewer than three
    tastings (or if the fit fails) it falls back to an inverse-distance
    average with the distance to the nearest tasted batch standing in for
    the uncertainty.  Either way ``predict`` returns ``(mean, sigma)``.
    """

    def __init__(self, Z, y):
        self.Z = np.asarray(Z, dtype=float)
        self.y = np.asarray(y, dtype=float)
        self.mean = float(self.y.mean()) if self.y.size else 0.0
        spread = float(self.y.std()) if self.y.size > 1 else 0.0
        self.spread = spread if spread > 1e-9 else 1.0
        self.gp = None

        if _HAVE_GP and self.y.size >= 3 and self.Z.shape[1] > 0 and spread > 1e-9:
            kernel = ConstantKernel(1.0, (1e-3, 1e3)) * Matern(
                length_scale=np.sqrt(max(self.Z.shape[1], 1)),
                length_scale_bounds=(1e-1, 1e3),
                nu=2.5,
            ) + WhiteKernel(1e-2, (1e-6, 1e1))
            try:
                gp = GaussianProcessRegressor(
                    kernel=kernel,
                    normalize_y=True,
                    n_restarts_optimizer=1,
                    random_state=RANDOM_STATE,
                )
                gp.fit(self.Z, self.y)
                self.gp = gp
            except Exception:
                self.gp = None

    def predict(self, Z):
        Z = np.asarray(Z, dtype=float)
        if Z.shape[0] == 0:
            return np.zeros(0), np.zeros(0)

        if self.gp is not None:
            try:
                mu, sigma = self.gp.predict(Z, return_std=True)
                mu = np.asarray(mu, dtype=float).ravel()
                sigma = np.asarray(sigma, dtype=float).ravel()
                mu = np.where(np.isfinite(mu), mu, self.mean)
                sigma = np.where(np.isfinite(sigma) & (sigma >= 0.0), sigma, self.spread)
                return mu, sigma
            except Exception:
                pass

        return self._nearest(Z)

    def _nearest(self, Z):
        """Inverse-distance average; unsure wherever nothing has been tasted."""
        if self.y.size == 0 or self.Z.shape[1] == 0:
            return (
                np.full(Z.shape[0], self.mean),
                np.full(Z.shape[0], self.spread),
            )

        d2 = ((Z[:, None, :] - self.Z[None, :, :]) ** 2).sum(axis=2)
        d2 = np.where(np.isfinite(d2), d2, np.inf)
        weight = 1.0 / (d2 + 1e-6)
        total = weight.sum(axis=1)
        mu = (weight @ self.y) / np.where(total > 0, total, 1.0)
        mu = np.where(np.isfinite(mu), mu, self.mean)

        nearest = np.sqrt(d2.min(axis=1))
        scale = float(np.median(nearest)) if nearest.size else 0.0
        if not np.isfinite(scale) or scale <= 1e-9:
            scale = 1.0
        sigma = self.spread * np.clip(nearest / scale, 0.0, 4.0)
        return mu, sigma


# --------------------------------------------------------------------------
# ranking batches: high Quality+, low Alcohol-
# --------------------------------------------------------------------------

def _bounds(columns):
    """Per-goal (low, high) with a guard against a flat column."""
    bounds = []
    for values in columns:
        usable = [v for v in values if v is not None and np.isfinite(v)]
        if not usable:
            bounds.append((0.0, 1.0))
            continue
        low, high = float(min(usable)), float(max(usable))
        if high - low <= 1e-12:
            high = low + 1.0
        bounds.append((low, high))
    return bounds


def _distance_to_heaven(values, weights, bounds):
    """How far one batch sits from the perfect batch, 0.0 being perfect.

    Each goal is min-max scaled and flipped so that 0.0 is always the ideal;
    the gaps are then combined root-mean-square, so a batch has to do well on
    *both* goals -- being superb on quality does not excuse being alcoholic.
    """
    gaps = []
    for value, weight, (low, high) in zip(values, weights, bounds):
        if value is None or not np.isfinite(value):
            gaps.append(1.0)
            continue
        unit = (float(value) - low) / (high - low)
        unit = min(max(unit, 0.0), 1.0)
        gaps.append(1.0 - unit if weight > 0 else unit)
    if not gaps:
        return 0.0
    return float(np.sqrt(np.mean(np.square(gaps))))


# --------------------------------------------------------------------------
# the tasting plan itself
# --------------------------------------------------------------------------

def _taste_one(label, row, calls):
    """Spend one tasting.  Returns (labelled_row, calls_used, ok)."""
    try:
        result = label(row)
    except Exception:
        # The tasting failed; stop planning rather than burn the budget.
        return None, calls + 1, False
    tasted = list(result) if isinstance(result, (list, tuple)) else list(row)
    return tasted, calls + 1, True


def _search(rows, label, budget):
    """Run the tasting plan; returns the labelled rows in the order tasted."""
    header, data = step1._split_table(rows)
    if not data or label is None:
        return []

    try:
        budget = int(budget)
    except Exception:
        budget = BUDGET
    budget = max(0, min(budget, len(data)))
    if budget == 0:
        return []

    goals = step1.goal_columns(header)
    weights = [weight for _index, weight in goals]
    Z = _lab_sheet(header, data)

    n_seed = min(budget, max(MIN_SEED, int(round(budget * SEED_FRACTION))))
    if not goals or Z.shape[1] == 0:
        # Nothing to steer by: a spread-out sample is the best we can offer.
        n_seed = budget

    tasted_rows = []           # labelled rows, in the order tasted
    tasted_index = []          # their positions in the data
    observed = [[] for _ in goals]  # per-goal values, aligned with tasted_index
    calls = 0

    for i in _seed_order(Z, n_seed):
        if calls >= budget:
            break
        row, calls, ok = _taste_one(label, data[i], calls)
        if not ok:
            return tasted_rows
        tasted_rows.append(row)
        tasted_index.append(i)
        for g, (index, _weight) in enumerate(goals):
            observed[g].append(step1._as_float(row[index]) if index < len(row) else None)

    taken = set(tasted_index)

    while calls < budget and len(taken) < len(data):
        candidates = np.asarray([i for i in range(len(data)) if i not in taken], dtype=int)
        if candidates.size == 0:
            break

        # Optimism: generous while there is budget left to recover, strict at
        # the end when the pick has to stand on its own.
        remaining = budget - calls
        total = max(budget - n_seed, 1)
        progress = 1.0 - (remaining / total)
        kappa = KAPPA_START + (KAPPA_END - KAPPA_START) * min(max(progress, 0.0), 1.0)

        optimistic = []
        columns = []
        usable = True
        for g, (_index, weight) in enumerate(goals):
            known = [(k, v) for k, v in enumerate(observed[g]) if v is not None]
            if not known:
                usable = False
                break
            Z_obs = Z[[tasted_index[k] for k, _v in known]]
            y_obs = [v for _k, v in known]
            mu, sigma = _Surrogate(Z_obs, y_obs).predict(Z[candidates])
            # Upper confidence bound, pointed at whichever end is "better".
            optimistic.append(mu + kappa * sigma * (1.0 if weight > 0 else -1.0))
            columns.append(list(y_obs) + list(mu))

        if not usable:
            # The tastings so far told us nothing usable; keep spreading out.
            order = _seed_order(Z, len(taken) + 1)
            pick = next((i for i in order if i not in taken), int(candidates[0]))
        else:
            bounds = _bounds(columns)
            # Linear scalarisation here (not root-mean-square) so that an
            # optimistic value beyond anything yet seen keeps on helping the
            # batch's case instead of folding back on itself.
            acquisition = np.zeros(candidates.size, dtype=float)
            for values, weight, (low, high) in zip(optimistic, weights, bounds):
                unit = (np.asarray(values, dtype=float) - low) / (high - low)
                acquisition += (1.0 - unit) if weight > 0 else unit
            acquisition /= max(len(weights), 1)
            acquisition = np.where(np.isfinite(acquisition), acquisition, np.inf)

            # Ties broken towards the batch least like anything tasted, then
            # by row order, so the result is reproducible.
            if Z.shape[1] > 0 and tasted_index:
                d2 = ((Z[candidates][:, None, :] - Z[tasted_index][None, :, :]) ** 2).sum(axis=2)
                novelty = np.sqrt(d2.min(axis=1))
            else:
                novelty = np.zeros(candidates.size, dtype=float)
            order = np.lexsort((candidates, -novelty, acquisition))
            pick = int(candidates[order[0]])

        row, calls, ok = _taste_one(label, data[pick], calls)
        if not ok:
            break
        taken.add(pick)
        tasted_rows.append(row)
        tasted_index.append(pick)
        for g, (index, _weight) in enumerate(goals):
            observed[g].append(step1._as_float(row[index]) if index < len(row) else None)

    return tasted_rows


# --------------------------------------------------------------------------
# "which 20 should the panel taste to find our best wine?"
# --------------------------------------------------------------------------

def taste(rows, label, budget=BUDGET):
    """The batches to send to the panel, in the order they should be tasted.

    ``label`` is called at most ``budget`` times -- once per batch returned --
    and the returned list holds those batches with their goals filled in.
    The first third of the budget maps the cellar; the rest chases whatever
    the tastings so far suggest is the best wine (high ``Quality+``, low
    ``Alcohol-``), with the uncertainty of that suggestion folded in so the
    plan does not tunnel into one corner too early.
    """
    return _search(rows, label, budget)


# --------------------------------------------------------------------------
# "find me a batch that scores high but stays low in alcohol"
# --------------------------------------------------------------------------

def choose(rows, label, budget=BUDGET):
    """The best batch found within the tasting budget.

    Runs the same plan as :func:`taste` and hands back the single tasted
    batch closest to heaven -- the best compromise between a high panel score
    and a low alcohol level -- with its goals filled in.  If the budget does
    not allow a single tasting, the most typical batch in the cellar is
    returned untasted, since there is nothing better to say.
    """
    tasted = _search(rows, label, budget)

    header, data = step1._split_table(rows)
    if not tasted:
        if not data:
            return []
        Z = _lab_sheet(header, data)
        seed = _seed_order(Z, 1)
        return list(data[seed[0]]) if seed else list(data[0])

    goals = step1.goal_columns(header)
    if not goals:
        return list(tasted[0])

    columns = []
    for index, _weight in goals:
        columns.append(
            [step1._as_float(row[index]) if index < len(row) else None for row in tasted]
        )
    bounds = _bounds(columns)
    weights = [weight for _index, weight in goals]

    best, best_distance = tasted[0], None
    for k, row in enumerate(tasted):
        values = [column[k] for column in columns]
        # A batch whose goals never arrived cannot be recommended over one
        # that was actually tasted and measured.
        if any(v is None or not np.isfinite(v) for v in values):
            continue
        distance = _distance_to_heaven(values, weights, bounds)
        if best_distance is None or distance < best_distance:
            best, best_distance = row, distance

    return list(best)
