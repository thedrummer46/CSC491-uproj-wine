"""Step 5: spend a tiny tasting budget well.

The panel is the bottleneck. In this step every data row arrives with its
goal cells blank -- ``Alcohol-`` and ``Quality+`` read ``'?'`` until that
batch is actually tasted -- and the only way to fill them in is::

    label(row) -> the same batch with its goals filled in

One call is one tasting, so the whole month's panel time is a handful of
calls. Two requests are answered here:

    taste(rows, label, budget=20)
        Which batches to put in front of the panel, in the order to
        taste them, so that the best wine in the cellar turns up inside
        the budget. Returns the tasted batches, labelled.

    choose(rows, label, budget=20)
        The best batch found -- high ``Quality+``, low ``Alcohol-`` --
        having tasted at most ``budget`` batches.

Column conventions are the ones fixed in step 1 and reused from it: a
name ending in ``+`` is a goal to maximise, ``-`` a goal to minimise,
and everything else is a lab reading. Here that split matters more than
ever: the lab readings are known for all 1279 batches up front, and the
goals are known only for batches we have paid to taste.

How the budget is spent
-----------------------
This is sequential model-based search over a fixed catalogue, in three
beats repeated until the budget runs out:

    1. Spread out first. With nothing tasted there is nothing to model,
       so the opening picks are a *coverage* design: the cellar is
       clustered on its lab readings and the batch nearest each cluster
       centre is tasted, biggest kind first. About 40% of the budget
       goes here -- enough to see the shape of the cellar, not so much
       that there is nothing left to follow up with.

    2. Model what the panel will say. A Gaussian process (Matern, plus a
       white-noise term for the fact that the panel scores in whole
       points) is fitted to the tasted batches -- one per goal -- and
       asked for a mean *and* an uncertainty at every untasted batch.
       A GP is the right tool at this size precisely because 10 training
       points is normal for it and it reports how little it knows.

    3. Pick the most promising untasted batch by optimism: the goals are
       put on a common scale, oriented so bigger is better, added up,
       and the next batch tasted is the one maximising
       ``score + beta * uncertainty``. ``beta`` decays from 2 to 0 over
       the remaining budget, so early picks are allowed to gamble on
       unexplored corners and the last pick is pure exploitation. With
       twenty tastings there is no time for a long exploration phase and
       no excuse for not exploring at all.

The two goals are weighted equally after each is scaled by its observed
spread -- that is the reading of "scores high but stays low in alcohol"
used here, and nothing in the data says what the true exchange rate
between a quality point and an alcohol point should be.

Cost
----
The budget caps the work: at most ``budget`` tastings, each followed by
two GP fits on fewer than 20 points and one prediction over the <1279
untasted rows. That is milliseconds per round and well under a second
in total, which leaves the 90-second limit untouched.
"""

from __future__ import annotations

import math
import warnings
from typing import Any, Callable, Dict, List, Optional, Sequence

import numpy as np

import step1

MAXIMIZE = step1.MAXIMIZE
MINIMIZE = step1.MINIMIZE

NAN = float("nan")

# The panel's capacity this month.
BUDGET = 20

SEED = 0

# Share of the budget spent on coverage before any model is fitted.
WARMUP_FRACTION = 0.4
MIN_WARMUP = 3

# Optimism at the first model-guided pick and at the last one.
BETA_START = 2.0
BETA_END = 0.0

# Standardised readings are clipped here so one mis-keyed cell cannot
# drag the search off to an absurd corner of the cellar.
CLIP = 6.0


# --------------------------------------------------------------------------
# the search
# --------------------------------------------------------------------------
class _Search:
    """One run of the budgeted search over a catalogue of untasted batches."""

    def __init__(
        self,
        rows: Sequence[Sequence[Any]],
        label: Callable[[Sequence[Any]], Sequence[Any]],
        budget: int,
    ) -> None:
        self.label = label
        self.header = step1._header(rows) if rows else []
        self.width = len(self.header)
        goals, labs = step1._classify(self.header)
        self.goals = goals          # [(column index, +1 maximise / -1 minimise)]
        self.labs = labs            # lab readings: known for every batch

        # The catalogue rows are kept by reference, so ``label`` is handed
        # the very object the caller gave us.
        self.catalogue: List[Sequence[Any]] = list(rows[1:]) if rows else []
        self.data = step1._data(rows, self.width) if rows else []
        self.n = len(self.data)

        try:
            self.budget = max(0, int(budget))
        except (TypeError, ValueError):
            self.budget = BUDGET

        self.X = self._features()
        self.order: List[int] = []                  # catalogue rows tasted
        self.tasted: List[List[Any]] = []           # labelled, in order
        self.obs: Dict[int, List[float]] = {i: [] for i, _ in self.goals}

    # -- the lab sheet as a matrix -----------------------------------------
    def _features(self) -> np.ndarray:
        """Standardised lab readings for every batch in the catalogue.

        Only the lab readings go in: the goal columns are blank until a
        batch is tasted, so they cannot help us decide what to taste.
        Blanks are filled with the column median and every column is put
        on the same footing, so a wide-ranging column like total SO2
        cannot dominate the distances used for coverage and for the GP.
        """
        if self.n == 0 or not self.labs:
            return np.zeros((max(self.n, 0), 1))

        M = np.asarray(
            [[row[i] for i in self.labs] for row in self.data], dtype=float
        )
        for j in range(M.shape[1]):
            column = M[:, j]
            good = column[np.isfinite(column)]
            column[~np.isfinite(column)] = float(np.median(good)) if good.size else 0.0
            M[:, j] = column

        mean = M.mean(axis=0)
        spread = M.std(axis=0)
        spread[~np.isfinite(spread) | (spread < 1e-12)] = 1.0
        return np.clip((M - mean) / spread, -CLIP, CLIP)

    # -- tasting -----------------------------------------------------------
    def _taste(self, index: int) -> None:
        """Spend one tasting on catalogue row ``index``."""
        row = self.catalogue[index]
        try:
            labelled = self.label(row)
        except Exception:
            labelled = None
        if labelled is None:
            labelled = row

        values = [step1._as_float(v) for v in list(labelled)[: self.width]]
        for goal, _ in self.goals:
            self.obs[goal].append(values[goal] if goal < len(values) else NAN)

        self.order.append(index)
        self.tasted.append(list(labelled))

    # -- opening picks: coverage ------------------------------------------
    def _coverage(self, k: int) -> List[int]:
        """``k`` batches spread across the cellar, most typical kind first."""
        k = min(k, self.n)
        if k <= 0:
            return []
        if k >= self.n:
            return list(range(self.n))

        try:
            from sklearn.cluster import KMeans

            km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(self.X)
            labels = km.labels_
            sizes = [(int((labels == c).sum()), c) for c in range(k)]
            # Biggest kind first: if the budget is cut short we have at
            # least tasted the batches most of the cellar looks like.
            sizes.sort(key=lambda pair: (-pair[0], pair[1]))

            picked: List[int] = []
            for _, c in sizes:
                centre = km.cluster_centers_[c]
                gaps = ((self.X - centre) ** 2).sum(axis=1)
                for taken in picked:
                    gaps[taken] = math.inf
                best = int(np.argmin(gaps))
                if math.isfinite(gaps[best]):
                    picked.append(best)
            if picked:
                return picked
        except Exception:
            pass

        return self._farthest_point(k)

    def _farthest_point(self, k: int) -> List[int]:
        """Greedy max-min design: start central, then keep moving away."""
        centre = np.median(self.X, axis=0)
        first = int(np.argmin(((self.X - centre) ** 2).sum(axis=1)))
        picked = [first]
        gaps = ((self.X - self.X[first]) ** 2).sum(axis=1)
        while len(picked) < k:
            gaps[picked] = -1.0
            nxt = int(np.argmax(gaps))
            if gaps[nxt] < 0:
                break
            picked.append(nxt)
            gaps = np.minimum(gaps, ((self.X - self.X[nxt]) ** 2).sum(axis=1))
        return picked

    # -- the surrogate -----------------------------------------------------
    def _posterior(self, Xtr: np.ndarray, yz: np.ndarray, Xca: np.ndarray):
        """Mean and uncertainty for one goal at every candidate batch.

        ``yz`` is already centred and scaled, so the numbers coming back
        are in "spreads of this goal" and can be added across goals.
        """
        if Xtr.shape[0] >= 2 and float(np.std(yz)) > 1e-12:
            try:
                from sklearn.gaussian_process import GaussianProcessRegressor
                from sklearn.gaussian_process.kernels import (
                    ConstantKernel,
                    Matern,
                    WhiteKernel,
                )

                kernel = ConstantKernel(1.0, (1e-2, 1e3)) * Matern(
                    length_scale=1.0, length_scale_bounds=(1e-1, 1e2), nu=2.5
                ) + WhiteKernel(1e-1, (1e-4, 1e1))
                gp = GaussianProcessRegressor(
                    kernel=kernel,
                    normalize_y=False,
                    random_state=SEED,
                )
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    gp.fit(Xtr, yz)
                    mu, sigma = gp.predict(Xca, return_std=True)
                mu = np.asarray(mu, dtype=float)
                sigma = np.abs(np.asarray(sigma, dtype=float))
                if np.all(np.isfinite(mu)) and np.all(np.isfinite(sigma)):
                    return mu, sigma
            except Exception:
                pass

        return self._neighbour_posterior(Xtr, yz, Xca)

    def _neighbour_posterior(self, Xtr: np.ndarray, yz: np.ndarray, Xca: np.ndarray):
        """Distance-weighted fallback, used before the GP has anything to chew on.

        The mean is a smooth average of the tasted batches; the
        uncertainty grows from 0 right next to a tasted batch towards 1
        far away from all of them, which is the behaviour the search
        needs even when every tasted batch scored the same.
        """
        D = ((Xca[:, None, :] - Xtr[None, :, :]) ** 2).sum(axis=2)
        typical = float(np.median(D)) if D.size else 1.0
        if not (math.isfinite(typical) and typical > 1e-12):
            typical = 1.0

        weights = np.exp(-D / (2.0 * typical))
        total = weights.sum(axis=1)
        total[total < 1e-12] = 1e-12
        mu = (weights * yz[None, :]).sum(axis=1) / total

        nearest = D.min(axis=1)
        sigma = nearest / (nearest + typical)
        return mu, sigma

    # -- picking the next batch -------------------------------------------
    def _next(self, warm: int) -> Optional[int]:
        """The most promising untasted batch, by optimistic score."""
        done = set(self.order)
        candidates = [i for i in range(self.n) if i not in done]
        if not candidates:
            return None

        Xca = self.X[candidates]
        Xtr = self.X[self.order]

        score = np.zeros(len(candidates))
        variance = np.zeros(len(candidates))
        modelled = False

        for goal, direction in self.goals:
            y = np.asarray(self.obs[goal], dtype=float)
            known = np.isfinite(y)
            if known.sum() < 1:
                continue
            y = y[known]
            spread = float(np.std(y))
            if not (math.isfinite(spread) and spread > 1e-12):
                spread = 1.0
            yz = (y - float(np.mean(y))) / spread

            mu, sigma = self._posterior(Xtr[known], yz, Xca)
            score += direction * mu
            variance += sigma ** 2
            modelled = True

        if not modelled:
            # Nothing tasted has told us anything yet; keep covering ground.
            return candidates[0]

        span = max(self.budget - warm - 1, 1)
        progress = min(max((len(self.order) - warm) / span, 0.0), 1.0)
        beta = BETA_START + (BETA_END - BETA_START) * progress

        acquisition = score + beta * np.sqrt(variance)
        return candidates[int(np.argmax(acquisition))]

    # -- running it --------------------------------------------------------
    def run(self) -> List[List[Any]]:
        """Spend the budget and return the tasted batches, in order."""
        cap = min(self.budget, self.n)
        if cap <= 0:
            return self.tasted

        if not self.goals:
            # Nothing marks a batch as good, so there is nothing to home in
            # on: taste a spread of the cellar and report what came back.
            for index in self._coverage(cap):
                self._taste(index)
            return self.tasted

        warm = min(max(MIN_WARMUP, int(round(cap * WARMUP_FRACTION))), cap)
        for index in self._coverage(warm):
            self._taste(index)

        while len(self.order) < cap:
            pick = self._next(warm)
            if pick is None:
                break
            self._taste(pick)

        return self.tasted

    # -- reading off the winner -------------------------------------------
    def best(self) -> Optional[List[Any]]:
        """The best batch among those tasted.

        Goals are compared by rank rather than by raw value, so the
        answer does not depend on quality points and alcohol percent
        happening to have similar numbers, and one freak batch cannot
        swamp the comparison. A batch that came back with a goal still
        unreadable is ranked last for that goal rather than dropped, so
        there is always an answer.
        """
        if not self.tasted:
            return None
        if not self.goals:
            return self.tasted[0]

        n = len(self.tasted)
        overall = [0.0] * n
        upward = [0.0] * n
        n_up = 0

        for goal, direction in self.goals:
            oriented = [
                -math.inf if math.isnan(v) else direction * v
                for v in self.obs[goal]
            ]
            ranks = step1._average_ranks(oriented)
            for i, r in enumerate(ranks):
                overall[i] += r
                if direction > 0:
                    upward[i] += r
            if direction > 0:
                n_up += 1

        for i in range(n):
            overall[i] /= len(self.goals)
            if n_up:
                upward[i] /= n_up

        # Best on the goals overall; ties go to the higher-scoring batch
        # (quality is the headline number), then to the one tasted first.
        pick = min(range(n), key=lambda i: (-overall[i], -upward[i], i))
        return self.tasted[pick]


def _search(
    rows: Sequence[Sequence[Any]],
    label: Callable[[Sequence[Any]], Sequence[Any]],
    budget: Any,
) -> Optional[_Search]:
    """Run one budgeted search, or return ``None`` if there is nothing to do."""
    if not rows or len(rows) < 2 or label is None:
        return None
    engine = _Search(rows, label, BUDGET if budget is None else budget)
    if engine.n == 0:
        return None
    engine.run()
    return engine


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def taste(
    rows: Sequence[Sequence[Any]],
    label: Callable[[Sequence[Any]], Sequence[Any]],
    budget: int = BUDGET,
) -> List[List[Any]]:
    """Choose the batches to put in front of the panel this month.

    ``rows`` is the full table (header first, then numbers) with every
    goal cell blank; ``label`` tastes one batch and returns it with its
    goals filled in. ``label`` is called at most ``budget`` times -- once
    per batch, never twice on the same batch.

    Returns the labelled batches in the order they were tasted: the
    opening spread across the cellar first, then the follow-ups the
    earlier results pointed at. The last batches in the list are the ones
    the search believed in most.
    """
    engine = _search(rows, label, budget)
    return engine.tasted if engine is not None else []


def choose(
    rows: Sequence[Sequence[Any]],
    label: Callable[[Sequence[Any]], Sequence[Any]],
    budget: int = BUDGET,
) -> Optional[List[Any]]:
    """Find a batch that scores high while staying low in alcohol.

    Same inputs and the same tasting discipline as :func:`taste` -- at
    most ``budget`` calls to ``label`` -- but the answer is the single
    best batch found, returned labelled, with its goal cells filled in by
    the panel.

    The two goals are weighted equally once each has been scaled by its
    own observed spread; no exchange rate between a quality point and an
    alcohol point is assumed beyond that. ``None`` comes back only when
    there is nothing to taste.
    """
    engine = _search(rows, label, budget)
    return engine.best() if engine is not None else None
