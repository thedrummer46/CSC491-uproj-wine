"""Step 6: explain the scores -- what matters, and what is going wrong.

Two more requests from the winemaker:

    blame(train, k=3) -> the ``k`` lab readings that matter most for
        whether a batch scores well, most important first.

    dragging(train) -> the readings that sit too high or too low in the
        poor batches (``Quality+`` below 6), worst offender first, as
        ``(column name, 'high'|'low')`` pairs.

Column conventions are the ones fixed in step 1 and reused from it: a
name ending in ``+`` is a goal to maximise, ``-`` a goal to minimise,
and everything else is a lab reading.

Only lab readings are ever named
--------------------------------
Both answers are things the cellar can act on, so only lab readings are
considered -- never a goal column. ``Alcohol-`` is excluded even though
step 2 happily uses it to predict: telling a winemaker that alcohol
explains quality is telling them about the outcome of fermentation, not
about a dial they can turn before it starts.

What "matters most" means here
------------------------------
Importance is measured by *permutation importance*: a random forest is
fitted on the lab readings, then one reading at a time is shuffled and
the loss of accuracy recorded. A reading matters to the extent that
destroying it hurts the predictions. This is preferred to the forest's
built-in impurity importances, which quietly favour columns with many
distinct values, and to a correlation, which cannot see that quality
responds to acidity in a bumpy, interacting way.

Crucially the shuffling is scored on batches the forest never trained
on, averaged over a 3-fold split of the cellar. Measured on the training
rows themselves, a deep forest looks heavily dependent on every column
it memorised, so in-sample importances flatter the noisy readings. Each
fold trains on two thirds and measures on the held-out third, so what
comes back is how much a reading helps on batches not yet seen.

What "dragging them down" means here
------------------------------------
A poor batch is one the panel scored below 6. For each lab reading the
poor batches are compared with the rest using Cliff's delta -- the
chance that a randomly chosen poor batch reads higher than a randomly
chosen decent one, minus the chance it reads lower. It is a rank
comparison, so it needs no assumption about the shape of the
distributions, it is immune to a few wild cells, and it is already on a
common scale across columns (-1 to +1), which is what makes ranking
different readings against each other meaningful. A positive delta means
the poor batches read high on that column, a negative one that they read
low.

A difference on its own is not blame, though: a reading can separate
poor from decent batches while being irrelevant to quality, just by
travelling with something that is not. So each shift is tempered by that
reading's permutation importance, and a reading whose shuffling does not
hurt predictions at all is not reported however badly it is shifted.
Small shifts (Cliff's delta under 0.1, the usual "negligible" line) are
left out too, so the list names the handful of readings genuinely worth
chasing rather than every column on the sheet.

Cost
----
Each function is called once per split on 1279 rows and 11 readings. The
work is three forest fits on ~850 rows plus 11 x 8 shuffled predictions
over ~426 held-out rows per fold -- a few seconds in total, and the
result is cached so the second of the two calls is free. Well inside the
90-second budget.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

import step1
import step2

HIGH = "high"
LOW = "low"

# The line the winemaker drew: below this the panel was unimpressed.
POOR_BELOW = 6.0

# How many readings to name when the caller does not say.
DEFAULT_K = 3

# Forest and shuffling budget. Smaller than step 2's forest because this
# one is fitted three times and then interrogated column by column.
N_TREES = 200
N_FOLDS = 3
N_REPEATS = 8
SEED = step2.SEED + 2

# Below this many scored batches a held-out forest tells us nothing, so
# importance falls back to a rank correlation.
MIN_ROWS_FOR_FOREST = 30

# Neither group of batches is worth comparing if it is smaller than this.
MIN_GROUP = 5

# Cliff's delta below which a shift is conventionally negligible.
MIN_DELTA = 0.1


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _cliffs_delta(poor: np.ndarray, good: np.ndarray) -> float:
    """P(poor reads higher) - P(poor reads lower), in [-1, +1].

    Computed by binary search into the sorted decent batches rather than
    over all pairs, so 600 x 700 comparisons cost a sort instead of half
    a million subtractions. Ties count for neither side.
    """
    n1, n2 = int(poor.size), int(good.size)
    if n1 == 0 or n2 == 0:
        return float("nan")

    ordered = np.sort(good)
    lower = int(np.searchsorted(ordered, poor, side="left").sum())
    lower_or_equal = int(np.searchsorted(ordered, poor, side="right").sum())
    higher = n1 * n2 - lower_or_equal
    return float(lower - higher) / float(n1 * n2)


# --------------------------------------------------------------------------
# everything learned from one train set
# --------------------------------------------------------------------------
class _Explainer:
    """Importances of the lab readings, and how the poor batches differ."""

    def __init__(self, rows: Sequence[Sequence[Any]]) -> None:
        # step 2 already knows which column the panel scores, which
        # columns are lab readings, and the median of each (for blanks).
        model = step2._model(rows)
        self.model = model

        self.cols: List[int] = list(model.labs)       # lab readings only
        self.names: List[str] = [model.header[i] for i in self.cols]

        usable = [i for i, y in enumerate(model.ys) if not math.isnan(y)]
        self.y = np.asarray([model.ys[i] for i in usable], dtype=float)
        if self.cols and usable:
            self.X = model._matrix([model.data[i] for i in usable], self.cols)
        else:
            self.X = np.zeros((len(usable), len(self.cols)), dtype=float)

        self.importance = self._importances()

    # -- which readings matter --------------------------------------------
    def _importances(self) -> np.ndarray:
        """Permutation importance per lab reading, averaged over folds."""
        if not self.cols:
            return np.zeros(0)
        if self.X.shape[0] < MIN_ROWS_FOR_FOREST or float(np.std(self.y)) <= 1e-12:
            return self._correlations()

        try:
            n_rows = self.X.shape[0]
            folds = max(2, min(N_FOLDS, n_rows // 10))
            splitter = KFold(n_splits=folds, shuffle=True, random_state=SEED)

            total = np.zeros(len(self.cols))
            counted = 0
            for train_idx, check_idx in splitter.split(self.X):
                if len(check_idx) < 2 or float(np.std(self.y[train_idx])) <= 1e-12:
                    continue
                forest = RandomForestRegressor(
                    n_estimators=N_TREES,
                    min_samples_leaf=1,
                    n_jobs=-1,
                    random_state=SEED,
                )
                forest.fit(self.X[train_idx], self.y[train_idx])
                result = permutation_importance(
                    forest,
                    self.X[check_idx],
                    self.y[check_idx],
                    n_repeats=N_REPEATS,
                    random_state=SEED,
                    n_jobs=1,
                )
                total += np.asarray(result.importances_mean, dtype=float)
                counted += 1

            if counted:
                return total / counted
        except Exception:
            pass

        return self._correlations()

    def _correlations(self) -> np.ndarray:
        """Fallback strength: |rank correlation| with the panel's score.

        Used only when there are too few scored batches to hold any out,
        or when a forest refuses to fit. Ranks rather than raw values, so
        a handful of odd cells cannot invent a relationship.
        """
        out = np.zeros(len(self.cols))
        if self.X.shape[0] < 3:
            return out

        yr = np.asarray(step1._average_ranks(list(self.y)), dtype=float)
        yr = yr - yr.mean()
        y_norm = float(np.linalg.norm(yr))
        if y_norm <= 1e-12:
            return out

        for j in range(len(self.cols)):
            xr = np.asarray(step1._average_ranks(list(self.X[:, j])), dtype=float)
            xr = xr - xr.mean()
            x_norm = float(np.linalg.norm(xr))
            if x_norm > 1e-12:
                out[j] = abs(float(xr @ yr) / (x_norm * y_norm))
        return out

    # -- reading the answers off ------------------------------------------
    def ranking(self) -> List[str]:
        """Lab readings, most important for quality first.

        Ties (and a cellar where nothing matters) fall back to the order
        the columns appear in the CSV, so the answer is deterministic.
        """
        order = sorted(
            range(len(self.cols)),
            key=lambda j: (-float(self.importance[j]), j),
        )
        return [self.names[j] for j in order]

    def shifts(self) -> List[Tuple[str, str]]:
        """Readings that sit wrong in the poor batches, worst first."""
        if not self.cols or self.X.shape[0] == 0:
            return []

        poor = self.y < POOR_BELOW
        decent = ~poor
        if int(poor.sum()) < MIN_GROUP or int(decent.sum()) < MIN_GROUP:
            # Either every batch is poor or none is: there is nothing to
            # compare the poor batches against, so we say nothing.
            return []

        peak = float(np.max(self.importance)) if self.importance.size else 0.0

        scored: List[Tuple[float, float, int, str, str]] = []
        for j in range(len(self.cols)):
            column = self.X[:, j]
            bad = column[poor]
            ok = column[decent]
            bad = bad[np.isfinite(bad)]
            ok = ok[np.isfinite(ok)]
            if bad.size < MIN_GROUP or ok.size < MIN_GROUP:
                continue

            delta = _cliffs_delta(bad, ok)
            if not math.isfinite(delta) or abs(delta) < MIN_DELTA:
                continue

            strength = float(self.importance[j])
            if strength <= 0.0:
                # Shuffling this reading does not hurt the predictions, so
                # it is a passenger, not a cause.
                continue

            # Severity: how cleanly the reading separates poor from decent
            # batches, tempered by how much it actually matters. The square
            # root keeps a reading of middling importance from being written
            # off when its shift is large.
            weight = math.sqrt(strength / peak) if peak > 0.0 else 1.0
            scored.append(
                (abs(delta) * weight, abs(delta), j, self.names[j],
                 HIGH if delta > 0 else LOW)
            )

        # Worst first; equal severity goes to the bigger shift, then to the
        # earlier column so the result is deterministic.
        scored.sort(key=lambda item: (-item[0], -item[1], item[2]))
        return [(name, direction) for _, _, _, name, direction in scored]


# --------------------------------------------------------------------------
# caching: blame() and dragging() share one fit of the same train set
# --------------------------------------------------------------------------
_CACHE: Dict[Any, _Explainer] = {}


def _explainer(rows: Sequence[Sequence[Any]]) -> _Explainer:
    key = step2._cache_key(rows)
    explainer = _CACHE.get(key)
    if explainer is None:
        if len(_CACHE) > 4:  # one train set per split; don't hoard
            _CACHE.clear()
        explainer = _Explainer(rows)
        _CACHE[key] = explainer
    return explainer


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def blame(train: Sequence[Sequence[Any]], k: int = DEFAULT_K) -> List[str]:
    """The ``k`` lab readings that matter most for ``Quality+``.

    ``train`` is a full table (header first, then numbers). Returns
    column names exactly as they appear in the header, most important
    first. Only lab readings are ever named -- goal columns (``Quality+``
    itself and ``Alcohol-``) are outcomes, not dials the cellar can turn
    before fermentation.

    Fewer than ``k`` names come back only when the CSV has fewer lab
    readings than that; an empty list when there is nothing to learn
    from.
    """
    if not train or len(train) < 2:
        return []

    try:
        want = int(k)
    except (TypeError, ValueError):
        want = DEFAULT_K
    if want <= 0:
        return []

    return _explainer(train).ranking()[:want]


def dragging(train: Sequence[Sequence[Any]]) -> List[Tuple[str, str]]:
    """Which readings are dragging the poor batches down.

    ``train`` is a full table (header first, then numbers). A poor batch
    is one the panel scored below 6. Returns ``[(column name, 'high'),
    ...]`` -- ``'high'`` meaning the poor batches read too high on that
    reading and it should come down, ``'low'`` that it should come up --
    with the worst offender first.

    A reading is listed only if it both separates the poor batches from
    the rest by more than a negligible margin and carries real predictive
    weight for quality, so the list is short by design. An empty list
    means the poor batches' chemistry is not distinguishable from
    everyone else's -- or that there are too few batches on one side of
    the line to compare.
    """
    if not train or len(train) < 2:
        return []
    return _explainer(train).shifts()
