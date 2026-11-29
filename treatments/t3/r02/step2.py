"""Step 2: predict a batch's panel score, and sort the cellar into kinds.

Two requests from the winemaker are answered here:

    guess(train, row) -> the score the panel will probably give one new
                         batch, worked out from its lab sheet alone.
    kinds(train)      -> a handful of groups of similar batches, each with
                         the score to expect from that kind of batch.

Column conventions are the ones fixed in step 1 and reused from it: a
name ending in ``+`` is a goal to maximise, ``-`` a goal to minimise, and
anything else is a lab reading. ``Quality+`` is the score the panel
awards, so it is the thing being predicted.

Which columns are allowed as inputs
-----------------------------------
Everything on the lab sheet is fair game except the panel's own verdict.
That means all the plain lab readings, plus any *other* goal column
(``Alcohol-`` is a goal to keep low, but it is still a number the lab
measures before the panel sits, and it is strongly tied to quality).
Because a caller may hand over a short row, or one with the other goals
left blank, two models are fitted: the full one, and a lab-readings-only
fallback used when the extra columns are not actually available. Both are
cheap at this size.

Cost
----
``guess`` is called once per test batch with the same ``train`` list, so
the fitted models are cached and reused; only the first call pays for
training. Fitting a few hundred rows takes a fraction of a second, and
each prediction is a single tree-ensemble lookup, so a whole 320-row test
split finishes in about a second.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import step1

MAXIMIZE = step1.MAXIMIZE
MINIMIZE = step1.MINIMIZE

NAN = float("nan")

# Forest size: enough trees that repeated calls give a stable number,
# small enough that fitting a few hundred rows is instant.
N_TREES = 300
SEED = 0

# "A few kinds": the winemaker has to be able to hold them all in mind.
MIN_KINDS = 2
MAX_KINDS = 6
# Don't split so finely that a kind is too small to generalise from.
MIN_ROWS_PER_KIND = 8


# --------------------------------------------------------------------------
# column bookkeeping
# --------------------------------------------------------------------------
def _strip_goal(name: str) -> str:
    """Column name without its goal marker."""
    return str(name).strip().rstrip(MAXIMIZE + MINIMIZE).strip()


def _target_index(header: Sequence[str], goals) -> int:
    """Index of the column being predicted: the panel's quality score."""
    for i, name in enumerate(header):
        if _strip_goal(name).lower() == "quality":
            return i
    # No column is literally called quality; fall back to a goal to
    # maximise, then to any goal, then to the last column.
    for index, direction in goals:
        if direction > 0:
            return index
    if goals:
        return goals[0][0]
    return len(header) - 1


# --------------------------------------------------------------------------
# the fitted model, built once per train set
# --------------------------------------------------------------------------
class _Model:
    """Everything learned from one train set, ready to answer questions."""

    def __init__(self, rows: Sequence[Sequence[Any]]) -> None:
        self.header = step1._header(rows)
        self.width = len(self.header)
        goals, labs = step1._classify(self.header)
        self.target = _target_index(self.header, goals)

        # Inputs: lab readings, plus the other goal columns (not the target).
        self.labs = [i for i in labs if i != self.target]
        extras = [i for i, _ in goals if i != self.target]
        self.full = sorted(set(self.labs) | set(extras))
        self.extras = extras
        if not self.full:  # degenerate CSV: nothing to learn from
            self.full = self.labs = []

        data = step1._data(rows, self.width)
        ys = [row[self.target] for row in data]
        usable = [i for i, y in enumerate(ys) if not math.isnan(y)]

        self.fallback = step1._median([ys[i] for i in usable]) if usable else 0.0
        self.low, self.high = -math.inf, math.inf
        self.full_model = None
        self.lab_model = None
        self.medians: Dict[int, float] = {}

        if not usable or not self.full:
            self.rows = [list(rows[i + 1]) for i in range(len(data))]
            self.data = data
            self.ys = ys
            return

        # Median of every input column, used to fill blanks.
        for index in self.full:
            self.medians[index] = step1._median([row[index] for row in data])

        y = np.asarray([ys[i] for i in usable], dtype=float)
        self.low, self.high = float(y.min()), float(y.max())

        self.full_model = self._fit([data[i] for i in usable], y, self.full)
        if self.labs and self.labs != self.full:
            self.lab_model = self._fit([data[i] for i in usable], y, self.labs)
        else:
            self.lab_model = self.full_model

        self.rows = [list(rows[i + 1]) for i in range(len(data))]
        self.data = data
        self.ys = ys

    # -- fitting -----------------------------------------------------------
    def _fit(self, rows: Sequence[Sequence[float]], y: np.ndarray, cols):
        """A random forest over the given columns.

        A forest is used rather than a linear fit because quality responds
        to these readings in bumpy, interacting ways (too little acid and
        too much are both bad), and because it needs no tuning to behave
        sensibly on a few hundred rows.
        """
        X = self._matrix(rows, cols)
        model = RandomForestRegressor(
            n_estimators=N_TREES,
            min_samples_leaf=1,
            n_jobs=-1,
            random_state=SEED,
        )
        model.fit(X, y)
        return model

    def _matrix(self, rows: Sequence[Sequence[float]], cols) -> np.ndarray:
        return np.asarray([[self._cell(row, i) for i in cols] for row in rows],
                          dtype=float)

    def _cell(self, row: Sequence[float], index: int) -> float:
        """One input value, with blanks replaced by the column median."""
        v = row[index] if index < len(row) else NAN
        if isinstance(v, float) and math.isnan(v):
            return self.medians.get(index, 0.0)
        return v

    # -- using it ----------------------------------------------------------
    def predict(self, row: Sequence[Any]) -> float:
        """Predicted panel score for one batch."""
        if self.full_model is None:
            return float(self.fallback)

        values = [step1._as_float(v) for v in row[: self.width]]

        # Use the richer model only when the extra goal columns really are
        # on this batch's lab sheet; otherwise fall back to lab readings.
        have_extras = all(
            i < len(values) and not math.isnan(values[i]) for i in self.extras
        )
        model = self.full_model if have_extras else self.lab_model
        cols = self.full if have_extras else self.labs

        X = self._matrix([values], cols)
        guessed = float(model.predict(X)[0])

        # Never promise a score the panel has never actually awarded.
        return min(max(guessed, self.low), self.high)

    def expected(self, indexes: Sequence[int]) -> float:
        """Score to expect from a group of train batches."""
        known = [self.ys[i] for i in indexes if not math.isnan(self.ys[i])]
        if known:
            return float(sum(known) / len(known))
        return float(self.fallback)


# --------------------------------------------------------------------------
# caching: guess() is called hundreds of times with the same train rows
# --------------------------------------------------------------------------
_CACHE: Dict[Any, _Model] = {}


def _cache_key(rows: Sequence[Sequence[Any]]) -> Any:
    """Cheap fingerprint of a train set.

    ``id`` alone could be recycled by a freed list, so the header and the
    first and last data rows are included. Values are stringified so that
    blank cells (NaN, which never equals itself) still compare equal.
    """
    def shape(row) -> Tuple[str, ...]:
        return tuple(str(v) for v in row)

    return (
        id(rows),
        len(rows),
        shape(rows[0]),
        shape(rows[1]) if len(rows) > 1 else (),
        shape(rows[-1]),
    )


def _model(rows: Sequence[Sequence[Any]]) -> _Model:
    key = _cache_key(rows)
    model = _CACHE.get(key)
    if model is None:
        if len(_CACHE) > 4:  # one train set per split; don't hoard
            _CACHE.clear()
        model = _Model(rows)
        _CACHE[key] = model
    return model


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def guess(train: Sequence[Sequence[Any]], row: Sequence[Any]) -> float:
    """Estimate the panel score for ``row``, learning only from ``train``.

    ``train`` is a full table (header first, then numbers); ``row`` is a
    single batch in the same column order. The batch's own quality value,
    if it happens to be present, is ignored.
    """
    if not train or len(train) < 2:
        return 0.0
    if row is None:
        return float(_model(train).fallback)
    return _model(train).predict(row)


def kinds(train: Sequence[Sequence[Any]]) -> List[Tuple[List[List[Any]], float]]:
    """Sort the batches into a few kinds and score each kind.

    Returns ``[(group_rows, expected_quality), ...]``, best kind first.
    ``group_rows`` holds the original train rows (no header) belonging to
    that kind; ``expected_quality`` is the average panel score those
    batches actually received.

    Grouping uses the lab readings only -- the chemistry is what the
    winemaker can recognise in a new batch -- standardised first so that a
    wide-ranging column like total SO2 cannot drown out pH. The number of
    kinds is picked by silhouette score over a small range, which asks
    "how cleanly separated are these groups?" rather than assuming a
    number in advance.
    """
    if not train or len(train) < 2:
        return []

    model = _model(train)
    n = len(model.data)
    if n == 0:
        return []

    cols = model.labs or model.full
    if not cols or n < MIN_KINDS * MIN_ROWS_PER_KIND:
        # Too little to split meaningfully: the cellar is one kind.
        return [(list(model.rows), model.expected(range(n)))]

    X = StandardScaler().fit_transform(model._matrix(model.data, cols))

    best_labels, best_score = None, -math.inf
    top = min(MAX_KINDS, max(MIN_KINDS, n // MIN_ROWS_PER_KIND))
    for k in range(MIN_KINDS, top + 1):
        labels = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit_predict(X)
        if len(set(labels)) < 2:
            continue
        try:
            score = silhouette_score(X, labels)
        except ValueError:
            continue
        if score > best_score:
            best_labels, best_score = labels, score

    if best_labels is None:
        return [(list(model.rows), model.expected(range(n)))]

    groups: Dict[int, List[int]] = {}
    for i, label in enumerate(best_labels):
        groups.setdefault(int(label), []).append(i)

    out = [
        ([model.rows[i] for i in indexes], model.expected(indexes))
        for indexes in groups.values()
    ]
    # Best kind first, with larger groups ahead of smaller ones on a tie.
    out.sort(key=lambda pair: (-pair[1], -len(pair[0])))
    return out
