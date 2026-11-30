"""step2.py -- prediction and grouping helpers for the winemaker's assistant.

Two more questions from the cellar, two functions:

  guess(train, row) -> the score the panel will probably give one batch,
                       read off its lab sheet alone
  kinds(train)      -> a few kinds of batch, each with the score to
                       expect from it

Rows arrive exactly as in step1: rows[0] is the header of column names,
rows[1:] are numeric batches, a name ending in '+' is a goal to maximize
and one ending in '-' a goal to minimize.  The panel's verdict is the
'Quality+' column; everything else on the row (lab readings and the
'Alcohol-' goal alike) is known before the panel sits, so everything
else is fair game as a feature.

Budget.  guess() is called once per test batch -- 320 times with the
very same train rows -- so the model is fitted once, remembered, and
reused; each later call is a single-row predict.  Fitting (a small
model bake-off by cross validation) and the clustering each cost a
couple of seconds on a few thousand rows, comfortably inside the 90
second budget for a split.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from sklearn.cluster import KMeans
from sklearn.ensemble import (
    ExtraTreesRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
)
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.preprocessing import StandardScaler

import step1

# Candidate numbers of kinds to offer the winemaker: "a few", not dozens.
MIN_KINDS = 2
MAX_KINDS = 6

# Guard rails so a surprisingly large table cannot blow the time budget.
MAX_ROWS_FOR_BAKEOFF = 5000
SILHOUETTE_SAMPLE = 1000


# --------------------------------------------------------------------------
# which column is the verdict, and which are the lab sheet
# --------------------------------------------------------------------------

def _target_index(header: Sequence[str]) -> int:
    """The column the panel fills in: 'Quality+' if present, else a goal.

    Named lookup first, because that is the question actually being
    asked.  Failing that, fall back to the last '+' goal, and failing
    even that to the last column, so the module still does something
    sensible on a differently labelled table.
    """
    for i, name in enumerate(header):
        if name.endswith("+") and name[:-1].strip().lower() == "quality":
            return i
    plus = [i for i, direction in step1._goal_columns(header) if direction > 0]
    if plus:
        return plus[-1]
    return max(len(header) - 1, 0)


def _feature_indices(header: Sequence[str], target: int) -> List[int]:
    """Everything on the lab sheet: every column except the verdict."""
    return [i for i in range(len(header)) if i != target]


# --------------------------------------------------------------------------
# the fitted model, remembered between calls
# --------------------------------------------------------------------------

class _Fitted:
    """Everything learned from one set of train rows."""

    __slots__ = ("header", "target", "features", "medians", "model",
                 "lo", "hi", "fallback", "rows", "X", "y")

    def __init__(self) -> None:
        self.header: List[str] = []
        self.target: int = 0
        self.features: List[int] = []
        self.medians: np.ndarray = np.zeros(0)
        self.model = None
        self.lo: float = 0.0
        self.hi: float = 0.0
        self.fallback: float = 0.0
        self.rows: List[Sequence[Any]] = []
        self.X: np.ndarray = np.zeros((0, 0))
        self.y: np.ndarray = np.zeros(0)

    def vector(self, row: Sequence[Any]) -> np.ndarray:
        """One batch as a feature vector, gaps filled with the typical value."""
        x = self.medians.copy()
        for slot, index in enumerate(self.features):
            if index < len(row):
                try:
                    value = float(row[index])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(value):
                    x[slot] = value
        return x

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Predicted scores, kept inside the range the panel actually uses."""
        if self.model is None or X.shape[0] == 0:
            return np.full(X.shape[0], self.fallback, dtype=float)
        out = np.asarray(self.model.predict(X), dtype=float)
        out[~np.isfinite(out)] = self.fallback
        return np.clip(out, self.lo, self.hi)


# One entry is enough for the workload (320 calls, one train set), but a
# handful are kept in case a harness interleaves splits.
_CACHE: "Dict[Tuple[Any, ...], _Fitted]" = {}
_CACHE_LIMIT = 8


def _fingerprint(train: Sequence[Sequence[Any]]) -> Tuple[Any, ...]:
    """A cheap key for 'the same train rows as last time'."""
    header, data_rows = step1._header_and_data(train)
    first = tuple(str(v) for v in data_rows[0]) if data_rows else ()
    last = tuple(str(v) for v in data_rows[-1]) if data_rows else ()
    return (id(train), len(data_rows), tuple(header), first, last)


def _candidates(n_rows: int) -> List[Tuple[str, Any]]:
    """The models worth trying on a table this size."""
    jobs = -1
    return [
        ("forest", RandomForestRegressor(
            n_estimators=300, min_samples_leaf=1, random_state=0, n_jobs=jobs)),
        ("extra", ExtraTreesRegressor(
            n_estimators=300, min_samples_leaf=1, random_state=0, n_jobs=jobs)),
        ("boost", HistGradientBoostingRegressor(
            max_iter=300, learning_rate=0.06, min_samples_leaf=10,
            early_stopping=True, validation_fraction=0.15, random_state=0)),
    ]


def _fit(train: Sequence[Sequence[Any]]) -> _Fitted:
    """Learn the lab-sheet-to-score relationship, once per train set."""
    key = _fingerprint(train)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached

    header, data_rows = step1._header_and_data(train)
    fit = _Fitted()
    fit.header = header
    fit.rows = data_rows
    fit.target = _target_index(header)
    fit.features = _feature_indices(header, fit.target)

    # Median per feature column, reused as the filler for missing readings.
    # step1.summary already computes exactly these medians by name.
    profile = step1.summary(train)
    fit.medians = np.array(
        [float(profile.get(header[i], 0.0)) for i in fit.features], dtype=float)

    if not data_rows or not fit.features:
        _remember(key, fit)
        return fit

    X = np.column_stack([step1._column(data_rows, i) for i in fit.features])
    y = step1._column(data_rows, fit.target)

    # Fill feature gaps; drop only the batches whose verdict is unknown,
    # since those teach nothing about the panel.
    for slot in range(X.shape[1]):
        column = X[:, slot]
        column[~np.isfinite(column)] = fit.medians[slot]
    labelled = np.isfinite(y)

    fit.X = X
    fit.y = y
    if not labelled.any():
        _remember(key, fit)
        return fit

    Xl, yl = X[labelled], y[labelled]
    fit.fallback = float(np.median(yl))
    fit.lo = float(np.min(yl))
    fit.hi = float(np.max(yl))

    if Xl.shape[0] < 8 or fit.lo == fit.hi:
        # Too little to learn from (or nothing to learn): quote the typical
        # score and stop pretending otherwise.
        _remember(key, fit)
        return fit

    # A small bake-off: whichever model predicts held-out batches closest,
    # judged on mean absolute error because the panel's score is a coarse
    # whole-number verdict and a single odd batch should not decide it.
    candidates = _candidates(Xl.shape[0])
    best, best_error = None, float("inf")
    if Xl.shape[0] <= MAX_ROWS_FOR_BAKEOFF:
        folds = KFold(n_splits=min(5, Xl.shape[0]), shuffle=True, random_state=0)
        for _name, model in candidates:
            try:
                scores = cross_val_score(
                    model, Xl, yl, cv=folds,
                    scoring="neg_mean_absolute_error", n_jobs=None)
                error = -float(np.mean(scores))
            except Exception:
                continue
            if np.isfinite(error) and error < best_error:
                best, best_error = model, error
    if best is None:
        best = candidates[0][1]

    try:
        best.fit(Xl, yl)
        fit.model = best
    except Exception:
        fit.model = None  # fall back to the typical score

    _remember(key, fit)
    return fit


def _remember(key: Tuple[Any, ...], fit: _Fitted) -> None:
    """Keep the fitted model around for the next 319 calls."""
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = fit


# --------------------------------------------------------------------------
# the two answers
# --------------------------------------------------------------------------

def guess(train: Sequence[Sequence[Any]], row: Sequence[Any]) -> float:
    """Predicted 'Quality+' for one batch, learned only from `train`.

    The batch's own verdict column, if the row carries one, is ignored:
    the estimate comes from the lab sheet alone.  The answer is held
    inside the range of scores the panel has actually handed out.
    """
    fit = _fit(train)
    if row is None or not fit.features:
        return float(fit.fallback)
    x = fit.vector(row).reshape(1, -1)
    return float(fit.predict(x)[0])


def kinds(train: Sequence[Sequence[Any]]) -> List[Tuple[List[Sequence[Any]], float]]:
    """Group the batches into a few kinds, each with the score to expect.

    Batches are grouped by their lab sheets (standardized first, so a
    wide-ranging reading like total SO2 does not drown out pH), and the
    number of kinds is chosen by silhouette score over a small range --
    the winemaker wants a few recognizable kinds, not one per barrel.

    Returns (group_rows, expected_quality) pairs, best kind first.  The
    groups are the original row objects, without the header, and together
    they partition train[1:] exactly once.  A kind's expected score is
    the mean verdict of its known batches, falling back to the model's
    estimate when no batch in the kind has been scored yet.
    """
    fit = _fit(train)
    data_rows = fit.rows
    if not data_rows:
        return []

    def answer(members: Sequence[int]) -> Tuple[List[Sequence[Any]], float]:
        rows = [data_rows[i] for i in members]
        if fit.y.size:
            known = fit.y[list(members)]
            known = known[np.isfinite(known)]
            if known.size:
                return rows, round(float(np.mean(known)), 6)
        if fit.X.size:
            predicted = fit.predict(fit.X[list(members)])
            return rows, round(float(np.mean(predicted)), 6)
        return rows, round(float(fit.fallback), 6)

    n = len(data_rows)
    if n < 2 * MIN_KINDS or not fit.features or fit.X.size == 0:
        return [answer(range(n))]

    X = StandardScaler().fit_transform(fit.X)
    upper = min(MAX_KINDS, n // 2)
    best_labels, best_score = None, -2.0
    for k in range(MIN_KINDS, max(upper, MIN_KINDS) + 1):
        try:
            labels = KMeans(n_clusters=k, n_init=10, random_state=0).fit_predict(X)
        except Exception:
            continue
        if len(set(labels)) < 2:
            continue
        try:
            score = float(silhouette_score(
                X, labels,
                sample_size=min(SILHOUETTE_SAMPLE, n), random_state=0))
        except Exception:
            continue
        if score > best_score:
            best_labels, best_score = labels, score

    if best_labels is None:
        return [answer(range(n))]

    groups: Dict[int, List[int]] = {}
    for i, label in enumerate(best_labels):
        groups.setdefault(int(label), []).append(i)

    out = [answer(members) for members in groups.values()]
    out.sort(key=lambda pair: -pair[1])  # the kinds worth making, first
    return out
