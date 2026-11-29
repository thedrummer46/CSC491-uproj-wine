"""Step 2 of the winemaker's assistant.

Two more questions are answered here:

* ``guess(train, row)``  -> the score the panel is likely to give a new
  batch, read off its lab sheet alone.
* ``kinds(train)``       -> a handful of batch "kinds" (clusters of
  similar lab sheets) together with the score to expect from each.

The column naming convention and the small table helpers come from
:mod:`step1` and are reused rather than rewritten:

  ``Name+``  goal, higher is better
  ``Name-``  goal, lower is better
  ``Name``   plain lab reading

The lab sheet is everything that is *not* a goal column, so the
predictor never peeks at a goal when guessing another one.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.cluster import KMeans
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import step1

# Candidate numbers of batch kinds; "a few kinds" means a few.
K_RANGE = (2, 3, 4, 5, 6)

# Rows sampled when scoring a clustering (silhouette is quadratic).
SILHOUETTE_SAMPLE = 600

RANDOM_STATE = 0


# ---------------------------------------------------------------- layout

def _target_index(header):
    """Index of the column the panel scores, preferably ``Quality+``.

    Falls back to the first maximized goal, then the first minimized one.
    """
    maximize, minimize, _ = step1._classify(header)
    for i in maximize:
        if header[i][:-1].strip().lower().startswith("quality"):
            return i
    if maximize:
        return maximize[0]
    if minimize:
        return minimize[0]
    return None


def _feature_indices(header, target):
    """Columns of the lab sheet: the plain readings, goals excluded."""
    _, _, readings = step1._classify(header)
    features = [i for i in readings if i != target]
    if not features:
        # Degenerate header (everything is a goal): use whatever is left.
        features = [i for i in range(len(header)) if i != target]
    return features


def _matrix(data, features):
    """Feature matrix; unusable cells become NaN for the imputer."""
    out = np.full((len(data), len(features)), np.nan, dtype=float)
    for r, row in enumerate(data):
        for c, idx in enumerate(features):
            value = step1._number(row[idx]) if idx < len(row) else None
            if value is not None:
                out[r, c] = value
    return out


def _vector(row, features):
    """One lab sheet as a 1 x n_features matrix."""
    out = np.full((1, len(features)), np.nan, dtype=float)
    for c, idx in enumerate(features):
        value = step1._number(row[idx]) if idx < len(row) else None
        if value is not None:
            out[0, c] = value
    return out


# ------------------------------------------------------------- the model

class _Model:
    """Everything learned from one set of train rows, fitted once.

    Two complementary regressors are averaged: a random forest and a
    histogram gradient booster. Both are quick on a cellar-sized log and
    they make different mistakes, so the blend is steadier than either.
    """

    def __init__(self, rows):
        self.header, data = step1._split_rows(rows)
        self.target = _target_index(self.header) if self.header else None
        self.features = (
            _feature_indices(self.header, self.target)
            if self.target is not None
            else []
        )
        self.fallback = 0.0
        self.data = []
        self.y = np.empty(0)
        self.X = np.empty((0, 0))
        self.models = []

        if self.target is None or not data:
            return

        # Keep only batches whose panel score is actually readable.
        kept, targets = [], []
        for row in data:
            value = step1._number(row[self.target]) if self.target < len(row) else None
            if value is not None:
                kept.append(list(row))
                targets.append(value)
        self.data = kept
        if not kept:
            typical = step1.summary(rows).get(self.header[self.target])
            if typical is not None:
                self.fallback = float(typical)
            return

        self.y = np.asarray(targets, dtype=float)
        self.fallback = float(np.median(self.y))
        self.X = _matrix(kept, self.features)

        # Nothing to learn from: a single batch, or no usable reading.
        if len(kept) < 5 or not np.isfinite(self.X).any():
            return

        forest = make_pipeline(
            SimpleImputer(strategy="median", keep_empty_features=True),
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=1,
                n_jobs=-1,
                random_state=RANDOM_STATE,
            ),
        )
        booster = HistGradientBoostingRegressor(
            max_iter=400,
            learning_rate=0.06,
            early_stopping=True,
            validation_fraction=0.15,
            random_state=RANDOM_STATE,
        )
        for model in (forest, booster):
            try:
                model.fit(self.X, self.y)
                self.models.append(model)
            except Exception:
                pass

    # ------------------------------------------------------------ usage

    def predict_matrix(self, X):
        """Average the fitted regressors; the cellar median if none fitted."""
        if not self.models or X.shape[0] == 0:
            return np.full(X.shape[0], self.fallback, dtype=float)
        total = np.zeros(X.shape[0], dtype=float)
        for model in self.models:
            total += np.asarray(model.predict(X), dtype=float).ravel()
        return total / len(self.models)

    def predict_row(self, row):
        if self.target is None or not self.features:
            return self.fallback
        value = float(self.predict_matrix(_vector(row, self.features))[0])
        if not math.isfinite(value):
            return self.fallback
        return value


# ---------------------------------------------------------------- cache

# ``guess`` is called once per test batch with the same train rows, so the
# fitted model is kept between calls. Identity is checked first (cheap);
# a content fingerprint is only computed if the object differs.
_cached_rows = None
_cached_print = None
_cached_model = None


def _fingerprint(rows):
    header, data = step1._split_rows(rows)
    return (
        tuple(header),
        len(data),
        tuple(tuple(str(cell) for cell in row) for row in data[:3]),
        tuple(tuple(str(cell) for cell in row) for row in data[-3:]),
    )


def _model_for(rows):
    global _cached_rows, _cached_print, _cached_model

    if _cached_model is not None and rows is _cached_rows:
        return _cached_model

    stamp = _fingerprint(rows)
    if _cached_model is not None and stamp == _cached_print:
        _cached_rows = rows
        return _cached_model

    _cached_model = _Model(rows)
    _cached_rows = rows
    _cached_print = stamp
    return _cached_model


# ------------------------------------------------------------------- API

def guess(train, row):
    """Predicted panel score for one batch, learned from ``train`` only.

    Only the lab-sheet columns of ``row`` are read, so this works before
    the panel sits and even if the goal columns are blank.
    """
    if not train:
        return 0.0
    model = _model_for(train)
    if row is None:
        return model.fallback
    return model.predict_row(row)


def kinds(train):
    """Group the batches into a few kinds and score each kind.

    Batches are grouped by their lab sheets (standardised, so no single
    reading dominates the distance). The number of kinds is the one with
    the best silhouette, i.e. the grouping the data itself supports.
    Each kind reports the mean panel score of its batches -- that is the
    score to expect from the next batch of that kind -- and the kinds
    come back best first.

    Returns a list of ``(group_rows, expected_quality)`` pairs, where
    ``group_rows`` holds the original data rows of that kind (no header).
    """
    if not train:
        return []

    model = _model_for(train)
    data = model.data
    if not data:
        header, raw = step1._split_rows(train)
        if not raw:
            return []
        return [([list(r) for r in raw], model.fallback)]

    # Too few batches to split meaningfully: one kind, the whole cellar.
    if len(data) < min(K_RANGE) * 2 or not model.features:
        return [([list(r) for r in data], float(np.mean(model.y)))]

    X = SimpleImputer(strategy="median", keep_empty_features=True).fit_transform(model.X)
    X = StandardScaler().fit_transform(X)
    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    rng = np.random.RandomState(RANDOM_STATE)
    if len(X) > SILHOUETTE_SAMPLE:
        sample = rng.choice(len(X), SILHOUETTE_SAMPLE, replace=False)
    else:
        sample = np.arange(len(X))

    best_labels, best_score = None, -2.0
    for k in K_RANGE:
        if k >= len(X):
            break
        try:
            labels = KMeans(
                n_clusters=k, n_init=10, random_state=RANDOM_STATE
            ).fit_predict(X)
        except Exception:
            continue
        if len(set(labels)) < 2:
            continue
        sub = labels[sample]
        if len(set(sub)) < 2:
            sub_score = -2.0
        else:
            sub_score = silhouette_score(X[sample], sub)
        if sub_score > best_score:
            best_labels, best_score = labels, sub_score

    if best_labels is None:
        return [([list(r) for r in data], float(np.mean(model.y)))]

    groups = []
    for label in sorted(set(best_labels)):
        members = np.flatnonzero(best_labels == label)
        rows = [list(data[i]) for i in members]
        expected = float(np.mean(model.y[members]))
        if not math.isfinite(expected):
            expected = model.fallback
        groups.append((rows, expected))

    groups.sort(key=lambda pair: -pair[1])
    return groups
