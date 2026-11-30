"""step2.py -- prediction and grouping for the winemaker's assistant.

Two more questions from the winemaker are answered here:

  * "Before the panel sits, estimate what score this new batch will get
    from its lab sheet alone."            ->  guess(train, row)
  * "Group our batches into a few kinds, and tell me what score to expect
    from each kind."                      ->  kinds(train)

Column naming convention is the same as in :mod:`step1`:

    "Name+"   goal, higher is better   (e.g. Quality+)
    "Name-"   goal, lower is better    (e.g. Alcohol-)
    "Name"    ordinary lab reading

The panel score (``Quality+``) is what we predict; everything else on the
row -- the plain lab readings *and* the minimise goal (alcohol is measured
in the lab, not voted on by the panel) -- is fair game as input, because
those are exactly the numbers on the lab sheet that arrives before the
panel sits.

Cost
----
``guess`` is called once per test batch with the *same* train rows, so the
model is fitted once and cached on a fingerprint of the training table; the
remaining 319 calls are a single ``predict`` on one row.  Fitting means a
small cross-validated bake-off between a ridge, a random forest and a
gradient booster on a few hundred rows: a couple of seconds, once.
``kinds`` fits k-means for a handful of k values on the same data.  Both
are comfortably inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

import step1

from sklearn.cluster import KMeans
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import RidgeCV
from sklearn.metrics import silhouette_score
from sklearn.model_selection import KFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

RANDOM_STATE = 0

# The winemaker wants "a few kinds", not a catalogue.
MIN_KINDS = 2
MAX_KINDS = 6
MIN_ROWS_PER_KIND = 12


# --------------------------------------------------------------------------
# which column is the panel score, and which are the lab sheet
# --------------------------------------------------------------------------

def _target_index(header):
    """Index of the column we predict: the panel score, i.e. ``Quality+``.

    Prefers a maximise goal actually called "Quality"; otherwise the first
    maximise goal; otherwise, if the header carries no goal marker at all,
    the last column (the usual CSV layout).
    """
    goals = step1.goal_columns(header)
    maximise = [i for i, weight in goals if weight > 0]
    for i in maximise:
        if step1.column_name(header[i]).strip().lower().startswith("quality"):
            return i
    if maximise:
        return maximise[0]
    if goals:
        return goals[0][0]
    return len(header) - 1 if header else 0


def _feature_indices(header, target):
    """Everything on the lab sheet: all columns except the panel score."""
    return [i for i in range(len(header)) if i != target]


# --------------------------------------------------------------------------
# turning rows of mixed junk into a clean numeric matrix
# --------------------------------------------------------------------------

def _value(row, index, fallback):
    """One numeric cell, with blanks/garbage/short rows filled in."""
    if 0 <= index < len(row):
        value = step1._as_float(row[index])
        if value is not None:
            return value
    return fallback


def _matrix(data, indices, fallbacks):
    if not data:
        return np.zeros((0, len(indices)), dtype=float)
    return np.asarray(
        [[_value(row, j, fallbacks[j]) for j in indices] for row in data],
        dtype=float,
    )


def _align(row, header, target):
    """Make a test row line up with the training header.

    A test batch normally arrives as a full row (panel score included but
    ignored).  If it arrives one column short we assume the score itself was
    the thing left out and slot a placeholder back in, so the lab readings
    still land under the right names.
    """
    row = list(row)
    if len(row) == len(header) - 1 and len(header) > 0:
        row.insert(target, None)
    return row


# --------------------------------------------------------------------------
# the fitted model, built once per training table
# --------------------------------------------------------------------------

def _candidates(n_rows):
    """Models worth trying on a few hundred rows of lab chemistry."""
    models = [
        ("ridge", make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))),
        (
            "forest",
            RandomForestRegressor(
                n_estimators=300,
                min_samples_leaf=1,
                random_state=RANDOM_STATE,
                n_jobs=-1,
            ),
        ),
    ]
    # Boosting needs a few rows per leaf to be worth its fitting time.
    if n_rows >= 60:
        models.append(
            (
                "boost",
                GradientBoostingRegressor(
                    n_estimators=300,
                    learning_rate=0.05,
                    max_depth=3,
                    subsample=0.9,
                    random_state=RANDOM_STATE,
                ),
            )
        )
    return models


class _Model:
    """Everything needed to score one new batch from its lab sheet."""

    def __init__(self, header, data):
        self.header = [str(name) for name in header]
        self.target = _target_index(self.header)
        self.features = _feature_indices(self.header, self.target)

        # Column medians stand in for anything missing, in training and at
        # prediction time alike.
        self.fallbacks = {
            j: step1._median(step1._column_values(data, j))
            for j in range(len(self.header))
        }

        y_raw = [_value(row, self.target, None) for row in data]
        keep = [i for i, value in enumerate(y_raw) if value is not None]
        labelled = [data[i] for i in keep]

        self.y = np.asarray([y_raw[i] for i in keep], dtype=float)
        self.X = _matrix(labelled, self.features, self.fallbacks)
        self.rows = labelled

        self.default = float(np.median(self.y)) if self.y.size else 0.0
        self.low = float(self.y.min()) if self.y.size else 0.0
        self.high = float(self.y.max()) if self.y.size else 0.0

        self.estimator = self._fit()

    # -- fitting ---------------------------------------------------------

    def _fit(self):
        n = len(self.y)
        if n < 5 or self.X.shape[1] == 0:
            return None  # too little to learn from; fall back to the median

        candidates = _candidates(n)
        folds = KFold(n_splits=min(5, n), shuffle=True, random_state=RANDOM_STATE)

        best, best_score = None, -np.inf
        for _name, model in candidates:
            try:
                scores = cross_val_score(
                    model,
                    self.X,
                    self.y,
                    cv=folds,
                    scoring="neg_mean_squared_error",
                )
            except Exception:
                continue
            score = float(np.mean(scores))
            if score > best_score:
                best, best_score = model, score

        if best is None:
            best = _candidates(n)[0][1]
        try:
            best.fit(self.X, self.y)
        except Exception:
            return None
        return best

    # -- using -----------------------------------------------------------

    def predict_matrix(self, X):
        if self.estimator is None or X.shape[0] == 0:
            return np.full(X.shape[0], self.default, dtype=float)
        try:
            pred = np.asarray(self.estimator.predict(X), dtype=float)
        except Exception:
            return np.full(X.shape[0], self.default, dtype=float)
        pred = np.where(np.isfinite(pred), pred, self.default)
        # The panel cannot award a score outside the range it has ever
        # awarded, so neither will we.
        return np.clip(pred, self.low, self.high)

    def predict_row(self, row):
        row = _align(row, self.header, self.target)
        x = np.asarray(
            [[_value(row, j, self.fallbacks[j]) for j in self.features]],
            dtype=float,
        )
        return float(self.predict_matrix(x)[0])


# --------------------------------------------------------------------------
# cache: one fit per training table, reused across the 320 test batches
# --------------------------------------------------------------------------

_CACHE = {}
_CACHE_LIMIT = 4


def _fingerprint(rows):
    """Cheap, order-sensitive signature of a training table."""
    n = len(rows)
    header = tuple(str(name) for name in rows[0]) if n else ()
    probe = []
    for i in (1, n // 2, n - 1):
        if 0 < i < n:
            cell = tuple(
                v if (v := step1._as_float(value)) is not None else math.nan
                for value in rows[i]
            )
            probe.append(cell)
    return (n, header, tuple(probe))


def _model(train):
    header, data = step1._split_table(train)
    key = _fingerprint(train)
    model = _CACHE.get(key)
    if model is None:
        model = _Model(header, data)
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        _CACHE[key] = model
    return model


# --------------------------------------------------------------------------
# "estimate what score this new batch will get from its lab sheet alone"
# --------------------------------------------------------------------------

def guess(train, row):
    """Predicted panel score (``Quality+``) for one batch.

    Only ``train`` is learned from; any score already sitting on ``row`` is
    ignored.  With no usable training labels this returns the median score
    of the cellar's history, which is the best guess available.
    """
    if not train or len(train) < 2:
        return 0.0
    return _model(train).predict_row(row)


# --------------------------------------------------------------------------
# "group our batches into a few kinds, and what score to expect from each"
# --------------------------------------------------------------------------

def _best_clustering(X, n_rows):
    """k-means with k chosen by silhouette; returns labels (or None)."""
    top = min(MAX_KINDS, max(MIN_KINDS, n_rows // MIN_ROWS_PER_KIND))
    if n_rows < 2 * MIN_KINDS or X.shape[1] == 0:
        return None

    scaled = StandardScaler().fit_transform(X)
    best, best_score = None, -np.inf
    for k in range(MIN_KINDS, max(MIN_KINDS, top) + 1):
        if k >= n_rows:
            break
        try:
            labels = KMeans(n_clusters=k, n_init=10, random_state=RANDOM_STATE).fit_predict(scaled)
        except Exception:
            continue
        if len(set(labels)) < 2:
            continue
        try:
            score = float(silhouette_score(scaled, labels))
        except Exception:
            continue
        if score > best_score:
            best, best_score = labels, score
    return best


def kinds(train):
    """A few kinds of batch, each with the score to expect from it.

    Returns ``[(group_rows, expected_quality), ...]``, best expected score
    first.  Grouping uses only the lab sheet (so a new batch can be placed
    in a kind before the panel sits); the expected score of a kind is the
    mean panel score of the training batches that fell into it, which is
    what the winemaker would actually see from a cellar full of that kind.
    """
    if not train or len(train) < 2:
        return []

    model = _model(train)
    rows, X, y = model.rows, model.X, model.y
    if not rows:
        return []

    labels = _best_clustering(X, len(rows))
    if labels is None:
        # Not enough history to split meaningfully: one kind, the cellar.
        return [([list(r) for r in rows], float(np.mean(y)))]

    groups = []
    for label in sorted(set(labels)):
        members = np.flatnonzero(labels == label)
        if members.size == 0:
            continue
        groups.append(
            (
                [list(rows[i]) for i in members],
                float(np.mean(y[members])),
            )
        )

    groups.sort(key=lambda pair: -pair[1])
    return groups
