"""Step 2: prediction and grouping for the winemaker's assistant.

Two requests from the cellar:

* "Before the panel sits, estimate what score this new batch will get from its
  lab sheet alone."  -> ``guess(train, row)``
* "Group our batches into a few kinds, and tell me what score to expect from
  each kind."  -> ``kinds(train)``

A "rows" object keeps the step 1 shape: a list of lists whose first element is
the header (strings) and whose remaining elements are numeric lab records.
Column names ending in "+" are goals to maximize, "-" are goals to minimize,
and the rest are plain lab readings.  Only the lab readings go onto the new
batch's sheet, so only lab readings are allowed as inputs here -- predicting
Quality+ from a different goal column would be reading the answer sheet.

Cost: ``guess`` is called once per test batch (320 times) with the same train
rows, so the model is trained once and cached, keyed on the identity and shape
of the train object; each later call is a single forward pass.  ``kinds`` runs
one small k-means sweep.  Both stay far inside the 90 second budget for a
split.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import step1

# The score the panel gives; "+" means the winemaker wants it high.
TARGET_SUFFIX = step1.MAXIMIZE_SUFFIX
TARGET_NAME = "Quality"

# A "few kinds" -- enough to tell styles apart, few enough to talk about.
MIN_KINDS = 2
MAX_KINDS = 6

# Keep every run reproducible: the same cellar data gives the same answer.
RANDOM_STATE = 0


def _header(rows):
    return step1._header(rows)


def _data_rows(rows):
    return step1._data_rows(rows)


def _as_float(value):
    return step1._as_float(value)


def _is_goal(name):
    clean = str(name).strip()
    return clean.endswith(step1.MAXIMIZE_SUFFIX) or clean.endswith(
        step1.MINIMIZE_SUFFIX
    )


def _target_index(header):
    """Column holding the panel's score.

    Prefer a maximized column actually named Quality; otherwise fall back to
    the last maximized column, then to the last column, so the module still
    works on a CSV whose goal was renamed.
    """
    maximized = [
        index
        for index, name in enumerate(header)
        if str(name).strip().endswith(TARGET_SUFFIX)
    ]
    for index in maximized:
        if str(header[index]).strip().rstrip(TARGET_SUFFIX).strip().lower() == (
            TARGET_NAME.lower()
        ):
            return index
    if maximized:
        return maximized[-1]
    return len(header) - 1 if header else None


def _feature_indices(header, target_index):
    """The lab readings: every non-goal column, never the goals themselves."""
    features = [
        index
        for index, name in enumerate(header)
        if index != target_index and not _is_goal(name)
    ]
    if features:
        return features
    # Degenerate header (everything marked as a goal): use whatever is left
    # apart from the target rather than refusing to answer.
    return [index for index in range(len(header)) if index != target_index]


def _column_medians(matrix):
    """Per-column median over the finite entries, 0.0 for an empty column."""
    medians = []
    for column in range(matrix.shape[1]):
        values = matrix[:, column]
        finite = values[np.isfinite(values)]
        medians.append(float(np.median(finite)) if finite.size else 0.0)
    return np.asarray(medians, dtype=float)


def _design_matrix(data, indices):
    """Rows x features, with non-numeric or missing readings left as NaN."""
    matrix = np.full((len(data), len(indices)), np.nan, dtype=float)
    for r, row in enumerate(data):
        for c, index in enumerate(indices):
            if index < len(row):
                value = _as_float(row[index])
                if value is not None:
                    matrix[r, c] = value
    return matrix


def _targets(data, target_index):
    values = np.full(len(data), np.nan, dtype=float)
    for r, row in enumerate(data):
        if target_index is not None and target_index < len(row):
            value = _as_float(row[target_index])
            if value is not None:
                values[r] = value
    return values


def _fill(matrix, medians):
    filled = np.array(matrix, dtype=float, copy=True)
    bad = ~np.isfinite(filled)
    if bad.any():
        filled[bad] = np.take(medians, np.nonzero(bad)[1])
    return filled


class _Model:
    """Everything learned from one set of train rows."""

    def __init__(self, header, target_index, feature_indices, medians, fallback,
                 estimator):
        self.header = header
        self.target_index = target_index
        self.feature_indices = feature_indices
        self.medians = medians
        self.fallback = fallback
        self.estimator = estimator

    def predict_row(self, row):
        if self.estimator is None:
            return self.fallback
        matrix = _design_matrix([row], self.feature_indices)
        filled = _fill(matrix, self.medians)
        try:
            prediction = float(self.estimator.predict(filled)[0])
        except Exception:
            return self.fallback
        if not math.isfinite(prediction):
            return self.fallback
        return prediction


def _train_key(train):
    """Cheap identity for the repeated train argument.

    ``guess`` gets the same train rows 320 times in a row; keying on the
    object's id plus its shape catches that without copying the data, and a
    different object (or a changed length) simply retrains.
    """
    try:
        shape = (len(train), len(train[0]) if train else 0)
    except TypeError:
        shape = (0, 0)
    return (id(train), shape)


_CACHE = {}


def _build_model(train):
    header = _header(train)
    data = _data_rows(train)

    target_index = _target_index(header)
    feature_indices = _feature_indices(header, target_index)

    y = _targets(data, target_index)
    X = _design_matrix(data, feature_indices)

    usable = np.isfinite(y)
    if usable.any():
        fallback = float(np.median(y[usable]))
    else:
        fallback = 0.0

    X = X[usable]
    y = y[usable]
    medians = _column_medians(X) if X.size else np.zeros(len(feature_indices))

    # Too little to learn from, or no features at all: the typical score is
    # the honest answer.
    if y.size < 5 or not feature_indices:
        return _Model(header, target_index, feature_indices, medians, fallback,
                      None)

    estimator = Pipeline(
        [
            ("scale", StandardScaler()),
            (
                "forest",
                RandomForestRegressor(
                    # Quality responds to the readings in steps and
                    # combinations (sulphates only matter alongside alcohol,
                    # volatile acidity hurts past a threshold), which a forest
                    # captures without being tuned per cellar.
                    n_estimators=300,
                    min_samples_leaf=1,
                    max_features=0.5,
                    n_jobs=-1,
                    random_state=RANDOM_STATE,
                ),
            ),
        ]
    )
    try:
        estimator.fit(_fill(X, medians), y)
    except Exception:
        estimator = None

    return _Model(header, target_index, feature_indices, medians, fallback,
                  estimator)


def _model_for(train):
    key = _train_key(train)
    model = _CACHE.get(key)
    if model is None:
        model = _build_model(train)
        _CACHE.clear()  # only ever one split in flight; keep memory flat
        _CACHE[key] = model
    return model


def guess(train, row):
    """Predicted Quality+ for one batch, from its lab readings alone.

    Learned only from ``train``; the batch's own goal columns are ignored even
    if the caller passes a full row, so the estimate is what the winemaker
    could know before the panel sits.
    """
    return _model_for(train).predict_row(row)


def _choose_k(scaled, upper):
    """Pick a number of kinds by silhouette, defaulting to the smallest.

    A silhouette score says how cleanly separated the grouping is, which is
    what "a few kinds" should mean; ties and failures fall back to the fewest
    groups so the winemaker is never handed noise.
    """
    from sklearn.metrics import silhouette_score

    best_k, best_score = MIN_KINDS, -2.0
    for k in range(MIN_KINDS, upper + 1):
        try:
            labels = KMeans(
                n_clusters=k, n_init=10, random_state=RANDOM_STATE
            ).fit_predict(scaled)
            if len(set(labels)) < 2:
                continue
            score = float(silhouette_score(scaled, labels))
        except Exception:
            continue
        if score > best_score:
            best_k, best_score = k, score
    return best_k


def kinds(train):
    """Group the batches into a few kinds and score each kind.

    Grouping uses the lab readings only -- the kinds are styles of wine the
    cellar actually makes, not score bands -- and each kind's expected quality
    is the median measured Quality+ of its members, which is the score to
    expect from the next batch of that kind.  Each pair is
    ``(group_rows, expected_quality)`` where ``group_rows`` keeps the step 1
    shape: header first, then that kind's batches.  Kinds come back best
    expected score first.
    """
    header = _header(train)
    data = _data_rows(train)
    if not header:
        return []
    if not data:
        return []

    target_index = _target_index(header)
    feature_indices = _feature_indices(header, target_index)
    y = _targets(data, target_index)

    def _expected(positions):
        values = [y[p] for p in positions if math.isfinite(y[p])]
        return float(np.median(values)) if values else 0.0

    def _pack(positions):
        return [list(header)] + [list(data[p]) for p in positions]

    X = _design_matrix(data, feature_indices)
    if not feature_indices or X.size == 0 or len(data) < 2 * MIN_KINDS:
        # Not enough to split meaningfully: one kind, the whole cellar.
        return [(_pack(range(len(data))), _expected(range(len(data))))]

    medians = _column_medians(X)
    filled = _fill(X, medians)

    try:
        scaled = StandardScaler().fit_transform(filled)
        upper = min(MAX_KINDS, len(data) // 2)
        k = _choose_k(scaled, max(MIN_KINDS, upper))
        labels = KMeans(
            n_clusters=k, n_init=10, random_state=RANDOM_STATE
        ).fit_predict(scaled)
    except Exception:
        return [(_pack(range(len(data))), _expected(range(len(data))))]

    groups = {}
    for position, label in enumerate(labels):
        groups.setdefault(int(label), []).append(position)

    result = [
        (_pack(positions), _expected(positions))
        for _, positions in sorted(groups.items())
        if positions
    ]
    result.sort(key=lambda pair: -pair[1])
    return result
