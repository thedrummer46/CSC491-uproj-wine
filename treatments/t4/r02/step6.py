"""Step 6 of the winemaker's assistant.

Two questions about *why* a batch scores the way it does:

* ``blame(train, k=3)``  -> the two or three lab readings that matter
  most for whether a batch scores well, most important first.
* ``dragging(train)``    -> the readings that sit too high or too low in
  the poor batches (``Quality+`` below 6), worst first.

Both answers are read off the assistant's own predictor -- the one
fitted in :mod:`step2` -- rather than from a fresh model of their own.
That matters: the winemaker is told which readings *this* assistant
leans on, so the explanation and the prediction cannot disagree.

How importance is measured
--------------------------

By spoiling one reading at a time. A column of the cellar log is
shuffled, every batch is guessed again, and the extra error that
shuffling causes is how much the assistant was relying on that reading.
No assumption about straight lines or monotone effects is needed, and
readings that only matter *through* another reading are not credited
twice -- which is what "matters most" means to a winemaker standing in
front of a tank.

How "dragging them down" is measured
------------------------------------

The poor batches (``Quality+`` below 6) are held against the rest of the
cellar, reading by reading, and the gap is expressed in deviations so
that a sulphate figure and an acidity figure can be compared at all. A
reading that sits above the good batches is reported ``'high'``, one
below them ``'low'``. The gaps are then weighed by the importances
above, so a reading that drifts in the poor batches but that the
assistant never relies on is not paraded as a culprit.

Column naming convention, the table helpers, the choice of the panel's
score column and the definition of the lab sheet all come from
:mod:`step1` / :mod:`step2`; the bar for a good batch comes from
:mod:`step4`. As in every earlier step the candidates are the plain lab
readings only -- a goal column (``Quality+``, ``Alcohol-``) is what the
winemaker is steering, never an explanation of itself.
"""

from __future__ import annotations

import math

import numpy as np

import step1
import step2
import step4

# Below this panel score a batch is one of the "low-scoring batches".
POOR_BELOW = step4.WORTH_THRESHOLD

# Reshuffles per reading. Five is enough to settle the ordering of a
# dozen readings on a cellar-sized log, and costs a few seconds.
PERM_REPEATS = 5

# Gaps smaller than this many deviations are cellar-to-cellar wobble,
# not something to send the winemaker chasing.
MIN_EFFECT = 0.15

# A reading must carry at least this share of the top reading's
# importance before its drift is called a cause.
MIN_RELEVANCE = 0.05

RANDOM_STATE = step2.RANDOM_STATE


# ---------------------------------------------------------------- helpers

def _names(model):
    """Header names of the lab-sheet columns, in feature order."""
    return [model.header[i] for i in model.features]


def _column_scale(column):
    """Spread of one reading, or 1.0 when it never varies."""
    column = column[np.isfinite(column)]
    if column.size < 2:
        return 1.0
    spread = float(np.std(column))
    return spread if math.isfinite(spread) and spread > 1e-12 else 1.0


def _permutation_importance(model):
    """Extra error caused by spoiling each reading, one at a time."""
    X = model.X
    y = model.y
    if X.size == 0 or y.size == 0 or not model.models:
        return None

    work = X.copy()
    base = model.predict_matrix(work)
    base = np.where(np.isfinite(base), base, model.fallback)
    base_error = float(np.mean((base - y) ** 2))
    if not math.isfinite(base_error):
        return None

    rng = np.random.RandomState(RANDOM_STATE)
    out = np.zeros(work.shape[1], dtype=float)
    for c in range(work.shape[1]):
        original = work[:, c].copy()
        if _column_scale(original) <= 1e-12:
            continue  # a reading that never moves explains nothing
        losses = []
        for _ in range(PERM_REPEATS):
            shuffled = original.copy()
            rng.shuffle(shuffled)
            work[:, c] = shuffled
            guess = model.predict_matrix(work)
            guess = np.where(np.isfinite(guess), guess, model.fallback)
            losses.append(float(np.mean((guess - y) ** 2)))
        work[:, c] = original
        gain = float(np.mean(losses)) - base_error
        out[c] = gain if math.isfinite(gain) and gain > 0.0 else 0.0
    return out


def _correlation_importance(model):
    """Stand-in importance when no model could be fitted: plain |r|."""
    X, y = model.X, model.y
    if X.size == 0 or y.size < 2:
        return np.zeros(max(1, X.shape[1]) if X.ndim == 2 else 1, dtype=float)

    out = np.zeros(X.shape[1], dtype=float)
    for c in range(X.shape[1]):
        column = X[:, c]
        ok = np.isfinite(column) & np.isfinite(y)
        if np.count_nonzero(ok) < 3:
            continue
        a, b = column[ok], y[ok]
        if _column_scale(a) <= 1e-12 or _column_scale(b) <= 1e-12:
            continue
        r = float(np.corrcoef(a, b)[0, 1])
        out[c] = abs(r) if math.isfinite(r) else 0.0
    return out


def _importances(model):
    """Importance per lab reading, measured if possible, inferred if not."""
    out = _permutation_importance(model)
    if out is None or not np.any(out > 0.0):
        out = _correlation_importance(model)
    return np.asarray(out, dtype=float)


def _reference(model, rows):
    """The lab sheets the poor batches are judged against.

    Normally the batches that cleared the bar. If the whole cellar is
    below it, step 1's exceptional batches stand in as the best-known
    comparison.
    """
    X, y = model.X, model.y
    good = X[y >= POOR_BELOW]
    if good.shape[0] >= 2:
        return good
    best = step1.remember(rows)
    if best:
        return step2._matrix(best, model.features)
    return good


# ------------------------------------------------------------------- API

def blame(train, k=3):
    """The ``k`` lab readings that matter most for ``Quality+``.

    Importance is how much worse the assistant's guesses get when that
    one reading is scrambled, so the list is the readings the prediction
    genuinely rests on. Goal columns are never candidates -- they are
    not readings a winemaker can blame.
    """
    if not train:
        return []

    model = step2._model_for(train)
    names = _names(model)
    if not names:
        return []

    try:
        k = int(k)
    except (TypeError, ValueError):
        k = 3
    k = max(0, min(k, len(names)))
    if k == 0:
        return []

    importance = _importances(model)
    if importance.size != len(names):
        importance = np.zeros(len(names), dtype=float)

    order = sorted(range(len(names)), key=lambda i: (-importance[i], i))
    return [names[i] for i in order[:k]]


def dragging(train):
    """Readings that are too high or too low in the poor batches.

    Each reading of the batches scoring below 6 is compared with the
    same reading in the batches that scored at or above it; the gap is
    measured in deviations so readings on different scales can be ranked
    together, and then weighed by how much the assistant actually relies
    on that reading. ``'high'`` means the poor batches sit above the good
    ones, ``'low'`` means below.

    Returns ``(column name, 'high' | 'low')`` pairs, worst first; empty
    if there are no poor batches, or nothing to compare them against.
    """
    if not train:
        return []

    model = step2._model_for(train)
    names = _names(model)
    if not names or model.X.size == 0 or model.y.size == 0:
        return []

    poor = model.X[model.y < POOR_BELOW]
    if poor.shape[0] == 0:
        return []
    good = _reference(model, train)
    if good.shape[0] == 0:
        return []

    importance = _importances(model)
    if importance.size != len(names):
        importance = np.zeros(len(names), dtype=float)
    top = float(np.max(importance)) if importance.size else 0.0
    relevance = importance / top if top > 0.0 else np.ones(len(names))

    findings = []
    for c, name in enumerate(names):
        bad = poor[:, c][np.isfinite(poor[:, c])]
        ref = good[:, c][np.isfinite(good[:, c])]
        if bad.size == 0 or ref.size == 0:
            continue

        scale = _column_scale(model.X[:, c])
        gap = (float(np.mean(bad)) - float(np.mean(ref))) / scale
        if not math.isfinite(gap) or abs(gap) < MIN_EFFECT:
            continue
        if relevance[c] < MIN_RELEVANCE:
            continue  # it drifts, but the score does not hang on it

        severity = abs(gap) * relevance[c]
        if severity <= 0.0:
            continue
        findings.append((severity, c, name, "high" if gap > 0.0 else "low"))

    findings.sort(key=lambda item: (-item[0], item[1]))
    return [(name, side) for _, _, name, side in findings]
