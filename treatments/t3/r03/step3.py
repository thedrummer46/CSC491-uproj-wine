"""step3.py -- confidence and self-assessment for the winemaker's assistant.

The last two questions from the winemaker are answered here:

  * "When you say batch A will beat batch B, tell me whether that's a real
    difference or just tasting noise."      ->  certify(train, a, b)
  * "How often are your score estimates right on batches you've never seen
    before?"                                ->  accuracy(train, test)

Column naming convention is the same as in :mod:`step1` and :mod:`step2`:

    "Name+"   goal, higher is better   (e.g. Quality+)
    "Name-"   goal, lower is better    (e.g. Alcohol-)
    "Name"    ordinary lab reading

Both answers lean on the panel-score model of :mod:`step2`, so the choice
of estimator, the handling of blanks and the clipping to the range of
scores the panel has actually awarded are all shared with ``step2.guess``.

How "real difference or just noise" is decided
----------------------------------------------
Two batches are only called apart when the *model's* predicted gap is big
enough to survive the model's own error.  That bar is not guessed: it is
calibrated out-of-fold on the training cellar.  Every training batch gets
a prediction from folds it took no part in, pairs of those batches are
drawn, and the gap threshold is chosen to best reproduce the truth of each
pair -- A better, B better, or genuinely the same score.  The bar is never
allowed below half the resolution of the panel's scale (half a point on an
integer 0-10 scale), because a gap finer than that is not something the
panel could have expressed in the first place.

Cost
----
``certify`` is called for 500 pairs with the *same* train rows, so the
model (cached by :mod:`step2`) and the threshold (cached here on the same
fingerprint) are built once: one cross-validated bake-off plus one round
of out-of-fold predictions, a few seconds.  Each of the 500 calls is then
two single-row ``predict`` calls.  ``accuracy`` predicts its 320 test rows
in a single batched call.  Comfortably inside the 90 second budget.
"""

from __future__ import annotations

import numpy as np

import step1
import step2

from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict

RANDOM_STATE = step2.RANDOM_STATE

# How many out-of-fold pairs to calibrate the "is it noise?" bar on.
MAX_CALIBRATION_PAIRS = 40000

# Thresholds tried during calibration, as a grid over the observed gaps.
THRESHOLD_STEPS = 60


# --------------------------------------------------------------------------
# small numeric helpers
# --------------------------------------------------------------------------

def _round_half_up(values):
    """Round to the nearest whole number, halves away from zero.

    ``numpy.round`` rounds halves to even, which would quietly mark a
    prediction of 5.5 as a 6 but 6.5 as a 6 as well; the panel's own
    arithmetic is the schoolbook kind, so we match it.
    """
    values = np.asarray(values, dtype=float)
    return np.sign(values) * np.floor(np.abs(values) + 0.5)


def _scale_resolution(y):
    """Smallest real step the panel's scale can express.

    For the usual integer quality score this is 1.0, so half of it -- 0.5 --
    is the finest gap that could ever be a genuine difference.
    """
    unique = np.unique(np.asarray(y, dtype=float))
    if unique.size < 2:
        return 1.0
    gaps = np.diff(unique)
    gaps = gaps[gaps > 0]
    return float(gaps.min()) if gaps.size else 1.0


# --------------------------------------------------------------------------
# out-of-fold predictions: the model's honest error on unseen batches
# --------------------------------------------------------------------------

def _out_of_fold(model):
    """Prediction for every labelled training batch, from folds it was out of.

    Returns ``None`` when there is too little history to hold anything back.
    """
    n = len(model.y)
    if model.estimator is None or n < 5 or model.X.shape[1] == 0:
        return None

    folds = KFold(n_splits=min(5, n), shuffle=True, random_state=RANDOM_STATE)
    try:
        pred = cross_val_predict(clone(model.estimator), model.X, model.y, cv=folds)
    except Exception:
        return None

    pred = np.asarray(pred, dtype=float).ravel()
    if pred.shape[0] != n:
        return None
    pred = np.where(np.isfinite(pred), pred, model.default)
    return np.clip(pred, model.low, model.high)


# --------------------------------------------------------------------------
# calibrating the bar that separates a real difference from tasting noise
# --------------------------------------------------------------------------

def _pair_indices(n):
    """Pairs of distinct training batches to calibrate on."""
    rng = np.random.default_rng(RANDOM_STATE)
    if n * (n - 1) // 2 <= MAX_CALIBRATION_PAIRS:
        left, right = np.triu_indices(n, k=1)
        return left, right

    left = rng.integers(0, n, size=MAX_CALIBRATION_PAIRS)
    right = rng.integers(0, n, size=MAX_CALIBRATION_PAIRS)
    keep = left != right
    return left[keep], right[keep]


def _macro_recall(truth, verdict):
    """Mean per-class recall over the classes that actually occur.

    Plain hit rate would be gamed by whichever of "A better", "B better" and
    "same" happens to be commonest in the cellar; averaging the recalls keeps
    all three honest, so the bar cannot be driven to zero (never say "same")
    or to infinity (always say "same").
    """
    recalls = []
    for label in (-1, 0, 1):
        mask = truth == label
        total = int(mask.sum())
        if total:
            recalls.append(float((verdict[mask] == label).sum()) / total)
    return float(np.mean(recalls)) if recalls else 0.0


def _calibrate(model):
    """The smallest predicted gap worth calling a real difference."""
    floor = 0.5 * _scale_resolution(model.y) if model.y.size else 0.5

    oof = _out_of_fold(model)
    if oof is None or model.y.size < 8:
        return floor

    left, right = _pair_indices(len(model.y))
    if left.size == 0:
        return floor

    gap = oof[left] - oof[right]
    true_gap = model.y[left] - model.y[right]
    truth = np.sign(true_gap).astype(int)

    magnitude = np.abs(gap)
    high = float(np.quantile(magnitude, 0.98)) if magnitude.size else 0.0
    grid = np.unique(
        np.concatenate(
            (
                np.array([0.0, floor], dtype=float),
                np.linspace(0.0, max(high, floor), THRESHOLD_STEPS),
            )
        )
    )

    sign = np.sign(gap).astype(int)
    best, best_score = floor, -np.inf
    for threshold in grid:
        verdict = np.where(magnitude > threshold, sign, 0)
        score = _macro_recall(truth, verdict)
        # On a tie prefer the smaller bar: be as decisive as the evidence allows.
        if score > best_score:
            best, best_score = float(threshold), score

    # Never go below what the panel's own scale can express.
    return max(best, floor)


_THRESHOLDS = {}
_THRESHOLD_LIMIT = 4


def _threshold(train, model):
    """Calibrated bar for this training table, computed once and cached."""
    key = step2._fingerprint(train)
    value = _THRESHOLDS.get(key)
    if value is None:
        value = _calibrate(model)
        if len(_THRESHOLDS) >= _THRESHOLD_LIMIT:
            _THRESHOLDS.clear()
        _THRESHOLDS[key] = value
    return value


# --------------------------------------------------------------------------
# "is that a real difference or just tasting noise?"
# --------------------------------------------------------------------------

def certify(train, a, b):
    """Which of two batches scores better: ``'A'``, ``'B'`` or ``'same'``.

    Both batches are scored from their lab sheets alone (any panel score
    already on the rows is ignored, exactly as in ``step2.guess``).  The
    verdict is ``'same'`` unless the predicted gap clears the calibrated
    bar -- i.e. unless the difference is larger than the model's own
    uncertainty and coarser than the panel's own resolution.
    """
    if not train or len(train) < 2:
        return "same"

    model = step2._model(train)
    if model.estimator is None:
        return "same"

    gap = model.predict_row(a) - model.predict_row(b)
    if not np.isfinite(gap):
        return "same"

    if abs(gap) <= _threshold(train, model):
        return "same"
    return "A" if gap > 0 else "B"


# --------------------------------------------------------------------------
# "how often are your estimates right on batches you've never seen?"
# --------------------------------------------------------------------------

def accuracy(train, test):
    """Share of test batches whose guessed score rounds to the true one.

    The score is predicted from the lab sheet only; it is then rounded to
    the panel's whole-point scale and compared with the batch's recorded
    ``Quality+``.  Test rows with no recorded score cannot be judged and are
    left out of the share; if none of them has one, the answer is 0.0.
    """
    if not train or len(train) < 2 or not test:
        return 0.0

    model = step2._model(train)
    _, data = step1._split_table(test)
    if not data:
        return 0.0

    rows, truth = [], []
    for row in data:
        aligned = step2._align(row, model.header, model.target)
        actual = step2._value(aligned, model.target, None)
        if actual is None:
            continue
        rows.append(aligned)
        truth.append(actual)

    if not rows:
        return 0.0

    X = step2._matrix(rows, model.features, model.fallbacks)
    predicted = model.predict_matrix(X)

    hits = _round_half_up(predicted) == _round_half_up(np.asarray(truth, dtype=float))
    return float(np.mean(hits))
