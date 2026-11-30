"""Step 3: certainty and track record for the winemaker's assistant.

Two more requests from the cellar:

* "When you say batch A will beat batch B, tell me whether that's a real
  difference or just tasting noise."  -> ``certify(train, a, b)``
* "How often are your score estimates right on batches you've never seen
  before?"  -> ``accuracy(train, test)``

Both answers are built on the step 2 estimator, so the assistant speaks with
one voice: ``certify`` ranks two batches with the very same predictions that
``guess`` would hand the winemaker, and ``accuracy`` reports the track record
of those predictions.

What counts as "real" is not decided by taste.  The panel scores on a whole
number scale and repeats itself imperfectly, so a predicted gap of a tenth of
a point means nothing.  We calibrate the smallest gap worth reporting from
the model's own out-of-bag predictions -- predictions made for rows that were
held out of the trees that scored them, i.e. batches the model had not seen --
by asking: how wide does the predicted gap have to be before the winner we
name really does out-score the loser at least ``CONFIDENCE`` of the time?
Anything narrower than that gap is reported as ``'same'``.

Cost: ``certify`` is called for 500 pairs with the same train rows, so the
calibration (one out-of-bag forest fit plus a vectorised sweep over sampled
pairs) is done once and cached on the identity and shape of the train object;
each later call is two forward passes through the cached step 2 model.
``accuracy`` is 320 forward passes against one cached fit.  A whole split
costs a few seconds, far inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.ensemble import RandomForestRegressor

import step1
import step2

# How often the winner we name must actually win, over unseen batches, before
# we are willing to call a difference real rather than noise.
CONFIDENCE = 0.80

# A calibrated gap has to rest on more than a handful of pairs, and we never
# need more pairs than this to pin it down.
MIN_DECISIVE_PAIRS = 200
MAX_CALIBRATION_PAIRS = 200_000

# The panel scores in whole points: a predicted gap this small cannot be a
# real difference no matter what the calibration says.
MIN_REAL_GAP = 0.25

# Used only when the data is too thin to calibrate: one standard error of a
# difference of two scores, or failing even that, one whole panel point.
FALLBACK_Z = 1.0
DEFAULT_REAL_GAP = 1.0

# Enough trees that every train row is out-of-bag for a good many of them.
CALIBRATION_TREES = 400

RANDOM_STATE = step2.RANDOM_STATE


def _header(rows):
    return step1._header(rows)


def _data_rows(rows):
    return step1._data_rows(rows)


def _as_float(value):
    return step1._as_float(value)


def _round_half_up(value):
    """Round a score the way a panel chair would: .5 goes up."""
    return math.floor(float(value) + 0.5)


def _oob_predictions(X, y):
    """Out-of-bag score for every train row, or None if unavailable.

    An out-of-bag prediction for a row is made only by the trees that never
    saw it, so the spread of these predictions is an honest stand-in for how
    the step 2 model behaves on a batch from next season.  The forest matches
    step 2's shape (the scaler there is a no-op for trees, so it is skipped).
    """
    try:
        forest = RandomForestRegressor(
            n_estimators=CALIBRATION_TREES,
            min_samples_leaf=1,
            max_features=0.5,
            bootstrap=True,
            oob_score=True,
            n_jobs=-1,
            random_state=RANDOM_STATE,
        )
        forest.fit(X, y)
        predictions = np.asarray(forest.oob_prediction_, dtype=float)
    except Exception:
        return None
    if predictions.shape != y.shape:
        return None
    return predictions


def _sample_pairs(count, rng):
    """Index pairs (i, j) over ``count`` rows: all of them, or a sample."""
    total = count * (count - 1) // 2
    if total <= 0:
        return None, None
    if total <= MAX_CALIBRATION_PAIRS:
        return np.triu_indices(count, k=1)
    left = rng.integers(0, count, size=MAX_CALIBRATION_PAIRS)
    right = rng.integers(0, count, size=MAX_CALIBRATION_PAIRS)
    keep = left != right
    return left[keep], right[keep]


def _robust_sigma(residuals):
    """Scale of the model's error, via the median absolute deviation.

    The median absolute deviation ignores the few wildly odd batches that
    would otherwise inflate a plain standard deviation.
    """
    finite = residuals[np.isfinite(residuals)]
    if finite.size < 3:
        return None
    spread = float(np.median(np.abs(finite - np.median(finite))))
    sigma = 1.4826 * spread
    if sigma <= 0.0:
        # Degenerate (almost every residual identical): fall back to the
        # ordinary deviation so the threshold is not zero.
        sigma = float(np.std(finite))
    return sigma if sigma > 0.0 else None


def _calibrate_gap(gaps, true_differences):
    """Smallest predicted gap whose called winner really wins often enough.

    Walks the pairs from the widest predicted gap inwards.  At each cut-off
    the "called right" share counts a pair as right only if the batch we would
    name really scored higher -- a pair the panel scored level counts against
    us, because there naming a winner is exactly the mistake the winemaker is
    asking us to avoid.  Returns ``(gap, share, decisive_share)`` or None.
    """
    magnitude = np.abs(gaps)
    called_right = (np.sign(gaps) == np.sign(true_differences)) & (
        true_differences != 0
    )

    order = np.argsort(-magnitude, kind="stable")
    magnitude = magnitude[order]
    correct = called_right[order].astype(np.float64)

    counts = np.arange(1, magnitude.size + 1, dtype=np.float64)
    shares = np.cumsum(correct) / counts

    eligible = (counts >= MIN_DECISIVE_PAIRS) & (shares >= CONFIDENCE)
    if not eligible.any():
        return None

    # The last eligible cut-off is the loosest one, i.e. the smallest gap we
    # can defend; everything wider than it is also defensible.
    k = int(np.nonzero(eligible)[0][-1])
    gap = max(float(magnitude[k]), MIN_REAL_GAP)
    return gap, float(shares[k]), float(counts[k] / magnitude.size)


class _Calibration:
    """What the train rows tell us about our own reliability."""

    def __init__(self, real_gap, confidence, decisive_share, sigma, basis):
        self.real_gap = real_gap
        self.confidence = confidence
        self.decisive_share = decisive_share
        self.sigma = sigma
        self.basis = basis

    def verdict(self, prediction_a, prediction_b):
        gap = float(prediction_a) - float(prediction_b)
        if not math.isfinite(gap) or abs(gap) < self.real_gap:
            return "same"
        return "A" if gap > 0.0 else "B"


def _build_calibration(train):
    header = _header(train)
    data = _data_rows(train)

    target_index = step2._target_index(header)
    feature_indices = step2._feature_indices(header, target_index)

    y = step2._targets(data, target_index)
    X = step2._design_matrix(data, feature_indices)

    usable = np.isfinite(y)
    X, y = X[usable], y[usable]

    if y.size < 10 or not feature_indices or X.size == 0:
        # Too thin to learn a threshold from: on a whole-point panel scale,
        # demand a whole point before naming a winner.
        return _Calibration(DEFAULT_REAL_GAP, None, None, None, "default")

    filled = step2._fill(X, step2._column_medians(X))
    oob = _oob_predictions(filled, y)
    if oob is None:
        return _Calibration(DEFAULT_REAL_GAP, None, None, None, "default")

    known = np.isfinite(oob)
    sigma = _robust_sigma(y[known] - oob[known])

    # The gap between two batches carries both batches' worth of error, hence
    # the sqrt(2); this is the honest answer when calibration cannot run.
    if sigma is not None:
        fallback_gap = max(FALLBACK_Z * math.sqrt(2.0) * sigma, MIN_REAL_GAP)
    else:
        fallback_gap = DEFAULT_REAL_GAP

    scores, truths = oob[known], y[known]
    if scores.size < 4:
        return _Calibration(fallback_gap, None, None, sigma, "noise")

    rng = np.random.default_rng(RANDOM_STATE)
    left, right = _sample_pairs(scores.size, rng)
    if left is None or left.size == 0:
        return _Calibration(fallback_gap, None, None, sigma, "noise")

    calibrated = _calibrate_gap(
        scores[left] - scores[right], truths[left] - truths[right]
    )
    if calibrated is None:
        # No gap, however wide, is reliable enough at this confidence level;
        # fall back to the noise scale rather than pretending otherwise.
        return _Calibration(fallback_gap, None, None, sigma, "noise")

    gap, share, decisive = calibrated
    return _Calibration(gap, share, decisive, sigma, "calibrated")


_CACHE = {}


def _calibration_for(train):
    key = step2._train_key(train)
    calibration = _CACHE.get(key)
    if calibration is None:
        calibration = _build_calibration(train)
        _CACHE.clear()  # only ever one split in flight; keep memory flat
        _CACHE[key] = calibration
    return calibration


def certify(train, a, b):
    """Which of two batches will score better, or ``'same'`` if it is noise.

    Both batches are scored with the step 2 estimator from their lab readings
    alone, and the predicted gap is compared against the smallest gap this
    cellar's data says we can trust (see the module docstring).  Narrower than
    that and the winemaker hears ``'same'``: the two batches are not
    distinguishable, so acting on the difference would be acting on noise.
    """
    calibration = _calibration_for(train)
    return calibration.verdict(step2.guess(train, a), step2.guess(train, b))


def confidence_report(train):
    """Plain-language note on how the ``certify`` threshold was arrived at.

    Not required by the cellar, but it is what the winemaker will ask next.
    """
    calibration = _calibration_for(train)
    report = {
        "smallest_real_gap": calibration.real_gap,
        "basis": calibration.basis,
        "error_scale": calibration.sigma,
    }
    if calibration.basis == "calibrated":
        report["called_right_share"] = calibration.confidence
        report["pairs_called_share"] = calibration.decisive_share
    return report


def accuracy(train, test):
    """Share of unseen batches whose guessed score rounds to the true one.

    Learned from ``train`` only and measured on ``test``, so this is the track
    record on batches the assistant has never seen.  A batch counts as right
    when the rounded estimate lands on the panel's whole-number score -- the
    same standard the winemaker would apply reading the two side by side.
    Test batches with no recorded score are left out of both counts; with
    nothing to check against, the honest answer is 0.0.
    """
    header = _header(test)
    data = _data_rows(test)
    if not header or not data:
        return 0.0

    target_index = step2._target_index(header)
    if target_index is None:
        return 0.0

    hits = 0
    checked = 0
    for row in data:
        truth = _as_float(row[target_index]) if target_index < len(row) else None
        if truth is None:
            continue
        checked += 1
        prediction = _as_float(step2.guess(train, row))
        if prediction is None:
            continue
        if _round_half_up(prediction) == _round_half_up(truth):
            hits += 1

    if checked == 0:
        return 0.0
    return hits / float(checked)
