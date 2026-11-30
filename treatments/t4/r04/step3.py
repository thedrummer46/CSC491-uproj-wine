"""step3.py -- confidence and self-checking for the winemaker's assistant.

The last two questions from the cellar, two functions:

  certify(train, a, b) -> 'A', 'B' or 'same': which batch the panel will
                          score higher, or 'same' when the gap is small
                          enough that it is just tasting noise
  accuracy(train, test) -> how often the guessed score, rounded to a
                           whole point, matches the panel's verdict on
                           batches the model has never seen

Rows arrive exactly as in step1 and step2: rows[0] is the header of
column names, rows[1:] are numeric batches, '+' marks a goal to
maximize and '-' one to minimize, and the panel's verdict is 'Quality+'.

How 'same' is decided.  The model's own error is measured honestly, by
cross validation on the train rows: refit the model step2 chose on four
fifths of the cellar, predict the fifth it never saw, and collect the
leftovers (true score minus predicted score).  Those out-of-fold
residuals *are* the tasting noise plus whatever the model cannot see.
To compare two batches, each one's prediction is jittered by a residual
drawn from that pool, the two jittered scores are rounded onto the
panel's own scale (whole points, for this data), and the whole
experiment is replayed thousands of times.  Whichever outcome wins most
often -- A better, B better, or the two landing on the same point -- is
the answer.  So a 0.1 point gap between two predictions comes back
'same' (the noise swamps it) while a 2 point gap comes back as a real
winner, with no hand-picked threshold anywhere.

Budget.  Both functions lean on step2._fit, which fits once per train
set and is then reused, and the residual pool is cached the same way.
The one extra cost here is a single cross validation of the chosen
model (a few seconds on a few thousand rows); after that each of the
500 certify calls is two single-row predicts plus some vectorized
arithmetic, and accuracy is one batched predict over the 320 test rows.
A whole split lands in a handful of seconds, well inside 90.
"""

from __future__ import annotations

from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from sklearn.base import clone
from sklearn.model_selection import KFold, cross_val_predict

import step1
import step2

# How many times to replay the tasting when comparing two batches.
N_SIM = 20000

# Guard rails so a surprisingly large table cannot blow the time budget.
MAX_ROWS_FOR_RESIDUALS = 4000
RESIDUAL_FOLDS = 5


def _round_half_up(values: np.ndarray) -> np.ndarray:
    """Round to the nearest whole point, .5 going up (not banker's rounding)."""
    return np.floor(np.asarray(values, dtype=float) + 0.5)


def _resolution(y: np.ndarray) -> float:
    """The step of the scale the panel actually scores on.

    Whole-number verdicts (this data) give 1.0; a finer or continuous
    target gives the smallest gap between two scores ever handed out, so
    'same' keeps meaning 'indistinguishable on the panel's own scale'.
    """
    uniques = np.unique(y[np.isfinite(y)])
    if uniques.size < 2:
        return 0.0
    gaps = np.diff(uniques)
    gaps = gaps[gaps > 0]
    return float(np.min(gaps)) if gaps.size else 0.0


# --------------------------------------------------------------------------
# the measured noise, remembered between calls
# --------------------------------------------------------------------------

class _Noise:
    """What cross validation on one train set says about our own error."""

    __slots__ = ("jitter_a", "jitter_b", "resolution", "lo", "hi", "mae")

    def __init__(self) -> None:
        self.jitter_a: np.ndarray = np.zeros(0)
        self.jitter_b: np.ndarray = np.zeros(0)
        self.resolution: float = 0.0
        self.lo: float = 0.0
        self.hi: float = 0.0
        self.mae: float = 0.0


_NOISE_CACHE: "Dict[Tuple[Any, ...], _Noise]" = {}
_NOISE_CACHE_LIMIT = 8


def _noise(train: Sequence[Sequence[Any]]) -> _Noise:
    """Measure the model's out-of-fold error once per train set."""
    key = step2._fingerprint(train)
    cached = _NOISE_CACHE.get(key)
    if cached is not None:
        return cached

    fit = step2._fit(train)
    noise = _Noise()
    noise.lo, noise.hi = fit.lo, fit.hi

    y = fit.y
    labelled = np.isfinite(y) if y.size else np.zeros(0, dtype=bool)
    if y.size:
        noise.resolution = _resolution(y[labelled])

    if fit.model is None or not labelled.any() or fit.X.size == 0:
        # No model to measure (step2 already fell back to the typical
        # score), so there is nothing to jitter with.
        _remember_noise(key, noise)
        return noise

    Xl, yl = fit.X[labelled], y[labelled]
    if Xl.shape[0] > MAX_ROWS_FOR_RESIDUALS:
        # A random slice is plenty to describe the spread of our errors.
        pick = np.random.default_rng(0).choice(
            Xl.shape[0], size=MAX_ROWS_FOR_RESIDUALS, replace=False)
        Xl, yl = Xl[pick], yl[pick]

    folds = min(RESIDUAL_FOLDS, Xl.shape[0])
    residuals = np.zeros(0, dtype=float)
    if folds >= 2:
        try:
            held_out = cross_val_predict(
                clone(fit.model), Xl, yl,
                cv=KFold(n_splits=folds, shuffle=True, random_state=0),
                n_jobs=None)
            held_out = np.clip(np.asarray(held_out, dtype=float),
                               fit.lo, fit.hi)
            residuals = yl - held_out
            residuals = residuals[np.isfinite(residuals)]
        except Exception:
            residuals = np.zeros(0, dtype=float)

    if residuals.size == 0:
        _remember_noise(key, noise)
        return noise

    noise.mae = float(np.mean(np.abs(residuals)))
    # Two independent draws from the pool: one batch's error tells us
    # nothing about the other's, so A and B get their own jitter.
    rng = np.random.default_rng(0)
    noise.jitter_a = rng.choice(residuals, size=N_SIM, replace=True)
    noise.jitter_b = rng.choice(residuals, size=N_SIM, replace=True)

    _remember_noise(key, noise)
    return noise


def _remember_noise(key: Tuple[Any, ...], noise: _Noise) -> None:
    """Keep the measurement around for the next 499 comparisons."""
    if len(_NOISE_CACHE) >= _NOISE_CACHE_LIMIT:
        _NOISE_CACHE.clear()
    _NOISE_CACHE[key] = noise


# --------------------------------------------------------------------------
# lining a test table up with the train table
# --------------------------------------------------------------------------

def _align(fit: "step2._Fitted", header: Sequence[str]) -> Tuple[List[int], int]:
    """Which column of the given table holds each train column.

    Normally the test table is the train table's twin and the answer is
    just step2's own indices; if the names come in a different order,
    they are matched by name so the lab sheet still lines up.
    """
    names = [str(name).strip() for name in header]
    if not names or names == list(fit.header):
        return list(fit.features), fit.target

    lookup: Dict[str, int] = {}
    for i, name in enumerate(names):
        lookup.setdefault(name, i)

    def source(index: int) -> int:
        name = fit.header[index] if index < len(fit.header) else ""
        return lookup.get(name, index)

    return [source(i) for i in fit.features], source(fit.target)


def _matrix(fit: "step2._Fitted",
            data_rows: Sequence[Sequence[Any]],
            feature_sources: Sequence[int]) -> np.ndarray:
    """The lab sheets of many batches as one feature matrix.

    Missing or unreadable readings are filled with the train set's
    typical value for that column, exactly as step2.guess does for a
    single row.
    """
    X = np.empty((len(data_rows), len(feature_sources)), dtype=float)
    for slot, source in enumerate(feature_sources):
        column = step1._column(data_rows, source)
        column[~np.isfinite(column)] = fit.medians[slot]
        X[:, slot] = column
    return X


# --------------------------------------------------------------------------
# the two answers
# --------------------------------------------------------------------------

def certify(train: Sequence[Sequence[Any]],
            a: Sequence[Any],
            b: Sequence[Any]) -> str:
    """'A', 'B' or 'same' -- is A beating B a real difference or noise?

    Both batches are scored from their lab sheets alone (their own
    verdict column, if the rows carry one, is ignored).  The two
    predictions are then replayed N_SIM times with the model's measured
    out-of-fold error added to each, rounded onto the panel's scale; the
    outcome that happens most often is returned.  'same' therefore means
    'the gap is smaller than our own error', which is the honest answer
    when two batches are a tenth of a point apart.
    """
    fit = step2._fit(train)
    noise = _noise(train)

    if a is None or b is None:
        return "same"

    pa = step2.guess(train, a)
    pb = step2.guess(train, b)

    step = noise.resolution
    if noise.jitter_a.size == 0:
        # Nothing measured to judge the gap against: only call a winner
        # when the two batches differ by a full point of the panel's
        # scale, otherwise admit they look the same.
        if step > 0 and abs(pa - pb) < step:
            return "same"
        if pa > pb:
            return "A"
        if pb > pa:
            return "B"
        return "same"

    sim_a = np.clip(pa + noise.jitter_a, noise.lo, noise.hi)
    sim_b = np.clip(pb + noise.jitter_b, noise.lo, noise.hi)
    if step > 0:
        # Score both on the panel's own grid, so landing on the same
        # point counts as a genuine tie rather than a photo finish.
        sim_a = _round_half_up(sim_a / step)
        sim_b = _round_half_up(sim_b / step)

    a_wins = int(np.count_nonzero(sim_a > sim_b))
    b_wins = int(np.count_nonzero(sim_b > sim_a))
    ties = int(sim_a.size) - a_wins - b_wins

    if ties >= a_wins and ties >= b_wins:
        return "same"
    if a_wins > b_wins:
        return "A"
    if b_wins > a_wins:
        return "B"
    return "same"


def accuracy(train: Sequence[Sequence[Any]],
             test: Sequence[Sequence[Any]]) -> float:
    """Share of unseen batches whose guessed score rounds to the truth.

    The predictions are the very same ones guess() hands out -- the model
    learned from `train` only, never from `test` -- so this is a report
    card on guess(), not a separate estimator.  Batches whose verdict is
    missing cannot be marked, so they are left out of the count; with
    nothing markable at all the answer is 0.0.
    """
    fit = step2._fit(train)
    header, data_rows = step1._header_and_data(test)
    if not data_rows:
        return 0.0

    feature_sources, target_source = _align(fit, header)
    truth = step1._column(data_rows, target_source)
    markable = np.isfinite(truth)
    if not markable.any():
        return 0.0

    X = _matrix(fit, data_rows, feature_sources)
    predicted = fit.predict(X)

    hits = _round_half_up(predicted[markable]) == _round_half_up(truth[markable])
    return float(np.count_nonzero(hits) / int(np.count_nonzero(markable)))
