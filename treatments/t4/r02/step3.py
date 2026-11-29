"""Step 3 of the winemaker's assistant.

Two last questions are answered here:

* ``certify(train, a, b)``  -> which of two batches will taste better,
  or ``'same'`` when the gap is small enough to be tasting noise.
* ``accuracy(train, test)`` -> how often the guessed score of a batch
  the assistant has never seen rounds to the panel's true ``Quality+``.

Nothing is learned from scratch here. The predictor is the one fitted in
:mod:`step2` (and the table helpers come from :mod:`step1`), so what this
step reports really is the behaviour of the assistant's own estimates.

The one new idea is the *noise floor*. The fitted model is re-fitted on
folds of the cellar log so every past batch gets a score guessed without
having been seen; the spread of those out-of-fold misses is the size of a
typical mistake, and the smallest gap worth calling a difference is
calibrated on those same out-of-fold guesses against what the panel
actually said. A gap below that floor is reported as ``'same'``.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.model_selection import KFold

import step1
import step2

# Folds used to score the cellar log with models that never saw the row.
N_FOLDS = 5
FEWER_FOLDS_ABOVE = 4000  # a very large log gets 3 folds, to stay quick
MIN_ROWS_FOR_FOLDS = 20

# Random past pairs used to calibrate the noise floor.
PAIR_SAMPLE = 20000

# Candidate floors are spread over this many multiples of the noise.
GRID_SPAN = 2.0
GRID_STEPS = 41

# Floor used when the log is too small to measure the noise at all:
# a quarter of the spread of the panel scores.
BLIND_FRACTION = 0.25

RANDOM_STATE = step2.RANDOM_STATE


# ---------------------------------------------------------------- helpers

def _robust_scale(values):
    """Size of a typical miss, median-based so one bad batch cannot inflate it."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 0.0
    middle = np.median(values)
    spread = 1.4826 * np.median(np.abs(values - middle))
    if not math.isfinite(spread) or spread <= 0.0:
        spread = float(np.std(values))
    return float(spread) if math.isfinite(spread) and spread > 0.0 else 0.0


def _round_half_up(values):
    """Round to the nearest whole panel point, halves going upwards."""
    return np.floor(np.asarray(values, dtype=float) + 0.5)


# ----------------------------------------------------------- the referee

class _Judge:
    """The step 2 model plus a measured noise floor, fitted once per log."""

    def __init__(self, rows):
        self.model = step2._model_for(rows)
        self.noise = 0.0
        self.threshold = 0.0
        self.low = None
        self.high = None
        self.oof = None
        self._memo = {}

        y = self.model.y
        if y.size:
            self.low = float(np.min(y))
            self.high = float(np.max(y))

        oof = self._out_of_fold()
        if oof is None:
            # Too little history to measure anything: fall back on the
            # spread of the panel scores themselves.
            spread = float(np.std(y)) if y.size > 1 else 0.0
            self.noise = spread
            self.threshold = BLIND_FRACTION * spread if math.isfinite(spread) else 0.0
            return

        self.oof = oof
        self.noise = _robust_scale(oof - y)
        self.threshold = self._calibrate(oof, y)

    # ------------------------------------------------------- calibration

    def _out_of_fold(self):
        """Guess every past batch with a model fitted without that batch."""
        model = self.model
        data = model.data
        if len(data) < MIN_ROWS_FOR_FOLDS or not model.models or not model.features:
            return None

        n = len(data)
        folds = N_FOLDS if n <= FEWER_FOLDS_ABOVE else 3
        header = model.header
        guesses = np.full(n, np.nan, dtype=float)

        splitter = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
        fitted_any = False
        for train_idx, test_idx in splitter.split(np.arange(n)):
            try:
                fold = step2._Model([header] + [data[i] for i in train_idx])
                if not fold.models:
                    continue
                X = step2._matrix([data[i] for i in test_idx], fold.features)
                guesses[test_idx] = fold.predict_matrix(X)
                fitted_any = True
            except Exception:
                continue

        if not fitted_any:
            return None
        # Any fold that refused to fit leaves gaps; the cellar median is
        # the assistant's own stand-in guess, so use it here too.
        return np.where(np.isfinite(guesses), guesses, model.fallback)

    def _calibrate(self, oof, y):
        """Smallest gap worth trusting, chosen on past pairs.

        Random pairs of past batches are compared twice: by their
        out-of-fold guesses and by what the panel really said (equal
        scores count as ``'same'``). The floor kept is the one that gets
        the most of those verdicts right.
        """
        n = len(y)
        scale = self.noise * math.sqrt(2.0)  # two independent guesses
        blind = BLIND_FRACTION * float(np.std(y)) if n > 1 else 0.0
        if n < 2:
            return max(scale * 0.6745, 0.0)

        rng = np.random.RandomState(RANDOM_STATE)
        left = rng.randint(0, n, PAIR_SAMPLE)
        right = rng.randint(0, n, PAIR_SAMPLE)
        keep = left != right
        left, right = left[keep], right[keep]
        if left.size == 0:
            return max(scale * 0.6745, blind, 0.0)

        gaps = oof[left] - oof[right]
        truth = np.sign(y[left] - y[right])

        span = scale if scale > 0.0 else max(blind, 1e-6)
        grid = np.unique(
            np.concatenate(
                [
                    np.linspace(0.0, GRID_SPAN * span, GRID_STEPS),
                    [scale * 0.6745, blind],
                ]
            )
        )
        grid = grid[np.isfinite(grid) & (grid >= 0.0)]

        best_tau, best_hits = 0.0, -1
        for tau in grid:
            verdict = np.where(gaps > tau, 1.0, np.where(gaps < -tau, -1.0, 0.0))
            hits = int(np.count_nonzero(verdict == truth))
            if hits > best_hits:
                best_tau, best_hits = float(tau), hits
        return best_tau

    # ------------------------------------------------------------- usage

    def guess_row(self, row):
        """Guessed score for one batch, remembered in case it comes back.

        ``certify`` sees the same few hundred batches paired up many
        times over, so the lab sheet is used as a cache key.
        """
        model = self.model
        if row is None:
            return model.fallback
        key = tuple(
            step1._number(row[i]) if i < len(row) else None for i in model.features
        )
        if key in self._memo:
            return self._memo[key]
        value = model.predict_row(row)
        if not math.isfinite(value):
            value = model.fallback
        self._memo[key] = value
        return value

    def remember_rows(self, rows, values):
        """Store a batch of guesses so later pair questions are free."""
        model = self.model
        for row, value in zip(rows, values):
            key = tuple(
                step1._number(row[i]) if i < len(row) else None for i in model.features
            )
            self._memo.setdefault(key, float(value))


# ---------------------------------------------------------------- cache

# The 500 pair questions and the accuracy question all arrive with the
# same train rows, so the fitted referee is kept between calls (identity
# first, then step 2's content fingerprint).
_cached_rows = None
_cached_print = None
_cached_judge = None


def _judge_for(rows):
    global _cached_rows, _cached_print, _cached_judge

    if _cached_judge is not None and rows is _cached_rows:
        return _cached_judge

    stamp = step2._fingerprint(rows)
    if _cached_judge is not None and stamp == _cached_print:
        _cached_rows = rows
        return _cached_judge

    _cached_judge = _Judge(rows)
    _cached_rows = rows
    _cached_print = stamp
    return _cached_judge


# ------------------------------------------------------------------- API

def certify(train, a, b):
    """Say which batch will score better, or ``'same'`` if it is noise.

    Both batches are scored by the step 2 predictor from their lab
    sheets. The gap is then held against the noise floor measured on the
    cellar's own history: wider means a real difference (``'A'`` or
    ``'B'``), narrower means the assistant cannot honestly tell the two
    apart and ``'same'`` is reported.
    """
    if not train:
        return "same"

    judge = _judge_for(train)
    if a is None and b is None:
        return "same"

    gap = judge.guess_row(a) - judge.guess_row(b)
    if not math.isfinite(gap):
        return "same"

    floor = judge.threshold if math.isfinite(judge.threshold) else 0.0
    tol = max(floor, 1e-9)
    if gap > tol:
        return "A"
    if gap < -tol:
        return "B"
    return "same"


def accuracy(train, test):
    """Share of unseen batches whose guessed score rounds to the true one.

    The guesses come from the step 2 model fitted on ``train`` only, so
    the number describes the assistant as the winemaker actually uses
    it. Guesses are kept inside the range of scores the panel has ever
    awarded and then rounded to the nearest whole point. Test batches
    with no readable ``Quality+`` cannot be checked and are left out of
    both halves of the fraction.
    """
    if not train or not test:
        return 0.0

    judge = _judge_for(train)
    model = judge.model

    header, data = step1._split_rows(test)
    if not data:
        return 0.0

    target = step2._target_index(header) if header else None
    if target is None:
        target = model.target
    if target is None or not model.features:
        return 0.0

    rows, truth = [], []
    for row in data:
        value = step1._number(row[target]) if target < len(row) else None
        if value is not None:
            rows.append(row)
            truth.append(value)
    if not rows:
        return 0.0

    guesses = model.predict_matrix(step2._matrix(rows, model.features))
    guesses = np.where(np.isfinite(guesses), guesses, model.fallback)
    if judge.low is not None and judge.high is not None:
        guesses = np.clip(guesses, judge.low, judge.high)

    judge.remember_rows(rows, guesses)

    hits = np.isclose(_round_half_up(guesses), _round_half_up(truth))
    return float(np.count_nonzero(hits)) / float(len(truth))
