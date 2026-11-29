"""Step 3: say when a difference between two batches is real, and report
how often the score estimates land on the right number.

Two more requests from the winemaker:

    certify(train, a, b) -> 'A', 'B' or 'same'
        Which of two batches the panel will score higher -- or 'same'
        when the gap is small enough to be tasting noise rather than a
        real difference in the wine.

    accuracy(train, test) -> float
        The share of unseen batches whose estimated score rounds to the
        quality the panel actually awarded.

Column conventions are the ones fixed in step 1 (``+`` maximise, ``-``
minimise, everything else a lab reading) and the predictions come from
the step 2 model, so a certified comparison and a quoted accuracy always
agree with the number ``step2.guess`` would give.

Where the "noise" number comes from
-----------------------------------
The panel scores in whole points, and two batches it scores the same are
indistinguishable as far as the cellar is concerned. So "real
difference" is read as: the panel would have given these two batches
different scores. Deciding that from a pair of estimates needs to know
how wrong a single estimate typically is on a batch the model has never
seen -- which is exactly what the forest's out-of-bag predictions
measure, each train batch scored only by the trees that never saw it.

Rather than assume a formula for turning that spread into a cutoff, the
cutoff is *calibrated*: every pair of train batches is compared using
its out-of-bag estimates, and the gap that best reproduces the panel's
own 'A'/'B'/'same' verdicts on those pairs is the gap used on new pairs.

Cost
----
``certify`` is called for 500 pairs drawn from the same few hundred test
batches, so both the fitted models and the per-batch estimates are
cached; the work is one training pass (about a second) plus one forest
lookup per distinct batch. ``accuracy`` predicts its whole test table in
a single batched call. A full split finishes in a few seconds.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.ensemble import RandomForestRegressor

import step1
import step2

A_WINS = "A"
B_WINS = "B"
TIE = "same"

# Forest used for the out-of-bag noise estimate; same size as step 2's so
# the spread it reports matches the model actually doing the predicting.
N_TREES = step2.N_TREES
SEED = step2.SEED + 1

# All pairs of train batches are compared when the cellar is this small
# (320 rows -> ~51k pairs, instant); above it a random sample is used.
ALL_PAIRS_LIMIT = 600
MAX_PAIRS = 200_000

# Gaps tried when calibrating, as quantiles of the observed gap sizes.
N_CANDIDATES = 49
CANDIDATE_TOP_QUANTILE = 0.98

# Used only when there is too little labelled data to calibrate anything:
# half a point, i.e. half the smallest step the panel can express.
DEFAULT_THRESHOLD = 0.5


# --------------------------------------------------------------------------
# batched prediction (same answers as step2.guess, fewer forest calls)
# --------------------------------------------------------------------------
def _predict_rows(model: "step2._Model", rows: Sequence[Sequence[Any]]) -> np.ndarray:
    """Estimated panel scores for many batches at once.

    Mirrors ``step2._Model.predict`` exactly -- the richer model when the
    other goal columns are really on the lab sheet, the lab-readings-only
    model when they are not, clipped to scores the panel has awarded --
    but groups the rows so each forest is asked once instead of once per
    batch.
    """
    width = model.width
    values = [[step1._as_float(v) for v in row[:width]] for row in rows]
    out = np.full(len(values), float(model.fallback), dtype=float)

    if model.full_model is None or not values:
        return out

    have_extras = [
        all(i < len(vals) and not math.isnan(vals[i]) for i in model.extras)
        for vals in values
    ]

    for flag, fitted, cols in (
        (True, model.full_model, model.full),
        (False, model.lab_model, model.labs),
    ):
        picked = [i for i, h in enumerate(have_extras) if h == flag]
        if not picked or fitted is None or not cols:
            continue
        X = model._matrix([values[i] for i in picked], cols)
        guessed = np.asarray(fitted.predict(X), dtype=float)
        out[picked] = np.clip(guessed, model.low, model.high)

    return out


def _round_half_up(x: float) -> float:
    """Round to the nearest whole point, .5 going away from zero.

    Python's built-in ``round`` breaks ties to the even number, which
    would quietly mark a 6.5 estimate wrong on a 7-point batch and right
    on a 6-point one.
    """
    if not math.isfinite(x):
        return x
    return math.floor(x + 0.5) if x >= 0 else -math.floor(-x + 0.5)


# --------------------------------------------------------------------------
# the calibrated comparator, built once per train set
# --------------------------------------------------------------------------
def _pair_indexes(n: int) -> Tuple[np.ndarray, np.ndarray]:
    """Index pairs of train batches to calibrate on."""
    if n <= ALL_PAIRS_LIMIT:
        return np.triu_indices(n, k=1)
    rng = np.random.default_rng(SEED)
    left = rng.integers(0, n, MAX_PAIRS)
    right = rng.integers(0, n, MAX_PAIRS)
    keep = left != right
    return left[keep], right[keep]


def _calibrate(gaps: np.ndarray, verdicts: np.ndarray) -> Tuple[float, float]:
    """Pick the gap that best reproduces the panel's own verdicts.

    ``gaps`` are estimated score differences (A minus B) for pairs of
    train batches, scored out-of-bag; ``verdicts`` are the matching true
    signs (+1, -1 or 0 when the panel scored both the same). Returns the
    chosen gap and the three-way agreement it achieves.
    """
    sizes = np.abs(gaps)
    signs = np.sign(gaps)

    candidates = np.unique(
        np.concatenate(
            (
                [0.0],
                np.quantile(
                    sizes, np.linspace(0.0, CANDIDATE_TOP_QUANTILE, N_CANDIDATES)
                ),
            )
        )
    )

    best_gap, best_agreement = float(candidates[0]), -1.0
    for gap in candidates:
        called = np.where(sizes > gap, signs, 0.0)
        agreement = float(np.mean(called == verdicts))
        # Strict improvement only, so ties keep the smaller (more
        # decisive) gap and the choice is deterministic.
        if agreement > best_agreement + 1e-12:
            best_gap, best_agreement = float(gap), agreement

    return best_gap, best_agreement


class _Certifier:
    """A step 2 model plus the gap below which a difference is noise."""

    def __init__(self, rows: Sequence[Sequence[Any]]) -> None:
        self.model = step2._model(rows)
        self.threshold = DEFAULT_THRESHOLD
        self.noise = 0.0
        self.agreement = float("nan")
        self._scores: Dict[Tuple[str, ...], float] = {}

        model = self.model
        usable = [i for i, y in enumerate(model.ys) if not math.isnan(y)]
        if model.full_model is None or not model.full or len(usable) < 4:
            return  # nothing learnable; every comparison will be a tie anyway

        X = model._matrix([model.data[i] for i in usable], model.full)
        y = np.asarray([model.ys[i] for i in usable], dtype=float)

        try:
            forest = RandomForestRegressor(
                n_estimators=N_TREES,
                min_samples_leaf=1,
                bootstrap=True,
                oob_score=True,
                n_jobs=-1,
                random_state=SEED,
            )
            forest.fit(X, y)
            oob = np.asarray(forest.oob_prediction_, dtype=float)
        except Exception:
            return  # keep the default half-point gap

        known = np.isfinite(oob)
        if known.sum() < 4:
            return

        oob, y = oob[known], y[known]
        # How far a single estimate typically falls from the panel on a
        # batch the model never trained on.
        self.noise = float(np.sqrt(np.mean((oob - y) ** 2)))

        left, right = _pair_indexes(len(y))
        if left.size == 0:
            self.threshold = self.noise or DEFAULT_THRESHOLD
            return

        self.threshold, self.agreement = _calibrate(
            oob[left] - oob[right], np.sign(y[left] - y[right])
        )

    # -- using it ----------------------------------------------------------
    def score(self, row: Sequence[Any]) -> float:
        """Estimated panel score for one batch, remembered between calls."""
        key = tuple(str(v) for v in row)
        cached = self._scores.get(key)
        if cached is None:
            cached = float(_predict_rows(self.model, [row])[0])
            self._scores[key] = cached
        return cached

    def verdict(self, a: Sequence[Any], b: Sequence[Any]) -> str:
        gap = self.score(a) - self.score(b)
        if abs(gap) <= self.threshold:
            return TIE
        return A_WINS if gap > 0 else B_WINS


_CACHE: Dict[Any, _Certifier] = {}


def _certifier(rows: Sequence[Sequence[Any]]) -> _Certifier:
    key = step2._cache_key(rows)
    certifier = _CACHE.get(key)
    if certifier is None:
        if len(_CACHE) > 4:  # one train set per split; don't hoard
            _CACHE.clear()
        certifier = _Certifier(rows)
        _CACHE[key] = certifier
    return certifier


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def certify(
    train: Sequence[Sequence[Any]],
    a: Sequence[Any],
    b: Sequence[Any],
) -> str:
    """Say which of two batches will score better, or ``'same'``.

    ``train`` is a full table (header first, then numbers); ``a`` and
    ``b`` are single batches in the same column order. Their own quality
    values, if present, are ignored -- the verdict comes from the lab
    sheets only.

    Returns ``'A'`` or ``'B'`` when the estimated gap is wider than the
    model's own error on unseen batches, and ``'same'`` when it is not:
    in that case the two batches are too close to call apart from
    tasting noise.
    """
    if not train or len(train) < 2:
        return TIE
    if a is None or b is None:
        return TIE
    return _certifier(train).verdict(a, b)


def accuracy(
    train: Sequence[Sequence[Any]],
    test: Sequence[Sequence[Any]],
) -> float:
    """Share of unseen batches whose estimate rounds to the true score.

    ``train`` and ``test`` are both full tables (header first, then
    numbers). Only ``train`` is learned from; each test batch is scored
    from its lab sheet, rounded to the nearest whole point, and compared
    with the quality the panel actually gave it.

    Test batches with no recorded quality cannot be checked and are left
    out of the share. ``0.0`` comes back when there is nothing to check.
    """
    if not train or len(train) < 2 or not test or len(test) < 2:
        return 0.0

    certifier = _certifier(train)
    model = certifier.model

    rows = list(test[1:])
    if not rows:
        return 0.0

    # The quality column is located in the test table's own header, in
    # case the caller hands over the columns in a different order.
    header = step1._header(test)
    goals, _ = step1._classify(header)
    target = step2._target_index(header, goals)

    truths = [
        step1._as_float(row[target]) if target < len(row) else float("nan")
        for row in rows
    ]
    checkable = [i for i, t in enumerate(truths) if not math.isnan(t)]
    if not checkable:
        return 0.0

    guessed = _predict_rows(model, [rows[i] for i in checkable])

    hits = sum(
        1
        for i, g in zip(checkable, guessed)
        if abs(_round_half_up(float(g)) - truths[i]) < 1e-9
    )
    return hits / len(checkable)
