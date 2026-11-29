"""Step 9: flag a lab sheet that looks wrong, and a batch unlike anything
the cellar has made before.

The winemaker's last two requests:

    odd(train, row) -> True when this lab sheet looks wrong: a typo, a
        broken sensor, or a reading that does not fit the rest of the
        sheet.

    novel(train, row) -> True when this batch is unlike any batch on
        record, so a prediction for it should not be trusted.

Column conventions are the ones fixed in step 1 and reused from it: a
name ending in ``+`` is a goal to maximise, ``-`` a goal to minimise,
and everything else is a lab reading.

What counts as "the sheet"
--------------------------
Every column except the panel's own verdict (``Quality+``). That is the
same set of columns step 2 feeds its model -- the plain lab readings
plus ``Alcohol-``, which is a number the lab measures and can therefore
be mis-keyed or mis-read by a sensor. The panel's score is a human
judgement, not a sensor reading, so it is never evidence that a sheet is
wrong; and judging a sheet by the score we are elsewhere trying to
predict from it would be circular.

Two different kinds of strange
------------------------------
These are deliberately separate questions, and a batch can be either,
both or neither:

    *odd* is about the sheet. Some number on it is not a believable
    measurement -- an impossible value, a value the cellar's instruments
    have never come close to, or a value that contradicts the other
    readings on the same sheet. The right response is to re-measure.

    *novel* is about the wine. Every reading is believable on its own
    and the sheet hangs together, but the combination sits somewhere the
    cellar has never been, so the model is extrapolating and its number
    should not be relied on. The right response is to taste it.

Three ways a sheet can look wrong
---------------------------------
    1. A cell that cannot be read at all, or is missing because the row
       is short. An incomplete sheet is a sheet to send back.

    2. A physically impossible reading: a value at or below zero in a
       column where every past batch read strictly positive. A density
       or pH of 0 is a dead sensor, not a wine. Which columns this
       applies to is read off the data rather than assumed, so the
       columns that genuinely do hit zero (citric acid, say) are left
       alone.

    3. A reading far from anything the cellar has measured, judged by a
       robust z-score -- distance from the column median in units of its
       median absolute deviation. Robust statistics are used because the
       thing being detected is exactly the kind of value that would wreck
       a mean and a standard deviation: a misplaced decimal point sits
       ten times out, and that must not be allowed to redefine "normal".

    4. A reading that contradicts the rest of the sheet. Wine chemistry
       is tied together -- density follows from alcohol and sugar, total
       SO2 cannot sit below free SO2 -- so each column is predicted from
       all the others by ridge regression and the leftover residual
       scored against how large that column's residuals usually are. A
       density that is plausible in isolation but wrong for this
       batch's alcohol is caught here and nowhere else.

Where the cutoffs come from
---------------------------
Nothing is assumed about how far out is too far: both cutoffs are
*calibrated* on the train set. The worst robust z-score on each past
sheet is collected, and the level only the most extreme 0.5% of real
sheets exceed becomes the cutoff -- so a column with naturally heavy
tails (residual sugar) is not reported batch after batch, while a tidy
column is still held to a tight standard. The consistency cutoff is
calibrated the same way, from residuals measured out-of-sample by a
3-fold split, because a ridge fit scored on its own training rows looks
more accurate than it really is and would make honest sheets look
contradictory. A floor is kept under each cutoff so that a freak train
set cannot make the test absurdly strict.

How "unlike anything we've made" is measured
--------------------------------------------
The readings are put on a common robust scale and then whitened by PCA,
which removes the correlations between them: in that space a batch that
is ordinary in alcohol and ordinary in density but ordinary-in-neither
*together* is correctly far away, which plain per-column distances would
miss. Directions the cellar barely varies in at all are dropped rather
than whitened, since blowing up a direction that is pure measurement
noise would call every batch novel.

Distance is then the average distance to the five nearest past batches
-- five rather than one so that a single freak record cannot make a
whole corner of the space look well-travelled. The cutoff is again
calibrated: every past batch is measured against its own five nearest
neighbours (itself excluded), and the cutoff is the 99th percentile of
those distances with a little slack. So "novel" means, in plain terms,
"further from the cellar's records than all but about one in a hundred
of the records are from each other".

Cost
----
No forest is fitted here; everything is built once per train set and is
cheap at this size -- eleven small ridge fits with a 3-fold split, one
PCA, and one neighbour index over at most 1279 rows, a few tens of
milliseconds in total. Each of the 640 calls is then eleven ridge
predictions and one neighbour query: well under a millisecond. A whole
split finishes in a fraction of a second, so the 90-second limit is
never in play.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold, cross_val_predict
from sklearn.neighbors import NearestNeighbors

import step1
import step2

NAN = float("nan")
INF = float("inf")

# Turns a median absolute deviation into a standard-deviation equivalent,
# so a "robust z-score" of 3 means roughly what a z-score of 3 means.
MAD_TO_SIGMA = 1.4826

# Standardised readings are clipped here, so one wildly mis-keyed cell
# cannot swamp the consistency check or the novelty distance. The cell
# check sees the unclipped value, which is where such a cell belongs.
CLIP = 8.0

SEED = step2.SEED + 3

# -- odd(): the per-cell check -------------------------------------------
CELL_QUANTILE = 0.995       # share of past sheets deemed clean
CELL_Z_FLOOR = 6.0          # never flag closer in than this

# -- odd(): the does-it-fit check ----------------------------------------
RIDGE_ALPHA = 1.0
FIT_FOLDS = 3
FIT_QUANTILE = 0.995
FIT_Z_FLOOR = 5.0
MIN_ROWS_FOR_FIT = 30       # below this, residuals say nothing
RESID_FLOOR = 1e-3          # a column the others pin down exactly

# -- novel() --------------------------------------------------------------
K_NEIGHBOURS = 5
NOVEL_QUANTILE = 0.99
NOVEL_SLACK = 1.15          # room for honest sampling variation
MIN_ROWS_FOR_NOVELTY = 20
VARIANCE_FLOOR = 1e-3       # drop directions the cellar does not vary in
MAX_CALIBRATION_ROWS = 2000


# --------------------------------------------------------------------------
# everything learned from one train set
# --------------------------------------------------------------------------
class _Auditor:
    """What a believable lab sheet looks like, and where the cellar has been.

    State worth knowing about:

        ``center``, ``spread``  robust location and scale per column.
        ``positive``            columns where every past batch read > 0.
        ``cell_cutoff``         robust z-score above which a cell is wrong.
        ``fit``                 per column: the other columns, a ridge fit
                                over them, and the usual residual size.
        ``fit_cutoff``          standardised residual above which a
                                reading contradicts its sheet.
        ``nn``, ``novel_cutoff`` the cellar's chemistry, and how far from
                                it is further than the records sit from
                                each other.

    A check whose cutoff stays at infinity is simply off -- that happens
    when there is too little on record to calibrate it, and the honest
    answer there is to raise no alarm rather than to guess.
    """

    def __init__(self, rows: Sequence[Sequence[Any]]) -> None:
        self.header = step1._header(rows) if rows else []
        self.width = len(self.header)

        goals, _ = step1._classify(self.header)
        self.target = step2._target_index(self.header, goals) if self.header else -1
        # The sheet: everything the lab measures, i.e. every column except
        # the panel's own verdict.
        self.cols: List[int] = [i for i in range(self.width) if i != self.target]
        self.m = len(self.cols)

        data = step1._data(rows, self.width) if rows else []
        self.n = len(data)

        self.center = np.zeros(self.m)
        self.spread = np.zeros(self.m)
        self.positive = np.zeros(self.m, dtype=bool)

        self.cell_cutoff = INF
        self.fit: List[Any] = [None] * self.m
        self.fit_cutoff = INF
        self.pca: Any = None
        self.keep: Any = None
        self.nn: Any = None
        self.k = 0
        self.novel_cutoff = INF

        self._values_cache: Dict[Tuple[str, ...], List[float]] = {}

        if self.n == 0 or self.m == 0:
            return  # only the header is known; the blank-cell check still works

        raw = np.asarray([[row[i] for i in self.cols] for row in data], dtype=float)
        self._column_statistics(raw)

        X = self._fill(raw)
        self._calibrate_cells(X)

        Z = self._standardise(X)
        self._calibrate_fit(Z)
        self._calibrate_novelty(Z)

    # -- what normal looks like, column by column --------------------------
    def _column_statistics(self, raw: np.ndarray) -> None:
        """Robust centre and scale per column, plus which are always positive.

        The median and the median absolute deviation are used rather than
        the mean and standard deviation precisely because the values this
        step hunts for -- a decimal point in the wrong place -- would
        otherwise help define the range they are supposed to fall outside
        of. A column with no spread at all keeps a scale of zero, which
        the scorer reads as "any deviation here is suspect".
        """
        for j in range(self.m):
            column = raw[:, j]
            good = column[np.isfinite(column)]
            if good.size == 0:
                continue

            c = float(np.median(good))
            s = float(np.median(np.abs(good - c))) * MAD_TO_SIGMA
            if not (math.isfinite(s) and s > 0):
                s = float(np.std(good))
            if not (math.isfinite(s) and s > 0):
                s = 0.0

            self.center[j] = c
            self.spread[j] = s
            self.positive[j] = bool(np.all(good > 0.0))

    def _fill(self, raw: np.ndarray) -> np.ndarray:
        """Blanks filled with the column median, as every earlier step does."""
        X = np.array(raw, dtype=float, copy=True)
        for j in range(self.m):
            column = X[:, j]
            column[~np.isfinite(column)] = self.center[j]
            X[:, j] = column
        return X

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        safe = np.where(self.spread > 0, self.spread, 1.0)
        Z = (X - self.center) / safe
        Z = np.where(np.isfinite(Z), Z, 0.0)
        return np.clip(Z, -CLIP, CLIP)

    # -- cutoff 1: a single implausible reading ----------------------------
    def _cell_scores(self, x: np.ndarray) -> np.ndarray:
        """Robust z-score per reading; a constant column flags any change."""
        gap = np.abs(x - self.center)
        out = np.zeros(self.m)
        for j in range(self.m):
            s = self.spread[j]
            if s > 0:
                out[j] = gap[j] / s
            else:
                out[j] = INF if gap[j] > 1e-12 else 0.0
        return out

    def _calibrate_cells(self, X: np.ndarray) -> None:
        """The z-score only the most extreme past sheets reach."""
        gap = np.abs(X - self.center)
        safe = np.where(self.spread > 0, self.spread, 1.0)
        scores = np.where(self.spread > 0, gap / safe, 0.0)
        worst = scores.max(axis=1) if scores.size else np.zeros(0)
        if worst.size == 0:
            return
        calibrated = float(np.quantile(worst, CELL_QUANTILE))
        self.cell_cutoff = max(CELL_Z_FLOOR, calibrated)

    # -- cutoff 2: a reading that contradicts its own sheet -----------------
    def _calibrate_fit(self, Z: np.ndarray) -> None:
        """Predict each reading from the others, and learn the usual error.

        Residuals are measured out-of-sample by a 3-fold split; an
        in-sample residual understates how wrong a fit normally is, which
        would make ordinary sheets look self-contradictory.
        """
        if self.n < MIN_ROWS_FOR_FIT or self.m < 2:
            return

        try:
            folds = max(2, min(FIT_FOLDS, self.n // 10))
            cv = KFold(n_splits=folds, shuffle=True, random_state=SEED)
            scores = np.zeros((self.n, self.m))

            for j in range(self.m):
                others = [c for c in range(self.m) if c != j]
                y = Z[:, j]
                if float(np.std(y)) <= 1e-12:
                    continue  # a flat column cannot contradict anything

                predicted = cross_val_predict(
                    Ridge(alpha=RIDGE_ALPHA), Z[:, others], y, cv=cv
                )
                resid = y - np.asarray(predicted, dtype=float)

                s = float(np.median(np.abs(resid - np.median(resid)))) * MAD_TO_SIGMA
                if not (math.isfinite(s) and s > RESID_FLOOR):
                    s = float(np.std(resid))
                if not (math.isfinite(s) and s > RESID_FLOOR):
                    s = RESID_FLOOR

                fitted = Ridge(alpha=RIDGE_ALPHA).fit(Z[:, others], y)
                self.fit[j] = (np.asarray(others, dtype=int), fitted, s)
                scores[:, j] = np.abs(resid) / s

            if not any(entry is not None for entry in self.fit):
                return

            worst = scores.max(axis=1)
            self.fit_cutoff = max(FIT_Z_FLOOR, float(np.quantile(worst, FIT_QUANTILE)))
        except Exception:
            # Leave the check off rather than report an uncalibrated number.
            self.fit = [None] * self.m
            self.fit_cutoff = INF

    def _fit_score(self, z: np.ndarray) -> float:
        """Worst standardised disagreement between a reading and the rest."""
        worst = 0.0
        for j in range(self.m):
            entry = self.fit[j]
            if entry is None:
                continue
            others, fitted, s = entry
            predicted = float(fitted.predict(z[others].reshape(1, -1))[0])
            score = abs(z[j] - predicted) / s
            if score > worst:
                worst = score
        return worst

    # -- cutoff 3: somewhere the cellar has never been ---------------------
    def _calibrate_novelty(self, Z: np.ndarray) -> None:
        """Whiten the cellar's chemistry and learn how spread out it is."""
        if self.n < MIN_ROWS_FOR_NOVELTY or self.m == 0:
            return

        W = Z
        try:
            components = int(min(self.m, self.n - 1))
            if components >= 1:
                pca = PCA(
                    n_components=components, whiten=True, random_state=SEED
                ).fit(Z)
                keep = np.asarray(pca.explained_variance_ratio_) >= VARIANCE_FLOOR
                if not bool(keep.any()):
                    keep = np.ones(components, dtype=bool)
                self.pca, self.keep = pca, keep
                W = np.asarray(pca.transform(Z), dtype=float)[:, keep]
        except Exception:
            self.pca, self.keep = None, None
            W = Z

        if W.ndim != 2 or W.shape[0] < 2 or W.shape[1] < 1:
            return
        if not np.all(np.isfinite(W)):
            return

        self.k = int(min(K_NEIGHBOURS, W.shape[0] - 1))
        if self.k < 1:
            return

        try:
            index = NearestNeighbors(n_neighbors=self.k + 1).fit(W)
        except Exception:
            return

        # Calibrate on the records themselves: each past batch against its
        # k nearest neighbours, itself excluded (the first match, at
        # distance zero). A huge cellar is sampled, deterministically.
        if W.shape[0] > MAX_CALIBRATION_ROWS:
            rng = np.random.default_rng(SEED)
            picked = rng.choice(W.shape[0], MAX_CALIBRATION_ROWS, replace=False)
            sample = W[picked]
        else:
            sample = W

        try:
            distances, _ = index.kneighbors(sample, n_neighbors=self.k + 1)
        except Exception:
            return

        loo = np.asarray(distances, dtype=float)[:, 1:].mean(axis=1)
        loo = loo[np.isfinite(loo)]
        if loo.size == 0:
            return

        self.nn = index
        self.novel_cutoff = float(np.quantile(loo, NOVEL_QUANTILE)) * NOVEL_SLACK

    # -- one batch, as the auditor reads it --------------------------------
    def _row_values(self, row: Sequence[Any]) -> List[float]:
        """Numeric view of one row, padded to the header, remembered.

        ``odd`` and ``novel`` are each called once per batch, so the pair
        of calls for the same batch shares this work.
        """
        key = tuple(str(v) for v in row)
        cached = self._values_cache.get(key)
        if cached is not None:
            return cached

        vals = [step1._as_float(v) for v in list(row)[: self.width]]
        if len(vals) < self.width:
            vals.extend([NAN] * (self.width - len(vals)))
        if len(self._values_cache) > 4096:
            self._values_cache.clear()
        self._values_cache[key] = vals
        return vals

    def _sheet(self, row: Sequence[Any]) -> np.ndarray:
        vals = self._row_values(row)
        return np.asarray([vals[i] for i in self.cols], dtype=float)

    # -- the two answers ---------------------------------------------------
    def is_odd(self, row: Sequence[Any]) -> bool:
        """Does this lab sheet look wrong?"""
        if row is None:
            return True  # no sheet at all is not a sheet that reads right
        if self.m == 0:
            return False

        x = self._sheet(row)

        # 1. A cell that cannot be read, or is simply not there.
        if not bool(np.all(np.isfinite(x))):
            return True
        if self.n == 0:
            return False  # nothing on record to compare the numbers against

        # 2. A reading no instrument should ever produce.
        if bool(np.any(self.positive & (x <= 0.0))):
            return True

        # 3. A reading far outside anything the cellar has measured.
        if float(np.max(self._cell_scores(x))) > self.cell_cutoff:
            return True

        # 4. A reading that contradicts the rest of this sheet.
        if self.fit_cutoff == INF:
            return False
        z = self._standardise(x.reshape(1, -1))[0]
        return self._fit_score(z) > self.fit_cutoff

    def is_novel(self, row: Sequence[Any]) -> bool:
        """Is this batch unlike anything on record?"""
        if row is None or self.nn is None or self.m == 0:
            return False

        x = self._sheet(row)
        if not bool(np.all(np.isfinite(x))):
            # A blank cell is a sheet problem, not evidence about the wine:
            # ``odd`` already reports it, and filling it with the median
            # would only make the batch look more ordinary than it is.
            x = np.where(np.isfinite(x), x, self.center)

        z = self._standardise(x.reshape(1, -1))
        if self.pca is not None and self.keep is not None:
            try:
                w = np.asarray(self.pca.transform(z), dtype=float)[:, self.keep]
            except Exception:
                return False
        else:
            w = z

        if not bool(np.all(np.isfinite(w))):
            return False

        try:
            distances, _ = self.nn.kneighbors(w, n_neighbors=self.k)
        except Exception:
            return False

        distance = float(np.asarray(distances, dtype=float)[0].mean())
        if not math.isfinite(distance):
            return False
        return distance > self.novel_cutoff


# --------------------------------------------------------------------------
# caching: odd() and novel() are called 320 times apiece on one train set
# --------------------------------------------------------------------------
_CACHE: Dict[Any, _Auditor] = {}


def _auditor(rows: Sequence[Sequence[Any]]) -> _Auditor:
    key = step2._cache_key(rows)
    auditor = _CACHE.get(key)
    if auditor is None:
        if len(_CACHE) > 4:  # one train set per split; don't hoard
            _CACHE.clear()
        auditor = _Auditor(rows)
        _CACHE[key] = auditor
    return auditor


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def odd(train: Sequence[Sequence[Any]], row: Sequence[Any]) -> bool:
    """``True`` if this lab sheet looks wrong and should be re-measured.

    ``train`` is a full table (header first, then numbers) standing in
    for the cellar's records; ``row`` is a single sheet in the same
    column order. The panel's own ``Quality+`` score is ignored -- this
    is a question about the measurements, not about the wine.

    A sheet is called wrong when any one of these holds: a cell cannot be
    read or is missing; a reading is at or below zero in a column that
    has only ever read positive, which is a dead sensor; a reading sits
    further from the column's normal range than all but the most extreme
    0.5% of past sheets, which is what a misplaced decimal point looks
    like; or a reading contradicts the other readings on the same sheet
    by more than those columns normally disagree.

    Both of the last two cutoffs are measured from ``train`` rather than
    assumed, so a column with naturally wide tails is not reported batch
    after batch. ``False`` comes back for a sheet whose numbers are all
    believable -- including one that is merely unusual, which is what
    :func:`novel` is for.
    """
    if not train:
        return row is None
    return _auditor(train).is_odd(row)


def novel(train: Sequence[Sequence[Any]], row: Sequence[Any]) -> bool:
    """``True`` if this batch is unlike any batch in ``train``.

    ``train`` is a full table (header first, then numbers); ``row`` is a
    single batch in the same column order, and its own quality value, if
    present, is ignored -- the comparison is between chemistries.

    The readings are put on a common robust scale and whitened, so that
    the correlations the cellar's wines normally obey are taken into
    account rather than each column being judged alone. The batch is
    called novel when its average distance to the five most similar past
    batches is further than all but about one in a hundred of the past
    batches sit from each other.

    A ``True`` here is a warning about trust, not about quality: the
    model has nothing comparable to reason from, so its predicted score
    for this batch is an extrapolation and the panel should decide. It is
    also independent of :func:`odd` -- a perfectly recorded sheet can
    describe a wine the cellar has never made, and a typo can land
    squarely in the middle of familiar territory.
    """
    if not train or len(train) < 2:
        return False
    return _auditor(train).is_novel(row)
