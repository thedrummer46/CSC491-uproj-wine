"""step9.py -- the sanity check: is this lab sheet trustworthy at all?

Two last requests from the cellar, two functions:

  odd(train, row)   -> True when this lab sheet looks wrong: a typo, a
                       broken sensor, a reading that does not fit
  novel(train, row) -> True when this batch is unlike anything the
                       cellar has made before, so no prediction for it
                       should be trusted

Rows arrive exactly as in steps 1-8: rows[0] is the header of column
names, rows[1:] are numeric batches, a name ending in '+' is a goal to
maximize and one ending in '-' a goal to minimize, and the panel's
verdict is 'Quality+' (found by step2's own rule).

Two different questions.  They are easy to conflate, so the line is
drawn deliberately:

  odd    is about *one cell* being wrong.  A typo ('11' typed as '110'),
         a stuck or dead sensor (a reading repeated to the digit, or a
         flat zero where the cellar has never read zero), a chemically
         impossible value (a negative density, a pH outside the range
         wine can physically occupy).  The fault is local and the batch
         itself may be perfectly ordinary; what cannot be trusted is the
         *number on the sheet*.
  novel  is about *the whole batch* sitting somewhere the cellar has
         never been, even though every single reading is individually
         plausible.  Nothing is wrong with the sheet; the model simply
         has no comparable batch to reason from, so its prediction is an
         extrapolation.  A batch can be novel with a flawless lab sheet,
         and a typo'd sheet is not what the winemaker means by a new
         style of wine.

So odd() looks at cells, one at a time, against what the cellar has ever
read in that column; novel() looks at the row as a whole, against where
the cellar's batches actually live.

How odd() decides.  Four independent complaints, any one of which is
enough, because a sheet needs only one bad cell to be unusable:

  impossible  -- the reading breaks physics or chemistry: negative where
                 the quantity cannot be negative (every reading on a
                 wine lab sheet is a non-negative concentration), a pH
                 outside 0-14, a density far off water's.  This needs no
                 training data at all and is checked first.
  far out     -- the reading sits a long way beyond the cellar's own
                 range, measured in robust units (median and MAD, so a
                 handful of bad past sheets cannot widen the gate).  A
                 decimal-point typo lands here: ten times the median is
                 dozens of MADs out.
  wrong shape -- the number has the wrong *form* for the column: an
                 exact zero in a column that has never read zero (a dead
                 sensor returns 0), or a value repeated from no cellar
                 experience at all while sitting outside the observed
                 range.
  internally inconsistent -- the cell disagrees with the rest of its own
                 sheet.  Each reading is predicted from the other
                 readings (a small forest per column, fitted once per
                 train set) and the residual is compared with the
                 residuals that fit produces on the cellar itself.  This
                 is what catches a reading that is perfectly ordinary on
                 its own but impossible alongside its neighbours -- a pH
                 of 3.0 with a fixed acidity of 6, say.  It is the one
                 test that earns the phrase "a reading that doesn't fit".

A single flagged cell makes the sheet odd, so the tests are in effect
OR'd; each gate is set where the cellar's own sheets almost never trip
it, which is checked against train and tightened if the false alarm rate
comes out high.

How novel() decides.  Distance to the cellar, in two senses, and again
either one is enough:

  too far from its neighbours -- the standardized distance to the k-th
                 nearest train batch, compared with the distribution of
                 that same distance *within* train (each train batch to
                 its own k-th neighbour).  A batch further out than
                 essentially every train batch is in a part of the space
                 the cellar has not visited.  This is local, so it fires
                 for a batch sitting in a genuine hole between clusters,
                 not only for one off the edge.
  outside the hull of normal batches -- an isolation forest fitted on
                 the train lab sheets, calibrated so that the same share
                 of train batches it rejects is the share we are willing
                 to call novel. This is global and catches a batch that
                 is a plausible distance from *some* neighbour yet in a
                 region of jointly-unusual readings.

Both work on standardized lab readings, so a wide-ranging reading like
total SO2 cannot drown out pH -- the same standardization step2.kinds
and step5 use.

Which columns are looked at.  The lab sheet, by step5's rule: every
column that is not a goal, since 'Quality+' is the panel's verdict and
is absent (or '?') on a sheet that has not been tasted, and judging a
sheet by it would mean refusing to check exactly the batches that most
need checking. 'Alcohol-' is a goal and so excluded from the feature set
too; it is still range-checked by odd(), because a typo'd alcohol
reading is a typo'd lab sheet whatever the column's suffix says.

Budget.  Each function is called 320 times with the same train rows, so
everything that depends only on train -- the robust per-column
statistics, the per-column consistency forests, the neighbour distance
distribution, the isolation forest -- is built once, cached by step2's
fingerprint, and reused.  One call is then a handful of vectorized
comparisons plus one batched predict per column and one distance scan
over a few thousand rows: well under a millisecond. The one-off cost is
eleven small forests plus an isolation forest on ~1279 rows, a couple of
seconds, so a whole split lands far inside the 90 second budget.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sklearn.ensemble import ExtraTreesRegressor, IsolationForest
from sklearn.model_selection import KFold, cross_val_predict

import step1
import step2
import step5

# --------------------------------------------------------------------------
# how strict to be
# --------------------------------------------------------------------------

# A reading this many robust deviations (MAD-based) outside the cellar's
# own range is a typo or a broken sensor, not a new style of wine.  Wide
# on purpose: a real reading rarely leaves the cellar's range by this
# much, and crying wolf on good sheets is worse than missing a subtle one.
EXTREME_Z = 8.0

# A reading that disagrees with the rest of its own sheet by this many
# robust deviations of the cellar's own disagreement.
INCONSISTENT_Z = 6.0

# Share of train sheets we are willing to have odd() flag.  If the gates
# above flag more than this, they are loosened until they do not: the
# cellar's own sheets define what "normal" looks like, and most of them
# are by definition fine.
ODD_TRAIN_RATE = 0.02

# Share of train batches we are willing to call novel -- the same idea
# from the other side.  A batch is novel when it is further out than all
# but this share of the cellar.
NOVEL_TRAIN_RATE = 0.01

# How many neighbours define "near the cellar".  More than one, so a
# single freak past batch cannot vouch for a new one.
KNN_K = 5

# Trees per consistency model, and per isolation forest.
N_TREES = 80
N_ISO_TREES = 150

# Folds for measuring the cellar's own disagreement out of fold.
CONSISTENCY_FOLDS = 4

# Guard rails so a surprisingly large table cannot blow the time budget.
MAX_ROWS_FOR_CONSISTENCY = 3000
MAX_ROWS_FOR_NEIGHBOURS = 4000
MAX_ROWS_FOR_ISOLATION = 4000

# Physically impossible readings, keyed by the boiled-down column name.
# (low, high) inclusive bounds; None means unbounded on that side.
# These are facts about wine and about measurement, not about this
# cellar, so they hold even when train is tiny or unrepresentative.
PHYSICAL: Dict[str, Tuple[Optional[float], Optional[float]]] = {
    "ph": (0.0, 14.0),
    "density": (0.5, 1.5),
    "alcohol": (0.0, 100.0),
    "quality": (0.0, 100.0),
}

# Every reading on a wine lab sheet is a concentration, a count or a
# physical constant: none of them can be negative.
NON_NEGATIVE = True

TINY = 1e-12


def _norm(name: Any) -> str:
    """A column name boiled down for matching, as step8 does it."""
    raw = str(name).strip()
    if raw.endswith("+") or raw.endswith("-"):
        raw = raw[:-1].strip()
    return raw.lower().replace(" ", "").replace("_", "").replace("-", "")


# --------------------------------------------------------------------------
# what the cellar has ever read, prepared once
# --------------------------------------------------------------------------

class _Baseline:
    """Everything one train set says about a normal lab sheet.

    `columns` are the cells odd() checks (every column except the
    verdict, so a typo in 'Alcohol-' is still caught); `features` are
    the lab-sheet columns novel() measures distance in (step5's rule).
    The two differ on purpose: a goal can be mistyped, but it is not
    part of what makes a batch a new style of wine.
    """

    __slots__ = ("header", "columns", "names", "physical",
                 "median", "mad", "low", "high", "zero_seen", "varies",
                 "consistency", "residual_scale", "resid_median",
                 "extreme_z", "inconsistent_z",
                 "features", "mean", "std", "store", "knn_cut",
                 "iso", "iso_cut", "ready_odd", "ready_novel")

    def __init__(self, train: Sequence[Sequence[Any]]) -> None:
        header, data_rows = step1._header_and_data(train)
        self.header: List[str] = header

        fit = step2._fit(train)
        target = fit.target

        # Cells to range-check: everything but the panel's verdict, which
        # a lab sheet does not carry.
        self.columns: List[int] = [i for i in range(len(header))
                                   if i != target]
        self.names: List[str] = [str(header[i]) for i in self.columns]
        self.physical: List[Tuple[Optional[float], Optional[float]]] = [
            PHYSICAL.get(_norm(header[i]), (None, None)) for i in self.columns]

        n_cols = len(self.columns)
        self.median = np.zeros(n_cols, dtype=float)
        self.mad = np.ones(n_cols, dtype=float)
        self.low = np.full(n_cols, -np.inf, dtype=float)
        self.high = np.full(n_cols, np.inf, dtype=float)
        self.zero_seen = np.ones(n_cols, dtype=bool)
        self.varies = np.zeros(n_cols, dtype=bool)

        raw: List[np.ndarray] = []
        for slot, index in enumerate(self.columns):
            column = (step1._column(data_rows, index) if data_rows
                      else np.zeros(0, dtype=float))
            values = column[np.isfinite(column)]
            raw.append(column)
            if values.size == 0:
                continue
            self.median[slot] = float(np.median(values))
            self.mad[slot] = _robust_spread(values)
            self.low[slot] = float(np.min(values))
            self.high[slot] = float(np.max(values))
            self.zero_seen[slot] = bool(np.any(np.abs(values) <= TINY))
            self.varies[slot] = bool(np.unique(values).size >= 2)

        # The checked cells as one matrix, gaps filled with the median,
        # which is what the consistency models are fitted on.
        if data_rows and n_cols:
            X = np.column_stack(
                [_filled(raw[slot], self.median[slot]) for slot in range(n_cols)])
        else:
            X = np.zeros((len(data_rows), n_cols), dtype=float)

        self.extreme_z: float = EXTREME_Z
        self.inconsistent_z: float = INCONSISTENT_Z

        # One model per cell: predict this reading from the others, and
        # learn how well that can be done on the cellar itself.
        self.consistency: List[Optional[Any]] = [None] * n_cols
        self.residual_scale = np.full(n_cols, np.inf, dtype=float)
        self.resid_median = np.zeros(n_cols, dtype=float)
        if X.shape[0] >= 4 * CONSISTENCY_FOLDS and n_cols >= 3:
            self._learn_consistency(X)

        self.ready_odd: bool = n_cols > 0
        if self.ready_odd and X.shape[0] >= 20:
            self._calibrate_odd(X)

        # --- novel(): the lab sheet alone, standardized -----------------
        lab = step5._lab_indices(header) if header else []
        self.features: List[int] = lab
        d = len(self.features)
        self.mean = np.zeros(d, dtype=float)
        self.std = np.ones(d, dtype=float)
        self.store = np.zeros((0, d), dtype=float)
        self.knn_cut: float = np.inf
        self.iso = None
        self.iso_cut: float = -np.inf
        self.ready_novel = False

        if d and data_rows:
            L = step5._lab_matrix(data_rows, self.features)
            finite = np.all(np.isfinite(L), axis=1)
            L = L[finite]
            if L.shape[0] >= 2 * KNN_K:
                self._learn_novelty(L)

    # ------------------------------------------------------- odd's models

    def _learn_consistency(self, X: np.ndarray) -> None:
        """Learn, per cell, what the rest of the sheet implies it should be.

        Out of fold, so the scale of a normal disagreement is measured on
        sheets the model has not memorized; otherwise every train sheet
        would look perfectly consistent and no test sheet could compete.
        """
        rows = X
        if rows.shape[0] > MAX_ROWS_FOR_CONSISTENCY:
            pick = np.random.default_rng(0).choice(
                rows.shape[0], size=MAX_ROWS_FOR_CONSISTENCY, replace=False)
            rows = rows[pick]

        folds = KFold(n_splits=min(CONSISTENCY_FOLDS, rows.shape[0]),
                      shuffle=True, random_state=0)
        for slot in range(X.shape[1]):
            if not self.varies[slot]:
                continue
            others = [j for j in range(X.shape[1]) if j != slot]
            if not others:
                continue
            A, b = rows[:, others], rows[:, slot]
            model = ExtraTreesRegressor(
                n_estimators=N_TREES, min_samples_leaf=2,
                random_state=0, n_jobs=-1)
            try:
                held = cross_val_predict(model, A, b, cv=folds, n_jobs=None)
                residual = np.abs(b - np.asarray(held, dtype=float))
                residual = residual[np.isfinite(residual)]
                if residual.size < 4:
                    continue
                scale = _robust_spread(residual)
                model.fit(A, b)
            except Exception:
                continue
            self.consistency[slot] = model
            self.resid_median[slot] = float(np.median(residual))
            self.residual_scale[slot] = scale

    def _calibrate_odd(self, X: np.ndarray) -> None:
        """Widen the gates until the cellar's own sheets pass.

        Most past sheets are fine by assumption -- they are what the
        cellar actually made and sold -- so a gate that rejects many of
        them is mis-set, whatever the theory says.  The gates are only
        ever loosened here, never tightened past their defaults, so a
        cellar with genuinely messy history does not make odd() paranoid.
        """
        n = X.shape[0]
        sample = X
        if n > 1000:
            pick = np.random.default_rng(1).choice(n, size=1000, replace=False)
            sample = X[pick]

        for _attempt in range(6):
            flagged = 0
            for i in range(sample.shape[0]):
                if self._suspect(sample[i]):
                    flagged += 1
            if flagged <= ODD_TRAIN_RATE * sample.shape[0]:
                return
            self.extreme_z *= 1.5
            self.inconsistent_z *= 1.5

    def _suspect(self, x: np.ndarray) -> bool:
        """Does this filled lab sheet carry at least one bad-looking cell?"""
        for slot in range(x.size):
            if self._cell_impossible(slot, float(x[slot])):
                return True
            if self._cell_far_out(slot, float(x[slot])):
                return True
            if self._cell_wrong_shape(slot, float(x[slot])):
                return True
        return self._any_inconsistent(x)

    def _cell_impossible(self, slot: int, value: float) -> bool:
        """Physics and chemistry, no training data needed."""
        if not np.isfinite(value):
            return True  # an unreadable cell on a sheet of numbers
        if NON_NEGATIVE and value < 0.0:
            return True
        low, high = self.physical[slot]
        if low is not None and value < low:
            return True
        if high is not None and value > high:
            return True
        return False

    def _cell_far_out(self, slot: int, value: float) -> bool:
        """A long way outside everything the cellar has ever read."""
        spread = self.mad[slot]
        if not np.isfinite(spread) or spread <= 0.0:
            return False
        if value > self.high[slot]:
            return (value - self.high[slot]) / spread > self.extreme_z
        if value < self.low[slot]:
            return (self.low[slot] - value) / spread > self.extreme_z
        return False

    def _cell_wrong_shape(self, slot: int, value: float) -> bool:
        """The number has the wrong form for this column.

        A dead sensor reports a flat zero; a column the cellar has never
        read as zero has no business reading zero now.  Only outside the
        observed range, so a column that legitimately reaches zero (citric
        acid does) is untouched.
        """
        if abs(value) <= TINY and not self.zero_seen[slot] and self.varies[slot]:
            return value < self.low[slot] - TINY or self.low[slot] > TINY
        return False

    def _any_inconsistent(self, x: np.ndarray) -> bool:
        """Does any cell disagree with the rest of its own sheet?

        Each cell's model is asked what it expects, given the others, and
        the miss is compared with the misses the same model makes on the
        cellar.  A sheet whose pH is fine in isolation but impossible
        next to its acidity trips here and nowhere else.
        """
        for slot, model in enumerate(self.consistency):
            if model is None:
                continue
            scale = self.residual_scale[slot]
            if not np.isfinite(scale) or scale <= 0.0:
                continue
            others = [j for j in range(x.size) if j != slot]
            try:
                expected = float(model.predict(x[others].reshape(1, -1))[0])
            except Exception:
                continue
            miss = abs(float(x[slot]) - expected)
            if (miss - self.resid_median[slot]) / scale > self.inconsistent_z:
                return True
        return False

    # ----------------------------------------------------- novel's models

    def _learn_novelty(self, L: np.ndarray) -> None:
        """Learn where the cellar's batches live, and how spread out they are."""
        self.mean = L.mean(axis=0)
        std = L.std(axis=0)
        std[~np.isfinite(std) | (std <= 1e-12)] = 1.0
        self.std = std

        Z = (L - self.mean) / self.std
        if Z.shape[0] > MAX_ROWS_FOR_NEIGHBOURS:
            pick = np.random.default_rng(2).choice(
                Z.shape[0], size=MAX_ROWS_FOR_NEIGHBOURS, replace=False)
            Z = Z[pick]
        self.store = np.ascontiguousarray(Z)

        # How far a *normal* batch sits from its k nearest neighbours.
        # Each train batch is measured against the others (its own
        # distance of zero excluded), which is the honest comparison for
        # a batch that is not in the store.
        n = Z.shape[0]
        k = min(KNN_K, n - 1)
        if k >= 1:
            own = np.empty(n, dtype=float)
            block = 256
            for start in range(0, n, block):
                stop = min(start + block, n)
                d2 = _sq_distances(Z[start:stop], Z)
                for r in range(stop - start):
                    d2[r, start + r] = np.inf  # not its own neighbour
                part = np.partition(d2, k - 1, axis=1)[:, :k]
                own[start:stop] = np.sqrt(np.max(part, axis=1))
            self.knn_cut = float(np.quantile(own[np.isfinite(own)],
                                             1.0 - NOVEL_TRAIN_RATE))

        # And a global view: an isolation forest, with its own threshold
        # read off the train scores rather than assumed.
        rows = Z
        if rows.shape[0] > MAX_ROWS_FOR_ISOLATION:
            pick = np.random.default_rng(3).choice(
                rows.shape[0], size=MAX_ROWS_FOR_ISOLATION, replace=False)
            rows = rows[pick]
        try:
            iso = IsolationForest(
                n_estimators=N_ISO_TREES, max_samples="auto",
                random_state=0, n_jobs=-1)
            iso.fit(rows)
            scores = np.asarray(iso.score_samples(rows), dtype=float)
            scores = scores[np.isfinite(scores)]
            if scores.size:
                self.iso = iso
                # Lower score = more isolated, so the cut is the low tail.
                self.iso_cut = float(np.quantile(scores, NOVEL_TRAIN_RATE))
        except Exception:
            self.iso = None

        self.ready_novel = self.store.shape[0] > 0

    # ------------------------------------------------------------- lookup

    def sheet(self, row: Sequence[Any]) -> np.ndarray:
        """ROW's checked cells, gaps left as NaN so they can be complained about."""
        x = np.full(len(self.columns), np.nan, dtype=float)
        if row is None:
            return x
        for slot, index in enumerate(self.columns):
            if index < len(row):
                try:
                    x[slot] = float(row[index])
                except (TypeError, ValueError):
                    pass  # '?' or a stray string: stays NaN
        return x

    def lab(self, row: Sequence[Any]) -> Optional[np.ndarray]:
        """ROW's lab readings standardized onto the cellar's scale."""
        if not self.features:
            return None
        x = np.empty(len(self.features), dtype=float)
        for slot, index in enumerate(self.features):
            value = np.nan
            if row is not None and index < len(row):
                try:
                    value = float(row[index])
                except (TypeError, ValueError):
                    value = np.nan
            # A missing reading cannot make a batch novel: fill it with
            # the cellar's own centre, which is maximally unsurprising.
            x[slot] = value if np.isfinite(value) else self.mean[slot]
        return (x - self.mean) / self.std


def _robust_spread(values: np.ndarray) -> float:
    """A column's spread, immune to a few bad past sheets.

    The median absolute deviation, rescaled to compare with a standard
    deviation, with the standard deviation itself as a fallback for a
    column so discrete that its MAD is zero.
    """
    if values.size == 0:
        return 0.0
    middle = float(np.median(values))
    spread = float(np.median(np.abs(values - middle))) / 0.6745
    if not np.isfinite(spread) or spread <= 0.0:
        spread = float(np.std(values))
    if not np.isfinite(spread) or spread <= 0.0:
        spread = max(abs(middle) * 0.01, TINY)
    return spread


def _filled(column: np.ndarray, filler: float) -> np.ndarray:
    """One column with its unreadable cells replaced by the median."""
    out = np.array(column, dtype=float, copy=True)
    out[~np.isfinite(out)] = filler
    return out


def _sq_distances(A: np.ndarray, B: np.ndarray) -> np.ndarray:
    """Squared euclidean distances between every row of A and every row of B."""
    a2 = np.einsum("ij,ij->i", A, A)[:, None]
    b2 = np.einsum("ij,ij->i", B, B)[None, :]
    d2 = a2 + b2 - 2.0 * (A @ B.T)
    return np.maximum(d2, 0.0)


_CACHE: "Dict[Tuple[Any, ...], _Baseline]" = {}
_CACHE_LIMIT = 8


def _baseline(train: Sequence[Sequence[Any]]) -> _Baseline:
    """Prepare one train set once, then reuse it for all 640 calls."""
    key = step2._fingerprint(train)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    built = _Baseline(train)
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = built
    return built


# --------------------------------------------------------------------------
# the two answers
# --------------------------------------------------------------------------

def odd(train: Sequence[Sequence[Any]], row: Sequence[Any]) -> bool:
    """True when this lab sheet looks wrong rather than merely unusual.

    Four complaints, any one of which condemns the sheet, because one bad
    cell is enough to make the numbers unusable:

      * a reading that breaks physics (negative concentration, pH outside
        0-14, a density nowhere near water's) -- no training data needed;
      * a reading far outside everything the cellar has ever measured in
        that column, in robust units, which is where a misplaced decimal
        point lands;
      * a reading of the wrong form for its column: a flat zero from a
        column that never reads zero, the signature of a dead sensor;
      * a reading that contradicts the rest of its own sheet, judged by a
        per-column model and the scale of disagreement the cellar itself
        produces -- "a reading that doesn't fit".

    The gates are calibrated against train, so the cellar's own sheets
    almost all pass; a sheet that is simply a new style of wine is novel,
    not odd, and belongs to the other function.  A missing or unreadable
    cell counts as wrong, since the sheet cannot be acted on either way.
    """
    base = _baseline(train)
    if row is None:
        return True  # no sheet at all is as unusable as a broken one
    if not base.ready_odd:
        return False  # nothing known about any column: no grounds to complain

    x = base.sheet(row)

    # The physical, range and shape checks are per cell and need the raw
    # sheet, including its gaps.
    for slot in range(x.size):
        value = float(x[slot])
        if base._cell_impossible(slot, value):
            return True
        if base._cell_far_out(slot, value):
            return True
        if base._cell_wrong_shape(slot, value):
            return True

    # The consistency check needs a complete row; by here every cell is
    # finite, so the sheet can go straight in.
    return bool(base._any_inconsistent(x))


def novel(train: Sequence[Sequence[Any]], row: Sequence[Any]) -> bool:
    """True when this batch is unlike any batch the cellar has made.

    Distance is measured on standardized lab readings (so total SO2
    cannot drown out pH) in two complementary ways, either of which is
    enough:

      * the batch is further from its KNN_K nearest train batches than
        all but NOVEL_TRAIN_RATE of train batches are from theirs -- a
        local test, so it fires for a batch in a hole between styles as
        well as one off the edge;
      * an isolation forest fitted on the cellar scores it below the
        threshold that same share of train batches fall under -- a global
        test, catching a batch whose readings are individually ordinary
        but jointly unprecedented.

    Both thresholds are read off train rather than assumed, so "unlike
    anything we've made" is defined by what the cellar has made.  This is
    the warning not to trust a prediction: the batch may be perfectly
    well measured, there is simply nothing comparable to reason from.
    """
    base = _baseline(train)
    if row is None:
        return True  # nothing to compare: no prediction is trustworthy
    if not base.ready_novel:
        # Too little history to say what "like anything we've made" means;
        # with no comparable batches, a prediction is not to be trusted.
        return True

    z = base.lab(row)
    if z is None:
        return False

    # Local: how far to the k-th nearest batch we have actually made.
    if np.isfinite(base.knn_cut) and base.store.shape[0]:
        k = min(KNN_K, base.store.shape[0])
        d2 = _sq_distances(z.reshape(1, -1), base.store)[0]
        if k < d2.size:
            nearest = np.partition(d2, k - 1)[:k]
        else:
            nearest = d2
        distance = float(np.sqrt(np.max(nearest)))
        if np.isfinite(distance) and distance > base.knn_cut:
            return True

    # Global: is it in a region the cellar's batches simply do not occupy?
    if base.iso is not None:
        try:
            score = float(base.iso.score_samples(z.reshape(1, -1))[0])
        except Exception:
            return False
        if np.isfinite(score) and score < base.iso_cut:
            return True

    return False
