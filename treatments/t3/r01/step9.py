"""step9.py -- the sanity checks for the winemaker's AI assistant.

Data convention (same as :mod:`step1` .. :mod:`step8`)
------------------------------------------------------
``rows`` is a list of lists.  ``rows[0]`` is the header (strings); every later
row holds numbers.  A column name ending in ``+`` is a goal to be maximized,
one ending in ``-`` is a goal to be minimized, and anything else is a lab
reading.  The panel's ``Quality+`` column is the score the other steps predict.

Two requests are answered here -- both about whether the lab sheet in front of
us can be taken at face value at all:

* "Flag any lab sheet that looks wrong: a typo, a broken sensor,
   a reading that doesn't fit."                                -> odd()
* "Warn me when a batch is unlike anything we've made before,
   so I don't trust a prediction for it."                      -> novel()

Only lab readings are examined.  ``Quality+`` is what the models predict and
``Alcohol-`` is another goal the cellar steers, so neither is evidence about
whether the bench wrote the sheet down correctly (and on an untasted batch
both may be blank or ``'?'`` anyway).

Two different kinds of doubt
----------------------------
They are deliberately not the same question, and a batch can be one without
the other:

* **odd** is about *this sheet being wrong*: one cell that cannot be right.  A
  chloride of 0.0 from a sensor that has died, a pH of 33 where the decimal
  point slipped, a volatile acidity that contradicts every other reading on
  the same sheet.  The fault is local -- name the cell and the bench can go
  and re-measure it.
* **novel** is about *this wine being new*: every reading is individually
  believable, but the combination sits in a corner of the cellar we have never
  filled, so the models in steps 2-8 would be extrapolating.  Nothing is wrong
  with the sheet; the prediction simply has no company to lean on.

A gross typo usually trips both, which is honest: a sheet we think is wrong is
also a sheet no prediction should be trusted from.

How "looks wrong" is decided
----------------------------
Four checks, each calibrated on the train rows themselves rather than against
numbers picked out of the air -- the bar is set just above the worst the
cellar's own history shows, so a normal batch is not flagged:

1. **Unreadable or missing cell.**  A reading the bench left blank, or wrote
   as something that is not a number, is a fault in the sheet.
2. **Impossible value.**  A negative (or zero) reading in a column where
   every past batch was positive: that is a sensor fault, not a wine.
3. **A reading far outside anything measured.**  Distance from the column's
   median in robust spreads (median absolute deviation, so a handful of odd
   past barrels cannot inflate the bar).  When such a value is also a clean
   factor of ten away from a plausible one, it is reported as the decimal-point
   slip it almost certainly is.
4. **A reading that doesn't fit the rest of the sheet.**  Each reading is
   predicted from the other ten by a ridge fit on the cellar's history -- a
   chemist expects pH and fixed acidity to move together -- and a residual
   bigger than anything the history produces means the readings contradict one
   another even though each is individually in range.

How "unlike anything we've made" is decided
-------------------------------------------
Distance, on standardized readings so that sulphates and total SO2 count for
about as much.  The mean distance to this batch's five nearest past batches is
compared with the same quantity measured *within* the train rows: if the batch
sits further from the cellar than all but the loneliest of the cellar's own
batches, it is new.  Two supporting signals: a reading beyond the range ever
measured means we are extrapolating outright, and a borderline distance is
promoted when scikit-learn's local-outlier-factor novelty detector agrees that
the neighbourhood is thinner than it should be.

Honest caveats
--------------
* Both answers are about *our records*, not about chemistry.  A perfectly good
  experimental batch will be called novel -- correctly: we have nothing to
  predict it from.  And a typo that lands inside the normal range is invisible
  to every check here.
* The thresholds are tuned to be quiet.  The cost of crying wolf on the cellar
  floor is high, so a sheet has to be worse than anything in the history
  before it is flagged.  If the winemaker would rather over-flag, lower
  ``Z_MARGIN`` and ``NOVEL_MARGIN``.

Cost
----
One analysis per train set, memoized: eleven small ridge fits with five-fold
cross-validation, one neighbour index and one novelty detector over 1279 rows
by 11 readings -- well under a second.  Each of the 320 ``odd``/``novel`` pairs
is then a dot product and one neighbour query, so a whole split lands in a
couple of seconds, far inside the 90 second budget.
"""

from __future__ import annotations

import math

import step1
import step2
import step6

try:  # numpy carries the distances and the linear algebra
    import numpy as np

    _HAVE_NUMPY = True
except Exception:  # pragma: no cover - the pure-Python path below still answers
    _HAVE_NUMPY = False

try:  # scikit-learn supplies the ridge, the neighbour index and the detector
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.neighbors import LocalOutlierFactor, NearestNeighbors

    _HAVE_SKLEARN = _HAVE_NUMPY
except Exception:  # pragma: no cover
    _HAVE_SKLEARN = False

MIN_TRAIN = 12  # fewer past batches than this: nothing to judge against

# -- "this cell cannot be right" -------------------------------------------
Z_QUANTILE = 0.999  # where the history's own extremeness sits
Z_MARGIN = 1.20  # ... and how far past it a value must go
Z_FLOOR = 6.0  # never flag anything inside 6 robust spreads
SHIFT_FACTORS = (10.0, 100.0, 1000.0)  # decimal-point slips
SHIFT_TOLERANCE = 0.25  # how loosely a slip has to match a plausible value

# -- "this reading contradicts the others" ---------------------------------
RESID_QUANTILE = 0.999
RESID_MARGIN = 1.20
RESID_FLOOR = 4.0
RIDGE_ALPHA = 1.0
RESID_FOLDS = 5

# -- "we have never made anything like this" -------------------------------
NEIGHBOURS = 5
NOVEL_QUANTILE = 0.995
NOVEL_MARGIN = 1.50
SOFT_QUANTILE = 0.95  # borderline, promoted only if the detector agrees
SOFT_MARGIN = 1.10
LOF_NEIGHBOURS = 20
RANGE_MARGIN = 0.25  # a quarter of the observed span past either end
MAX_PURE_PYTHON_REF = 200  # without numpy, calibrate against a sample

_CACHE_SIZE = 4
_EPS = 1e-12
_MAD_TO_SD = 1.4826  # median absolute deviation -> standard deviation
_IQR_TO_SD = 1.349


# --------------------------------------------------------------------------
# small statistics, written out so the pure-Python path needs nothing
# --------------------------------------------------------------------------
def _quantile(sorted_values, q):
    """Linear-interpolated quantile of an already sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


def _sd(values):
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    spread = sum((v - mean) ** 2 for v in values) / (n - 1)
    return math.sqrt(max(spread, 0.0))


def _looks_blank(raw):
    """Is this cell empty, or a placeholder the bench uses for 'not measured'?"""
    if raw is None:
        return True
    text = str(raw).strip().lower()
    return text in ("", "?", "-", "--", "na", "n/a", "nan", "none", "null")


# --------------------------------------------------------------------------
# what the history says about one reading
# --------------------------------------------------------------------------
class _Column:
    """Where one lab reading normally sits, and how far is too far."""

    __slots__ = (
        "index", "name", "median", "scale", "lo", "hi", "span",
        "threshold", "positive", "nonneg", "varies",
    )

    def __init__(self, index, name, values):
        self.index = index
        self.name = name
        self.median = step1._median(values)
        self.lo = min(values) if values else 0.0
        self.hi = max(values) if values else 0.0
        self.span = self.hi - self.lo
        self.positive = bool(values) and all(v > _EPS for v in values)
        self.nonneg = bool(values) and all(v >= -_EPS for v in values)
        self.varies = self.span > _EPS

        self.scale = self._robust_scale(values)
        self.threshold = self._calibrate(values)

    def _robust_scale(self, values):
        """A spread the odd past barrel cannot inflate."""
        if not self.varies:
            return 0.0
        mad = step1._median([abs(v - self.median) for v in values]) * _MAD_TO_SD
        if mad > _EPS:
            return mad
        ordered = sorted(values)
        iqr = (_quantile(ordered, 0.75) - _quantile(ordered, 0.25)) / _IQR_TO_SD
        if iqr > _EPS:
            return iqr
        sd = _sd(values)
        if sd > _EPS:
            return sd
        return self.span / 4.0 if self.span > _EPS else 0.0

    def _calibrate(self, values):
        """The bar: just past the most extreme reading the cellar ever had."""
        if self.scale <= _EPS:
            return float("inf")
        zs = sorted(abs(v - self.median) / self.scale for v in values)
        return max(Z_FLOOR, _quantile(zs, Z_QUANTILE) * Z_MARGIN)

    # -- the checks ------------------------------------------------------
    def z(self, value):
        if self.scale <= _EPS:
            return 0.0
        return abs(value - self.median) / self.scale

    def in_range(self, value):
        return self.lo - _EPS <= value <= self.hi + _EPS

    def far_outside(self, value):
        """Beyond the range ever measured, by a quarter of that range."""
        if not self.varies:
            return abs(value - self.median) > _EPS
        slack = RANGE_MARGIN * self.span
        return value > self.hi + slack or value < self.lo - slack

    def impossible(self, value):
        """A value this reading physically cannot take, going by the history."""
        if self.positive and value <= _EPS:
            return True
        if self.nonneg and value < -_EPS:
            return True
        return False

    def decimal_slip(self, value):
        """Would moving the decimal point put this value back in range?"""
        if self.in_range(value) or abs(value) <= _EPS:
            return False
        for factor in SHIFT_FACTORS:
            for shifted in (value / factor, value * factor):
                if not self.in_range(shifted):
                    continue
                if self.z(shifted) >= self.z(value):
                    continue
                # a real slip lands near a value the cellar actually sees
                reference = max(abs(self.median), _EPS)
                if abs(shifted - self.median) <= reference / SHIFT_TOLERANCE:
                    return True
        return False


# --------------------------------------------------------------------------
# everything learned about "can we believe this sheet?", for one train set
# --------------------------------------------------------------------------
class _Auditor:
    """The cellar's history, arranged so one lab sheet can be doubted."""

    def __init__(self, train):
        header = [str(h).strip() for h in train[0]]
        data = [row for row in train[1:] if row is not None]

        self.header = header
        self.y_index = step2._target_index(header)
        self.x_index = step6._reading_indices(header, self.y_index)
        self.columns = []
        self.ok = False
        self.consistency = None
        self.novel_threshold = None
        self.soft_threshold = None
        self.neighbours = None
        self.detector = None
        self.reference = []
        self.Z = None
        self._memo = {}

        if not self.x_index or len(data) < MIN_TRAIN:
            return  # too thin a history to call anything wrong or new

        self.data = data
        raw_columns = {i: step1._column(data, i) for i in self.x_index}
        self.fill = {i: step1._median(raw_columns[i]) for i in self.x_index}

        for i in self.x_index:
            values = raw_columns[i]
            if not values:
                values = [0.0]
            self.columns.append(_Column(i, header[i], values))

        self.width = len(self.columns)
        table = [self.vector(row) for row in data]

        # a plain mean/sd standardization, used for distances and for the
        # reading-against-reading ridge fits
        self.center, self.scale_z = [], []
        for p in range(self.width):
            column = [row[p] for row in table]
            mean = sum(column) / len(column)
            sd = _sd(column)
            self.center.append(mean)
            self.scale_z.append(sd if sd > 1e-9 else 1.0)

        self.table = table
        self.Zrows = [self.standardize(row) for row in table]
        if _HAVE_NUMPY:
            try:
                self.Z = np.asarray(self.Zrows, dtype=float)
            except Exception:  # pragma: no cover
                self.Z = None

        self.consistency = self._fit_consistency()
        self._fit_novelty()
        self.ok = True

    # -- the lab sheet as numbers ---------------------------------------
    def vector(self, row):
        """One lab sheet, with any blank cell filled by the typical reading."""
        out = []
        for column in self.columns:
            value = step2._cell(row, column.index)
            out.append(self.fill[column.index] if value is None else value)
        return out

    def standardize(self, vector):
        return [
            (v - self.center[p]) / self.scale_z[p] for p, v in enumerate(vector)
        ]

    # -- "does this reading fit the rest of the sheet?" ------------------
    def _fit_consistency(self):
        """Per reading: predict it from the other ten, and learn the residual.

        The threshold for each reading comes from *out-of-fold* residuals on
        the train rows, so a reading cannot look consistent merely because the
        fit memorized the batches it was built on.
        """
        if not (_HAVE_SKLEARN and self.Z is not None and self.width >= 3):
            return None

        try:
            cv = KFold(
                n_splits=max(2, min(RESID_FOLDS, len(self.Zrows) // 2)),
                shuffle=True,
                random_state=0,
            )
        except Exception:  # pragma: no cover
            return None

        out = []
        for p in range(self.width):
            others = [q for q in range(self.width) if q != p]
            try:
                X = self.Z[:, others]
                y = self.Z[:, p]
                predicted = cross_val_predict(
                    Ridge(alpha=RIDGE_ALPHA), X, y, cv=cv
                )
                residuals = sorted(abs(np.asarray(predicted, dtype=float) - y))
                threshold = max(
                    RESID_FLOOR,
                    _quantile(residuals, RESID_QUANTILE) * RESID_MARGIN,
                )
                model = Ridge(alpha=RIDGE_ALPHA).fit(X, y)
                weights = np.asarray(model.coef_, dtype=float)
                intercept = float(model.intercept_)
            except Exception:
                out.append(None)
                continue
            if not (np.all(np.isfinite(weights)) and math.isfinite(threshold)):
                out.append(None)
                continue
            out.append((others, weights, intercept, float(threshold)))
        return out if any(entry is not None for entry in out) else None

    # -- "have we made anything like this?" ------------------------------
    def _fit_novelty(self):
        """Calibrate loneliness against how lonely the cellar's own batches are."""
        k = min(NEIGHBOURS, max(1, len(self.Zrows) - 1))

        if _HAVE_SKLEARN and self.Z is not None:
            try:
                self.neighbours = NearestNeighbors(n_neighbors=k + 1).fit(self.Z)
                distances, _ = self.neighbours.kneighbors(self.Z)
                # column 0 is the row itself
                self.reference = sorted(
                    float(v) for v in distances[:, 1:].mean(axis=1)
                )
            except Exception:
                self.neighbours = None
                self.reference = []

            if self.reference:
                try:
                    lof = LocalOutlierFactor(
                        n_neighbors=min(LOF_NEIGHBOURS, max(2, len(self.Zrows) - 1)),
                        novelty=True,
                    )
                    self.detector = lof.fit(self.Z)
                except Exception:
                    self.detector = None

        if not self.reference:
            self.reference = self._reference_pure_python(k)

        if self.reference:
            top = _quantile(self.reference, NOVEL_QUANTILE)
            typical = _quantile(self.reference, 0.5)
            floor = max(typical, _EPS)
            self.novel_threshold = max(top * NOVEL_MARGIN, floor)
            self.soft_threshold = max(
                _quantile(self.reference, SOFT_QUANTILE) * SOFT_MARGIN, floor
            )

    def _reference_pure_python(self, k):  # pragma: no cover - no sklearn
        """The same calibration, against an evenly spaced sample of the cellar."""
        n = len(self.Zrows)
        step = max(1, n // MAX_PURE_PYTHON_REF)
        sample = list(range(0, n, step))
        out = []
        for i in sample:
            a = self.Zrows[i]
            distances = []
            for j, b in enumerate(self.Zrows):
                if j == i:
                    continue
                distances.append(
                    math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))
                )
            distances.sort()
            chosen = distances[:k]
            if chosen:
                out.append(sum(chosen) / len(chosen))
        return sorted(out)

    def _loneliness(self, zrow):
        """Mean distance to the five most similar past batches."""
        k = min(NEIGHBOURS, max(1, len(self.Zrows)))
        if self.neighbours is not None:
            try:
                distances, _ = self.neighbours.kneighbors(
                    np.asarray([zrow], dtype=float), n_neighbors=k
                )
                return float(distances[0].mean())
            except Exception:
                pass
        distances = sorted(
            math.sqrt(sum((x - y) ** 2 for x, y in zip(zrow, other)))
            for other in self.Zrows
        )
        chosen = distances[:k]
        return sum(chosen) / len(chosen) if chosen else 0.0

    # -- the audit -------------------------------------------------------
    def audit(self, row):
        """``(faults, novelty_reasons)``: why this sheet is wrong, and why new.

        Both are lists of short strings, empty when there is nothing to say.
        The results are memoized by lab sheet, so ``odd`` and ``novel`` share
        one pass over each batch.
        """
        if not self.ok or row is None:
            return [], []

        try:
            key = tuple(row)
        except TypeError:
            return self._audit(row)
        found = self._memo.get(key)
        if found is None:
            found = self._audit(row)
            self._memo[key] = found
        return found

    def _audit(self, row):
        faults, newness = [], []
        values = []

        for p, column in enumerate(self.columns):
            raw = row[column.index] if column.index < len(row) else None
            value = step2._cell(row, column.index)

            if value is None:
                # a reading the bench did not record, or wrote unreadably
                if _looks_blank(raw):
                    faults.append("%s is blank" % column.name)
                else:
                    faults.append("%s is not a number (%r)" % (column.name, raw))
                values.append(self.fill[column.index])
                continue

            values.append(value)

            if column.impossible(value):
                faults.append(
                    "%s is %s, which this sensor cannot read" % (column.name, value)
                )
                continue

            if column.decimal_slip(value):
                faults.append(
                    "%s is %s -- looks like a misplaced decimal point"
                    % (column.name, value)
                )
                continue

            if column.z(value) > column.threshold:
                faults.append(
                    "%s is %s, far outside anything measured before"
                    % (column.name, value)
                )
                continue

            if column.far_outside(value):
                newness.append("%s is outside the range we have made" % column.name)

        # readings that contradict one another, each one plausible alone
        zrow = self.standardize(values)
        faults.extend(self._contradictions(zrow))

        lonely = self._loneliness(zrow)
        if self.novel_threshold is not None:
            if lonely > self.novel_threshold:
                newness.append(
                    "no past batch is close to this one (distance %.2f, "
                    "we usually sit within %.2f)" % (lonely, self.novel_threshold)
                )
            elif (
                self.soft_threshold is not None
                and lonely > self.soft_threshold
                and self._detector_says_new(zrow)
            ):
                newness.append(
                    "this corner of the cellar is thinly populated "
                    "(distance %.2f)" % lonely
                )

        return faults, newness

    def _contradictions(self, zrow):
        """Readings that disagree with what the other readings imply."""
        if not self.consistency or self.Z is None:
            return []
        out = []
        for p, entry in enumerate(self.consistency):
            if entry is None:
                continue
            others, weights, intercept, threshold = entry
            try:
                expected = float(
                    np.dot(weights, np.asarray([zrow[q] for q in others], dtype=float))
                ) + intercept
            except Exception:
                continue
            residual = abs(zrow[p] - expected)
            if math.isfinite(residual) and residual > threshold:
                out.append(
                    "%s does not fit the other readings on this sheet"
                    % self.columns[p].name
                )
        return out

    def _detector_says_new(self, zrow):
        if self.detector is None:
            return False
        try:
            return float(self.detector.decision_function(
                np.asarray([zrow], dtype=float)
            )[0]) < 0.0
        except Exception:
            return False


# --------------------------------------------------------------------------
# memoization: one audit per train set, shared by both answers
# --------------------------------------------------------------------------
_cache = {}
_cache_order = []


def _auditor(train):
    """The auditor for this train set (built once, then reused)."""
    if not train or len(train) < 2:
        return None

    key = step2._fingerprint(train)
    if key in _cache:
        return _cache[key]

    auditor = _Auditor(train)
    _cache[key] = auditor
    _cache_order.append(key)
    while len(_cache_order) > _CACHE_SIZE:
        _cache.pop(_cache_order.pop(0), None)
    return auditor


# --------------------------------------------------------------------------
# "flag any lab sheet that looks wrong"
# --------------------------------------------------------------------------
def odd(train, row):
    """``True`` when this lab sheet looks wrong rather than unusual.

    Four faults count: a reading left blank or written unreadably, a value the
    sensor physically cannot produce (a zero or a negative in a column that is
    always positive), a value so far from the column's median that no past
    batch comes near it -- reported as a decimal-point slip when moving the
    point would put it back in range -- and a reading that contradicts the
    other readings on the same sheet.

    Every bar is set from `train` itself, just past the most extreme the
    cellar's own history shows, so an ordinary batch is not flagged.  ``False``
    is also the answer when there is no history to judge against, because
    without it nothing can honestly be called wrong.
    """
    auditor = _auditor(train)
    if auditor is None:
        return False
    try:
        faults, _newness = auditor.audit(row)
    except Exception:
        # a check that fails must never turn into a false accusation
        return False
    return bool(faults)


# --------------------------------------------------------------------------
# "warn me when a batch is unlike anything we've made before"
# --------------------------------------------------------------------------
def novel(train, row):
    """``True`` when no batch in `train` resembles this one.

    Readings are standardized and the batch's mean distance to its five
    nearest past batches is compared with how far the train batches sit from
    each other: further than all but the loneliest of them means we have never
    made anything like this, and the predictions from steps 2-8 are
    extrapolating.  A reading beyond the range ever measured says the same
    thing outright, and a borderline distance counts when scikit-learn's
    novelty detector agrees the neighbourhood is too thin.

    A sheet that :func:`odd` flags will usually be novel too -- a wrong number
    has no company either -- which is the right warning to give: do not trust
    a prediction for it.
    """
    auditor = _auditor(train)
    if auditor is None:
        return False
    try:
        faults, newness = auditor.audit(row)
    except Exception:
        return False
    if newness:
        return True
    # a sheet we believe is wrong is also a sheet nothing can be predicted from
    return bool(faults)
