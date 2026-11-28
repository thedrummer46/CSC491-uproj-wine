"""step9.py -- flagging a lab sheet that looks wrong, and a batch we cannot judge.

Answers the winemaker's last two requests:

  "Flag any lab sheet that looks wrong: a typo, a broken sensor, a reading
   that doesn't fit."
        ->  odd(train, row) -> bool

  "Warn me when a batch is unlike anything we've made before, so I don't
   trust a prediction for it."
        ->  novel(train, row) -> bool

Data convention is step1's, and which columns belong on a lab sheet is
step2's: `step2._target_and_features` says which column the panel awards,
and every other column is audited here -- including 'Alcohol-', which is a
number the lab reports before the panel ever sits and so can be mistyped or
misread like any other.  'Quality+' is never audited: it is not a reading,
and a bare lab sheet does not have one.  Cell coercion is `step1._number`,
typical values are `step1._median`, the robust spread is `step3._robust_sigma`,
and the plain-English column names in the explanatory extras are step7's.
Nothing from the earlier steps is re-derived.

Two different questions, two different measurements
---------------------------------------------------
`odd` asks whether *a cell is wrong*.  Three things can show that, and any
one of them is enough:

* Impossible.  A negative reading in a column the cellar has only ever
  recorded as positive, or any departure at all in a column that has never
  varied.  No amount of unusual winemaking produces -0.4 g/l of chlorides;
  that is a sensor or a keystroke.

* Off the end of the records.  A reading more than RANGE_SLACK robust
  spreads beyond the highest or lowest value the cellar has ever recorded
  for that column.  This is what catches a misplaced decimal point, which
  does not look merely unusual -- it looks like a different quantity.

* Doesn't fit the rest of the sheet.  Each reading is predicted from the
  other ten and the residual checked, so a value that is perfectly ordinary
  on its own but contradicts its sheet gets caught: a pH of 3.9 is normal,
  a pH of 3.9 next to that fixed acidity is not.  The prediction is the
  Gaussian conditional implied by the precision matrix of the standardized
  readings -- one 11x11 inverse, fitted once per train table -- which gives
  all eleven leave-one-reading-out regressions and their conditional spreads
  in closed form, for the cost of a single matrix inverse.

`novel` asks whether *the whole batch is new*, which is a question about
where it sits rather than about any one cell.  A batch can be entirely
plausible -- every reading in range, every reading consistent -- and still
be a style the cellar has never made, and that is precisely the batch whose
prediction should not be trusted: step2's forest and step4's neighbours can
only interpolate between batches they have seen.  Measured two ways, either
of which raises the warning:

* No neighbours.  Mean distance to the NEIGHBOURS nearest train batches in
  robust-standardized reading space.  This is the honest reading of "unlike
  anything we've made before": not far from average, but far from everyone.

* Off the manifold.  Mahalanobis distance from the centre of the cellar's
  chemistry, which catches a batch sitting inside every marginal range while
  combining those readings in a way the cellar never has.

Thresholds are calibrated, not guessed
--------------------------------------
Every limit is read off the train table's own distribution of the same
statistic -- a high quantile with a little slack -- and floored at a value
below which a flag would be meaningless.  That matters for this data:
residual sugar, chlorides and the sulfur dioxides have long right tails, and
a fixed z-score cutoff would spend the winemaker's attention on batches the
cellar has made dozens of times.  A flag here means "unlike your own
records", which is the only thing the records can actually establish.  Below
MIN_ROWS train batches nothing is calibratable, so the crude floors are used
alone and the conditional and distance tests stand down.

A blank is not a wrong reading
------------------------------
A cell that is absent, empty, or unreadable (step5's '?' for a goal not yet
measured, among other things) is treated as missing and imputed at the train
median -- not as evidence of a typo.  An unfilled sheet is incomplete, not
incorrect, and flagging it would fire on every row of a table whose goals
have not been measured yet.  A broken sensor announces itself as an
impossible or out-of-range *number*, which is caught above.

Cost
----
Per train table: one 11x11 inverse, one pass over the train rows for the
conditional and Mahalanobis calibration, and one chunked distance pass for
the neighbour calibration (1279 x 1279 by dot product, a few million flops).
Per batch: one 11-vector matrix multiply and one distance row -- microseconds
-- and the whole audit is memoized by reading vector, so `odd` and `novel`
on the same batch share the work.  640 calls against one train table are a
fraction of a second, far inside the 90s budget.
"""

from __future__ import annotations

import threading

import numpy as np

import step1
import step2
import step3
import step7

# --- how wrong a cell has to look -----------------------------------------

# Robust spreads beyond the most extreme value the cellar has on record
# before a reading is called a typo rather than an unusual batch.
RANGE_SLACK = 4.0

# Floors, used when the calibrated limit comes out below them (and alone
# when there are too few train batches to calibrate anything).
MARGINAL_FLOOR = 6.0
CONDITIONAL_FLOOR = 5.0

# Quantile of the train table's own scores that a flag has to clear, and the
# slack applied on top of it.
CALIBRATION_QUANTILE = 0.999
CALIBRATION_SLACK = 1.15

# --- how new a batch has to be --------------------------------------------

NEIGHBOURS = 5
NOVEL_QUANTILE = 0.99
NOVEL_SLACK = 1.5
MAHALANOBIS_SLACK = 1.25

# Used when there are too few train batches for a distance distribution.
NOVEL_FALLBACK_Z = 4.0

# --- bookkeeping ----------------------------------------------------------

# Below this many train batches, a quantile of eleven correlated columns is
# noise and the precision matrix is not estimable.
MIN_ROWS = 20

# Below this many, "this column has never varied" is a statement about the
# sample size rather than about the cellar.
MIN_FOR_FLAT = 5

# Keeps the precision matrix well behaved while two readings (density and
# fixed acidity, say) are still nearly collinear.
RIDGE = 1e-3

CHUNK = 256

_CACHE = {}
_CACHE_LIMIT = 4
_ROW_CACHE_LIMIT = 8192
_LOCK = threading.Lock()

_TINY = 1e-12


# ------------------------------------------------------------------ helpers

def _sigma(values):
    """Robust spread of one column, never zero.

    step3's estimator -- median absolute deviation rescaled, falling back to
    the standard deviation -- with 1.0 standing in for a column that has no
    spread at all, so it can be divided by safely.
    """
    if not len(values):
        return 1.0
    found = step3._robust_sigma(np.asarray(values, dtype=float))
    return float(found) if found else 1.0


def _quantile(values, q):
    """A quantile of a train statistic, or None when there is nothing to take."""
    arr = np.asarray(values, dtype=float)
    arr = arr[np.isfinite(arr)]
    if not len(arr):
        return None
    return float(np.quantile(arr, q))


# ------------------------------------------------------------------ auditor

class _Auditor:
    """What the cellar's records say a normal lab sheet looks like.

    Everything expensive happens here, once per train table: the column
    summaries, the precision matrix behind the "doesn't fit" test, and the
    calibration of all four limits against the train rows themselves.
    """

    def __init__(self, train):
        self.header, self.data = step1._split(train)
        self.target, self.columns = step2._target_and_features(self.header)
        self.n = len(self.data)
        self.d = len(self.columns)

        self.names = [str(self.header[i]) for i in self.columns]
        self.centre = np.zeros(self.d, dtype=float)
        self.spread = np.ones(self.d, dtype=float)
        self.lo = np.zeros(self.d, dtype=float)
        self.hi = np.zeros(self.d, dtype=float)
        self.flat = np.zeros(self.d, dtype=bool)
        self.nonneg = np.zeros(self.d, dtype=bool)

        self.Z = np.zeros((0, self.d), dtype=float)
        self.omega = None
        self.cond_scale = np.ones(self.d, dtype=float)

        self.marginal_limit = MARGINAL_FLOOR
        self.cond_limit = None
        self.knn_limit = None
        self.maha_limit = None

        self.calibrated = False
        self._rows = {}

        if self.n == 0 or self.d == 0:
            return

        self._summarize()
        if self.n >= 2:
            self._standardize()
        if self.n >= MIN_ROWS:
            self._calibrate()

    # ----------------------------------------------------------- fitting

    def _summarize(self):
        """Median, robust spread and observed range of every audited column."""
        for c, index in enumerate(self.columns):
            values = step1._column(self.data, index)
            self.centre[c] = step1._median(values)
            self.spread[c] = _sigma(values)
            if values:
                self.lo[c] = min(values)
                self.hi[c] = max(values)
                self.flat[c] = (self.hi[c] - self.lo[c]) <= _TINY
                self.nonneg[c] = self.lo[c] >= 0.0
            else:
                self.lo[c] = self.hi[c] = self.centre[c]
                self.flat[c] = True

    def _standardize(self):
        """The train readings in robust units, and their precision matrix."""
        raw = np.empty((self.n, self.d), dtype=float)
        for r, row in enumerate(self.data):
            for c, index in enumerate(self.columns):
                value = step1._number(row[index]) if index < len(row) else None
                raw[r, c] = self.centre[c] if value is None else value

        self.Z = (raw - self.centre) / self.spread

        if self.n < MIN_ROWS:
            return

        cov = np.atleast_2d(np.cov(self.Z, rowvar=False))
        if cov.shape != (self.d, self.d):
            return
        cov = cov + RIDGE * np.eye(self.d)
        try:
            omega = np.linalg.inv(cov)
        except np.linalg.LinAlgError:
            omega = np.linalg.pinv(cov)
        if not np.all(np.isfinite(omega)):
            return

        diag = np.maximum(np.diag(omega), _TINY)
        self.omega = omega
        self._root = np.sqrt(diag)

        # Residual of each reading against the other ten, in its own
        # conditional spread; rescaled by what that residual actually does
        # across the train table, since wine chemistry is not Gaussian and
        # the nominal unit would be optimistic.
        residuals = (self.Z @ omega) / self._root
        self.cond_scale = np.asarray(
            [_sigma(residuals[:, c]) for c in range(self.d)], dtype=float
        )
        self._train_cond = np.abs(residuals) / self.cond_scale

    def _calibrate(self):
        """Read every limit off the train table's own distribution."""
        marginal = np.abs(self.Z).max(axis=1) if len(self.Z) else []
        found = _quantile(marginal, CALIBRATION_QUANTILE)
        if found is not None:
            self.marginal_limit = max(MARGINAL_FLOOR, CALIBRATION_SLACK * found)

        if self.omega is None:
            return
        self.calibrated = True

        found = _quantile(self._train_cond.max(axis=1), CALIBRATION_QUANTILE)
        if found is not None:
            self.cond_limit = max(CONDITIONAL_FLOOR, CALIBRATION_SLACK * found)

        maha = self._mahalanobis(self.Z)
        found = _quantile(maha, NOVEL_QUANTILE)
        if found is not None and found > _TINY:
            self.maha_limit = MAHALANOBIS_SLACK * found

        knn = self._knn(self.Z, exclude_self=True)
        found = _quantile(knn, NOVEL_QUANTILE)
        if found is not None and found > _TINY:
            self.knn_limit = NOVEL_SLACK * found

    # ---------------------------------------------------------- distances

    def _mahalanobis(self, Z):
        """Distance from the centre of the cellar's chemistry, in robust units."""
        if self.omega is None or not len(Z):
            return np.zeros(len(Z), dtype=float)
        squared = np.einsum("ij,ij->i", Z @ self.omega, Z)
        return np.sqrt(np.maximum(squared, 0.0))

    def _knn(self, Q, exclude_self=False):
        """Mean distance from each query batch to its nearest train batches.

        Chunked and computed through the dot-product identity, so the train
        calibration pass never builds more than a CHUNK x n block.
        """
        if not len(Q) or self.n == 0:
            return np.zeros(len(Q), dtype=float)

        k = min(NEIGHBOURS, self.n - 1 if exclude_self else self.n)
        if k <= 0:
            return np.zeros(len(Q), dtype=float)

        train_norms = np.einsum("ij,ij->i", self.Z, self.Z)
        out = np.empty(len(Q), dtype=float)

        for start in range(0, len(Q), CHUNK):
            block = Q[start : start + CHUNK]
            norms = np.einsum("ij,ij->i", block, block)
            d2 = norms[:, None] + train_norms[None, :] - 2.0 * (block @ self.Z.T)
            d2 = np.maximum(d2, 0.0)
            if exclude_self:
                for r in range(len(block)):
                    d2[r, start + r] = np.inf
            nearest = np.partition(d2, k - 1, axis=1)[:, :k]
            out[start : start + len(block)] = np.sqrt(nearest).mean(axis=1)

        return out

    # ------------------------------------------------------------ reading

    def _read(self, row):
        """(vector in raw units, which audited cells were actually filled in).

        Built by column position with the target column skipped, so a fully
        labelled row can be handed in and the panel's own score is never
        read -- the same guarantee step2, step4, step7 and step8 give.
        """
        vector = np.empty(self.d, dtype=float)
        present = np.zeros(self.d, dtype=bool)
        for c, index in enumerate(self.columns):
            value = step1._number(row[index]) if index < len(row) else None
            if value is None:
                vector[c] = self.centre[c]
            else:
                vector[c] = value
                present[c] = True
        return vector, present

    # ------------------------------------------------------------- audit

    def audit(self, row):
        """Everything we can say about one lab sheet, memoized by its readings."""
        vector, present = self._read(row)
        key = (tuple(vector), tuple(bool(p) for p in present))

        with _LOCK:
            cached = self._rows.get(key)
        if cached is not None:
            return cached

        out = self._judge(vector, present)

        with _LOCK:
            if len(self._rows) >= _ROW_CACHE_LIMIT:
                self._rows.clear()
            self._rows[key] = out
        return out

    def _judge(self, vector, present):
        blank = {
            "odd": False,
            "novel": False,
            "filled": int(np.count_nonzero(present)),
            "suspect": [],
            "neighbour_distance": 0.0,
            "neighbour_limit": None,
            "mahalanobis": 0.0,
            "mahalanobis_limit": None,
            "reasons": [],
        }
        if self.n == 0 or self.d == 0:
            return blank

        z = (vector - self.centre) / self.spread
        suspect = []        # (column, kind, statistic, limit)

        for c in range(self.d):
            if not present[c]:
                continue
            value = float(vector[c])

            # Impossible: a sign the cellar has never recorded.
            if self.nonneg[c] and value < 0.0:
                suspect.append((c, "impossible", abs(value), 0.0))
                continue

            # A column that has never varied: any departure is the reading,
            # not the wine.
            if self.flat[c]:
                if self.n >= MIN_FOR_FLAT and abs(value - self.lo[c]) > _TINY:
                    suspect.append((c, "impossible", abs(value - self.lo[c]), 0.0))
                continue

            # Off the end of the records -- a misplaced decimal point.
            if self.n >= 2:
                excess = 0.0
                if value > self.hi[c]:
                    excess = (value - self.hi[c]) / self.spread[c]
                elif value < self.lo[c]:
                    excess = (self.lo[c] - value) / self.spread[c]
                if excess > RANGE_SLACK:
                    suspect.append((c, "out of range", excess, RANGE_SLACK))
                    continue

            # Merely extreme, but further out than any sheet on record.
            if abs(z[c]) >= self.marginal_limit:
                suspect.append((c, "extreme", abs(float(z[c])),
                                self.marginal_limit))

        # Doesn't fit the rest of the sheet.
        if self.omega is not None and self.cond_limit is not None:
            residual = (self.omega @ z) / self._root
            scores = np.abs(residual) / self.cond_scale
            already = {c for c, _kind, _stat, _limit in suspect}
            for c in range(self.d):
                if not present[c] or c in already or self.flat[c]:
                    continue
                if scores[c] >= self.cond_limit:
                    suspect.append((c, "inconsistent", float(scores[c]),
                                    self.cond_limit))

        suspect.sort(key=lambda item: -item[2])

        out = dict(blank)
        out["suspect"] = [
            (self.names[c], kind, float(stat), float(limit))
            for c, kind, stat, limit in suspect
        ]
        out["odd"] = bool(suspect)

        # --- novelty ---------------------------------------------------
        Z = z.reshape(1, -1)
        if self.knn_limit is not None:
            distance = float(self._knn(Z)[0])
            out["neighbour_distance"] = distance
            out["neighbour_limit"] = float(self.knn_limit)
            if distance > self.knn_limit:
                out["novel"] = True

        if self.maha_limit is not None:
            distance = float(self._mahalanobis(Z)[0])
            out["mahalanobis"] = distance
            out["mahalanobis_limit"] = float(self.maha_limit)
            if distance > self.maha_limit:
                out["novel"] = True

        if self.knn_limit is None and self.maha_limit is None:
            # Too few past batches for a distance distribution: fall back to
            # "no sheet on record reads like this one".
            filled = np.flatnonzero(present)
            if len(filled):
                worst = float(np.max(np.abs(z[filled])))
                out["neighbour_distance"] = worst
                out["neighbour_limit"] = NOVEL_FALLBACK_Z
                beyond = any(
                    not self.flat[c]
                    and (vector[c] > self.hi[c] or vector[c] < self.lo[c])
                    for c in filled
                )
                out["novel"] = bool(worst >= NOVEL_FALLBACK_Z or beyond)

        out["reasons"] = self._reasons(out)
        return out

    def _reasons(self, report):
        """The findings in plain English, for the cellar and the extras below."""
        said = []
        for name, kind, stat, _limit in report["suspect"]:
            pretty = step7._pretty(name)
            if kind == "impossible":
                said.append("{0} cannot read that".format(pretty))
            elif kind == "out of range":
                said.append("{0} is further out than any sheet on record"
                            .format(pretty))
            elif kind == "inconsistent":
                said.append("{0} does not fit the rest of this sheet"
                            .format(pretty))
            else:
                said.append("{0} is more extreme than any sheet on record"
                            .format(pretty))
        if report["novel"]:
            said.append("this batch is unlike anything in our records")
        return said


def _auditor_for(train):
    key = step2._fingerprint(train)
    with _LOCK:
        found = _CACHE.get(key)
        if found is not None:
            return found

    found = _Auditor(train)

    with _LOCK:
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()              # only a handful of splits are live
        _CACHE[key] = found
    return found


# ------------------------------------------------------------------ public

def odd(train, row):
    """True when this lab sheet looks wrong rather than merely unusual.

    A reading is called wrong when it is impossible for its column (a
    negative value where the cellar has only recorded positives), when it
    sits further beyond the cellar's recorded range than a real batch ever
    has, or when it contradicts the other readings on its own sheet.
    Blank or unreadable cells are treated as not-yet-measured, not as
    errors.  With no past batches to compare against, nothing can be shown
    to be wrong and the answer is False.
    """
    if not train or row is None:
        return False
    return bool(_auditor_for(train).audit(list(row))["odd"])


def novel(train, row):
    """True when this batch is unlike any batch in `train`.

    Measured by how far the batch sits from its nearest past batches in the
    cellar's own reading space, and by how far its combination of readings
    sits from the cellar's chemistry as a whole -- either one being further
    out than NOVEL_QUANTILE of the past batches themselves raises the
    warning.  When it does, step2's and step4's estimates for this batch
    are extrapolations and should not be relied on.

    An empty `train` is vacuously True: there is no past batch for this one
    to be like, so no prediction for it could be trusted.
    """
    if row is None:
        return False
    if not train:
        return True
    auditor = _auditor_for(train)
    if auditor.n == 0:
        return True
    return bool(auditor.audit(list(row))["novel"])


# ------------------------------------------------------------------ extras

def odd_report(train, row):
    """`odd` with the evidence shown, for checking a flag before acting.

    {'odd', 'suspect', 'filled', 'reasons'} -- `suspect` is
    [(column name, kind, statistic, limit), ...] worst first, with kind one
    of 'impossible', 'out of range', 'extreme' or 'inconsistent', the
    statistic in robust spreads of that column, and the limit it cleared.
    """
    if not train or row is None:
        return {"odd": False, "suspect": [], "filled": 0, "reasons": []}
    report = _auditor_for(train).audit(list(row))
    return {
        "odd": report["odd"],
        "suspect": list(report["suspect"]),
        "filled": report["filled"],
        "reasons": list(report["reasons"]),
    }


def novel_report(train, row):
    """`novel` with the numbers shown, for judging how far out a batch is.

    {'novel', 'neighbour_distance', 'neighbour_limit', 'mahalanobis',
     'mahalanobis_limit'} -- the distance to this batch's nearest past
    batches and the distance of its whole reading pattern from the cellar's
    chemistry, each against the limit read off the train table.  A limit of
    None means there were too few past batches to calibrate that test.
    """
    if row is None or not train:
        return {
            "novel": bool(train is None or not train),
            "neighbour_distance": 0.0,
            "neighbour_limit": None,
            "mahalanobis": 0.0,
            "mahalanobis_limit": None,
        }
    report = _auditor_for(train).audit(list(row))
    return {
        "novel": report["novel"],
        "neighbour_distance": report["neighbour_distance"],
        "neighbour_limit": report["neighbour_limit"],
        "mahalanobis": report["mahalanobis"],
        "mahalanobis_limit": report["mahalanobis_limit"],
    }


def trusted(train, row):
    """True when nothing about this sheet argues against believing a prediction.

    That is, the sheet does not look wrong and the batch is not unlike
    anything on record -- the condition under which step2's `guess`,
    step4's `predict` and step7's `verdict` are interpolating rather than
    guessing.
    """
    return not odd(train, row) and not novel(train, row)


def warn(train, row):
    """The findings in one sentence, or an empty string when there are none.

    'Check this sheet: volatile acidity does not fit the rest of this sheet.'
    """
    if not train or row is None:
        return ""

    report = _auditor_for(train).audit(list(row))
    reasons = report["reasons"]
    if not reasons:
        return ""

    sentence = step7._join(reasons)
    sentence = sentence[0].upper() + sentence[1:]
    if report["odd"]:
        return "Check this sheet: " + sentence[0].lower() + sentence[1:] + "."
    return (sentence + " -- treat any score we estimate for it as a guess "
            "rather than a prediction.")
