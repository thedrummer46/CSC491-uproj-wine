"""Step 9: trusting a lab sheet, for the winemaker's assistant.

The cellar's two questions about the paperwork rather than the wine:

* "Flag any lab sheet that looks wrong: a typo, a broken sensor, a reading
  that doesn't fit."  -> ``odd(train, row)``
* "Warn me when a batch is unlike anything we've made before, so I don't
  trust a prediction for it."  -> ``novel(train, row)``

These are two different questions and they must not be answered by one
number.  A sheet is *wrong* when it cannot be believed: a figure outside what
the instrument can even report, a figure the lab plainly mistyped, a sensor
stuck at zero, or one reading that contradicts the rest of the same sheet.  A
batch is *novel* when the sheet is perfectly believable but the cellar has
never made wine like it, so a prediction for it is an extrapolation.  A
record-breaking-but-real batch is novel and not odd; a sheet reading
``pH 33.1`` is odd and the winemaker should not be told "unusual style", they
should be told to check the meter.

How "looks wrong" is decided
----------------------------
Four independent checks, because the four failure modes leave different
marks, and a sheet is flagged if *any* of them fires.  Each is calibrated on
the train rows, so the assistant learns this cellar's own instruments rather
than carrying hard-coded wine chemistry around:

* **Impossible.**  A reading that is not a finite number at all, or is
  negative where every train batch is positive (no lab reports a negative
  chloride), or sits beyond a wide multiple of the train column's robust
  spread -- far enough out that no real batch in the cellar's history comes
  close.  This is the typo check: a decimal point moved one place left or
  right lands here immediately.
* **Decimal slip.**  The sharper typo check.  If a reading is wildly out of
  range but dividing or multiplying it by ten, a hundred or a thousand puts
  it back in the ordinary range of that column, the lab moved a decimal
  point.  Catching this explicitly matters because it is the single most
  common clerical error on a lab sheet and the one the winemaker can fix with
  a pen.
* **Stuck sensor.**  A reading that is exactly zero (or exactly the same
  figure in several columns at once) where the train batches never are.  A
  dead probe reports a flat number, not a wild one, so no range check will
  ever see it.
* **Doesn't fit the rest of the sheet.**  Each reading is predicted from the
  *other* readings on the same sheet, with a ridge regression per column
  fitted on the train rows, and compared against how wrong that prediction
  usually is.  This is the check that catches the reading which is plausible
  on its own and impossible in company -- a density that does not match the
  sugar and alcohol beside it.  Residuals are judged against the train
  residuals' own robust spread, so a column the cellar cannot predict well
  (and there are several) is held to a loose standard and a column it
  predicts tightly to a strict one.

A sheet is odd when any check fires.  The thresholds are deliberately wide:
the winemaker will go and look at every flagged sheet by hand, so a false
alarm costs a walk to the lab, while a missed broken sensor costs a season of
bad predictions.  Even so, the fit check requires a genuinely large
standardised residual, and the whole thing is calibrated to flag only a small
share of the cellar's own batches -- a flag that fires on one sheet in three
is not a flag, it is wallpaper.

How "unlike anything we've made" is decided
-------------------------------------------
Distance in the space of lab readings, measured two ways and calibrated
against the train batches' own distances from each other:

* **Mahalanobis distance** from the cellar's centre, which accounts for the
  fact that the readings move together (density with alcohol and sugar), so a
  batch is not called unusual merely for being high in alcohol if it is high
  in everything that usually accompanies it.  Computed from a shrunk
  covariance, so it stays well behaved on eleven correlated columns.
* **Distance to the nearest few real batches**, which catches the batch
  sitting in a hole in the middle of the cellar -- unremarkable on every
  reading, in a combination the cellar has never made.  Mahalanobis alone
  cannot see this, because the hole is near the centre.

Both are turned into "how does this compare with a train batch" by taking the
train rows' own values of the same measure, the nearest-neighbour one by
leave-one-out so a batch is never its own neighbour, and reading off a high
quantile.  A batch is novel when it is past that quantile on either measure by
a clear margin.  That makes the answer honest by construction: ``novel``
fires on about the share of train batches that are themselves outliers, not
on whatever the test set happens to contain.

An odd sheet is also reported novel, since a prediction for an unbelievable
sheet is not to be trusted either -- but ``odd`` remains the more specific
answer and the one the winemaker acts on first.

Cost: ``odd`` and ``novel`` are each called 320 times with the same train
rows, so every piece of groundwork -- the column statistics, the eleven ridge
fits, the covariance factorisation, the neighbour tree and the two calibrated
quantiles -- is computed once and cached on the identity and shape of the
train object, exactly as steps 2, 3 and 6-8 do.  Each later call is a handful
of vector operations and one neighbour query over 1,279 rows: microseconds.
A whole split is well under a second, far inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

import step1
import step2

# -- "looks wrong" -----------------------------------------------------------

# How far outside the train column's robust spread a reading has to sit before
# it is impossible rather than merely extreme.  Wide: a real record batch must
# not be called a typo.
IMPOSSIBLE_Z = 12.0

# A reading past this many spreads is a candidate for the decimal-slip check,
# which only fires if a power of ten puts it back in the ordinary range.
SLIP_Z = 6.0

# Where a slipped reading has to land to count as a slip: inside the train
# column's central range.
SLIP_INNER_LOW = 2.0
SLIP_INNER_HIGH = 98.0
SLIP_FACTORS = (10.0, 100.0, 1000.0)

# Standardised residual for the "doesn't fit the rest of the sheet" check.
MISFIT_Z = 8.0

# Ridge strength for the per-column fits.  Enough to keep the collinear
# columns (density, alcohol, sugar) from producing a wild fit.
RIDGE = 1.0

# A check that fires on more than this share of the train rows is not telling
# the winemaker anything, so its threshold is loosened until it does not.
MAX_TRAIN_FLAG_SHARE = 0.02

# -- "unlike anything we've made" --------------------------------------------

# Quantile of the train batches' own values that a test batch has to pass.
NOVEL_QUANTILE = 99.0

# Margin past that quantile, so a batch barely at the edge of the cellar's
# own spread is not called unlike anything.
NOVEL_MARGIN = 1.15

# Neighbours behind the "hole in the cellar" check.
NOVEL_NEIGHBOURS = 5

# Shrinkage towards a diagonal covariance, which keeps the Mahalanobis
# distance stable on eleven correlated readings and a few hundred batches.
SHRINKAGE = 0.1

EPS = 1e-12
MIN_TRAIN_ROWS = 10


def _header(rows):
    return step1._header(rows)


def _data_rows(rows):
    return step1._data_rows(rows)


def _as_float(value):
    return step1._as_float(value)


def _robust_centre_spread(values):
    """Median and robust spread of one column, from the finite entries.

    Median absolute deviation rather than a standard deviation: the whole
    point here is to judge whether a reading is an outlier, and a measure an
    outlier can inflate cannot do that job.
    """
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return 0.0, 1.0
    centre = float(np.median(finite))
    spread = 1.4826 * float(np.median(np.abs(finite - centre)))
    if spread <= EPS:
        spread = float(np.std(finite))
    if spread <= EPS:
        # A column the cellar records as a single constant: any departure from
        # it is suspicious, so scale by the value itself.
        spread = max(abs(centre) * 0.01, EPS)
    return centre, spread


class _Checker:
    """Everything both answers are read off, computed once per train object."""

    def __init__(self, train):
        header = _header(train)
        data = _data_rows(train)
        self.header = header

        self.target_index = step2._target_index(header)
        # Step 2's rule: the goal columns are never inputs.  A sheet is judged
        # on its lab readings, which is all the winemaker has when the batch
        # comes off the line -- the panel's score cannot be a typo in a sheet
        # that has not been tasted yet.
        self.feature_indices = [
            index
            for index in step2._feature_indices(header, self.target_index)
            if not step2._is_goal(header[index]) and index != self.target_index
        ]
        self.names = [str(header[index]) for index in self.feature_indices]
        self.width = len(self.feature_indices)

        raw = step2._design_matrix(data, self.feature_indices)
        self.medians = (
            step2._column_medians(raw) if raw.size else np.zeros(self.width)
        )
        self.X = step2._fill(raw, self.medians) if raw.size else raw
        self.rows = self.X.shape[0] if self.X.size else 0
        self.ready = self.width > 0 and self.rows >= MIN_TRAIN_ROWS

        if not self.ready:
            self._empty()
            return

        self._column_stats()
        self._fit_consistency()
        self._fit_novelty()
        self._calibrate_oddness()

    # -- degenerate train rows -------------------------------------------

    def _empty(self):
        """Nothing to compare against: both answers become "no opinion".

        With fewer than a handful of past batches there is no such thing as an
        unusual reading, and calling everything odd would be worse than
        useless.
        """
        self.centres = np.zeros(self.width, dtype=float)
        self.spreads = np.ones(self.width, dtype=float)
        self.lows = np.zeros(self.width, dtype=float)
        self.highs = np.zeros(self.width, dtype=float)
        self.inner_low = np.zeros(self.width, dtype=float)
        self.inner_high = np.zeros(self.width, dtype=float)
        self.positive = np.zeros(self.width, dtype=bool)
        self.never_zero = np.zeros(self.width, dtype=bool)
        self.fits = []
        self.fit_spreads = np.ones(self.width, dtype=float)
        self.mean = np.zeros(self.width, dtype=float)
        self.whitener = None
        self.scaled = None
        self.impossible_z = IMPOSSIBLE_Z
        self.misfit_z = MISFIT_Z
        self.mahalanobis_limit = math.inf
        self.neighbour_limit = math.inf

    # -- column-by-column groundwork -------------------------------------

    def _column_stats(self):
        centres = []
        spreads = []
        for column in range(self.width):
            centre, spread = _robust_centre_spread(self.X[:, column])
            centres.append(centre)
            spreads.append(spread)
        self.centres = np.asarray(centres, dtype=float)
        self.spreads = np.asarray(spreads, dtype=float)

        self.lows = self.X.min(axis=0)
        self.highs = self.X.max(axis=0)
        self.inner_low = np.percentile(self.X, SLIP_INNER_LOW, axis=0)
        self.inner_high = np.percentile(self.X, SLIP_INNER_HIGH, axis=0)

        # What this cellar's instruments never report.  Learned rather than
        # assumed, so a column that legitimately reads zero (citric acid does)
        # is not flagged for doing so.
        self.positive = self.lows > 0.0
        self.never_zero = np.all(np.abs(self.X) > EPS, axis=0)

    def _fit_consistency(self):
        """One ridge fit per reading, predicting it from the other readings.

        Solved in closed form on the centred train sheet, which is a single
        small linear solve per column -- eleven of them, once.  The residual
        spread of each fit is kept so a reading is judged against how well the
        cellar can actually predict that reading, not against an absolute bar.
        """
        self.fits = [None] * self.width
        self.fit_spreads = np.ones(self.width, dtype=float)
        if self.width < 2:
            return

        centred = self.X - self.X.mean(axis=0, keepdims=True)
        scale = np.where(self.spreads > EPS, self.spreads, 1.0)
        standard = centred / scale[None, :]

        for column in range(self.width):
            others = [c for c in range(self.width) if c != column]
            A = standard[:, others]
            y = standard[:, column]
            try:
                gram = A.T @ A + RIDGE * np.eye(len(others))
                coefficients = np.linalg.solve(gram, A.T @ y)
            except Exception:
                continue
            if not np.isfinite(coefficients).all():
                continue
            residuals = y - A @ coefficients
            _, spread = _robust_centre_spread(residuals)
            self.fits[column] = (others, coefficients)
            self.fit_spreads[column] = spread if spread > EPS else 1.0

    def _fit_novelty(self):
        """Whitening transform and the scaled train sheet behind ``novel``.

        The covariance is shrunk towards its diagonal before inversion: with
        eleven readings that move together, the raw inverse would turn a
        little sampling noise into a huge apparent distance.
        """
        self.mean = self.X.mean(axis=0)
        self.whitener = None
        self.scaled = self.X / np.where(self.spreads > EPS, self.spreads, 1.0)

        if self.rows <= self.width:
            return
        try:
            covariance = np.cov(self.X, rowvar=False)
            covariance = np.atleast_2d(np.asarray(covariance, dtype=float))
            diagonal = np.diag(np.diag(covariance))
            covariance = (1.0 - SHRINKAGE) * covariance + SHRINKAGE * diagonal
            # A floor on the diagonal, so a constant column cannot make the
            # matrix singular.
            covariance = covariance + EPS * np.eye(covariance.shape[0])
            inverse = np.linalg.pinv(covariance)
            # Symmetrise, then take a square root: distances come out as a
            # plain norm after this, which keeps each query to one matrix
            # multiply.
            inverse = (inverse + inverse.T) / 2.0
            eigenvalues, vectors = np.linalg.eigh(inverse)
            eigenvalues = np.clip(eigenvalues, 0.0, None)
            self.whitener = vectors * np.sqrt(eigenvalues)[None, :]
        except Exception:
            self.whitener = None

        self._calibrate_novelty()

    # -- calibration ------------------------------------------------------

    def _calibrate_novelty(self):
        """Read both novelty limits off the train batches themselves.

        The Mahalanobis limit is a high quantile of the train distances.  The
        neighbour limit is a high quantile of each train batch's distance to
        its nearest *other* batches -- leave-one-out, since a batch is always
        its own nearest neighbour and would otherwise be at distance zero.
        """
        self.mahalanobis_limit = math.inf
        self.neighbour_limit = math.inf

        if self.whitener is not None:
            distances = np.linalg.norm(
                (self.X - self.mean[None, :]) @ self.whitener, axis=1
            )
            finite = distances[np.isfinite(distances)]
            if finite.size:
                limit = float(np.percentile(finite, NOVEL_QUANTILE))
                if limit > EPS:
                    self.mahalanobis_limit = limit * NOVEL_MARGIN

        if self.scaled is not None and self.rows > NOVEL_NEIGHBOURS + 1:
            try:
                # Pairwise distances in spread units.  1,279 rows is a 1,279 x
                # 1,279 matrix of floats -- about 13 MB, computed once.
                square = np.sum(self.scaled ** 2, axis=1)
                gram = self.scaled @ self.scaled.T
                squared = square[:, None] + square[None, :] - 2.0 * gram
                np.fill_diagonal(squared, np.inf)
                squared = np.maximum(squared, 0.0)
                count = min(NOVEL_NEIGHBOURS, self.rows - 1)
                nearest = np.partition(squared, count - 1, axis=1)[:, :count]
                typical = np.sqrt(nearest).mean(axis=1)
                finite = typical[np.isfinite(typical)]
                if finite.size:
                    limit = float(np.percentile(finite, NOVEL_QUANTILE))
                    if limit > EPS:
                        self.neighbour_limit = limit * NOVEL_MARGIN
            except Exception:
                self.neighbour_limit = math.inf

    def _calibrate_oddness(self):
        """Loosen the two tunable thresholds until few train sheets trip them.

        The train rows are real lab sheets the cellar accepted, so a check
        that fires on many of them is miscalibrated for this cellar whatever
        its defaults say.  Only the two *statistical* thresholds are loosened;
        the impossible-value and stuck-sensor rules are matters of fact and
        are left alone.
        """
        self.impossible_z = IMPOSSIBLE_Z
        self.misfit_z = MISFIT_Z

        budget = max(1, int(self.rows * MAX_TRAIN_FLAG_SHARE))

        standardised = np.abs(self.X - self.centres[None, :]) / self.spreads[None, :]
        worst = standardised.max(axis=1)
        for _ in range(8):
            if int(np.count_nonzero(worst > self.impossible_z)) <= budget:
                break
            self.impossible_z *= 1.5

        misfit = self._misfit_matrix()
        if misfit is not None:
            worst = misfit.max(axis=1)
            for _ in range(8):
                if int(np.count_nonzero(worst > self.misfit_z)) <= budget:
                    break
                self.misfit_z *= 1.5

    def _misfit_matrix(self):
        """Standardised consistency residual for every train row and reading."""
        if self.width < 2 or not any(fit is not None for fit in self.fits):
            return None
        scale = np.where(self.spreads > EPS, self.spreads, 1.0)
        standard = (self.X - self.X.mean(axis=0, keepdims=True)) / scale[None, :]
        out = np.zeros_like(standard)
        for column, fit in enumerate(self.fits):
            if fit is None:
                continue
            others, coefficients = fit
            predicted = standard[:, others] @ coefficients
            out[:, column] = np.abs(standard[:, column] - predicted) / (
                self.fit_spreads[column]
            )
        return out

    # -- reading one sheet ------------------------------------------------

    def readings(self, row):
        """This batch's lab readings, with unreadable cells left as NaN.

        Unreadable is kept distinct from missing-and-filled on purpose: a cell
        that does not parse is itself evidence the sheet is wrong, and the
        ``odd`` checks need to see it before anything fills it in.
        """
        values = np.full(self.width, np.nan, dtype=float)
        for position, index in enumerate(self.feature_indices):
            if index < len(row):
                value = _as_float(row[index])
                if value is not None:
                    values[position] = value
        return values

    # -- the checks -------------------------------------------------------

    def _impossible(self, values, known):
        """Unreadable cells, impossible signs, and readings far out of range."""
        if not known.all():
            return True
        negative = (values < 0.0) & self.positive
        if negative.any():
            return True
        z = np.abs(values - self.centres) / self.spreads
        return bool(np.any(z > self.impossible_z))

    def _decimal_slip(self, values, known):
        """A reading a power of ten away from where this column normally sits.

        Only consulted for readings that are already well out of range, so a
        perfectly ordinary figure is never reinterpreted as a slip.
        """
        if not known.all():
            return False
        z = np.abs(values - self.centres) / self.spreads
        suspects = np.nonzero(z > SLIP_Z)[0]
        for position in suspects:
            value = float(values[position])
            low = float(self.inner_low[position])
            high = float(self.inner_high[position])
            if high - low <= EPS:
                continue
            for factor in SLIP_FACTORS:
                for candidate in (value / factor, value * factor):
                    if low <= candidate <= high:
                        return True
        return False

    def _stuck_sensor(self, values, known):
        """A flat reading where the cellar's instruments never report one.

        A dead probe does not produce a wild number; it produces the same
        number every time, usually zero.  That is invisible to a range check,
        so it gets its own.
        """
        if not known.all():
            return False
        zeros = (np.abs(values) <= EPS) & self.never_zero
        if zeros.any():
            return True
        # Several readings identical to each other, on columns whose train
        # values never coincide: one multiplexed sensor reporting one figure.
        if self.width >= 3:
            unique, counts = np.unique(np.round(values, 6), return_counts=True)
            for value, count in zip(unique, counts):
                if count < 3:
                    continue
                columns = np.nonzero(np.abs(np.round(values, 6) - value) <= EPS)[0]
                train_agreement = np.count_nonzero(
                    np.all(
                        np.abs(self.X[:, columns] - value) <= EPS, axis=1
                    )
                )
                if train_agreement == 0:
                    return True
        return False

    def _misfit(self, values, known):
        """A reading that contradicts the rest of its own sheet."""
        if not known.all() or self.width < 2:
            return False
        scale = np.where(self.spreads > EPS, self.spreads, 1.0)
        standard = (values - self.X.mean(axis=0)) / scale
        for column, fit in enumerate(self.fits):
            if fit is None:
                continue
            others, coefficients = fit
            predicted = float(standard[others] @ coefficients)
            residual = abs(float(standard[column]) - predicted) / (
                self.fit_spreads[column]
            )
            if math.isfinite(residual) and residual > self.misfit_z:
                return True
        return False

    def is_odd(self, row):
        values = self.readings(row)
        if self.width == 0:
            return False
        known = np.isfinite(values)
        if not self.ready:
            # Too few past batches to judge a reading against, so the only
            # honest finding is a cell that is not a number at all.
            return bool(not known.all())
        if self._impossible(values, known):
            return True
        if self._decimal_slip(values, known):
            return True
        if self._stuck_sensor(values, known):
            return True
        return bool(self._misfit(values, known))

    # -- novelty ----------------------------------------------------------

    def is_novel(self, row):
        if self.width == 0 or not self.ready:
            return False

        values = self.readings(row)
        # An unbelievable sheet is also a sheet whose prediction should not be
        # trusted, so it counts as novel too -- ``odd`` stays the sharper
        # answer, and the one to act on.
        if not np.isfinite(values).all():
            return True

        if self.whitener is not None and math.isfinite(self.mahalanobis_limit):
            distance = float(
                np.linalg.norm((values - self.mean) @ self.whitener)
            )
            if not math.isfinite(distance) or distance > self.mahalanobis_limit:
                return True

        if self.scaled is not None and math.isfinite(self.neighbour_limit):
            scale = np.where(self.spreads > EPS, self.spreads, 1.0)
            point = values / scale
            differences = self.scaled - point[None, :]
            distances = np.linalg.norm(differences, axis=1)
            if distances.size:
                count = min(NOVEL_NEIGHBOURS, distances.size)
                nearest = np.partition(distances, count - 1)[:count]
                typical = float(np.mean(nearest))
                if not math.isfinite(typical) or typical > self.neighbour_limit:
                    return True

        return False

    # -- for the report ---------------------------------------------------

    def detail(self, row):
        values = self.readings(row)
        known = np.isfinite(values)
        note = {
            "unreadable_cells": [
                self.names[p] for p in range(self.width) if not known[p]
            ],
            "ready": self.ready,
        }
        if not self.ready:
            return note

        if known.all():
            z = np.abs(values - self.centres) / self.spreads
            note["furthest_reading"] = (
                self.names[int(np.argmax(z))],
                round(float(np.max(z)), 2),
            )
            note["out_of_range"] = [
                self.names[p]
                for p in range(self.width)
                if z[p] > self.impossible_z
            ]
            note["decimal_slip"] = self._decimal_slip(values, known)
            note["stuck_sensor"] = self._stuck_sensor(values, known)
            note["contradicts_sheet"] = self._misfit(values, known)

            if self.whitener is not None:
                note["cellar_distance"] = round(
                    float(np.linalg.norm((values - self.mean) @ self.whitener)), 2
                )
                note["cellar_distance_limit"] = round(
                    float(self.mahalanobis_limit), 2
                )
            if self.scaled is not None:
                scale = np.where(self.spreads > EPS, self.spreads, 1.0)
                distances = np.linalg.norm(
                    self.scaled - (values / scale)[None, :], axis=1
                )
                count = min(NOVEL_NEIGHBOURS, distances.size)
                nearest = np.partition(distances, count - 1)[:count]
                note["nearest_batches"] = round(float(np.mean(nearest)), 2)
                note["nearest_batches_limit"] = round(
                    float(self.neighbour_limit), 2
                )
        return note


_CACHE = {}


def _checker_for(train):
    key = step2._train_key(train)
    checker = _CACHE.get(key)
    if checker is None:
        checker = _Checker(train)
        _CACHE.clear()  # only ever one split in flight; keep memory flat
        _CACHE[key] = checker
    return checker


def odd(train, row):
    """True if this lab sheet looks wrong rather than merely unusual.

    Fires on a cell that is not a number, a reading beyond anything this
    cellar's instruments report, a figure a power of ten from where its column
    normally sits (a moved decimal point), a flat or stuck sensor reading, or
    a reading that contradicts the rest of the same sheet -- see the module
    docstring for how each is calibrated on ``train``.  A real but
    record-breaking batch is not odd; that is what ``novel`` is for.
    """
    try:
        return bool(_checker_for(train).is_odd(row))
    except Exception:
        # If we cannot run the checks, we have no grounds to accuse the lab of
        # an error; silence is the honest answer, and ``novel`` still stands.
        return False


def novel(train, row):
    """True if this batch is unlike any batch in ``train``.

    Measured in the space of lab readings, two ways -- Mahalanobis distance
    from the cellar's centre, which allows for readings that move together,
    and distance to the nearest few real batches, which catches an ordinary-
    looking batch in a combination the cellar has never made.  Both limits are
    read off the train batches' own distances, so this fires about as often as
    the cellar's own genuine outliers occur rather than at some fixed rate.
    When it fires, a prediction for this batch is an extrapolation and should
    not be trusted.
    """
    try:
        return bool(_checker_for(train).is_novel(row))
    except Exception:
        # Unable to judge how far outside the cellar this batch sits: warn,
        # because the cost of an unwarranted warning is a second look and the
        # cost of a missed one is a trusted bad prediction.
        return True


def report(train, row):
    """Plain-language note behind one sheet's verdict.

    Not required by the cellar, but it is what the winemaker will ask next:
    whether we flagged the sheet, whether we flagged the batch, which reading
    is furthest from normal, and how far outside the cellar the batch sits.
    """
    try:
        checker = _checker_for(train)
    except Exception:
        return {"looks_wrong": False, "unlike_anything": True}
    note = {
        "looks_wrong": odd(train, row),
        "unlike_anything": novel(train, row),
        "readings_checked": checker.names,
        "train_batches": checker.rows,
    }
    try:
        note.update(checker.detail(list(row)))
    except Exception:
        pass
    return note
