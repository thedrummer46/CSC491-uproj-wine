"""Step 9 of the winemaker's assistant.

Two requests about trusting the paperwork rather than the wine:

* ``odd(train, row)``   -> True if this lab sheet looks wrong: a typo, a
  broken sensor, a reading that does not fit the others.
* ``novel(train, row)`` -> True if this batch is unlike anything in the
  cellar log, so a prediction for it should not be trusted.

The two are different questions and they are answered differently.

A sheet "looks wrong"
---------------------

Three complaints are heard, and any one of them is enough:

* **Impossible or missing.** A lab-reading cell that cannot be read as a
  number at all, or that is negative (or zero) in a column the cellar
  has never seen go negative (or reach zero) -- the signature of a
  sensor that has died or a cell nobody filled in.
* **A reading out on its own.** Every column is measured in its own
  robust deviations (median and MAD, so a handful of unusual past
  batches cannot stretch the ruler), and the deviation is then compared
  with the *largest* deviations that column really shows in the log. A
  misplaced decimal point -- pH 33 instead of 3.3 -- lands far outside
  anything the column has ever done.
* **A reading that does not fit the rest.** Two readings can each be
  perfectly ordinary and still be impossible together (density and
  alcohol, free and total SO2). That is caught jointly: a Mahalanobis
  distance, which knows how the readings normally move together, and an
  isolation forest, which needs no shape at all.

How much of each complaint counts as "wrong" is not a number chosen
here: each detector is scored on the cellar log itself, rescaled so that
1.0 sits at its own 99th percentile, and the alarm level is then set
just above where the log's own worst sheets fall. So the assistant
flags what is extreme *for this cellar*, and a clean sheet from the same
cellar is almost never flagged.

A batch is "unlike anything we've made"
---------------------------------------

Novelty is distance, not extremeness. The lab sheet is placed among the
past sheets on the common robust scale and its distance to the nearest
few past batches is measured; a batch sitting further from its
neighbours than the log's own loneliest batches is novel. A reading that
is simply beyond anything the cellar has ever recorded counts too --
that is new chemistry whatever the distances say.

Column naming convention, the table helpers, the choice of the panel's
score column and the definition of the lab sheet all come from
:mod:`step1` / :mod:`step2` and are reused rather than rewritten. As in
every earlier step the joint checks and the distances use the plain lab
readings only: a goal column (``Quality+``, ``Alcohol-``) may legitimately
be blank on a sheet that has not been tasted yet, so it is never
required and never fed into the geometry -- though a goal value that *is*
written down is still checked for a typo of its own.

Note that the regressor of step 2 is deliberately *not* fitted here: this
step needs only the header layout, so asking these questions costs no
training time.
"""

from __future__ import annotations

import math

import numpy as np
from sklearn.ensemble import IsolationForest
from sklearn.neighbors import NearestNeighbors

import step1
import step2

RANDOM_STATE = step2.RANDOM_STATE

# Below this many past batches there is nothing to calibrate against and
# only the plain sanity checks are used.
MIN_CAL_ROWS = 20

# Per-column deviation that counts as "1.0" for that column: its own
# 99th percentile, but never less than ``UNI_FLOOR`` deviations, so a
# well-behaved column cannot become hypersensitive.
UNI_Q = 0.99
UNI_FLOOR = 4.0

# Each detector is rescaled so 1.0 is its own 99th percentile on the log.
DET_Q = 0.99

# Alarm level: just above the worst the log itself shows.
ODD_Q = 0.99
ODD_MARGIN = 1.10

# No calibration possible: a plain deviation cut, and a deviation no
# reading can ever reach honestly.
HARD_Z = 8.0
ABSURD_Z = 25.0

# Readings are held inside this many deviations before the forest sees
# them, so one garbled cell cannot swamp the joint view.
CLIP_Z = 8.0

N_TREES = 200

# Neighbours consulted when asking "have we made anything like this?".
NOVEL_K = 5
NOVEL_Q = 0.995
NOVEL_MARGIN = 1.25
NOVEL_SPACING = 1.5          # ... and never tighter than this much of the
                             # typical spacing between past batches
NOVEL_FALLBACK = 1.5         # used when the log is too small to calibrate

# Beyond the log's own range by this many inter-quartile ranges is new
# chemistry, whatever the distances say.
RANGE_PAD = 1.0

TINY = 1e-12


# ---------------------------------------------------------------- helpers

def _band(scores):
    """Median of a detector's scores and the step from there to ``DET_Q``.

    Scores are turned into ``(score - median) / step``, so every detector
    reads 0.0 at a typical past batch and 1.0 at its own 99th percentile
    and the three can be compared on one scale.
    """
    scores = np.asarray(scores, dtype=float)
    scores = scores[np.isfinite(scores)]
    if scores.size == 0:
        return 0.0, 1.0
    middle = float(np.median(scores))
    step = float(np.quantile(scores, DET_Q)) - middle
    if not math.isfinite(step) or step <= TINY:
        spread = float(np.std(scores))
        step = spread if math.isfinite(spread) and spread > TINY else 1.0
    return middle, step


def _robust_sigma(column):
    """Spread of one reading, median-based, or None if it never moves."""
    column = column[np.isfinite(column)]
    if column.size < 2:
        return None
    middle = float(np.median(column))
    sigma = 1.4826 * float(np.median(np.abs(column - middle)))
    if not math.isfinite(sigma) or sigma <= TINY:
        sigma = float(np.std(column))
    if not math.isfinite(sigma) or sigma <= TINY:
        return None
    return sigma


# -------------------------------------------------------------- the watch

class _Watch:
    """Everything the cellar log says about what a normal sheet looks like."""

    def __init__(self, rows):
        self.header, data = step1._split_rows(rows)
        self.n_cols = len(self.header)

        target = step2._target_index(self.header) if self.header else None
        if target is not None:
            self.features = step2._feature_indices(self.header, target)
        else:
            _, _, readings = step1._classify(self.header)
            self.features = list(readings) or list(range(self.n_cols))
        self.width = len(self.features)
        self.is_reading = np.zeros(self.n_cols, dtype=bool)
        for i in self.features:
            if 0 <= i < self.n_cols:
                self.is_reading[i] = True

        self.ready = False
        self.have_rows = False
        self.bands = {}
        self.odd_cut = math.inf
        self.novel_cut = math.inf
        self.forest = None
        self.precision = None
        self.neighbours = None
        self._memo = {}

        # ---- per-column picture of a normal sheet -----------------------
        self.ok = np.zeros(self.n_cols, dtype=bool)
        self.med = np.zeros(self.n_cols, dtype=float)
        self.sigma = np.ones(self.n_cols, dtype=float)
        self.znorm = np.full(self.n_cols, math.inf, dtype=float)
        self.lo = np.zeros(self.n_cols, dtype=float)
        self.hi = np.zeros(self.n_cols, dtype=float)
        self.iqr = np.ones(self.n_cols, dtype=float)
        self.nonneg = np.zeros(self.n_cols, dtype=bool)
        self.positive = np.zeros(self.n_cols, dtype=bool)

        if not self.header or not data:
            return

        n = len(data)
        A = np.full((n, self.n_cols), np.nan, dtype=float)
        for r, row in enumerate(data):
            for c in range(min(self.n_cols, len(row))):
                value = step1._number(row[c])
                if value is not None:
                    A[r, c] = value

        for c in range(self.n_cols):
            column = A[:, c]
            usable = column[np.isfinite(column)]
            if usable.size == 0:
                continue
            sigma = _robust_sigma(column)
            middle = float(np.median(usable))
            self.med[c] = middle if math.isfinite(middle) else 0.0
            self.lo[c] = float(np.min(usable))
            self.hi[c] = float(np.max(usable))
            spread = float(np.quantile(usable, 0.75) - np.quantile(usable, 0.25))
            if sigma is None:
                # A reading that never varies explains nothing and cannot
                # be judged: leave it out of the checks entirely.
                continue
            self.sigma[c] = sigma
            self.iqr[c] = spread if math.isfinite(spread) and spread > TINY else sigma
            self.nonneg[c] = self.lo[c] >= 0.0
            self.positive[c] = self.lo[c] > 0.0
            self.ok[c] = True

        self.have_rows = n > 0

        # ---- deviations the log itself shows, column by column ----------
        Zall = np.zeros_like(A)
        for c in range(self.n_cols):
            if self.ok[c]:
                Zall[:, c] = np.abs(A[:, c] - self.med[c]) / self.sigma[c]
            else:
                Zall[:, c] = np.nan
        for c in range(self.n_cols):
            if not self.ok[c]:
                continue
            column = Zall[:, c]
            column = column[np.isfinite(column)]
            if column.size == 0:
                continue
            self.znorm[c] = max(float(np.quantile(column, UNI_Q)), UNI_FLOOR)

        norm = np.where(np.isfinite(self.znorm), self.znorm, np.inf)
        with np.errstate(invalid="ignore", divide="ignore"):
            scaled = Zall / norm[None, :]
        uni_train = np.nanmax(np.where(np.isfinite(scaled), scaled, np.nan), axis=1)
        uni_train = np.where(np.isfinite(uni_train), uni_train, 0.0)

        if self.width == 0 or n < MIN_CAL_ROWS:
            return

        # ---- the sheets on one common scale ----------------------------
        fmed = self.med[self.features]
        fsigma = self.sigma[self.features]
        F = np.array(A[:, self.features], dtype=float)
        blank = ~np.isfinite(F)
        if blank.any():
            F[blank] = np.take(fmed, np.nonzero(blank)[1])
        self.fmed, self.fsigma = fmed, fsigma
        Z = (F - fmed[None, :]) / fsigma[None, :]
        Z = np.nan_to_num(Z, nan=0.0, posinf=0.0, neginf=0.0)
        Zc = np.clip(Z, -CLIP_Z, CLIP_Z)

        ratios = [self._add_band("uni", uni_train)]

        # ---- do the readings fit each other? ---------------------------
        try:
            cov = np.atleast_2d(np.cov(Zc, rowvar=False))
            cov = cov + 1e-6 * np.eye(cov.shape[0])
            precision = np.linalg.pinv(cov)
            d2 = np.einsum("ij,jk,ik->i", Z, precision, Z)
            if np.all(np.isfinite(d2)):
                self.precision = precision
                ratios.append(self._add_band("mahal", d2))
        except Exception:
            self.precision = None

        try:
            forest = IsolationForest(
                n_estimators=N_TREES,
                max_samples=min(256, len(Zc)),
                random_state=RANDOM_STATE,
                n_jobs=-1,
            )
            forest.fit(Zc)
            scores = -np.asarray(forest.score_samples(Zc), dtype=float).ravel()
            if np.all(np.isfinite(scores)):
                self.forest = forest
                ratios.append(self._add_band("forest", scores))
        except Exception:
            self.forest = None

        combined = np.max(np.vstack(ratios), axis=0)
        cut = float(np.quantile(combined, ODD_Q)) * ODD_MARGIN
        self.odd_cut = max(cut, 1.0) if math.isfinite(cut) else 1.0
        self.ready = True

        # ---- have we made anything like this before? -------------------
        try:
            k = min(NOVEL_K + 1, len(Z))
            finder = NearestNeighbors(n_neighbors=k).fit(Z)
            dist, _ = finder.kneighbors(Z)
            own = dist[:, 1:] if dist.shape[1] > 1 else dist
            lonely = own.mean(axis=1) / math.sqrt(max(1, self.width))
            lonely = lonely[np.isfinite(lonely)]
            if lonely.size:
                self.neighbours = finder
                self.novel_cut = max(
                    float(np.quantile(lonely, NOVEL_Q)) * NOVEL_MARGIN,
                    float(np.median(lonely)) * NOVEL_SPACING,
                    TINY,
                )
        except Exception:
            self.neighbours = None

    def _add_band(self, name, scores):
        middle, step = _band(scores)
        self.bands[name] = (middle, step)
        return (np.asarray(scores, dtype=float) - middle) / step

    # ------------------------------------------------------- one sheet

    def _standard(self, row):
        """One lab sheet on the common scale; a blank cell reads typical."""
        raw = step2._vector(row, self.features)[0]
        z = np.where(
            np.isfinite(raw), (raw - self.fmed) / self.fsigma, 0.0
        )
        return np.nan_to_num(z, nan=0.0, posinf=0.0, neginf=0.0)

    def _assess(self, row):
        """``(odd, novel)`` for one sheet, remembered in case it comes back."""
        if row is None:
            return True, True
        if not self.header or not self.have_rows:
            return False, True

        key = tuple(
            step1._number(row[c]) if c < len(row) else None
            for c in range(self.n_cols)
        )
        if key in self._memo:
            return self._memo[key]

        hard = False
        uni = 0.0
        worst_z = 0.0
        unprecedented = False

        for c in range(self.n_cols):
            value = key[c]
            if value is None:
                # A reading nobody could write down is a broken sensor; a
                # goal left blank is just a batch nobody has tasted yet.
                if self.is_reading[c]:
                    hard = True
                continue
            if not self.ok[c]:
                continue
            if self.is_reading[c]:
                if self.nonneg[c] and value < 0.0:
                    hard = True
                if self.positive[c] and value <= 0.0:
                    hard = True
            z = abs(value - self.med[c]) / self.sigma[c]
            if z > worst_z:
                worst_z = z
            if z > ABSURD_Z:
                hard = True
            ratio = z / self.znorm[c]
            if ratio > uni:
                uni = ratio
            if self.is_reading[c]:
                pad = RANGE_PAD * self.iqr[c]
                if value > self.hi[c] + pad or value < self.lo[c] - pad:
                    unprecedented = True

        if not self.ready:
            answer = (bool(hard or worst_z > HARD_Z), bool(unprecedented))
            self._memo[key] = answer
            return answer

        z = self._standard(row)
        scores = {"uni": uni}
        if self.precision is not None:
            d2 = float(z @ self.precision @ z)
            if math.isfinite(d2):
                scores["mahal"] = d2
        if self.forest is not None:
            try:
                clipped = np.clip(z, -CLIP_Z, CLIP_Z).reshape(1, -1)
                value = -float(self.forest.score_samples(clipped)[0])
                if math.isfinite(value):
                    scores["forest"] = value
            except Exception:
                pass

        combined = -math.inf
        for name, value in scores.items():
            middle, step = self.bands.get(name, (0.0, 1.0))
            ratio = (value - middle) / step
            if math.isfinite(ratio) and ratio > combined:
                combined = ratio

        is_odd = bool(hard or (math.isfinite(combined) and combined > self.odd_cut))

        is_novel = bool(unprecedented)
        if not is_novel and self.neighbours is not None:
            try:
                dist, _ = self.neighbours.kneighbors(
                    z.reshape(1, -1), n_neighbors=min(NOVEL_K, self.neighbours.n_samples_fit_)
                )
                lonely = float(np.mean(dist[0])) / math.sqrt(max(1, self.width))
                if math.isfinite(lonely) and lonely > self.novel_cut:
                    is_novel = True
            except Exception:
                pass

        answer = (is_odd, is_novel)
        self._memo[key] = answer
        return answer


# ---------------------------------------------------------------- cache

# ``odd`` and ``novel`` each arrive 320 times with the same train rows, so
# the fitted watch is kept between calls (identity first, then step 2's
# content fingerprint).
_cached_rows = None
_cached_print = None
_cached_watch = None


def _watch_for(rows):
    global _cached_rows, _cached_print, _cached_watch

    if _cached_watch is not None and rows is _cached_rows:
        return _cached_watch

    stamp = step2._fingerprint(rows)
    if _cached_watch is not None and stamp == _cached_print:
        _cached_rows = rows
        return _cached_watch

    _cached_watch = _Watch(rows)
    _cached_rows = rows
    _cached_print = stamp
    return _cached_watch


# ------------------------------------------------------------------- API

def odd(train, row):
    """True if this lab sheet looks wrong rather than merely unusual.

    Three things count as wrong: a lab-reading cell that cannot be read
    or that is impossible for its column (negative, or zero where the
    cellar has never recorded a zero); a reading further from its usual
    value than that column has ever strayed in the log -- the shape a
    typo or a drifting sensor takes; and a sheet whose readings do not
    fit each other, judged jointly so that two individually ordinary
    numbers can still be caught as an impossible pair.

    Every alarm level is calibrated on the cellar log itself, so what is
    flagged is extreme *for this cellar*. A goal column left blank is
    never held against a sheet -- an untasted batch is not a broken one --
    but a goal value that is written down is checked like any other
    number.
    """
    if not train:
        return False
    try:
        return bool(_watch_for(train)._assess(row)[0])
    except Exception:
        return False


def novel(train, row):
    """True if this batch is unlike any batch in ``train``.

    The sheet is placed among the past sheets on a common robust scale
    and its distance to the nearest few of them is compared with how far
    apart the log's own batches sit. A batch lonelier than the loneliest
    past batches is novel, and so is one carrying a reading beyond
    anything the cellar has ever recorded. When this comes back True the
    assistant is working outside its experience and its predicted panel
    score should not be relied on.
    """
    if not train:
        return True
    try:
        return bool(_watch_for(train)._assess(row)[1])
    except Exception:
        return False
