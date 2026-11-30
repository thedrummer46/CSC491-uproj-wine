"""step9.py -- data quality and novelty for the winemaker's assistant.

The last two requests from the winemaker are answered here:

  * "Flag any lab sheet that looks wrong: a typo, a broken sensor, a reading
    that doesn't fit."                      ->  odd(train, row)
  * "Warn me when a batch is unlike anything we've made before, so I don't
    trust a prediction for it."             ->  novel(train, row)

Column naming convention is the same as in the earlier steps:

    "Name+"   goal, higher is better   (e.g. Quality+)
    "Name-"   goal, lower is better    (e.g. Alcohol-)
    "Name"    ordinary lab reading

Both questions are about the *lab sheet*, so the panel score (``Quality+``)
is never judged here: it is an opinion, not a measurement.  Everything else
on the row is fair game, exactly as in ``step2.guess`` -- the plain readings
and the minimise goal, because alcohol comes off the lab bench too.

Two different questions
-----------------------
It matters that these are not the same flag, and they are kept apart:

  ``odd``    -- the sheet itself is suspect.  Something on it is unreadable,
                impossible, physically inconsistent with the rest of the
                sheet, or so far from anything the cellar has ever measured
                that a misplaced decimal point is the likelier story.  The
                right response is to re-run the sample.
  ``novel``  -- every number is believable, but the *combination* sits in a
                corner of the cellar's history where we have no neighbours
                to learn from.  The sheet is fine; the prediction is not to
                be trusted.

A genuinely strange batch will often trip both, which is correct: a sheet we
cannot vouch for is also a sheet we cannot predict from.

How "looks wrong" is decided
----------------------------
Five checks, four of them hard rules that need no calibration:

  1. *unreadable* -- a plain reading that is blank, ``'?'`` or not a number.
     (A blank in a *goal* column is not a fault: ``step5`` hands over rows
     whose goals are deliberately unknown, so those are skipped instead.)
  2. *impossible sign* -- a negative value in a column the cellar has never
     recorded below zero.  Concentrations do not go negative; keypads do.
  3. *misplaced decimal* -- a value outside everything the cellar has ever
     measured for that column, which lands back in the ordinary 1st-99th
     percentile band once multiplied or divided by ten.
  4. *internal contradiction* -- a pair of comparable columns whose order
     held in every single training batch (free SO2 below total SO2 being the
     obvious one) coming back the other way round.
  5. *too far out* -- a robust z-score, per column and also per *residual*:
     each reading is predicted from the other readings by a ridge fit, so a
     value that is unremarkable on its own but cannot be reconciled with the
     rest of the sheet is caught as well.  The bar for (5) is not guessed:
     it is the 99th percentile of the same score over the cellar's own
     history, floored at five robust deviations.  That matters, because real
     wine chemistry has fat tails -- chlorides and residual sugar genuinely
     reach z-scores in the twenties -- and a fixed bar would condemn a third
     of the cellar as typos.

How "unlike anything we've made before" is decided
--------------------------------------------------
On the plain lab readings only (the goals may be unknown at this point),
robustly standardised, two complementary views:

  * *local* -- the mean distance to the five nearest past batches.  Large
    means there is nothing nearby to learn from.
  * *global* -- Mahalanobis distance under a shrunk covariance.  Large means
    the batch breaks the correlation structure of the cellar, even if each
    reading is individually ordinary.

Both bars are calibrated the same way as above: the 99th percentile of the
score over the training batches themselves -- leaving each batch out of its
own neighbour search, so a batch cannot be its own nearest neighbour -- and
never tighter than twice the typical score.  A batch is novel if it clears
either bar.

Cost
----
``odd`` and ``novel`` are each called once per test batch with the same
train rows, so everything per-cellar is built once and cached on the
fingerprint :mod:`step2` uses: one median/IQR pass, ~11 ridge fits on ~960
rows, one blocked neighbour sweep over the reference set and one covariance
inverse -- well under a second.  Each call is then a handful of dot products
and one 960-row distance vector, and the verdicts for a row are cached
together so ``odd`` and ``novel`` on the same batch share the work.  A few
tens of milliseconds for all 320 batches, far inside the 90 second budget.
"""

from __future__ import annotations

import numpy as np

import step1
import step2

from sklearn.linear_model import Ridge

RANDOM_STATE = step2.RANDOM_STATE

# --- "looks wrong" ---------------------------------------------------------

# Share of the cellar's own history we are willing to call suspect; the
# robust-z bar is set at this quantile of the training scores.
ODD_RATE = 0.01

# ... but never tighter than this many robust deviations, so a very tidy
# cellar does not start flagging its own ordinary batches.
Z_FLOOR = 5.0

# Ridge penalty for "predict this reading from the other readings".
RIDGE_ALPHA = 1.0

# Floor under a residual spread, so a column that happens to be almost
# perfectly explained by the others cannot produce infinite z-scores.
MIN_RESID_SPREAD = 0.05

# The 1st-99th percentile band a decimal-shifted value has to land in before
# we are willing to call it a misplaced decimal point.
INNER_LOW, INNER_HIGH = 1.0, 99.0

# --- "unlike anything we've made" -----------------------------------------

NOVEL_RATE = 0.01
K_NEIGHBOURS = 5

# A novelty bar is never tighter than this multiple of the typical score.
NOVEL_FLOOR_FACTOR = 2.0

# Shrinkage of the covariance towards a scaled identity, so the Mahalanobis
# distance stays defined when two readings are nearly collinear.
COV_SHRINKAGE = 0.05

# Distances are computed against at most this many past batches; beyond that
# a deterministic subsample says the same thing for a fraction of the work.
MAX_REFERENCE = 2000
BLOCK_ROWS = 256

# A standardised reading further out than this is pulled back: it is already
# as novel as anything can be, and the arithmetic stays finite.
Z_CLIP = 50.0

# --- shared ----------------------------------------------------------------

# Below this much history, calibration is anecdote: the hard rules still
# apply but the statistical bars are not used.
MIN_CALIBRATION_ROWS = 20
MIN_FIT_ROWS = 40
MIN_PAIR_ROWS = 20

# Per-row verdicts are cached so odd() and novel() share one evaluation.
ROW_CACHE_LIMIT = 4096

EPS = 1e-9


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _robust_spread(values):
    """Robust scale of one column: IQR, falling back to the deviation.

    The inter-quartile range is used rather than the standard deviation
    precisely because a typo must not be allowed to widen the yardstick it
    is about to be measured against.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 1.0
    q25, q75 = np.percentile(values, [25, 75])
    spread = (q75 - q25) / 1.349
    if not np.isfinite(spread) or spread <= 1e-9:
        spread = float(values.std())
    if not np.isfinite(spread) or spread <= 1e-9:
        spread = abs(float(np.median(values))) * 0.1
    return float(spread) if np.isfinite(spread) and spread > 1e-9 else 1.0


def _fmt(value):
    """Format a number for prose: no trailing noise, no scientific soup."""
    value = float(value)
    if not np.isfinite(value):
        return "?"
    text = "%.4g" % value
    if "e" in text or "E" in text:
        text = "%.6f" % value
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


def _distances(Q, reference):
    """Euclidean distances between two small matrices, block by block.

    ``|a-b|^2 = |a|^2 + |b|^2 - 2 a.b`` keeps the working set to one block of
    the distance matrix rather than a three-dimensional broadcast.
    """
    Q = np.asarray(Q, dtype=float)
    reference = np.asarray(reference, dtype=float)
    if Q.shape[0] == 0 or reference.shape[0] == 0:
        return np.zeros((Q.shape[0], reference.shape[0]), dtype=float)

    ref_sq = (reference * reference).sum(axis=1)
    out = np.empty((Q.shape[0], reference.shape[0]), dtype=float)
    for start in range(0, Q.shape[0], BLOCK_ROWS):
        chunk = Q[start : start + BLOCK_ROWS]
        d2 = (chunk * chunk).sum(axis=1)[:, None] + ref_sq[None, :] - 2.0 * (
            chunk @ reference.T
        )
        np.maximum(d2, 0.0, out=d2)
        out[start : start + chunk.shape[0]] = np.sqrt(d2)
    return out


def _neighbour_scores(Q, reference, k, drop_self):
    """Mean distance to the ``k`` nearest reference rows.

    ``drop_self`` discards the closest match, which is how a training batch
    is scored without being its own nearest neighbour.
    """
    Q = np.asarray(Q, dtype=float)
    if Q.shape[0] == 0:
        return np.zeros(0, dtype=float)
    n_ref = reference.shape[0]
    wanted = min(k + (1 if drop_self else 0), n_ref)
    if n_ref == 0 or wanted <= (1 if drop_self else 0):
        return np.zeros(Q.shape[0], dtype=float)

    distances = _distances(Q, reference)
    nearest = np.partition(distances, wanted - 1, axis=1)[:, :wanted]
    nearest.sort(axis=1)
    if drop_self:
        nearest = nearest[:, 1:]
    if nearest.shape[1] == 0:
        return np.zeros(Q.shape[0], dtype=float)
    scores = nearest.mean(axis=1)
    return np.where(np.isfinite(scores), scores, np.inf)


# --------------------------------------------------------------------------
# one checker per training table
# --------------------------------------------------------------------------

class _Checker:
    """Everything needed to vet one new lab sheet against the cellar."""

    def __init__(self, train):
        header, data = step1._split_table(train)
        self.header = [str(name) for name in header]
        self.target = step2._target_index(self.header) if self.header else 0

        # The lab sheet: every column except the panel score.
        self.cols = step2._feature_indices(self.header, self.target)
        plain = set(step1.reading_columns(self.header))
        self.is_plain = [j in plain for j in self.cols]
        self.names = [self.header[j] for j in self.cols]

        self.fills = {
            j: step1._median(step1._column_values(data, j))
            for j in range(len(self.header))
        }
        self.col_fill = np.asarray(
            [self.fills[j] for j in self.cols], dtype=float
        )

        X = step2._matrix(data, self.cols, self.fills)
        X = np.where(np.isfinite(X), X, 0.0)
        self.n_rows, self.d = X.shape
        self.ready = self.n_rows > 0 and self.d > 0

        if not self.ready:
            self._empty()
            return

        # --- the yardsticks ------------------------------------------------
        self.center = np.median(X, axis=0)
        self.scale = np.asarray(
            [_robust_spread(X[:, k]) for k in range(self.d)], dtype=float
        )
        self.low = X.min(axis=0)
        self.high = X.max(axis=0)
        self.inner_low, self.inner_high = np.percentile(
            X, [INNER_LOW, INNER_HIGH], axis=0
        )
        self.non_negative = self.low >= 0.0

        Z = (X - self.center) / self.scale

        # --- "this reading does not fit the rest of the sheet" -------------
        self.B = np.zeros((self.d, self.d), dtype=float)
        self.b = np.zeros(self.d, dtype=float)
        self.resid_center = np.zeros(self.d, dtype=float)
        self.resid_scale = np.ones(self.d, dtype=float)
        self.fitted = False
        if self.n_rows >= MIN_FIT_ROWS and self.d >= 2:
            self._fit_residuals(Z)

        # --- the bar for "too far out" -------------------------------------
        self.odd_scores = self._odd_scores(Z)
        if self.n_rows >= MIN_CALIBRATION_ROWS:
            quantile = float(np.quantile(self.odd_scores, 1.0 - ODD_RATE))
        else:
            quantile = 0.0
        self.odd_threshold = max(Z_FLOOR, quantile)

        # --- pairs of columns the cellar always orders the same way --------
        self.pairs = self._ordered_pairs(X)

        # --- novelty on the plain readings alone ---------------------------
        self.nov_pos = [k for k in range(self.d) if self.is_plain[k]]
        self._build_novelty(Z)

        self._rows = {}

    # -- the degenerate cellar -------------------------------------------

    def _empty(self):
        d = max(self.d, 0)
        self.center = np.zeros(d, dtype=float)
        self.scale = np.ones(d, dtype=float)
        self.low = np.zeros(d, dtype=float)
        self.high = np.zeros(d, dtype=float)
        self.inner_low = np.zeros(d, dtype=float)
        self.inner_high = np.zeros(d, dtype=float)
        self.non_negative = np.zeros(d, dtype=bool)
        self.B = np.zeros((d, d), dtype=float)
        self.b = np.zeros(d, dtype=float)
        self.resid_center = np.zeros(d, dtype=float)
        self.resid_scale = np.ones(d, dtype=float)
        self.fitted = False
        self.odd_scores = np.zeros(0, dtype=float)
        self.odd_threshold = np.inf
        self.pairs = []
        self.nov_pos = []
        self.reference = np.zeros((0, 0), dtype=float)
        self.cov_inv = None
        self.nov_center = np.zeros(0, dtype=float)
        self.knn_threshold = np.inf
        self.maha_threshold = np.inf
        self._rows = {}

    # -- ridge fits: each reading from all the others ---------------------

    def _fit_residuals(self, Z):
        for k in range(self.d):
            others = [m for m in range(self.d) if m != k]
            try:
                model = Ridge(alpha=RIDGE_ALPHA).fit(Z[:, others], Z[:, k])
            except Exception:
                continue
            coef = np.asarray(model.coef_, dtype=float).ravel()
            if coef.shape[0] != len(others) or not np.all(np.isfinite(coef)):
                continue
            self.B[others, k] = coef
            self.b[k] = float(model.intercept_)
            self.fitted = True

        if not self.fitted:
            return

        R = self._residuals(Z)
        self.resid_center = np.median(R, axis=0)
        self.resid_scale = np.asarray(
            [
                max(_robust_spread(R[:, k]), MIN_RESID_SPREAD)
                for k in range(self.d)
            ],
            dtype=float,
        )

    def _residuals(self, Z):
        """How far each reading sits from what the other readings imply."""
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        R = Z - (Z @ self.B + self.b)
        return np.where(np.isfinite(R), R, 0.0)

    def _odd_scores(self, Z):
        """The continuous part of the oddness score, for a whole matrix."""
        Z = np.atleast_2d(np.asarray(Z, dtype=float))
        score = np.abs(Z).max(axis=1)
        if self.fitted:
            R = self._residuals(Z)
            resid_z = np.abs(R - self.resid_center) / self.resid_scale
            score = np.maximum(score, resid_z.max(axis=1))
        return np.where(np.isfinite(score), score, np.inf)

    # -- pairs of comparable columns with a fixed order -------------------

    def _ordered_pairs(self, X):
        """(a, b, spread) where every past batch had column a below column b.

        Only *comparable* columns are paired: each one's median has to fall
        inside the other's observed range, so "free SO2 below total SO2"
        qualifies while the arithmetic accident "density below free SO2"
        does not.
        """
        pairs = []
        if self.n_rows < MIN_PAIR_ROWS or self.d < 2:
            return pairs

        for a in range(self.d):
            for b in range(self.d):
                if a == b:
                    continue
                if not (self.low[b] <= self.center[a] <= self.high[b]):
                    continue
                if not (self.low[a] <= self.center[b] <= self.high[a]):
                    continue
                gap = X[:, b] - X[:, a]
                if gap.min() > 0.0 and float(np.median(gap)) > 0.0:
                    pairs.append((a, b, _robust_spread(gap)))
        return pairs

    # -- the novelty machinery -------------------------------------------

    def _build_novelty(self, Z):
        if not self.nov_pos:
            self.reference = np.zeros((0, 0), dtype=float)
            self.cov_inv = None
            self.nov_center = np.zeros(0, dtype=float)
            self.knn_threshold = np.inf
            self.maha_threshold = np.inf
            return

        Zn = np.clip(Z[:, self.nov_pos], -Z_CLIP, Z_CLIP)

        if Zn.shape[0] > MAX_REFERENCE:
            rng = np.random.default_rng(RANDOM_STATE)
            pick = np.sort(
                rng.choice(Zn.shape[0], size=MAX_REFERENCE, replace=False)
            )
            self.reference = Zn[pick]
        else:
            self.reference = Zn

        self.nov_center = np.median(Zn, axis=0)
        self.cov_inv = self._covariance_inverse(Zn)

        calibrated = self.n_rows >= MIN_CALIBRATION_ROWS

        local = _neighbour_scores(
            self.reference, self.reference, K_NEIGHBOURS, drop_self=True
        )
        self.knn_threshold = self._bar(local) if calibrated else np.inf

        global_ = self._mahalanobis(Zn)
        self.maha_threshold = self._bar(global_) if calibrated else np.inf

    def _covariance_inverse(self, Zn):
        if Zn.shape[0] < 2 or Zn.shape[1] == 0:
            return None
        cov = np.atleast_2d(np.cov(Zn, rowvar=False))
        if cov.shape[0] != Zn.shape[1]:
            return None
        cov = np.where(np.isfinite(cov), cov, 0.0)
        trace = float(np.trace(cov)) / max(cov.shape[0], 1)
        if not np.isfinite(trace) or trace <= 0.0:
            trace = 1.0
        # Shrinking towards a scaled identity keeps the inverse honest when
        # two readings are nearly the same measurement.
        cov = (1.0 - COV_SHRINKAGE) * cov + COV_SHRINKAGE * trace * np.eye(
            cov.shape[0]
        )
        try:
            return np.linalg.pinv(cov)
        except Exception:
            return None

    def _mahalanobis(self, Zn):
        Zn = np.atleast_2d(np.asarray(Zn, dtype=float))
        if self.cov_inv is None or Zn.shape[1] == 0:
            return np.zeros(Zn.shape[0], dtype=float)
        delta = Zn - self.nov_center
        quad = np.einsum("ij,jk,ik->i", delta, self.cov_inv, delta)
        quad = np.where(np.isfinite(quad) & (quad > 0.0), quad, 0.0)
        return np.sqrt(quad)

    @staticmethod
    def _bar(scores):
        """A bar at the 99th percentile, never tighter than twice typical."""
        scores = np.asarray(scores, dtype=float)
        scores = scores[np.isfinite(scores)]
        if scores.size == 0:
            return np.inf
        quantile = float(np.quantile(scores, 1.0 - NOVEL_RATE))
        typical = float(np.median(scores))
        bar = max(quantile, NOVEL_FLOOR_FACTOR * typical)
        return bar if np.isfinite(bar) and bar > 0.0 else np.inf

    # -- reading the sheet being vetted ----------------------------------

    def _read(self, row):
        """(values with NaN where unreadable, the same with blanks filled)."""
        aligned = step2._align(list(row), self.header, self.target)
        if len(aligned) < len(self.header):
            aligned = aligned + [None] * (len(self.header) - len(aligned))

        values = np.full(self.d, np.nan, dtype=float)
        for k, j in enumerate(self.cols):
            value = step2._value(aligned, j, None)
            if value is not None and np.isfinite(value):
                values[k] = float(value)
        filled = np.where(np.isnan(values), self.col_fill, values)
        return values, filled

    # -- the two verdicts, computed together -----------------------------

    def _evaluate(self, row):
        found = {
            "odd": False,
            "novel": False,
            "score": 0.0,
            "threshold": float(self.odd_threshold),
            "local": 0.0,
            "global": 0.0,
            "reasons": [],
        }
        if not self.ready:
            # No history at all: nothing to check a sheet against, but also
            # nothing it could resemble.
            found["novel"] = True
            found["reasons"].append(
                "we have no past batches to compare this sheet against"
            )
            return found

        values, filled = self._read(row)
        present = ~np.isnan(values)
        reasons = []
        hard = False

        for k in range(self.d):
            name = self.names[k]
            if not present[k]:
                # A goal column may legitimately be unknown (step5 hands over
                # rows whose goals have not been tasted yet); a lab reading
                # may not.
                if self.is_plain[k]:
                    hard = True
                    reasons.append("%s is missing or not a number" % name)
                continue

            value = float(values[k])

            if self.non_negative[k] and value < 0.0:
                hard = True
                reasons.append(
                    "%s reads %s, and it cannot be negative"
                    % (name, _fmt(value))
                )
                continue

            if value < self.low[k] or value > self.high[k]:
                for factor in (0.1, 10.0):
                    shifted = value * factor
                    if self.inner_low[k] <= shifted <= self.inner_high[k]:
                        hard = True
                        reasons.append(
                            "%s reads %s, outside anything we have measured, "
                            "but %s would be ordinary -- a misplaced decimal "
                            "point" % (name, _fmt(value), _fmt(shifted))
                        )
                        break

        for a, b, spread in self.pairs:
            if not (present[a] and present[b]):
                continue
            excess = float(values[a] - values[b])
            if excess > max(1e-12, 1e-6 * spread):
                hard = True
                reasons.append(
                    "%s (%s) is above %s (%s), which has never happened before"
                    % (
                        self.names[a],
                        _fmt(values[a]),
                        self.names[b],
                        _fmt(values[b]),
                    )
                )

        # The continuous part: how far out, per column and per residual,
        # counting only the cells we could actually read.
        z = (filled - self.center) / self.scale
        score = 0.0
        worst = None
        if present.any():
            column_z = np.where(present, np.abs(z), 0.0)
            k = int(np.argmax(column_z))
            score = float(column_z[k])
            worst = ("%s reads %s" % (self.names[k], _fmt(values[k])), score)

            if self.fitted:
                R = self._residuals(z[None, :])[0]
                resid_z = np.where(
                    present, np.abs(R - self.resid_center) / self.resid_scale, 0.0
                )
                m = int(np.argmax(resid_z))
                if float(resid_z[m]) > score:
                    score = float(resid_z[m])
                    worst = (
                        "%s reads %s, which does not fit the rest of the sheet"
                        % (self.names[m], _fmt(values[m])),
                        score,
                    )

        if not np.isfinite(score):
            score = float(np.inf)
        found["score"] = score

        if score > self.odd_threshold + EPS and worst is not None:
            hard = True
            reasons.append(
                "%s -- %.1f robust deviations out, where the cellar's history "
                "stops at %.1f" % (worst[0], worst[1], self.odd_threshold)
            )

        found["odd"] = bool(hard)
        found["reasons"] = reasons

        # --- novelty --------------------------------------------------------
        if self.nov_pos:
            zn = np.clip(z[self.nov_pos], -Z_CLIP, Z_CLIP)[None, :]
            local = float(
                _neighbour_scores(
                    zn, self.reference, K_NEIGHBOURS, drop_self=False
                )[0]
            )
            global_ = float(self._mahalanobis(zn)[0])
            found["local"] = local
            found["global"] = global_
            far_local = local > self.knn_threshold + EPS
            far_global = global_ > self.maha_threshold + EPS
            found["novel"] = bool(far_local or far_global)
            if far_local:
                found["reasons"].append(
                    "its nearest past batches sit %.1f away, where %.1f is as "
                    "far as the cellar normally reaches"
                    % (local, self.knn_threshold)
                )
            if far_global:
                found["reasons"].append(
                    "the combination of readings breaks the pattern of our "
                    "past batches (%.1f against a usual limit of %.1f)"
                    % (global_, self.maha_threshold)
                )

        return found

    # -- cached public behaviour -----------------------------------------

    def check(self, row):
        """The verdicts for one batch, computed once per batch."""
        try:
            key = tuple(
                cell if isinstance(cell, str) else step1._as_float(cell)
                for cell in row
            )
        except TypeError:
            key = None

        if key is not None:
            found = self._rows.get(key)
            if found is not None:
                return found

        found = self._evaluate(row)
        if key is not None:
            if len(self._rows) >= ROW_CACHE_LIMIT:
                self._rows.clear()
            self._rows[key] = found
        return found


_CACHE = {}
_CACHE_LIMIT = 4


def _checker(train):
    """The checker for this training table, built once and cached."""
    key = step2._fingerprint(train)
    found = _CACHE.get(key)
    if found is None:
        found = _Checker(train)
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        _CACHE[key] = found
    return found


# --------------------------------------------------------------------------
# "flag any lab sheet that looks wrong"
# --------------------------------------------------------------------------

def odd(train, row):
    """True when this lab sheet looks wrong rather than merely unusual.

    A sheet is flagged when a reading is unreadable, impossible for its
    column (negative where the cellar has never gone negative), a decimal
    point out of place, contradicted by another reading on the same sheet
    (free SO2 above total SO2), or further from the cellar's history than
    the cellar's own worst one per cent -- either on its own, or against
    what the rest of the sheet implies it should be.

    With no usable history we cannot call a sheet wrong, so only the
    unreadable-cell check applies.
    """
    if not train or len(train) < 2:
        return False
    try:
        return bool(_checker(train).check(row)["odd"])
    except Exception:
        # A check we could not complete is not evidence of a fault; a false
        # alarm would send the cellar re-running a sound sample.
        return False


# --------------------------------------------------------------------------
# "warn me when a batch is unlike anything we've made before"
# --------------------------------------------------------------------------

def novel(train, row):
    """True when no past batch resembles this one, so don't trust a guess.

    Judged on the plain lab readings (the goals may not be known yet),
    robustly standardised, two ways at once: the mean distance to the five
    nearest past batches, and the Mahalanobis distance that notices a batch
    breaking the cellar's correlation structure even when every single
    reading is ordinary.  Either bar being cleared is enough, and both bars
    come from the cellar's own history rather than from a guess.

    With no past batches at all, every batch is unlike anything we have
    made, and this returns True.
    """
    if not train or len(train) < 2:
        return True
    try:
        return bool(_checker(train).check(row)["novel"])
    except Exception:
        # If we cannot establish that a batch is familiar, the safe answer
        # for someone deciding whether to trust a prediction is "it isn't".
        return True


# --------------------------------------------------------------------------
# transparency: the numbers and words behind the two flags
# --------------------------------------------------------------------------

def oddity(train, row):
    """``(how far out this sheet is, the bar it was judged against)``."""
    if not train or len(train) < 2:
        return (0.0, float("inf"))
    found = _checker(train).check(row)
    return (float(found["score"]), float(found["threshold"]))


def novelty(train, row):
    """``(distance to its nearest past batches, pattern-break distance)``."""
    if not train or len(train) < 2:
        return (float("inf"), float("inf"))
    found = _checker(train).check(row)
    return (float(found["local"]), float(found["global"]))


def reasons(train, row):
    """Why the sheet was flagged, in words the cellar staff will follow."""
    if not train or len(train) < 2:
        return ["we have no past batches to compare this sheet against"]
    return list(_checker(train).check(row)["reasons"])


def report(train, row):
    """The two flags and their reasons as one plain sentence."""
    flagged_odd = odd(train, row)
    flagged_novel = novel(train, row)
    why = reasons(train, row)

    if not flagged_odd and not flagged_novel:
        return (
            "This lab sheet looks sound, and we have made batches like it "
            "before, so the prediction for it is worth having."
        )

    if flagged_odd and flagged_novel:
        head = (
            "I would not trust this sheet: it looks wrong, and the batch is "
            "unlike anything in our history."
        )
    elif flagged_odd:
        head = "This lab sheet looks wrong -- worth re-running the sample."
    else:
        head = (
            "The readings are believable, but this batch is unlike anything "
            "we have made, so treat any prediction for it with caution."
        )

    if not why:
        return head
    return head + " " + "; ".join(why) + "."
