"""Step 4 of the winemaker's assistant.

Two questions are answered here, both about the batch that is coming off
the line *right now*:

* ``predict(model, row)`` -> the score the panel is likely to give this
  batch, from its lab sheet alone.
* ``worth(model, row)``   -> whether that guess clears the bar (6) that
  makes a tasting worth the panel's time.

The model behind them is grown, never rebuilt:

* ``start(names)``       -> an empty model that knows only the header.
* ``learn(model, row)``  -> the same model, one scored batch wiser.

``learn`` folds a batch in with a rank-one update, so the model after n
batches is the model it would have been had it been fitted on those n
batches -- but no old batch is ever looked at twice and nothing is
refitted from scratch.

What is kept, and why three voices rather than one:

* a *linear* ridge fit on the standardised readings -- steady from the
  very first dozen batches;
* a *quadratic* ridge fit (squares and pairwise products) -- it can see
  the curves and the interactions a straight fit cannot;
* the *remembered cellar* itself, consulted as nearest neighbours --
  it needs no form at all, only batches that rhyme with this one;
* and, as a floor, the running average panel score.

The four are combined by a blender that is itself learned online: every
incoming batch is first guessed by all four (before any of them has seen
it), and the blender is trained on those honest out-of-sample guesses.
So the voice that is actually earning its keep this season gets the
weight, without anyone tuning anything by hand.

Column naming convention, the table helpers, the choice of target and
the definition of the lab sheet all come from :mod:`step1` / :mod:`step2`
and are reused rather than rewritten. In particular the inputs are the
lab-sheet columns only (plain readings): a goal column -- ``Alcohol-``
here -- is something the winemaker is trying to steer, not an innocent
predictor, so as in step 2 it is never fed in to guess another goal.
"""

from __future__ import annotations

import math

import numpy as np

import step1
import step2

# A batch earns a tasting at this predicted panel score or above.
WORTH_THRESHOLD = 6.0

# Batches buffered before the reading scales are frozen. The backlog is
# then fed through the ordinary one-batch-at-a-time update.
WARMUP = 50

# Ridge priors: the inverse of how much each fit is allowed to believe
# its first few batches.
RIDGE_LINEAR = 1e-2
RIDGE_QUAD = 1.0
RIDGE_BLEND = 1.0

# Neighbours consulted in the remembered cellar.
K_NEIGHBOURS = 15

# Standardised readings are held inside this many deviations, so one
# garbled lab sheet cannot blow up a squared term.
CLIP_Z = 6.0

# Wider lab sheets than this drop the cross terms (they grow as n^2).
MAX_CROSS = 24

# Batches folded in before the two fits are trusted as blend members.
MIN_FITTED = 10

# Growth step of the remembered-cellar arrays.
STORE_CHUNK = 256


# ------------------------------------------------------- incremental fit

class _RLS:
    """Ridge least squares kept exactly up to date, one batch at a time.

    ``P`` is the running inverse of ``X'X + ridge * I``; each new batch
    revises it in place through the Sherman-Morrison identity, which
    costs one small matrix-vector product and no history.

    A non-zero ``prior`` makes the fit shrink towards that vector rather
    than towards zero while batches are still scarce.
    """

    def __init__(self, width, ridge, prior=None):
        width = max(1, int(width))
        if prior is None:
            self.w = np.zeros(width, dtype=float)
        else:
            self.w = np.asarray(prior, dtype=float).copy()
        self.P = np.eye(width, dtype=float) / float(ridge)
        self._since_tidy = 0

    def predict(self, x):
        return float(self.w @ x)

    def update(self, x, y):
        Px = self.P @ x
        denom = 1.0 + float(x @ Px)
        if not math.isfinite(denom) or denom <= 1e-12:
            return
        error = float(y) - float(self.w @ x)
        if not math.isfinite(error):
            return
        self.w += (error / denom) * Px
        self.P -= np.outer(Px, Px) / denom

        self._since_tidy += 1
        if self._since_tidy >= 64:
            # Round-off makes P drift away from symmetry; nudge it back.
            self.P = 0.5 * (self.P + self.P.T)
            self._since_tidy = 0
        if not np.all(np.isfinite(self.w)):
            self.w = np.where(np.isfinite(self.w), self.w, 0.0)


# ------------------------------------------------------------- the model

class _Online:
    """Everything the assistant knows about this season, so far."""

    def __init__(self, names):
        self.header = [str(c).strip() for c in (names or [])]
        self.target = step2._target_index(self.header) if self.header else None
        self.features = (
            step2._feature_indices(self.header, self.target)
            if self.target is not None
            else []
        )
        self.width = len(self.features)
        self._pairs = (
            np.triu_indices(self.width, 1) if 0 < self.width <= MAX_CROSS else None
        )

        # Every panel score seen.
        self.n = 0
        self.y_sum = 0.0
        self.y_min = None
        self.y_max = None

        # Only the batches already folded into the fits (keeps the
        # blender's training guesses honestly out-of-sample).
        self.fit_n = 0
        self.fit_sum = 0.0

        # Warm-up batches, held just long enough to freeze the scales.
        self.buffer = []
        self.center = None
        self.scale = None

        self.lin = None
        self.quad = None
        self.blend = _RLS(5, RIDGE_BLEND, prior=[0.0, 0.25, 0.25, 0.25, 0.25])

        # The remembered cellar, standardised, grown in chunks.
        self.store = None
        self.store_y = None
        self.store_sq = None
        self.store_n = 0

    # ------------------------------------------------------- lab sheets

    def _quad_width(self):
        base = 1 + 2 * self.width
        if self._pairs is not None:
            base += len(self._pairs[0])
        return base

    def _quad_features(self, z):
        parts = [np.array([1.0]), z, z * z]
        if self._pairs is not None:
            i, j = self._pairs
            parts.append(z[i] * z[j])
        return np.concatenate(parts)

    def _standard(self, row):
        """One lab sheet on a common scale; a missing cell reads typical."""
        z = np.zeros(self.width, dtype=float)
        for c, idx in enumerate(self.features):
            value = step1._number(row[idx]) if idx < len(row) else None
            if value is not None:
                z[c] = (value - self.center[c]) / self.scale[c]
        np.clip(z, -CLIP_Z, CLIP_Z, out=z)
        return z

    def _fix_scale(self):
        """Freeze the per-reading centre and spread from the warm-up."""
        raw = np.full((len(self.buffer), self.width), np.nan, dtype=float)
        for r, (row, _) in enumerate(self.buffer):
            for c, idx in enumerate(self.features):
                value = step1._number(row[idx]) if idx < len(row) else None
                if value is not None:
                    raw[r, c] = value

        center = np.zeros(self.width, dtype=float)
        scale = np.ones(self.width, dtype=float)
        for c in range(self.width):
            column = raw[:, c]
            column = column[np.isfinite(column)]
            if column.size:
                mean = float(np.mean(column))
                if math.isfinite(mean):
                    center[c] = mean
                spread = float(np.std(column))
                if math.isfinite(spread) and spread > 1e-12:
                    scale[c] = spread

        self.center, self.scale = center, scale
        self.lin = _RLS(self.width + 1, RIDGE_LINEAR)
        self.quad = _RLS(self._quad_width(), RIDGE_QUAD)

    # -------------------------------------------------- remembered cellar

    def _append(self, z, y):
        if self.store is None:
            self.store = np.empty((STORE_CHUNK, self.width), dtype=float)
            self.store_y = np.empty(STORE_CHUNK, dtype=float)
            self.store_sq = np.empty(STORE_CHUNK, dtype=float)
        elif self.store_n >= self.store.shape[0]:
            grown = max(STORE_CHUNK, 2 * self.store.shape[0])
            store = np.empty((grown, self.width), dtype=float)
            store[: self.store_n] = self.store[: self.store_n]
            store_y = np.empty(grown, dtype=float)
            store_y[: self.store_n] = self.store_y[: self.store_n]
            store_sq = np.empty(grown, dtype=float)
            store_sq[: self.store_n] = self.store_sq[: self.store_n]
            self.store, self.store_y, self.store_sq = store, store_y, store_sq

        self.store[self.store_n] = z
        self.store_y[self.store_n] = y
        self.store_sq[self.store_n] = float(z @ z)
        self.store_n += 1

    def _neighbours(self, z):
        """Distance-weighted score of the batches that rhyme with this one."""
        n = self.store_n
        if n == 0:
            return None
        X = self.store[:n]
        d2 = self.store_sq[:n] - 2.0 * (X @ z) + float(z @ z)
        np.maximum(d2, 0.0, out=d2)

        k = min(K_NEIGHBOURS, n)
        if k < n:
            idx = np.argpartition(d2, k - 1)[:k]
        else:
            idx = np.arange(n)
        weights = 1.0 / (np.sqrt(d2[idx]) + 1e-3)
        total = float(weights.sum())
        if not math.isfinite(total) or total <= 0.0:
            return float(np.mean(self.store_y[idx]))
        value = float((weights * self.store_y[idx]).sum() / total)
        return value if math.isfinite(value) else None

    # ------------------------------------------------------- the voices

    def _base(self):
        if self.fit_n:
            return self.fit_sum / self.fit_n
        if self.n:
            return self.y_sum / self.n
        return 0.0

    def _members(self, z, base):
        """The four guesses the blender weighs, in a fixed order."""
        lin = quad = near = base
        if z is not None and self.fit_n >= MIN_FITTED:
            if self.lin is not None:
                value = self.lin.predict(np.concatenate(([1.0], z)))
                if math.isfinite(value):
                    lin = value
            if self.quad is not None:
                value = self.quad.predict(self._quad_features(z))
                if math.isfinite(value):
                    quad = value
        if z is not None:
            value = self._neighbours(z)
            if value is not None and math.isfinite(value):
                near = value
        return np.array([1.0, base, lin, quad, near], dtype=float)

    # ------------------------------------------------------------ usage

    def observe(self, row):
        """Fold one scored batch in. Cheap, and never a refit."""
        if self.target is None or row is None:
            return
        y = step1._number(row[self.target]) if self.target < len(row) else None
        if y is None:
            return

        self.n += 1
        self.y_sum += y
        self.y_min = y if self.y_min is None else min(self.y_min, y)
        self.y_max = y if self.y_max is None else max(self.y_max, y)

        if not self.features:
            return

        if self.center is None:
            self.buffer.append((list(row), y))
            if len(self.buffer) >= WARMUP:
                self._fix_scale()
                backlog, self.buffer = self.buffer, []
                for past_row, past_y in backlog:
                    self._fold(past_row, past_y)
            return

        self._fold(row, y)

    def _fold(self, row, y):
        base = self.fit_sum / self.fit_n if self.fit_n else y
        z = self._standard(row)

        # Guess first, learn second: the blender only ever trains on
        # guesses made before the batch was seen.
        members = self._members(z, base)
        if self.fit_n:
            self.blend.update(members, y)

        self.lin.update(np.concatenate(([1.0], z)), y)
        self.quad.update(self._quad_features(z), y)
        self._append(z, y)

        self.fit_n += 1
        self.fit_sum += y

    def predict_row(self, row):
        """The panel score to expect for one batch, right now."""
        base = self._base()
        if self.target is None:
            return float(base)

        z = None
        if row is not None and self.center is not None and self.features:
            z = self._standard(row)

        members = self._members(z, base)
        value = self.blend.predict(members)
        if not math.isfinite(value):
            value = float(np.mean(members[1:]))
        if not math.isfinite(value):
            value = base

        if self.y_min is not None and self.y_max is not None:
            # Never promise a score the panel has never awarded.
            value = min(max(value, self.y_min), self.y_max)
        return float(value)


# ------------------------------------------------------------------- API

def start(names):
    """An empty model that knows only the header row ``names``."""
    return _Online(names)


def learn(model, row):
    """The model after one more scored batch; the same object, grown.

    ``row`` carries its goals, and only the ``Quality+`` goal is read as
    the lesson -- the inputs stay the lab sheet.
    """
    if model is None:
        return model
    model.observe(row)
    return model


def predict(model, row):
    """Predicted ``Quality+`` for one batch, from what has been seen."""
    if model is None:
        return 0.0
    return model.predict_row(row)


def worth(model, row):
    """True if this batch is worth sending to the panel.

    "Worth it" is a predicted ``Quality+`` of 6 or more.
    """
    value = predict(model, row)
    return bool(math.isfinite(value) and value >= WORTH_THRESHOLD - 1e-9)
