"""Step 4: judge every batch as it comes off the line, and keep learning
from this season's scores without ever starting over.

Two more requests from the winemaker:

    start(names)        -> a model that knows only the column names.
    learn(model, row)   -> the model after one more scored batch.
    predict(model, row) -> the panel score to expect for one batch.
    worth(model, row)   -> is this batch worth sending to the panel?

Column conventions are the ones fixed in step 1 (``+`` maximise, ``-``
minimise, everything else a lab reading) and the column being predicted
is found the same way step 2 finds it: ``Quality+``, the panel's score.
Everything on the lab sheet except that verdict is used as an input --
the plain readings plus the other goal columns, since ``Alcohol-`` is
still a number the lab measures before the panel ever sits down.

Why not just refit a forest each time
-------------------------------------
``learn`` is called 1279 times in a row, and a batch comes off the line
while the winemaker is standing there, so re-reading the whole season
after every new score is both wasteful and against the brief ("without
starting over"). Instead the model keeps *sufficient statistics*: the
feature cross-product matrix ``A = XᵀX`` and the vector ``b = Xᵀy``.
Each new batch adds its own outer product to those and is then
forgotten. The fitted weights are whatever solves the ridge system
``(A + λI)w = b``, which can be worked out at any moment from the
statistics alone -- so the model is mathematically identical to a ridge
regression refitted on every batch seen so far, while each ``learn``
costs the same fixed amount of work no matter how long the season runs.

Quality does not respond to the readings in straight lines (too little
acid and too much are both bad), so the inputs are first expanded by a
random Fourier feature map -- scikit-learn's ``RBFSampler`` -- which
turns ridge regression into an approximation of kernel ridge regression
with an RBF kernel, i.e. a smooth non-linear fit. Three length scales
are stacked so the fit can be locally wiggly and globally smooth at
once, and ``λ`` is chosen on batches held out from the fitting, so the
amount of smoothing is measured rather than assumed.

The one-off warm-up
-------------------
The feature map needs to know the scale of each column, and ``start``
is given nothing but names. So the first ``WARMUP`` scored batches are
buffered; when the buffer fills, the column centres, spreads and kernel
widths are frozen from it, those buffered batches are folded into the
statistics once, and the buffer is dropped. Every batch is still looked
at exactly once; after the warm-up the model is purely streaming. The
frozen scaling is deliberate -- it is what keeps the statistics
accumulated in January comparable with those accumulated in October.

Cost
----
``learn`` is one 312x312 outer product (a fraction of a millisecond).
``predict`` is one feature map plus a dot product; the ridge solve is
done lazily, once after each run of ``learn`` calls, and its cost
depends on the number of features, not on the number of batches seen.
The stated workload -- 1279 learns and ~4,000 predicts -- takes a
couple of seconds.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence

import numpy as np
from sklearn.kernel_approximation import RBFSampler

import step1
import step2

NAN = float("nan")

# A batch is worth the panel's time if we expect it to score this well.
WORTH_THRESHOLD = 6.0

# Scored batches buffered before the feature map is frozen. Small enough
# that the model is useful early, large enough for stable column scales.
WARMUP = 40

# Random Fourier features per kernel width, and the widths themselves as
# multiples of the median-distance heuristic (a standard default).
RFF_PER_SCALE = 100
SCALES = (0.5, 1.0, 2.0)
SEED = 0

# Every Nth scored batch is kept out of the fitting statistics and used
# only to choose the ridge strength.
HOLDOUT_EVERY = 7
MIN_HOLDOUT = 12
MIN_FIT_ROWS = 4

# Ridge strengths tried, expressed per batch seen so that the same value
# means the same amount of smoothing early and late in the season.
LAMBDAS = (1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0)
DEFAULT_LAMBDA = 1e-3

# Standardised readings are clipped here, so one mis-keyed cell cannot
# drag a prediction to an absurd place.
CLIP = 6.0


# --------------------------------------------------------------------------
# the online model
# --------------------------------------------------------------------------
class _Online:
    """Ridge regression over random Fourier features, fed one batch at a time.

    State worth knowing about:

        ``At``, ``bt``   fitting statistics (XᵀX and Xᵀy).
        ``Av``, ``bv``   the same for the held-out batches, plus ``yy_v``,
                         which is all that is needed to score a candidate
                         ``λ`` on them in closed form.
        ``w``            the current weights, recomputed lazily.
    """

    def __init__(self, names: Sequence[Any]) -> None:
        self.header: List[str] = [str(n) for n in names] if names else []
        self._locate_columns()

        # Running picture of the panel's scores, used as a fallback answer
        # and to refuse to promise a score the panel has never awarded.
        self.n_seen = 0
        self.y_sum = 0.0
        self.y_low = math.inf
        self.y_high = -math.inf

        # Warm-up state.
        self.buffer: List[tuple] = []
        self.frozen = False
        self.mean: np.ndarray | None = None
        self.scale: np.ndarray | None = None
        self.samplers: List[RBFSampler] = []
        self.block_weight = 1.0
        self.dim = 0

        # Streaming statistics.
        self.At: np.ndarray | None = None
        self.bt: np.ndarray | None = None
        self.Av: np.ndarray | None = None
        self.bv: np.ndarray | None = None
        self.yy_v = 0.0
        self.n_fit = 0
        self.n_val = 0
        self.fit_seen = 0

        # Fitted weights, and whether they are still up to date.
        self.w: np.ndarray | None = None
        self.lam = DEFAULT_LAMBDA
        self.val_mse = NAN
        self.dirty = True

    # -- column bookkeeping -----------------------------------------------
    def _locate_columns(self) -> None:
        """Work out which column is the verdict and which are inputs."""
        self.width = len(self.header)
        if not self.header:
            self.target = -1
            self.inputs: List[int] = []
            return
        goals, _ = step1._classify(self.header)
        self.target = step2._target_index(self.header, goals)
        self.inputs = [i for i in range(self.width) if i != self.target]

    def _adopt_header(self, length: int) -> None:
        """Invent a header when ``start`` was given none.

        Only reachable if the caller never passed column names; the last
        column is taken to be the panel's score, matching step 2's own
        last-resort rule.
        """
        if length < 1:
            return
        self.header = [f"c{i}" for i in range(length - 1)] + ["Quality+"]
        self._locate_columns()

    def _values(self, row: Sequence[Any]) -> List[float]:
        """Numeric view of one row, padded or truncated to the header."""
        vals = [step1._as_float(v) for v in row[: self.width]]
        if len(vals) < self.width:
            vals.extend([NAN] * (self.width - len(vals)))
        return vals

    def _inputs_of(self, vals: Sequence[float]) -> np.ndarray:
        return np.asarray([vals[i] for i in self.inputs], dtype=float)

    # -- the feature map ---------------------------------------------------
    def _freeze(self) -> None:
        """Fix the column scaling and kernel widths from the warm-up batches."""
        raw = np.asarray([x for x, _ in self.buffer], dtype=float)
        d0 = raw.shape[1]

        # Centre and spread per column, skipping blanks; a column that is
        # constant (or entirely missing) is left alone rather than blown up.
        mean = np.zeros(d0)
        scale = np.ones(d0)
        for j in range(d0):
            column = raw[:, j]
            good = column[np.isfinite(column)]
            if good.size:
                mean[j] = float(good.mean())
                spread = float(good.std())
                if math.isfinite(spread) and spread > 1e-12:
                    scale[j] = spread
        self.mean, self.scale = mean, scale

        Z = self._standardise(raw)

        # Median-distance heuristic for the kernel width: the typical gap
        # between two batches is the length scale worth resolving.
        gaps = Z[:, None, :] - Z[None, :, :]
        sq = np.einsum("ijk,ijk->ij", gaps, gaps)
        upper = sq[np.triu_indices(len(Z), k=1)]
        typical = float(np.median(upper)) if upper.size else 0.0
        if not (math.isfinite(typical) and typical > 1e-12):
            typical = float(max(d0, 1))
        gamma = 1.0 / typical

        self.samplers = [
            RBFSampler(
                gamma=gamma * s,
                n_components=RFF_PER_SCALE,
                random_state=SEED + k,
            ).fit(Z)
            for k, s in enumerate(SCALES)
        ]
        self.block_weight = 1.0 / math.sqrt(len(SCALES))

        self.dim = 1 + d0 + RFF_PER_SCALE * len(SCALES)
        self.At = np.zeros((self.dim, self.dim))
        self.bt = np.zeros(self.dim)
        self.Av = np.zeros((self.dim, self.dim))
        self.bv = np.zeros(self.dim)
        self.frozen = True

        # Fold in the buffered batches, in the order they arrived, then
        # forget them: from here on nothing is stored per batch.
        buffered, self.buffer = self.buffer, []
        for x, y in buffered:
            self._absorb(x, y)

    def _standardise(self, X: np.ndarray) -> np.ndarray:
        Z = (X - self.mean) / self.scale
        Z = np.where(np.isfinite(Z), Z, 0.0)
        return np.clip(Z, -CLIP, CLIP)

    def _expand(self, Z: np.ndarray) -> np.ndarray:
        """Intercept, the readings themselves, and the kernel features."""
        parts = [np.ones((len(Z), 1)), Z]
        for sampler in self.samplers:
            parts.append(sampler.transform(Z) * self.block_weight)
        return np.hstack(parts)

    def _features(self, x: np.ndarray) -> np.ndarray:
        return self._expand(self._standardise(x.reshape(1, -1)))[0]

    # -- learning ----------------------------------------------------------
    def _absorb(self, x: np.ndarray, y: float) -> None:
        """Add one scored batch to the statistics and nothing else."""
        f = self._features(x)
        held_out = self.fit_seen % HOLDOUT_EVERY == HOLDOUT_EVERY - 1
        if held_out:
            self.Av += np.outer(f, f)
            self.bv += f * y
            self.yy_v += y * y
            self.n_val += 1
        else:
            self.At += np.outer(f, f)
            self.bt += f * y
            self.n_fit += 1
        self.fit_seen += 1
        self.dirty = True

    def observe(self, row: Sequence[Any]) -> None:
        """See one more scored batch."""
        if not self.header:
            self._adopt_header(len(row))
            if not self.header:
                return
        if not self.inputs:
            return  # nothing to learn from

        vals = self._values(row)
        y = vals[self.target] if 0 <= self.target < len(vals) else NAN
        if math.isnan(y):
            return  # an unscored batch teaches us nothing about the panel

        self.n_seen += 1
        self.y_sum += y
        self.y_low = min(self.y_low, y)
        self.y_high = max(self.y_high, y)

        x = self._inputs_of(vals)
        if not self.frozen:
            self.buffer.append((x, y))
            if len(self.buffer) >= WARMUP:
                self._freeze()
            else:
                self.dirty = True
            return
        self._absorb(x, y)

    # -- fitting -----------------------------------------------------------
    def _solve(self) -> None:
        """Recompute the weights from the statistics, choosing ``λ``.

        Called at most once per run of ``learn`` calls. One eigen
        decomposition of the fitting statistics gives every candidate
        ``λ`` for free; each is scored on the held-out batches in closed
        form, and the winner is then refitted on all batches, held-out
        ones included, so nothing is wasted in the end.
        """
        self.dirty = False
        if not self.frozen or self.n_fit < MIN_FIT_ROWS:
            self.w = None
            return

        s, V = np.linalg.eigh(self.At)
        s = np.clip(s, 0.0, None)
        Vtb = V.T @ self.bt

        lam = DEFAULT_LAMBDA
        best = math.inf
        if self.n_val >= MIN_HOLDOUT:
            for candidate in LAMBDAS:
                w = V @ (Vtb / (s + candidate * self.n_fit))
                mse = (
                    float(w @ (self.Av @ w)) - 2.0 * float(w @ self.bv) + self.yy_v
                ) / self.n_val
                if math.isfinite(mse) and mse < best - 1e-12:
                    best, lam = mse, candidate
        self.lam = lam
        self.val_mse = best if math.isfinite(best) else NAN

        A = self.At + self.Av
        b = self.bt + self.bv
        n = self.n_fit + self.n_val
        s_all, V_all = np.linalg.eigh(A)
        s_all = np.clip(s_all, 0.0, None)
        self.w = V_all @ ((V_all.T @ b) / (s_all + lam * n))

    @property
    def fallback(self) -> float:
        """Best guess with no usable fit: the season's average so far."""
        return self.y_sum / self.n_seen if self.n_seen else 0.0

    # -- using it ----------------------------------------------------------
    def estimate(self, row: Sequence[Any]) -> float:
        """Predicted panel score for one batch."""
        if row is None or not self.header or not self.inputs:
            return self.fallback
        if self.dirty:
            self._solve()
        if self.w is None:
            return self.fallback

        x = self._inputs_of(self._values(row))
        guessed = float(self._features(x) @ self.w)
        if not math.isfinite(guessed):
            return self.fallback
        # Never promise a score the panel has never actually awarded.
        return min(max(guessed, self.y_low), self.y_high)


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def start(names: Sequence[Any]) -> _Online:
    """An empty model that knows only the header row.

    ``names`` is the CSV header: a ``+``/``-`` suffix marks a goal, and
    ``Quality+`` is the panel's score, so that column is the thing to be
    predicted and every other column is an input.
    """
    return _Online(names)


def learn(model: _Online, row: Sequence[Any]) -> _Online:
    """Update ``model`` with one more scored batch and return it.

    ``row`` is a single batch in header order, its goal columns filled in
    (including the quality the panel awarded -- that is what is being
    learned from). The work done is the same for the first batch of the
    season and the thousandth: the batch is folded into running
    statistics and then forgotten, never refitted over from scratch.

    A batch with no recorded quality cannot teach us what the panel
    thinks, so it is passed over. The same model object is mutated and
    returned, so the return value can be ignored or reassigned.
    """
    if model is None:
        return model
    if row is None:
        return model
    model.observe(row)
    return model


def predict(model: _Online, row: Sequence[Any]) -> float:
    """Predicted ``Quality+`` for one batch, from what has been seen so far.

    ``row`` is a single batch in header order; its own quality value, if
    present, is ignored -- the estimate comes from the lab sheet only.
    Before enough scored batches have arrived to fit anything, the
    season's average score so far is returned, which is the most honest
    answer available at that point.
    """
    if model is None:
        return 0.0
    return float(model.estimate(row))


def worth(model: _Online, row: Sequence[Any]) -> bool:
    """Is this batch worth sending to the panel?

    ``True`` when the batch is expected to score 6 or better, which is
    the line the winemaker drew. Judged with exactly the number
    ``predict`` returns, so a sent batch and its quoted estimate always
    agree.
    """
    return predict(model, row) >= WORTH_THRESHOLD - 1e-9
