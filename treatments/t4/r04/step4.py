"""step4.py -- the online assistant for the winemaker's line.

Two last requests from the cellar, answered as the wine is made rather
than afterwards:

  start(names)        -> a model that knows only the column names
  learn(model, row)   -> the same model, one scored batch wiser
  predict(model, row) -> the score to expect from the panel
  worth(model, row)   -> is this batch worth the panel's time at all?

Rows arrive exactly as in steps 1-3: a header of column names, then
numeric batches, a name ending in '+' a goal to maximize and one ending
in '-' a goal to minimize.  The panel's verdict is 'Quality+'; every
other column (lab readings and the 'Alcohol-' goal alike) is on the lab
sheet before the panel sits, so every other column is a feature.  Which
column is which is decided by step2's own rules, so this model reads the
table the same way guess() does.

Never starting over.  learn() touches only the one batch it was handed:
it nudges a stochastic-gradient model by a single step and files the
batch away in the cellar's memory.  No pass over the season's history,
no refit.  The three things that watch the stream are

  the house average   -- the mean verdict so far, which is all anyone
                         can honestly say about the first few batches;
  the cellar's memory -- a distance-weighted vote of the most similar
                         batches ever seen (adding a batch to it is
                         filing one row, nothing more);
  the trend line      -- an averaged-SGD model over the lab readings and
                         all their pairwise products, so it can bend the
                         way quality actually bends with alcohol and
                         volatile acidity.

Each of the three is scored as the season runs, prequentially: before a
new batch is learned from, every expert guesses it, and the size of that
miss decays into the expert's running error.  A prediction is the
error-weighted blend of the three, so the house average carries the
early batches and quietly hands over to the other two as they earn it.

Settling the scale.  The first WARMUP batches are held in a small
buffer, because standardizing a reading needs some idea of its spread;
once the buffer is full its mean and spread are frozen, the buffer is
replayed through the gradient model a few times, and from then on every
batch is a single O(1) update.  That one-off initialization uses only
the buffered rows, and it happens once per model, never again.

Budget.  1279 learns, each a single-row (plus a handful of replayed
rows) gradient step and one appended row, and 4000 predicts, each a
distance scan over at most 1279 stored batches and two dot products.
That is tens of millions of vectorized floating point operations for a
whole split -- under a second of real work, far inside the 90 second
budget.
"""

from __future__ import annotations

from typing import Any, List, Optional, Sequence

import numpy as np

from sklearn.linear_model import SGDRegressor

import step1
import step2

# How many batches to watch before freezing the scale of each reading.
WARMUP = 64
# How many times to replay that first buffer through the gradient model.
WARMUP_EPOCHS = 5
# A few remembered batches revisited with each new one, so a single odd
# batch cannot drag the trend line around.
REPLAY = 8
# How many similar batches vote in the cellar's memory.
KNN_K = 10
# Pairwise products are only worth it while the lab sheet stays small.
MAX_FEATURES_FOR_PRODUCTS = 24
# Standardized readings are held in this range; a freak reading must not
# blow up once it is multiplied by another freak reading.
Z_CLIP = 5.0
# The decay of an expert's running error: recent misses matter most.
ERROR_DECAY = 0.98
# "Worth sending to the panel" means a predicted Quality+ of 6 or more.
WORTH_THRESHOLD = 6.0


# --------------------------------------------------------------------------
# the model itself
# --------------------------------------------------------------------------

class _Online:
    """One model, learning from a stream of scored batches."""

    __slots__ = (
        "header", "target", "features", "dim",
        "sum_f", "cnt_f", "fill",
        "buffer_x", "buffer_y", "ready", "mean", "std",
        "iu", "ju", "products",
        "sgd", "y_center",
        "store", "stored_y", "n_stored",
        "count", "y_sum", "lo", "hi",
        "err_mean", "err_knn", "err_sgd",
        "rng",
    )

    def __init__(self, names: Sequence[Any]) -> None:
        header = _header_names(names)
        self.header: List[str] = header
        self.target: int = step2._target_index(header) if header else 0
        self.features: List[int] = (
            step2._feature_indices(header, self.target) if header else [])
        self.dim: int = len(self.features)

        # Running mean per reading, used to fill a gap on a lab sheet.
        self.sum_f = np.zeros(self.dim, dtype=float)
        self.cnt_f = np.zeros(self.dim, dtype=float)
        self.fill = np.zeros(self.dim, dtype=float)

        # The warmup buffer, and the scale frozen from it.
        self.buffer_x: List[np.ndarray] = []
        self.buffer_y: List[float] = []
        self.ready = False
        self.mean = np.zeros(self.dim, dtype=float)
        self.std = np.ones(self.dim, dtype=float)

        # Which pairwise products the trend line gets to use.
        self.products = 0 < self.dim <= MAX_FEATURES_FOR_PRODUCTS
        if self.products:
            iu, ju = np.triu_indices(self.dim)
            self.iu, self.ju = iu, ju
        else:
            self.iu = np.zeros(0, dtype=int)
            self.ju = np.zeros(0, dtype=int)

        self.sgd: Optional[SGDRegressor] = None
        self.y_center = 0.0

        # The cellar's memory: standardized lab sheets and their verdicts.
        self.store = np.zeros((0, max(self.dim, 1)), dtype=float)
        self.stored_y = np.zeros(0, dtype=float)
        self.n_stored = 0

        # What the season has looked like so far.
        self.count = 0
        self.y_sum = 0.0
        self.lo = 0.0
        self.hi = 0.0

        # Each expert's decaying error, started neutral at one point.
        self.err_mean = 1.0
        self.err_knn = 1.0
        self.err_sgd = 1.0

        self.rng = np.random.default_rng(0)

    # ---------------------------------------------------------------- rows

    def raw(self, row: Sequence[Any]) -> np.ndarray:
        """One batch's lab sheet, gaps filled with the running typical value."""
        x = self.fill.copy()
        if row is None:
            return x
        for slot, index in enumerate(self.features):
            if index < len(row):
                try:
                    value = float(row[index])
                except (TypeError, ValueError):
                    continue
                if np.isfinite(value):
                    x[slot] = value
        return x

    def verdict(self, row: Sequence[Any]) -> Optional[float]:
        """The panel's score on this row, or None if it carries none."""
        if row is None or self.target >= len(row):
            return None
        try:
            value = float(row[self.target])
        except (TypeError, ValueError):
            return None
        return value if np.isfinite(value) else None

    def standardize(self, x: np.ndarray) -> np.ndarray:
        """A lab sheet on the frozen scale, outliers reined in."""
        z = (x - self.mean) / self.std
        return np.clip(z, -Z_CLIP, Z_CLIP)

    def expand(self, Z: np.ndarray) -> np.ndarray:
        """Standardized readings plus every pairwise product of them."""
        if not self.products:
            return Z
        return np.hstack([Z, Z[:, self.iu] * Z[:, self.ju]])

    # ------------------------------------------------------------- experts

    def knn(self, z: np.ndarray) -> Optional[float]:
        """The verdict of the most similar batches ever seen."""
        n = self.n_stored
        if n == 0:
            return None
        diff = self.store[:n] - z
        d2 = np.einsum("ij,ij->i", diff, diff)
        k = KNN_K if KNN_K < n else n
        if k < n:
            pick = np.argpartition(d2, k - 1)[:k]
        else:
            pick = np.arange(n)
        weights = 1.0 / (np.sqrt(d2[pick]) + 0.25)
        total = float(np.sum(weights))
        if not np.isfinite(total) or total <= 0.0:
            return float(np.mean(self.stored_y[pick]))
        return float(np.dot(weights, self.stored_y[pick]) / total)

    def trend(self, z: np.ndarray) -> Optional[float]:
        """The gradient model's reading of this lab sheet."""
        model = self.sgd
        if model is None or not hasattr(model, "coef_"):
            return None
        phi = self.expand(z.reshape(1, -1))[0]
        value = float(np.dot(phi, model.coef_) + float(model.intercept_[0]))
        value += self.y_center
        return value if np.isfinite(value) else None

    # ------------------------------------------------------------ blending

    @staticmethod
    def _weight(error: float) -> float:
        """How much to trust an expert that has been missing by `error`."""
        return 1.0 / (error * error + 1e-3)

    def blend(self, row: Sequence[Any]) -> float:
        """The season's best single answer for this batch."""
        if self.count == 0:
            # Nothing has been scored yet, so there is nothing to say.
            return 0.0

        house = self.y_sum / self.count
        total_w = self._weight(self.err_mean)
        total = house * total_w

        if self.ready and self.dim:
            z = self.standardize(self.raw(row))

            near = self.knn(z)
            if near is not None:
                w = self._weight(self.err_knn)
                total += near * w
                total_w += w

            line = self.trend(z)
            if line is not None:
                w = self._weight(self.err_sgd)
                total += line * w
                total_w += w

        answer = total / total_w if total_w > 0 else house
        if not np.isfinite(answer):
            answer = house
        # The panel has never handed out a score outside this range.
        return float(min(max(answer, self.lo), self.hi))

    # -------------------------------------------------------------- update

    def observe(self, row: Sequence[Any]) -> None:
        """Take in one scored batch: score the experts, then teach them."""
        y = self.verdict(row)
        if y is None or not self.dim:
            return  # an unscored batch teaches nothing about the panel

        x_raw = self.raw(row)

        # Grade each expert on a batch it has not seen (prequential error),
        # which is what decides how much its vote counts from here on.
        if self.count:
            house = self.y_sum / self.count
            self.err_mean = (ERROR_DECAY * self.err_mean
                             + (1.0 - ERROR_DECAY) * abs(y - house))
        if self.ready:
            z_old = self.standardize(x_raw)
            near = self.knn(z_old)
            if near is not None:
                self.err_knn = (ERROR_DECAY * self.err_knn
                                + (1.0 - ERROR_DECAY) * abs(y - near))
            line = self.trend(z_old)
            if line is not None:
                line = min(max(line, self.lo), self.hi)
                self.err_sgd = (ERROR_DECAY * self.err_sgd
                                + (1.0 - ERROR_DECAY) * abs(y - line))

        # The season so far.
        finite = np.isfinite(x_raw)
        self.sum_f[finite] += x_raw[finite]
        self.cnt_f[finite] += 1.0
        busy = self.cnt_f > 0
        self.fill[busy] = self.sum_f[busy] / self.cnt_f[busy]

        if self.count == 0:
            self.lo = self.hi = y
        else:
            self.lo = min(self.lo, y)
            self.hi = max(self.hi, y)
        self.count += 1
        self.y_sum += y

        if not self.ready:
            self.buffer_x.append(x_raw)
            self.buffer_y.append(y)
            if len(self.buffer_y) >= WARMUP:
                self._settle()
            return

        z = self.standardize(x_raw)
        self._append(z, y)
        self._step(z, y)

    def _settle(self) -> None:
        """Freeze the scale of each reading and start the trend line.

        A one-off, using only the batches already buffered: the spread of
        a reading cannot be guessed from a single batch, and a gradient
        model fed shifting units learns nothing.
        """
        X = np.vstack(self.buffer_x)
        y = np.asarray(self.buffer_y, dtype=float)

        self.mean = X.mean(axis=0)
        std = X.std(axis=0)
        std[~np.isfinite(std) | (std <= 1e-12)] = 1.0
        self.std = std
        self.y_center = float(np.mean(y))

        self.sgd = SGDRegressor(
            loss="squared_error", penalty="l2", alpha=1e-4,
            learning_rate="invscaling", eta0=0.01, power_t=0.25,
            average=True, max_iter=1, tol=None, shuffle=False,
            random_state=0, warm_start=True)

        Z = np.clip((X - self.mean) / self.std, -Z_CLIP, Z_CLIP)
        self.ready = True

        for z, value in zip(Z, y):
            self._append(z, value)

        # A few passes over the buffer so the trend line starts somewhere
        # sensible instead of at zero.
        phi = self.expand(Z)
        centered = y - self.y_center
        order = np.arange(Z.shape[0])
        for epoch in range(WARMUP_EPOCHS):
            self.rng.shuffle(order)
            try:
                self.sgd.partial_fit(phi[order], centered[order])
            except Exception:
                self.sgd = None
                break

        self.buffer_x = []
        self.buffer_y = []

    def _append(self, z: np.ndarray, y: float) -> None:
        """File one standardized batch in the cellar's memory."""
        if self.n_stored >= self.store.shape[0]:
            room = max(2 * self.store.shape[0], 128)
            grown = np.zeros((room, max(self.dim, 1)), dtype=float)
            grown[:self.n_stored] = self.store[:self.n_stored]
            self.store = grown
            grown_y = np.zeros(room, dtype=float)
            grown_y[:self.n_stored] = self.stored_y[:self.n_stored]
            self.stored_y = grown_y
        self.store[self.n_stored] = z
        self.stored_y[self.n_stored] = y
        self.n_stored += 1

    def _step(self, z: np.ndarray, y: float) -> None:
        """One gradient step: the new batch, plus a few remembered ones."""
        if self.sgd is None:
            return
        rows = [z]
        targets = [y - self.y_center]
        pool = self.n_stored - 1  # the new batch is already filed
        if pool > 0:
            take = REPLAY if REPLAY < pool else pool
            pick = self.rng.integers(0, pool, size=take)
            rows.extend(self.store[pick])
            targets.extend(self.stored_y[pick] - self.y_center)
        phi = self.expand(np.vstack(rows))
        try:
            self.sgd.partial_fit(phi, np.asarray(targets, dtype=float))
        except Exception:
            self.sgd = None  # fall back to memory and the house average


def _header_names(names: Sequence[Any]) -> List[str]:
    """The column names, whether handed the header alone or a whole table."""
    if names is None:
        return []
    items = list(names)
    if items and isinstance(items[0], (list, tuple)):
        items = list(items[0])  # someone passed rows; the header is rows[0]
    return [str(name).strip() for name in items]


# --------------------------------------------------------------------------
# the four answers
# --------------------------------------------------------------------------

def start(names: Sequence[Any]) -> _Online:
    """An empty model that knows only the header row.

    It has seen no batch, so it has no opinion yet; it does already know
    which column the panel fills in and which columns are the lab sheet,
    read off the names by step2's rules.
    """
    return _Online(names)


def learn(model: _Online, row: Sequence[Any]) -> _Online:
    """The model after one more scored batch, sharpened and not restarted.

    Only this batch is touched: the experts are first graded on it, then
    the gradient model takes a single step and the batch is filed in the
    cellar's memory.  Nothing is refitted over the season's history.  A
    row whose verdict is missing is simply not teachable and is passed
    over.  The same model object comes back, so callers may either keep
    their own reference or use the returned one.
    """
    if model is None:
        return model
    model.observe(row)
    return model


def predict(model: _Online, row: Sequence[Any]) -> float:
    """Predicted 'Quality+' for one batch, from what has been seen so far.

    The batch's own verdict column, if the row carries one, is ignored:
    the estimate comes from the lab sheet alone.  The answer is the
    error-weighted blend of the house average, the cellar's memory and
    the trend line, held inside the range of scores the panel has
    actually handed out.
    """
    if model is None:
        return 0.0
    return float(model.blend(row))


def worth(model: _Online, row: Sequence[Any]) -> bool:
    """True when this batch looks worth sending to the panel.

    The bar is the one the winemaker set: a predicted 'Quality+' of 6 or
    more.  Same prediction as predict(), so the two never disagree.
    """
    return bool(predict(model, row) >= WORTH_THRESHOLD)
