"""step4.py -- online learning for the winemaker's assistant.

The last two requests from the winemaker are answered here:

  * "As each new batch comes off the line, tell me right away whether it's
    worth sending to the panel."        ->  worth(model, row)
  * "Keep sharpening your sense of what makes a good batch as this
    season's scores come in, without starting over."
                                        ->  start(names) / learn(model, row)

Column naming convention is the same as in the earlier steps:

    "Name+"   goal, higher is better   (e.g. Quality+)
    "Name-"   goal, lower is better    (e.g. Alcohol-)
    "Name"    ordinary lab reading

As in :mod:`step2`, the panel score (``Quality+``) is what we predict and
everything else on the row -- the plain lab readings *and* the minimise
goal, because alcohol comes off the lab sheet rather than out of the
panel's mouth -- is used as input.

How the learning works
----------------------
``learn`` never refits.  The model is a ridge regression carried in its
*recursive* form: it keeps the running inverse covariance ``P`` of the
features it has seen and the weight vector ``w``, and one new scored batch
updates both in a single rank-one step (the classic recursive-least-squares
update).  After k batches the weights are mathematically identical to a
ridge fit on all k batches -- so nothing is forgotten and nothing is
recomputed; the cost per batch is O(d^2) with d fixed, not O(k).

To let the fit bend rather than only tilt, the lab sheet is expanded into
a fixed random-Fourier feature map (an approximation of an RBF kernel) on
top of the standardised readings.  The map needs a sense of each reading's
scale, so the first :data:`WARMUP_ROWS` scored batches are held in a small
buffer; the moment there are enough of them the scales are frozen, the map
is drawn once from a seeded generator, and the buffered batches are fed
through the same one-at-a-time update.  From then on every call to
``learn`` is a single rank-one step.  Until then ``predict`` answers with
the running mean score, which is the best available guess.

Cost
----
1279 ``learn`` calls at roughly 150k floating-point operations each, and
~4000 ``predict`` calls at a small matrix-vector product each: well under
a second in total, far inside the 90 second budget.
"""

from __future__ import annotations

import numpy as np

import step1
import step2

RANDOM_STATE = step2.RANDOM_STATE

# "Worth sending to the panel" means a predicted score of 6 or better.
WORTH_THRESHOLD = 6.0

# Scored batches held back before the feature map's scales are frozen.
WARMUP_ROWS = 40

# Width of the random-Fourier expansion of the lab sheet.
N_RANDOM_FEATURES = 200

# Ridge penalty, i.e. the prior that says "no weight is large until the
# batches say so".  It is what keeps the early predictions sane.
RIDGE = 1.0

# The intercept is given an almost flat prior: the average score should be
# learned from the first batch or two rather than shrunk towards zero.
INTERCEPT_PRIOR = 1e6

# A standardised reading further out than this is a mis-keyed cell far more
# often than a real wine, and is pulled back so it cannot dominate the map.
Z_CLIP = 8.0


class OnlineModel:
    """A panel-score model that is grown one scored batch at a time."""

    def __init__(self, names):
        self.header = [str(name) for name in (names or [])]
        self.target = step2._target_index(self.header) if self.header else 0
        self.features = step2._feature_indices(self.header, self.target)
        self.n_features = len(self.features)

        # Running statistics of the lab readings (Welford), used for the
        # scales of the feature map and to fill in blank cells.
        self.n_seen = 0
        self.mean = np.zeros(self.n_features, dtype=float)
        self.m2 = np.zeros(self.n_features, dtype=float)

        # Running statistics of the panel score.
        self.n_scored = 0
        self.y_sum = 0.0
        self.y_low = None
        self.y_high = None

        # Warm-up buffer, emptied once the feature map exists.
        self.buffer = []

        # The frozen feature map and the recursive ridge fit.
        self.center = None
        self.scale = None
        self.projection = None
        self.offset = None
        self.n_rff = 0
        self.w = None
        self.P = None

    # -- reading one row -------------------------------------------------

    def _label(self, row):
        """(row aligned to the training header, its panel score or None)."""
        aligned = step2._align(list(row), self.header, self.target)
        return aligned, step2._value(aligned, self.target, None)

    def _readings(self, aligned):
        """The lab sheet as a vector, blanks filled with the typical value."""
        fill = self.center if self.center is not None else self.mean
        if self.n_features == 0:
            return np.zeros(0, dtype=float)
        return np.asarray(
            [step2._value(aligned, j, float(fill[k])) for k, j in enumerate(self.features)],
            dtype=float,
        )

    def _observe(self, x):
        """Fold one lab sheet into the running mean/variance."""
        self.n_seen += 1
        delta = x - self.mean
        self.mean += delta / self.n_seen
        self.m2 += delta * (x - self.mean)

    # -- the feature map, drawn once ------------------------------------

    def _initialise(self):
        """Freeze the scales, draw the random features, replay the buffer."""
        spread = np.sqrt(self.m2 / max(self.n_seen - 1, 1))
        self.center = self.mean.copy()
        self.scale = np.where(np.isfinite(spread) & (spread > 1e-9), spread, 1.0)

        self.n_rff = N_RANDOM_FEATURES if self.n_features > 0 else 0
        if self.n_rff:
            rng = np.random.default_rng(RANDOM_STATE)
            # RBF kernel width scaled to the dimension: after standardising,
            # two unrelated batches sit about sqrt(2 * n_features) apart.
            gamma = 0.5 / self.n_features
            self.projection = rng.normal(
                0.0, np.sqrt(2.0 * gamma), size=(self.n_features, self.n_rff)
            )
            self.offset = rng.uniform(0.0, 2.0 * np.pi, size=self.n_rff)

        dim = 1 + self.n_features + self.n_rff
        self.w = np.zeros(dim, dtype=float)
        prior = np.full(dim, 1.0 / RIDGE, dtype=float)
        prior[0] = INTERCEPT_PRIOR
        self.P = np.diag(prior)

        buffered, self.buffer = self.buffer, []
        for x, y in buffered:
            self._update(self._design(x), y)

    def _design(self, x):
        """Intercept, standardised readings, random-Fourier expansion."""
        z = np.clip((x - self.center) / self.scale, -Z_CLIP, Z_CLIP)
        row = np.empty(1 + self.n_features + self.n_rff, dtype=float)
        row[0] = 1.0
        if self.n_features:
            row[1 : 1 + self.n_features] = z
        if self.n_rff:
            row[1 + self.n_features :] = np.cos(z @ self.projection + self.offset) * np.sqrt(
                2.0 / self.n_rff
            )
        return row

    # -- the recursive ridge update -------------------------------------

    def _update(self, row, y):
        """One rank-one step: the exact ridge fit, one batch wiser."""
        spread = self.P @ row
        denominator = 1.0 + float(row @ spread)
        if not np.isfinite(denominator) or denominator <= 0.0:
            return
        gain = spread / denominator
        residual = y - float(row @ self.w)
        if not np.isfinite(residual):
            return
        self.w = self.w + gain * residual
        self.P = self.P - np.outer(gain, spread)
        # Round-off slowly breaks the symmetry of P; restoring it each step
        # keeps a few thousand updates as stable as the first one.
        self.P = 0.5 * (self.P + self.P.T)

    # -- public behaviour ------------------------------------------------

    def learn_row(self, row):
        """See one more scored batch.  Unscored rows teach us nothing."""
        if not self.header:
            return self
        aligned, y = self._label(row)
        if y is None or not np.isfinite(y):
            return self

        x = self._readings(aligned)
        self._observe(x)

        self.n_scored += 1
        self.y_sum += float(y)
        self.y_low = float(y) if self.y_low is None else min(self.y_low, float(y))
        self.y_high = float(y) if self.y_high is None else max(self.y_high, float(y))

        if self.w is None:
            self.buffer.append((x, float(y)))
            if self.n_seen >= WARMUP_ROWS:
                self._initialise()
        else:
            self._update(self._design(x), float(y))
        return self

    @property
    def default(self):
        """Best guess with no fit yet: the mean score seen so far."""
        return self.y_sum / self.n_scored if self.n_scored else 0.0

    def _clip(self, value):
        """The panel never awards a score outside its own range; nor do we."""
        if self.y_low is None:
            return float(value)
        return float(min(max(value, self.y_low), self.y_high))

    def predict_row(self, row):
        aligned, _ = self._label(row)
        default = self.default
        if self.w is None:
            return self._clip(default)
        value = float(self._design(self._readings(aligned)) @ self.w)
        if not np.isfinite(value):
            value = default
        return self._clip(value)


# --------------------------------------------------------------------------
# "an empty model that knows only the header row"
# --------------------------------------------------------------------------

def start(names):
    """A model that has seen no batches, only the column names."""
    return OnlineModel(names)


# --------------------------------------------------------------------------
# "keep sharpening as this season's scores come in, without starting over"
# --------------------------------------------------------------------------

def learn(model, row):
    """Fold one scored batch into ``model`` and hand the model back.

    The update is rank-one: no earlier batch is looked at again and nothing
    is refitted, yet the weights match a ridge fit over every batch seen.
    """
    if model is None:
        return model
    return model.learn_row(row)


# --------------------------------------------------------------------------
# "estimate the score" / "is it worth sending to the panel?"
# --------------------------------------------------------------------------

def predict(model, row):
    """Predicted panel score (``Quality+``) from this batch's lab sheet.

    Any score already sitting on ``row`` is ignored.  Before the model has
    seen enough batches to fit anything, this is the mean score so far.
    """
    if model is None:
        return 0.0
    return float(model.predict_row(row))


def worth(model, row):
    """True when the batch is predicted to score 6 or better.

    Note that a regression predicts towards the middle, so a batch has to
    look clearly good -- not merely above average -- to clear 6; that is
    the intended reading of "worth the panel's time".
    """
    if model is None:
        return False
    return bool(predict(model, row) >= WORTH_THRESHOLD - 1e-9)
