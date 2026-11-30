"""Step 4: on-line judging for the winemaker's assistant.

Two last requests from the cellar:

* "As each new batch comes off the line, tell me right away whether it's
  worth sending to the panel."  -> ``worth(model, row)``
* "Keep sharpening your sense of what makes a good batch as this season's
  scores come in, without starting over."  -> ``learn(model, row)``

So this step is not a model that is fitted once and consulted; it is a model
that is *always* mid-season.  Every scored batch that comes back from the
panel is folded into what the assistant already believes with a single
update, and the next batch off the line can be judged immediately.

Three things learn at once, and the assistant trusts whichever of them has
been calling this season correctly:

* the **house average** -- the running typical score, which is what an honest
  assistant says before it has seen enough to say anything else;
* a **linear reader** of the lab sheet, which picks up the plain trends (less
  volatile acidity is better, and so on) from very few batches;
* a **curved reader** -- the same kind of linear machinery over a fixed random
  Fourier expansion of the readings, which is a kernel in disguise and so can
  pick up thresholds and interactions once enough batches have arrived.

The last two learn the *residual* from the house average, which is why they
are useful almost immediately: they start at "nothing to add" rather than
having to discover that good wine scores about six.  The three are combined
by their own track record on this season's batches -- each one is scored on
the batch *before* it is allowed to learn from it, so the track record is
earned on unseen wine -- and a reader that drifts simply loses its say.

Only the lab readings are read off the sheet, never another goal column, the
same rule as step 2: judging a batch before the panel sits means judging it
from what the cellar can actually measure.

Cost: one ``learn`` is two single-sample updates, one ``predict`` is two
forward passes over at most a few hundred features.  Across a whole split
(1279 updates and ~4,000 predictions) that is a fraction of a second, far
inside the 90 second budget, and nothing is ever refitted from scratch -- the
only replay is a one-off pass over the first handful of batches, held back
until there is enough of them to standardise a lab reading at all.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.kernel_approximation import RBFSampler
from sklearn.linear_model import SGDRegressor

import step1
import step2

# "Worth sending to the panel" as the winemaker defined it.
WORTH_THRESHOLD = 6.0
WORTH_TOLERANCE = 1e-9

# Nothing scored yet: the assistant has no opinion to offer.
NO_SCORE_YET = 0.0

# A lab reading cannot be standardised from one batch; hold the first few
# back, then feed them in once there is a spread to measure them against.
WARMUP_ROWS = 10

# A freak reading should not be allowed to throw the readers off course.
CLIP_Z = 5.0

# Size of the random Fourier expansion behind the curved reader.
RBF_COMPONENTS = 200

# Step sizes.  A standardised lab sheet has squared length about one per
# reading, the random expansion about one in total, so the curved reader
# needs the larger step to move at the same pace.
LINEAR_ETA0 = 0.02
RBF_ETA0 = 0.2
RIDGE = 1e-4

# How the readers' track records are kept: recent batches count for more
# (this season can drift), and a quarter-point edge in average error roughly
# triples a reader's say.
TRUST_DISCOUNT = 0.99
TRUST_SHARPNESS = 4.0

EPS = 1e-12
RANDOM_STATE = step2.RANDOM_STATE


def _as_float(value):
    return step1._as_float(value)


class _Scaler:
    """Running mean and spread of every lab reading, one batch at a time.

    Welford's method, kept per column so a batch with one unreadable figure
    still teaches us about its other readings.
    """

    def __init__(self, width):
        self.width = width
        self.counts = np.zeros(width, dtype=float)
        self.mean = np.zeros(width, dtype=float)
        self.m2 = np.zeros(width, dtype=float)
        self._cached_sd = None

    def observe(self, x):
        known = np.isfinite(x)
        if not known.any():
            return
        self.counts[known] += 1.0
        delta = x[known] - self.mean[known]
        self.mean[known] += delta / self.counts[known]
        self.m2[known] += delta * (x[known] - self.mean[known])
        self._cached_sd = None

    def _sd(self):
        if self._cached_sd is None:
            spread = np.sqrt(
                np.where(
                    self.counts > 1.0,
                    self.m2 / np.maximum(self.counts - 1.0, 1.0),
                    0.0,
                )
            )
            # A column we have not seen vary yet is left on its own scale.
            self._cached_sd = np.where(spread > EPS, spread, 1.0)
        return self._cached_sd

    def scale(self, x):
        """Standardised readings, with a missing one read as typical."""
        filled = np.where(np.isfinite(x), x, self.mean)
        return np.clip((filled - self.mean) / self._sd(), -CLIP_Z, CLIP_Z)


class _Reader:
    """One opinion about how far a batch sits from the house average.

    ``estimator`` is None for the house average itself, which has nothing to
    add and nothing to learn -- it is the floor the other readers have to beat.
    """

    def __init__(self, name, estimator=None, mapper=None):
        self.name = name
        self.estimator = estimator
        self.mapper = mapper
        self.ready = False
        self.loss = 0.0
        self.weight = 0.0

    def _features(self, z):
        row = z.reshape(1, -1)
        return row if self.mapper is None else self.mapper.transform(row)

    def residual(self, z):
        if self.estimator is None or not self.ready:
            return 0.0
        try:
            value = float(self.estimator.predict(self._features(z))[0])
        except Exception:
            return 0.0
        return value if math.isfinite(value) else 0.0

    def update(self, z, residual):
        if self.estimator is None:
            return
        try:
            self.estimator.partial_fit(
                self._features(z), np.asarray([residual], dtype=float)
            )
            self.ready = True
        except Exception:
            return
        self._steady()

    def _steady(self):
        """Undo a divergent step rather than carry a broken reader forward."""
        coefficients = getattr(self.estimator, "coef_", None)
        intercept = getattr(self.estimator, "intercept_", None)
        bad = coefficients is not None and not np.isfinite(coefficients).all()
        bad = bad or (intercept is not None and not np.isfinite(intercept).all())
        if bad:
            coefficients[:] = 0.0
            if intercept is not None:
                intercept[:] = 0.0
            self.loss = 0.0


def _linear_reader():
    return _Reader(
        "linear",
        SGDRegressor(
            loss="squared_error",
            penalty="l2",
            alpha=RIDGE,
            learning_rate="invscaling",
            eta0=LINEAR_ETA0,
            power_t=0.25,
            fit_intercept=True,
            shuffle=False,
            random_state=RANDOM_STATE,
        ),
    )


def _curved_reader(width):
    mapper = RBFSampler(
        # A sensible bandwidth for a standardised sheet: squared distances
        # between two batches run about one per reading.
        gamma=1.0 / float(max(width, 1)),
        n_components=RBF_COMPONENTS,
        random_state=RANDOM_STATE,
    )
    # RBFSampler draws its projection at random; it needs the width of a lab
    # sheet, not any actual batch, so this is not learning from data.
    mapper.fit(np.zeros((1, width), dtype=float))
    return _Reader(
        "curved",
        SGDRegressor(
            loss="squared_error",
            penalty="l2",
            alpha=RIDGE,
            learning_rate="invscaling",
            eta0=RBF_ETA0,
            power_t=0.25,
            fit_intercept=True,
            shuffle=False,
            random_state=RANDOM_STATE,
        ),
        mapper,
    )


class _Model:
    """What the assistant believes after a run of scored batches."""

    def __init__(self, header, target_index, feature_indices):
        self.header = header
        self.target_index = target_index
        self.feature_indices = list(feature_indices)
        self.width = len(self.feature_indices)
        self.scaler = _Scaler(self.width)

        self.readers = [_Reader("average")]
        if self.width:
            self.readers.append(_linear_reader())
            self.readers.append(_curved_reader(self.width))
        self.readers[0].weight = 1.0

        self.seen = 0            # scored batches folded in
        self.centre = 0.0        # running typical score
        self.lowest = None
        self.highest = None
        self.trust_mass = 0.0    # discounted count behind the track records
        self.waiting = []        # the first few batches, held for warm-up

    # -- reading a batch -------------------------------------------------

    def readings(self, row):
        if not self.width:
            return np.zeros(0, dtype=float)
        return step2._design_matrix([row], self.feature_indices)[0]

    def score_of(self, row):
        if self.target_index is None or self.target_index >= len(row):
            return None
        return _as_float(row[self.target_index])

    # -- answering -------------------------------------------------------

    def _settle(self, value):
        """Keep an answer inside the range of scores actually awarded."""
        if not math.isfinite(value):
            return self.centre
        if self.lowest is not None:
            value = min(max(value, self.lowest), self.highest)
        return float(value)

    def opinions(self, z):
        return [self._settle(self.centre + r.residual(z)) for r in self.readers]

    def blend(self, z):
        total = 0.0
        share = 0.0
        for reader, opinion in zip(self.readers, self.opinions(z)):
            total += reader.weight * opinion
            share += reader.weight
        if share <= EPS:
            return self._settle(self.centre)
        return self._settle(total / share)

    # -- learning --------------------------------------------------------

    def _rate(self, z, truth):
        """Score every reader on this batch, before any of them learns it."""
        for reader, opinion in zip(self.readers, self.opinions(z)):
            reader.loss = TRUST_DISCOUNT * reader.loss + (opinion - truth) ** 2
        self.trust_mass = TRUST_DISCOUNT * self.trust_mass + 1.0

        average = [r.loss / max(self.trust_mass, EPS) for r in self.readers]
        best = min(average)
        weights = [math.exp(-TRUST_SHARPNESS * (loss - best)) for loss in average]
        spread = sum(weights)
        for reader, weight in zip(self.readers, weights):
            reader.weight = weight / spread if spread > EPS else 1.0

    def _note_score(self, truth):
        self.seen += 1
        self.centre += (truth - self.centre) / float(self.seen)
        self.lowest = truth if self.lowest is None else min(self.lowest, truth)
        self.highest = truth if self.highest is None else max(self.highest, truth)

    def absorb(self, row):
        """Fold one scored batch in with a single update per reader."""
        x = self.readings(row)
        truth = self.score_of(row)

        if self.width:
            self.scaler.observe(x)
        if truth is None:
            # No panel score on this sheet: there is nothing to learn from it
            # beyond what its readings say about the cellar's usual range.
            return self

        z = self.scaler.scale(x) if self.width else x
        if self.seen:
            self._rate(z, truth)
        self._note_score(truth)

        if not self.width:
            return self

        if self.waiting is not None:
            self.waiting.append((x, truth))
            if len(self.waiting) < WARMUP_ROWS:
                return self
            # Enough spread to standardise by: feed the held-back batches in
            # once, in order, then stay on-line for good.
            held, self.waiting = self.waiting, None
            for past_x, past_truth in held:
                past_z = self.scaler.scale(past_x)
                for reader in self.readers:
                    reader.update(past_z, past_truth - self.centre)
            return self

        for reader in self.readers:
            reader.update(z, truth - self.centre)
        return self


def start(names):
    """An empty model that knows only the header row.

    It has seen no batches, so it has no opinion yet; it does already know
    which column the panel's score lands in and which columns are lab
    readings it is allowed to read (step 2's rule: goals are never inputs).
    """
    header = [str(name) for name in (names or [])]
    if not header:
        return _Model(header, None, [])
    target_index = step2._target_index(header)
    feature_indices = step2._feature_indices(header, target_index)
    return _Model(header, target_index, feature_indices)


def learn(model, row):
    """The model after one more scored batch, folded in without starting over.

    One update per reader on this batch alone -- no stored history is revisited
    and no reader is refitted -- so the cost of a season is flat in the number
    of batches.  The returned model is the same object, now a little wiser.
    """
    if model is None:
        return model
    try:
        return model.absorb(list(row))
    except Exception:
        # A malformed sheet must never cost the cellar its season's learning.
        return model


def predict(model, row):
    """Predicted Quality+ for one batch, from everything seen so far.

    The readers' opinions, weighted by how well each has been calling this
    season, and held inside the range of scores the panel has actually given.
    Before the first scored batch arrives there is nothing to go on, and the
    honest answer is 0.0.
    """
    if model is None or not model.seen:
        return NO_SCORE_YET
    try:
        x = model.readings(row)
        z = model.scaler.scale(x) if model.width else x
        return float(model.blend(z))
    except Exception:
        return float(model.centre)


def worth(model, row):
    """Whether this batch is worth the panel's time: a predicted 6 or better.

    Answered from the lab sheet the moment the batch comes off the line, with
    whatever the assistant has learned this season up to that point.
    """
    return bool(predict(model, row) >= WORTH_THRESHOLD - WORTH_TOLERANCE)


def report(model):
    """Plain-language note on where the model currently stands.

    Not required by the cellar, but it is what the winemaker will ask next:
    how many batches it has learned from, the house average it falls back on,
    and which reader it is listening to.
    """
    if model is None:
        return {"batches_learned": 0}
    mass = max(model.trust_mass, EPS)
    return {
        "batches_learned": model.seen,
        "house_average": float(model.centre),
        "scores_seen": (model.lowest, model.highest),
        "trust": {r.name: round(float(r.weight), 3) for r in model.readers},
        "typical_error": {
            r.name: round(math.sqrt(max(r.loss / mass, 0.0)), 3)
            for r in model.readers
        }
        if model.seen > 1
        else {},
    }
