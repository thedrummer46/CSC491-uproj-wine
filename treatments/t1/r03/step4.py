"""Step 4: judge each batch as it comes off the line, and keep learning.

Data layout (the same as steps 1-3):

    names    -> header, a list of column-name strings
    row       -> one list of numbers per batch

A column name ending in ``+`` is a goal to maximise, one ending in ``-`` a
goal to minimise; every other column is a plain lab reading.

Two requests are answered:

* ``predict(model, row)`` / ``worth(model, row)`` -- a verdict on a batch the
  moment its lab sheet exists, so the winemaker knows whether it is worth the
  panel's time (predicted ``Quality+`` of 6 or more).
* ``start`` / ``learn``   -- the model sharpens itself as this season's panel
  scores arrive, one batch at a time, never refitting from scratch.

How "without starting over" is honoured
---------------------------------------
Everything the model knows is kept as *running totals*: the count, the sum of
each reading, the sum of every pair of readings, and the sum of each reading
against the panel score.  One new batch adds itself to those totals in
O(d^2) arithmetic -- 121 additions for this sheet -- and no past batch is
ever revisited.  The ridge weights are read out of the totals by a single
12x12 solve, done lazily: the solve happens at most once after each new
batch, and the 320-batch prediction sweeps reuse the cached weights.

A bounded sample of past batches (``NEIGHBOUR_CAP``, kept by reservoir
sampling so it stays an unbiased picture of the season) also supports a
distance-weighted nearest-neighbour estimate, because quality often tracks
"sheets that look like this one" better than any straight line does.

Which learner to trust is itself learned online, and honestly: before a new
batch is folded into the totals, every candidate -- each ridge penalty, each
neighbourhood size, and each pairing of the two -- is asked to predict it.
The running (recency-discounted) absolute error of each candidate decides who
answers the next question.  Every one of those predictions is made by a model
that has not yet seen the batch, so nothing is scored on its own data.

Cost
----
Per ``learn``: one lazy solve per ridge penalty (~1 ms all told) plus one pass
over the neighbour sample.  Per ``predict``: one cached-weight dot product and
one pass over the neighbour sample (~0.3 ms).  The stated workload -- 1279
``learn`` calls and ~4,000 ``predict`` calls -- lands in a couple of seconds,
well inside the 90-second budget.
"""

import heapq
import math
import random

import step2

#: A batch is worth the panel's time at this predicted score or better.
WORTH_THRESHOLD = 6.0

#: Ridge penalties offered to the online chooser.  The penalty actually used
#: is ``lam * (1 + n / PENALTY_REF)``: the scaled Gram diagonal grows like
#: ``n``, so a fixed penalty would fade to nothing as the season fills up.
#: Scaling it keeps the amount of shrinkage steady, while the constant term
#: keeps the first handful of batches from fitting themselves exactly.
LAMBDAS = (0.1, 1.0, 10.0, 100.0)
PENALTY_REF = 100.0

#: Neighbourhood sizes offered to the online chooser.
K_CANDIDATES = (1, 5, 15)

#: Past batches kept for the neighbour estimate (bounded, so a long season
#: cannot slow the per-batch cost down).
NEIGHBOUR_CAP = 256

#: Weight given to older prequential errors, per batch.  ~0.999 remembers a
#: few hundred batches, so a candidate that only works early loses its claim.
DECAY = 0.999

#: Batches of honest online scoring needed before the chooser is believed.
MIN_HISTORY = 30

#: Used until the chooser has evidence: a mildly penalised ridge.
DEFAULT_CHOICE = ("ridge", 10.0, None)

#: Below this many scored batches there is nothing to fit; the running mean
#: of the panel scores is the best available answer.
MIN_FIT_ROWS = 4

SEED = 4242
_TINY = 1e-12


# ---------------------------------------------------------------- the model


class _Online(object):
    """A model that grows one batch at a time.

    Reuses step 2's reading of the header (which column is ``Quality+``,
    which columns are usable inputs) and of a single cell, so the four steps
    can never disagree about what is being predicted from what.
    """

    def __init__(self, names):
        self.header = [str(name) for name in (names or [])]
        self.target = step2._target_index(self.header) if self.header else None
        if self.target is None:
            self.columns = []
        else:
            self.columns = step2._input_indices(self.header, self.target)
        d = len(self.columns)
        self.d = d

        # --- the running totals: everything the model remembers -----------
        self.n = 0
        self.sum_x = [0.0] * d
        self.sum_xx = [[0.0] * d for _ in range(d)]  # upper triangle filled
        self.sum_xy = [0.0] * d
        self.sum_y = 0.0
        self.low = None
        self.high = None

        # --- bounded, unbiased sample of past batches, for the neighbours --
        self.points = []
        self.seen = 0
        self.rng = random.Random(SEED)

        # --- lazily derived quantities -------------------------------------
        self.dirty = True
        self.fits = {}
        self.mean_y = 0.0
        self.mu = [0.0] * d
        self.sd = [1.0] * d
        self.inv_sd = [1.0] * d

        # --- the online contest between candidate learners -----------------
        self.candidates = (
            [("ridge", lam, None) for lam in LAMBDAS]
            + [("knn", None, k) for k in K_CANDIDATES]
            + [("blend", lam, k) for lam in LAMBDAS for k in K_CANDIDATES]
        )
        self.rank = dict((cand, i) for i, cand in enumerate(self.candidates))
        self.errors = dict((cand, [0.0, 0.0]) for cand in self.candidates)
        self.history = 0

    # ------------------------------------------------------------ readings

    def _raw(self, row):
        """The input readings of one batch, missing ones filled in.

        A gap is filled with the running mean of that reading, which is the
        model's current best guess at it; with no batches seen yet there is
        nothing to guess, so the gap becomes 0.0 (and the centring below
        turns it into "no information").
        """
        out = []
        for k, index in enumerate(self.columns):
            value = step2._value(row, index)
            if value is None:
                value = self.mu[k] if self.n else 0.0
            out.append(value)
        return out

    def _clip(self, value):
        """The panel cannot score outside the range it has ever used."""
        if self.low is not None and value < self.low:
            return self.low
        if self.high is not None and value > self.high:
            return self.high
        return value

    # ------------------------------------------------- reading out the fit

    def _fit(self):
        """Derive the ridge weights from the running totals, once per batch.

        Centring and scaling are done here, analytically, from the sums --
        there is no pass over past batches.  The centred, scaled Gram matrix
        is the same one a from-scratch fit would build.
        """
        if not self.dirty:
            return
        self.dirty = False
        n = self.n
        d = self.d
        self.fits = {}
        if n:
            self.mean_y = self.sum_y / float(n)
            self.mu = [s / float(n) for s in self.sum_x]
        if n < MIN_FIT_ROWS or d == 0:
            return

        sd = []
        for a in range(d):
            var = self.sum_xx[a][a] / float(n) - self.mu[a] * self.mu[a]
            sd.append(math.sqrt(var) if var > _TINY else 1.0)
        self.sd = sd
        self.inv_sd = [1.0 / s for s in sd]

        base = [[0.0] * d for _ in range(d)]
        for a in range(d):
            for b in range(a, d):
                cov = self.sum_xx[a][b] - n * self.mu[a] * self.mu[b]
                value = cov * self.inv_sd[a] * self.inv_sd[b]
                base[a][b] = value
                base[b][a] = value
        rhs = [
            (self.sum_xy[a] - n * self.mu[a] * self.mean_y) * self.inv_sd[a]
            for a in range(d)
        ]

        strength = 1.0 + n / PENALTY_REF
        for lam in LAMBDAS:
            gram = [list(row) for row in base]
            penalty = lam * strength
            for a in range(d):
                gram[a][a] += penalty
            weights = step2._solve(gram, rhs)
            self.fits[lam] = weights if weights is not None else [0.0] * d

    # ------------------------------------------------------------ learners

    def _ridge_value(self, lam, raw):
        weights = self.fits.get(lam)
        if weights is None:
            return self.mean_y
        total = self.mean_y
        mu = self.mu
        inv = self.inv_sd
        for k in range(self.d):
            w = weights[k]
            if w:
                total += w * (raw[k] - mu[k]) * inv[k]
        return total

    def _knn_values(self, raw):
        """Distance-weighted neighbour averages, one per candidate ``k``.

        Distances are taken on the standardised readings, so no single
        wide-ranging reading decides who counts as similar.
        """
        points = self.points
        if not points:
            return {}
        inv = self.inv_sd
        d = self.d
        nearest = heapq.nsmallest(
            min(max(K_CANDIDATES), len(points)),
            (
                (
                    sum(
                        ((vector[k] - raw[k]) * inv[k]) ** 2
                        for k in range(d)
                    ),
                    score,
                )
                for vector, score in points
            ),
            key=lambda pair: pair[0],
        )

        out = {}
        weight_sum = 0.0
        value_sum = 0.0
        for taken, (d2, score) in enumerate(nearest, start=1):
            weight = 1.0 / (math.sqrt(d2) + 1e-6)
            weight_sum += weight
            value_sum += weight * score
            out[taken] = value_sum / weight_sum
        limit = len(nearest)
        return dict((k, out[min(k, limit)]) for k in K_CANDIDATES)

    def _all_values(self, raw):
        """Every candidate's answer for one batch, clipped to the seen range."""
        self._fit()
        ridge = dict((lam, self._ridge_value(lam, raw)) for lam in LAMBDAS)
        near = self._knn_values(raw)
        values = {}
        for cand in self.candidates:
            name, lam, k = cand
            if name == "ridge":
                value = ridge[lam]
            elif name == "knn":
                if k not in near:
                    continue
                value = near[k]
            else:
                if k not in near:
                    continue
                value = (ridge[lam] + near[k]) / 2.0
            values[cand] = self._clip(value)
        return values

    # --------------------------------------------------------- the chooser

    def _choice(self):
        """The candidate with the lowest recent out-of-sample error."""
        if self.history < MIN_HISTORY:
            return DEFAULT_CHOICE
        best = None
        for cand in self.candidates:
            total, weight = self.errors[cand]
            if weight <= 0.0:
                continue
            key = (total / weight, self.rank[cand])
            if best is None or key < best[0]:
                best = (key, cand)
        return best[1] if best is not None else DEFAULT_CHOICE

    # ------------------------------------------------------------ the pass

    def observe(self, row):
        """Fold one scored batch into the totals, scoring it honestly first."""
        if self.target is None or row is None:
            return
        truth = step2._value(row, self.target)
        if truth is None:
            return  # no panel verdict: nothing to learn from this sheet

        raw = self._raw(row)

        # Prequential scoring: every candidate answers *before* the batch is
        # learned from, so the contest costs no held-out data.
        if self.n:
            for cand, value in self._all_values(raw).items():
                record = self.errors[cand]
                record[0] = record[0] * DECAY + abs(value - truth)
                record[1] = record[1] * DECAY + 1.0
            self.history += 1

        self.n += 1
        self.sum_y += truth
        for a in range(self.d):
            xa = raw[a]
            self.sum_x[a] += xa
            self.sum_xy[a] += xa * truth
            srow = self.sum_xx[a]
            for b in range(a, self.d):
                srow[b] += xa * raw[b]
        if self.low is None or truth < self.low:
            self.low = truth
        if self.high is None or truth > self.high:
            self.high = truth

        # Reservoir sampling: the kept sample stays a uniform picture of the
        # whole season, however long the season runs.
        self.seen += 1
        if len(self.points) < NEIGHBOUR_CAP:
            self.points.append((raw, truth))
        else:
            slot = self.rng.randrange(self.seen)
            if slot < NEIGHBOUR_CAP:
                self.points[slot] = (raw, truth)

        self.dirty = True

    # ------------------------------------------------------------ verdicts

    def estimate(self, row):
        """Predicted ``Quality+`` for one batch, from what has been seen."""
        if self.target is None or self.n == 0 or row is None:
            return 0.0
        self._fit()
        if self.n < MIN_FIT_ROWS or self.d == 0:
            return float(self._clip(self.mean_y))

        raw = self._raw(row)
        name, lam, k = self._choice()
        if name == "ridge":
            value = self._ridge_value(lam, raw)
        else:
            near = self._knn_values(raw)
            if k not in near:
                value = self._ridge_value(lam if lam is not None else LAMBDAS[0], raw)
            elif name == "knn":
                value = near[k]
            else:
                value = (self._ridge_value(lam, raw) + near[k]) / 2.0
        return float(self._clip(value))


# ---------------------------------------------------------------- answers


def start(names):
    """An empty model that knows only the header row ``names``.

    It has seen no batches, so it has no opinions yet: ``predict`` returns
    0.0 and ``worth`` says no until the first scored batch arrives.
    """
    return _Online(names)


def learn(model, row):
    """The model after seeing one more scored batch.

    ``row`` is a full lab sheet including its goals; only its ``Quality+`` is
    taken as the answer, the rest as the question.  The batch is added to the
    running totals -- nothing is refitted from the raw history, and no past
    batch is looked at again -- and the same model object is returned so a
    long season costs no copying.
    """
    if model is None:
        return model
    model.observe(row)
    return model


def predict(model, row):
    """Predicted ``Quality+`` for one batch, from what the model has seen."""
    if model is None:
        return 0.0
    return model.estimate(row)


def worth(model, row):
    """True if this batch looks worth sending to the panel.

    "Worth it" is a predicted ``Quality+`` of 6 or more -- the call the
    winemaker asked for, made on the lab sheet alone, the moment the batch
    comes off the line.
    """
    return predict(model, row) >= WORTH_THRESHOLD - 1e-9
