"""Step 9: flag the lab sheets that look wrong, and the batches we have never seen.

Data layout (the same as steps 1-8):

    rows[0]  -> header, a list of column-name strings
    rows[1:] -> one list of numbers per batch

A column name ending in ``+`` is a goal to maximise, one ending in ``-`` a
goal to minimise; every other column is a plain lab reading.

Two requests are answered:

* ``odd(train, row)``   -- True if this lab sheet looks *wrong*: a typo, a
  sensor that has died, or a reading that cannot be squared with the rest of
  the same sheet.
* ``novel(train, row)`` -- True if this batch is unlike anything in ``train``,
  so a prediction for it is an extrapolation and should not be trusted.

The two questions are deliberately kept apart
---------------------------------------------
They feel similar and are not.  A sheet is *odd* when the paperwork is
suspect -- one cell disagrees with the cellar or with its own neighbours on
the same sheet -- and the right response is to re-run the sample.  A batch is
*novel* when the sheet is perfectly believable but describes a wine the
cellar has never made, and the right response is to keep the sheet and
distrust the number the assistant puts on it.  A typo is usually both; a
genuinely new style of wine should be only the second.  So ``odd`` looks at
single cells (and at each cell given the others on that sheet), while
``novel`` looks at the batch as a whole against the cellar's spread.

What counts as a readable sheet
-------------------------------
Every column except the panel score is treated as part of the lab sheet,
including the other goal (``Alcohol-``), because alcohol is measured on the
bench and can be mistyped like anything else.  ``Quality+`` itself is never
checked and never used: it is the panel's verdict, it is unknown for a batch
still in tank, and step 2 is the module that predicts it.

A plain bench reading that is missing or unreadable is a hard fault on its
own -- that is what a dead sensor looks like.  An unreadable *goal* cell is
not: goals are legitimately unknown before the panel tastes (step 5 hands
them over as ``'?'``), so those cells are skipped rather than blamed.

How "looks wrong" is decided
----------------------------
Three signals, any one of which flags the sheet:

1. *Impossible* -- a reading at or below zero on a bench whose every past
   batch read strictly positive, or a negative reading where the cellar has
   never gone below zero, or a plain reading that did not arrive at all.
   These need no statistics: they are not measurements.
2. *Out of scale* -- the reading's distance from the cellar's median in
   robust (median-absolute-deviation) units.  A misplaced decimal point moves
   a reading by tens of these; ordinary cellar variation moves it by two or
   three.  The MAD is used rather than the standard deviation precisely
   because a few bad sheets must not be allowed to widen the ruler that is
   meant to catch them.
3. *Does not fit its own sheet* -- each reading is predicted from the other
   readings on the same sheet by a small ridge regression, and the residual is
   measured against the spread of that column's residuals across the cellar.
   This is the signal that catches the plausible-looking typo: a density that
   is ordinary on its own but impossible next to this batch's sugar and
   alcohol, or a total SO2 below its own free SO2.

How "unlike anything we've made" is decided
-------------------------------------------
Two complementary views of the cellar, again either one is enough:

* *Nothing nearby* -- the mean distance to the ``K_NOVEL`` nearest past
  batches in standardised readings.  This is a local density test: it fires
  when a batch sits in a hole in the cellar's record even if every single
  reading is inside its usual range.
* *Off the manifold* -- the Mahalanobis distance from the cellar's centre,
  which accounts for how the readings move together.  A batch can be
  unremarkable on every bench taken one at a time and still be a combination
  nobody has ever made; only a correlation-aware distance sees that.
* Plus one plain check: a reading well beyond the extremes the cellar has
  ever recorded is, by definition, unlike anything made before.

Where the thresholds come from
------------------------------
Not from constants invented here.  Every score above is computed for the
training batches themselves, and the cut-off is the conformal quantile of
those training scores -- the ``ceil((n+1)(1-alpha))``-th smallest -- so on
batches that resemble the training cellar the flag rate is about ``alpha``
by construction, whatever the cellar's own spread happens to be.  The
oddness cut-offs additionally have an absolute floor (``Z_FLOOR``,
``FIT_FLOOR``): a reading has to be both unusual *for this cellar* and
extreme on a robust scale before the sheet is called wrong, so a tidy cellar
does not get its mildest readings reported as typos.

Honesty
-------
No test batch is consulted for any threshold: every scale, model and cut-off
comes from ``train`` alone, is cached against it, and is reused for all 320
test sheets.  A batch's own ``Quality+`` is never read.

Cost
----
One cached build per ``train`` list: the per-column robust scales, one
correlation matrix, one ridge solve per reading (11 solves of 10x10), one
matrix inverse, and a calibration pass of at most ``CAL_CAP`` batches against
at most ``REF_CAP`` reference batches.  Each later call is one pass over the
reference sample (~400 x 11 subtractions) plus a couple of hundred
multiplications, memoised per sheet so ``odd`` and ``novel`` on the same
batch share the work.  A whole train/test split lands in a few seconds.
"""

import heapq
import math
import random

import step2

MAXIMISE = "+"
MINIMISE = "-"

#: Share of ordinary sheets we are willing to flag by accident.  Oddness is
#: an accusation about the paperwork, so it is kept tight; novelty is only a
#: caution about a prediction, so it can afford to be louder.
ODD_ALPHA = 0.02
NOVEL_ALPHA = 0.05

#: Absolute floors on the oddness cut-offs, in robust standard deviations.
#: Below these a reading is unusual but not unbelievable, and saying "typo"
#: would cost the winemaker a re-run for nothing.
Z_FLOOR = 3.5
FIT_FLOOR = 3.5

#: Penalty for the per-reading "predict this cell from its neighbours" fits.
#: They run on a correlation matrix, so this is a small, scale-free amount of
#: shrinkage -- enough to keep two readings that move together from blowing
#: the fit up.
FIT_RIDGE = 0.05

#: Floor on a residual spread, in standard deviations of that reading.  A
#: column that is almost an exact function of the others would otherwise turn
#: ordinary rounding in the fourth decimal into a scandal.
FIT_SCALE_FLOOR = 0.05

#: Neighbours used for the "nothing nearby" view of novelty.
K_NOVEL = 5

#: Ridge added to the correlation matrix before inverting it for the
#: Mahalanobis distance; without it two near-duplicate readings make the
#: distance explode in a direction nobody measured.
MAHAL_RIDGE = 0.01

#: A reading this far past the cellar's observed extreme (in units of the
#: observed range) is unlike anything made before on its own.
RANGE_SLACK = 0.5

#: Caps that keep the O(n^2) calibration bounded on a big cellar.
REF_CAP = 400
CAL_CAP = 300

#: Below this many scored sheets there is no distribution to speak of: only
#: the checks that need no calibration are used.
MIN_ROWS = 15

#: Distinct missing-reading patterns for which a bespoke fit is kept.
PATTERN_CACHE = 8

SEED = 909
_TINY = 1e-12


# ---------------------------------------------------------------- helpers


def _split(rows):
    """Return ``(header, data)`` with the header as plain strings."""
    if not rows:
        return [], []
    header = [str(name) for name in rows[0]]
    data = [row for row in rows[1:] if row is not None]
    return header, data


def _mean(values):
    return sum(values) / float(len(values)) if values else 0.0


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return 0.0
    middle = n // 2
    if n % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _percentile(ordered, fraction):
    """Linear-interpolated percentile of an already sorted list."""
    n = len(ordered)
    if not n:
        return 0.0
    if n == 1:
        return float(ordered[0])
    position = fraction * (n - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return float(ordered[low])
    weight = position - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def _robust_scale(values, centre):
    """A spread for ``values`` that a handful of bad cells cannot widen.

    The median absolute deviation first (scaled so that it matches the
    standard deviation on normal data), then the inter-quartile range, then
    the plain standard deviation.  ``0.0`` means the reading never varies, in
    which case there is no scale to measure a deviation in.
    """
    if len(values) < 2:
        return 0.0
    mad = _median([abs(v - centre) for v in values])
    scale = 1.4826 * mad
    if scale > _TINY:
        return scale
    ordered = sorted(values)
    scale = (_percentile(ordered, 0.75) - _percentile(ordered, 0.25)) / 1.349
    if scale > _TINY:
        return scale
    mean = _mean(values)
    var = _mean([(v - mean) ** 2 for v in values])
    scale = math.sqrt(var)
    return scale if scale > _TINY else 0.0


def _conformal(scores, alpha):
    """The cut-off that flags about ``alpha`` of sheets like the training ones.

    The ``ceil((n+1)(1-alpha))``-th smallest training score: the standard
    conformal quantile, which is what makes "about ``alpha``" a property of
    the method rather than a hope.  When the cellar is too small to support
    the requested rate, the largest training score is used instead -- then
    only a sheet beyond everything ever seen can be flagged.
    """
    if not scores:
        return None
    ordered = sorted(scores)
    n = len(ordered)
    k = int(math.ceil((n + 1) * (1.0 - alpha)))
    if k > n:
        return ordered[-1]
    if k < 1:
        k = 1
    return ordered[k - 1]


def _distance2(a, b):
    total = 0.0
    for x, y in zip(a, b):
        diff = x - y
        total += diff * diff
    return total


def _inverse(matrix):
    """Matrix inverse by repeated solves; ``None`` if singular."""
    n = len(matrix)
    if not n:
        return []
    out = [[0.0] * n for _ in range(n)]
    for c in range(n):
        column = step2._solve(matrix, [1.0 if r == c else 0.0 for r in range(n)])
        if column is None:
            return None
        for r in range(n):
            out[r][c] = column[r]
    return out


# --------------------------------------------------------------- the checks


class _Inspector(object):
    """Everything step 9 learns from one ``train`` list, built once.

    Reuses step 2's reading of the header (which column the panel score is)
    and of a single cell, so the nine steps can never disagree about what is
    a lab reading and what is the verdict being predicted.
    """

    def __init__(self, train):
        self.train = train  # keeps the list alive, so id() stays meaningful
        header, data = _split(train)
        self.header = header
        self.target = step2._target_index(header) if header else None
        self.columns = step2._input_indices(header, self.target) if header else []
        self.goal_positions = set()
        self.stats = []
        self.active = []
        self.systems = {}
        self.refs = []
        self.inverse = None
        self.t_marginal = None
        self.t_fit = None
        self.t_near = None
        self.t_mahal = None
        self.calibrated = False
        self.ready = False
        self._sheets = {}
        self._novelty = {}

        if not self.columns or not data:
            return  # no sheet to check, or nothing to check it against

        for position, index in enumerate(self.columns):
            name = header[index].strip()
            if name.endswith(MAXIMISE) or name.endswith(MINIMISE):
                self.goal_positions.add(position)

        # ---- per-reading picture of the cellar ---------------------------
        raw = [[step2._value(row, index) for index in self.columns] for row in data]
        d = len(self.columns)
        for position in range(d):
            seen = [r[position] for r in raw if r[position] is not None]
            if not seen:
                # This bench has no readings at all in the record; it can
                # neither be judged nor used to judge anything else.
                self.stats.append(
                    {
                        "median": 0.0,
                        "scale": 0.0,
                        "mean": 0.0,
                        "sd": 1.0,
                        "low": None,
                        "high": None,
                        "span": 0.0,
                        "varies": False,
                    }
                )
                continue
            median = _median(seen)
            scale = _robust_scale(seen, median)
            mean = _mean(seen)
            var = _mean([(v - mean) ** 2 for v in seen])
            sd = math.sqrt(var)
            self.stats.append(
                {
                    "median": median,
                    "scale": scale,
                    "mean": mean,
                    "sd": sd if sd > _TINY else 1.0,
                    "low": min(seen),
                    "high": max(seen),
                    "span": max(seen) - min(seen),
                    "varies": scale > _TINY and sd > _TINY,
                }
            )
        self.active = [p for p in range(d) if self.stats[p]["varies"]]
        self.ready = True
        if not self.active:
            return  # every reading is a constant: only the hard checks apply

        # ---- the standardised cellar, shared by both questions -----------
        self.Z = []
        for r in raw:
            self.Z.append(
                [
                    (
                        (r[p] if r[p] is not None else self.stats[p]["median"])
                        - self.stats[p]["mean"]
                    )
                    / self.stats[p]["sd"]
                    for p in range(d)
                ]
            )
        n = len(self.Z)

        # Correlation matrix over the readings that vary: the one object both
        # the "does not fit" fits and the Mahalanobis distance are read from.
        self.correlation = self._correlation(self.active)
        self.systems[tuple(self.active)] = self._build_system(self.active)
        self.inverse = self._build_inverse()

        if n < MIN_ROWS:
            return  # too few sheets to calibrate anything honestly

        rng = random.Random(SEED)
        positions = list(range(n))
        refs = positions if n <= REF_CAP else sorted(rng.sample(positions, REF_CAP))
        self.refs = [(i, self.Z[i]) for i in refs]
        cal = positions if n <= CAL_CAP else sorted(rng.sample(positions, CAL_CAP))

        full = self.systems[tuple(self.active)]
        marginal, fit = [], []
        for i in range(n):
            m, f = self._sheet_scores(raw[i], self.Z[i], full)
            marginal.append(m)
            fit.append(f)
        self.t_marginal = max(_conformal(marginal, ODD_ALPHA) or 0.0, Z_FLOOR)
        self.t_fit = max(_conformal(fit, ODD_ALPHA) or 0.0, FIT_FLOOR)

        near = [self._near_score(self.Z[i], skip=i) for i in cal]
        mahal = [self._mahal_score(self.Z[i]) for i in cal]
        self.t_near = _conformal(near, NOVEL_ALPHA)
        self.t_mahal = _conformal(mahal, NOVEL_ALPHA)
        self.calibrated = True

    # ------------------------------------------------------- ridge plumbing

    def _correlation(self, positions):
        """``mean(z_a z_b)`` over the cellar, for the readings in ``positions``."""
        size = len(positions)
        out = [[0.0] * size for _ in range(size)]
        n = len(self.Z)
        if not n:
            return out
        for z in self.Z:
            for a in range(size):
                za = z[positions[a]]
                if za:
                    row = out[a]
                    for b in range(a, size):
                        row[b] += za * z[positions[b]]
        for a in range(size):
            for b in range(a, size):
                out[a][b] /= float(n)
                out[b][a] = out[a][b]
        return out

    def _build_system(self, positions):
        """One "predict this reading from the others" fit per reading.

        Returns ``{position: (others, weights, residual scale)}``.  The fits
        all come out of a single correlation matrix, so adding a reading costs
        one small solve rather than a pass over the cellar.
        """
        size = len(positions)
        if size < 2:
            return {}
        correlation = (
            self.correlation
            if positions == self.active
            else self._correlation(positions)
        )
        system = {}
        for a in range(size):
            others = [b for b in range(size) if b != a]
            gram = [[correlation[p][q] for q in others] for p in others]
            for t in range(len(others)):
                gram[t][t] += FIT_RIDGE
            rhs = [correlation[p][a] for p in others]
            weights = step2._solve(gram, rhs)
            if weights is None:
                continue
            target = positions[a]
            columns = [positions[b] for b in others]
            residuals = []
            for z in self.Z:
                guess = 0.0
                for w, c in zip(weights, columns):
                    if w:
                        guess += w * z[c]
                residuals.append(z[target] - guess)
            centre = _median(residuals)
            scale = _robust_scale(residuals, centre)
            if scale < FIT_SCALE_FLOOR:
                scale = FIT_SCALE_FLOOR
            system[target] = (columns, weights, centre, scale)
        return system

    def _system_for(self, available):
        """The fits usable when only ``available`` readings arrived.

        A sheet with a dead sensor must not have the rest of its readings
        judged against a prediction that leans on the missing one, so a
        bespoke set of fits is built for that pattern -- and kept, since a
        broken sensor usually breaks for more than one batch.
        """
        key = tuple(available)
        got = self.systems.get(key)
        if got is not None:
            return got
        if len(available) < 2:
            return {}
        system = self._build_system(list(available))
        if len(self.systems) < PATTERN_CACHE:
            self.systems[key] = system
        return system

    def _build_inverse(self):
        """Inverted (ridged) correlation matrix, for the Mahalanobis distance."""
        size = len(self.active)
        if not size:
            return None
        matrix = [list(row) for row in self.correlation]
        for a in range(size):
            matrix[a][a] += MAHAL_RIDGE
        out = _inverse(matrix)
        if out is None:
            # Perfectly collinear readings: fall back to plain Euclidean
            # distance from the centre, which is the same test without the
            # correlation correction.
            out = [[1.0 if a == b else 0.0 for b in range(size)] for a in range(size)]
        return out

    # -------------------------------------------------------- the two scores

    def _sheet_scores(self, raw_row, z_row, system):
        """``(worst out-of-scale reading, worst misfitting reading)``."""
        worst_marginal = 0.0
        worst_fit = 0.0
        for position, value in enumerate(raw_row):
            if value is None:
                continue
            info = self.stats[position]
            if not info["varies"]:
                continue
            scale = info["scale"]
            if scale > _TINY:
                z = abs(value - info["median"]) / scale
                if z > worst_marginal:
                    worst_marginal = z
            fit = system.get(position)
            if fit is None:
                continue
            columns, weights, centre, residual_scale = fit
            guess = 0.0
            for w, c in zip(weights, columns):
                if w:
                    guess += w * z_row[c]
            r = abs((z_row[position] - guess) - centre) / residual_scale
            if r > worst_fit:
                worst_fit = r
        return worst_marginal, worst_fit

    def _near_score(self, vector, skip=None):
        """Mean distance to the nearest past batches; large means nothing nearby."""
        if not self.refs:
            return 0.0
        pool = [
            _distance2(reference, vector)
            for position, reference in self.refs
            if skip is None or position != skip
        ]
        if not pool:
            return 0.0
        k = K_NOVEL if K_NOVEL < len(pool) else len(pool)
        return _mean([math.sqrt(d2) for d2 in heapq.nsmallest(k, pool)])

    def _mahal_score(self, vector):
        """Mahalanobis distance from the cellar's centre, in the readings' own shape."""
        if self.inverse is None:
            return 0.0
        active = self.active
        size = len(active)
        values = [vector[active[a]] for a in range(size)]
        total = 0.0
        for a in range(size):
            va = values[a]
            if not va:
                continue
            row = self.inverse[a]
            for b in range(size):
                total += va * row[b] * values[b]
        return math.sqrt(total) if total > 0.0 else 0.0

    # --------------------------------------------------------- one sheet

    def _read(self, row):
        """``(raw readings, standardised readings, available, hard fault)``.

        A missing bench reading is a fault in itself; a missing goal cell is
        not, since the panel has not sat yet.  Either way the gap is filled
        with the cellar's median so the readings that *did* arrive can still
        be judged.
        """
        raw = []
        available = []
        hard = False
        for position, index in enumerate(self.columns):
            value = step2._value(row, index)
            if value is None:
                raw.append(None)
                if position not in self.goal_positions:
                    hard = True  # a bench reading that never arrived
                continue
            raw.append(value)
            available.append(position)
            info = self.stats[position]
            low = info["low"]
            if low is None:
                continue
            if low > 0.0 and value <= 0.0:
                hard = True  # a bench that has never read zero just read zero
            elif low >= 0.0 and value < 0.0:
                hard = True  # a negative concentration is not a measurement

        z_row = []
        for position in range(len(self.columns)):
            info = self.stats[position]
            value = raw[position]
            if value is None:
                value = info["median"]
            z_row.append((value - info["mean"]) / info["sd"])
        return raw, z_row, available, hard

    def sheet(self, row):
        """Oddness verdict for one sheet, memoised by its readings."""
        key = None
        try:
            key = tuple(row)
        except TypeError:
            key = None
        if key is not None and key in self._sheets:
            return self._sheets[key]

        raw, z_row, available, hard = self._read(row)
        verdict = hard
        if not verdict and self.calibrated and self.active:
            active_available = [p for p in available if self.stats[p]["varies"]]
            if active_available == self.active:
                system = self.systems[tuple(self.active)]
            else:
                system = self._system_for(active_available)
            marginal, fit = self._sheet_scores(raw, z_row, system)
            verdict = marginal > self.t_marginal or fit > self.t_fit

        if key is not None:
            self._sheets[key] = verdict
        return verdict

    def strange(self, row):
        """Novelty verdict for one batch, memoised by its readings."""
        key = None
        try:
            key = tuple(row)
        except TypeError:
            key = None
        if key is not None and key in self._novelty:
            return self._novelty[key]

        raw, z_row, _available, _hard = self._read(row)

        verdict = False
        # Beyond the extremes the cellar has ever recorded: unseen, full stop.
        for position, value in enumerate(raw):
            if value is None:
                continue
            info = self.stats[position]
            if info["low"] is None:
                continue
            span = info["span"]
            if span <= _TINY:
                if abs(value - info["high"]) > _TINY:
                    verdict = True
                    break
                continue
            slack = RANGE_SLACK * span
            if value > info["high"] + slack or value < info["low"] - slack:
                verdict = True
                break

        if not verdict and self.calibrated:
            if self.t_near is not None and self._near_score(z_row) > self.t_near:
                verdict = True
            elif self.t_mahal is not None and self._mahal_score(z_row) > self.t_mahal:
                verdict = True

        if key is not None:
            self._novelty[key] = verdict
        return verdict


# ------------------------------------------------------- one-slot cache


_CACHED = None


def _inspector(train):
    """Build (or reuse) the checks for ``train``.

    ``odd`` and ``novel`` are each called once per test batch with the same
    list, so everything is built once and cached against that list's
    identity, exactly as the earlier steps cache theirs; holding a reference
    keeps the identity from being recycled.
    """
    global _CACHED
    if _CACHED is not None and _CACHED.train is train and len(_CACHED.train) == len(train):
        return _CACHED
    _CACHED = _Inspector(train)
    return _CACHED


# ---------------------------------------------------------------- answers


def odd(train, row):
    """True if this lab sheet looks wrong rather than merely unusual.

    Three things can flag it: a reading that is not a measurement (missing on
    a bench that should have reported, zero or negative where the cellar has
    never gone), a reading absurdly far from the cellar's median on a robust
    scale -- the signature of a misplaced decimal point or a sensor stuck at
    a rail -- or a reading that cannot be reconciled with the other readings
    on its own sheet, which is how a plausible-looking typo gives itself
    away.

    The cut-offs are the conformal quantiles of the same scores over the
    training sheets, floored at an absolute robust distance, so a sheet has to
    be both unusual for this cellar and extreme in its own right.  The
    batch's ``Quality+`` is never looked at: a panel verdict is not a lab
    reading, and a new batch has not got one.
    """
    if row is None:
        return False
    inspector = _inspector(train)
    if not inspector.ready:
        return False  # nothing on file to call this sheet wrong against
    return bool(inspector.sheet(row))


def novel(train, row):
    """True if this batch is unlike any batch in ``train``.

    A warning about the *prediction*, not about the sheet: the readings may be
    perfectly good, but if nothing resembling this batch has ever been made
    then every model in the assistant is extrapolating and its number should
    be treated as a guess.  Three ways to earn the warning: a reading well
    past the extremes the cellar has recorded, no close neighbours among the
    past batches, or a combination of readings that sits off the shape the
    cellar's readings normally take -- the last being the one that catches a
    batch that is ordinary on every bench taken one at a time.

    With no past batches to compare against, the answer is True: an empty
    record vouches for nothing.
    """
    inspector = _inspector(train)
    if not inspector.ready:
        return True
    if row is None:
        return True
    return bool(inspector.strange(row))
