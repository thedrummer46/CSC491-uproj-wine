"""Step 9 helpers for the winemaker's AI assistant.

Two requests, both about trusting the paperwork rather than the wine:

  * ``odd(train, row)``   -> True when this lab sheet looks wrong: a typo, a
                            dead sensor, a reading that does not fit the rest
                            of the sheet.
  * ``novel(train, row)`` -> True when the batch itself is unlike anything in
                            the history, so no prediction for it should be
                            trusted.

Also here, for the cellar whiteboard:

  * ``reasons(train, row)`` -> every complaint, each in a sentence.
  * ``report(train, row)``  -> the same thing as one short paragraph.

The two questions are different in kind and are answered differently.  A sheet
is *wrong* when its numbers contradict themselves or contradict every sheet
ever filed -- that is a clerical or instrument problem, and the answer is to
go and re-measure.  A batch is *novel* when every number on it is perfectly
believable but the combination has never been made here -- nothing to
re-measure, but every model in this assistant is extrapolating, so its answer
should be taken as a guess.  A broken sheet usually trips both; a novel batch
often trips only the second.

How "looks wrong" is decided
----------------------------
Nothing is assumed about what a wine may contain; it is all measured against
the history, and a sheet is only called wrong when it is *more* surprising
than anything the cellar has ever filed.  Four checks, any one of which is
enough:

  * *Missing.*  A lab reading that cannot be read as a number, in a column
    the cellar has filled in on every past sheet -- a blank, a stray comma,
    ``n/a``.  Goal columns are exempt: nobody has tasted the batch yet.
  * *Impossible.*  A reading at or below zero in a column whose whole history
    is strictly positive: the classic dead sensor.
  * *Too far out.*  How far the reading sits from its column's median, in
    robust spreads (median absolute deviation), compared with the furthest
    any past batch has sat.  Each column gets its own limit, so a naturally
    long-tailed reading such as residual sugar is not punished for being
    long-tailed.
  * *Does not fit.*  Readings on a wine sheet move together -- density with
    sugar, free SO2 with total SO2 -- so each reading is predicted from all
    the others by a small ridge regression read off the correlation matrix,
    and the leftover error is compared with the worst leftover error in the
    history.  This is what catches a reading that is individually plausible
    but impossible beside its neighbours.  The same idea in a cruder, surer
    form: any ordering that has held on every past sheet (free SO2 never
    above total SO2) is reported when a new sheet breaks it by more than half
    a reading's spread -- which is exactly what two swapped columns look
    like.

How "unlike anything we've made" is decided
-------------------------------------------
In :mod:`step2`'s normalized reading space, the mean distance to the five
nearest past batches says how crowded a batch's neighbourhood is.  That
number is calibrated on the history itself, each past batch measured against
the others with itself left out, and the bar is set just above the loneliest
batches the cellar has actually made (the 99th percentile, plus a little
slack).  A batch lonelier than that has no neighbours to vote on it, so the
neighbour predictions of steps 2, 3, 7 and 8 are guesses.  A reading beyond
the range the history shows at all counts as novel outright: there the models
are extrapolating whatever the distances say.

Cost: the column statistics, the per-column fits and the loneliness bar are
built once per train table and cached, so the 320 calls apiece cost one
distance sweep over the history each -- a few seconds for the lot.

Reuse: :mod:`step1` reads the header, pulls numbers safely out of a row and
supplies the robust median; :mod:`step2` locates the column the panel decides
and supplies the cached normalized view of the history and its distance;
:mod:`step4` supplies the linear solve and its ridge constant; :mod:`step6`
the standardizer; :mod:`step7` the plain-English wording.

Plain Python 3, standard library only.
"""

from heapq import nsmallest
from math import sqrt
import random

import step1
import step2
import step4
import step6
import step7

# ---- how wrong a sheet has to look before we say so ------------------------

# A reading is only called wrong when it is this much more surprising than
# the most surprising reading on record.
ODD_SLACK = 1.15

# Floors, so that a tidy column with a short history cannot set a silly bar.
Z_FLOOR = 4.0
RESID_FLOOR = 4.0

# An ordering that has always held counts as broken only when it is broken by
# this much, in spreads of the two readings involved -- a hair's breadth is
# the history being lucky, not the sheet being wrong.
CONSTRAINT_MARGIN = 0.5

# No statistical judgement at all from fewer past sheets than this.
MIN_FOR_STATS = 20

# ---- how lonely a batch has to be before we distrust its prediction --------

# Neighbours whose distance decides whether a batch has company.
NOVEL_K = 5

# The bar: just past the loneliest batches the cellar has really made.
NOVEL_QUANTILE = 0.99
NOVEL_SLACK = 1.15

# Past batches measured against the rest to set that bar (a fixed, seeded
# sample when the history is long, so the cost stays flat).
MAX_ANCHORS = 200

# No loneliness bar from fewer past batches than this.
MIN_FOR_NOVELTY = 10

# A reading this far outside the observed range (as a fraction of the range)
# is extrapolation, whatever the distances say.
OUTSIDE_RANGE = 0.05

# Complaints quoted in one sentence; the rest are left to ``reasons``.
MAX_COMPLAINTS = 3

_EPS = step2._EPS


# ------------------------------------------------------------------- plumbing

def _robust_sigma(vals, centre):
    """Typical distance from ``centre``, proof against a few wild readings.

    The median absolute deviation, scaled to read like a standard deviation;
    when more than half a column is one repeated value the MAD is zero and
    the plain spread is used instead.
    """
    if not vals:
        return 0.0
    mad = step1._median([abs(v - centre) for v in vals])
    sigma = 1.4826 * mad if mad else 0.0
    if sigma <= _EPS:
        mean = sum(vals) / float(len(vals))
        var = sum((v - mean) * (v - mean) for v in vals) / float(len(vals))
        sigma = sqrt(var) if var > _EPS else 0.0
    return sigma


def _quantile(order, q):
    """The ``q`` quantile of an already sorted list, interpolated."""
    if not order:
        return None
    if len(order) == 1:
        return order[0]
    pos = q * (len(order) - 1)
    low = int(pos)
    high = min(low + 1, len(order) - 1)
    frac = pos - low
    return order[low] * (1.0 - frac) + order[high] * frac


# --------------------------------------------------- the history, column-wise

class _Audit(object):
    """What every past sheet says about what a sheet should look like.

    Built once per train table: per column the typical value and its robust
    spread, the range, whether the cellar always fills it in, how far out the
    furthest past reading sat, a fit of that reading against all the others
    with the worst leftover error on record, and the orderings between
    columns that have never yet been broken.
    """

    def __init__(self, train):
        header, data = step1._split(train)
        self.header = header
        self.target = step2._target_column(header)
        self.goals = step1._goal_weights(header)
        self.rows = data
        self.n = len(data)

        self.cols = []        # column index on the sheet
        self.names = []       # column name, markers stripped
        self.lab = []         # a plain lab reading (not a goal column)
        self.always = []      # readable on every past sheet
        self.values = []      # per column: this column down the history
        self.med = []
        self.sigma = []
        self.mean = []
        self.sd = []
        self.lo = []
        self.hi = []
        self.above_zero = []
        self.zmax = []

        for i in range(len(header)):
            if i == self.target:
                continue  # the panel's own score is not a reading to audit
            vals = step1._numbers(data, i)
            if not vals:
                continue
            med = step1._median(vals)
            sigma = _robust_sigma(vals, med)
            mean, sd = step6._standardize(vals)
            self.cols.append(i)
            self.names.append(step1._clean_name(header[i]))
            self.lab.append(i not in self.goals)
            self.always.append(self.n > 0 and len(vals) == self.n)
            self.values.append([step1._value(r, i) for r in data])
            self.med.append(med)
            self.sigma.append(sigma)
            self.mean.append(mean)
            self.sd.append(sd)
            self.lo.append(min(vals))
            self.hi.append(max(vals))
            self.above_zero.append(min(vals) > 0.0)
            if sigma > 0.0:
                self.zmax.append(max(abs(v - med) / sigma for v in vals))
            else:
                self.zmax.append(0.0)

        d = len(self.cols)
        self.live = [p for p in range(d) if self.sd[p] > 0.0]
        self.fit = [None] * d
        self.rsigma = [0.0] * d
        self.rmax = [0.0] * d
        self.pairs = []

        if self.n >= MIN_FOR_STATS:
            self._fit_columns()
            self._find_orderings()

    # -- each reading against all the others ---------------------------------

    def _fit_columns(self):
        """Ridge-fit every reading from the rest; keep its leftover errors.

        An unreadable cell sits at its column's typical value, which after
        standardizing is simply zero.
        """
        live = self.live
        if len(live) < 2:
            return
        n = self.n

        z = {}
        for p in live:
            mean = self.mean[p]
            sd = self.sd[p]
            z[p] = [0.0 if v is None else (v - mean) / sd
                    for v in self.values[p]]

        # Correlation matrix of the standardized readings, computed once.
        C = {}
        for a in live:
            za = z[a]
            for b in live:
                if b < a:
                    continue
                zb = z[b]
                total = 0.0
                for x, y in zip(za, zb):
                    total += x * y
                total /= float(n)
                C[(a, b)] = total
                C[(b, a)] = total

        for a in live:
            others = [b for b in live if b != a]
            m = len(others)
            aug = [[0.0] * (m + 1) for _ in range(m)]
            for p, b in enumerate(others):
                arow = aug[p]
                for q, c in enumerate(others):
                    arow[q] = C[(b, c)]
                arow[p] += step4.RIDGE
                arow[m] = C[(b, a)]
            sol = step4._solve(aug, m)
            if sol is None:
                continue

            keep = [(q, sol[q], z[b]) for q, b in enumerate(others) if sol[q]]
            za = z[a]
            resid = []
            for idx in range(n):
                pred = 0.0
                for _, w, col in keep:
                    pred += w * col[idx]
                resid.append(za[idx] - pred)

            rs = _robust_sigma(resid, 0.0)
            if rs <= _EPS:
                continue
            self.fit[a] = (others, sol)
            self.rsigma[a] = rs
            self.rmax[a] = max(abs(r) for r in resid) / rs

    # -- orderings that have never been broken --------------------------------

    def _find_orderings(self):
        """Pairs ``(a, b)`` where every past sheet has ``a <= b``.

        Pairs whose ranges do not even overlap are dropped: "pH below total
        SO2" is true of every wine ever made and says nothing about a sheet.
        """
        d = len(self.cols)
        for a in range(d):
            for b in range(d):
                if a == b:
                    continue
                if self.hi[a] <= self.lo[b]:
                    continue  # trivially true, so never informative
                col_a = self.values[a]
                col_b = self.values[b]
                holds = True
                seen = False
                for idx in range(self.n):
                    va = col_a[idx]
                    vb = col_b[idx]
                    if va is None or vb is None:
                        continue
                    if va > vb:
                        holds = False
                        break
                    seen = True
                if holds and seen:
                    self.pairs.append((a, b))

    # -- the complaints -------------------------------------------------------

    def complaints(self, row):
        """Everything wrong with one sheet, worst kind of fault first."""
        out = []
        if not self.n:
            return out

        # Standardized sheet, reused by the fit check below.
        z = {}
        for p in self.live:
            v = step1._value(row, self.cols[p])
            z[p] = None if v is None else (v - self.mean[p]) / self.sd[p]

        for p, i in enumerate(self.cols):
            name = step7._pretty(self.names[p])
            v = step1._value(row, i)

            if v is None:
                if self.lab[p] and self.always[p]:
                    out.append("%s is blank or unreadable, and the cellar "
                               "records it on every sheet" % name)
                continue

            if self.sd[p] <= 0.0:
                if abs(v - self.med[p]) > 1e-9 * max(1.0, abs(self.med[p])):
                    out.append("%s reads %s where every past sheet reads %s"
                               % (name, step7._num(v),
                                  step7._num(self.med[p])))
                continue

            if self.above_zero[p] and v <= 0.0:
                out.append("%s reads %s, and no past batch has measured at "
                           "or below zero" % (name, step7._num(v)))
                continue

            sigma = self.sigma[p]
            if sigma > 0.0 and self.n >= MIN_FOR_STATS:
                far = abs(v - self.med[p]) / sigma
                limit = max(Z_FLOOR, self.zmax[p]) * ODD_SLACK
                if far > limit:
                    out.append("%s reads %s, further from normal (%s) than "
                               "any of the %d sheets on record"
                               % (name, step7._num(v),
                                  step7._num(self.med[p]), self.n))

        # Readings that are plausible on their own but not beside the others.
        for a in self.live:
            fit = self.fit[a]
            if fit is None or z.get(a) is None:
                continue
            others, sol = fit
            pred = 0.0
            for q, b in enumerate(others):
                w = sol[q]
                if not w:
                    continue
                zb = z.get(b)
                if zb is None:
                    continue  # a reading we lack sits at typical
                pred += w * zb
            off = abs(z[a] - pred) / self.rsigma[a]
            limit = max(RESID_FLOOR, self.rmax[a]) * ODD_SLACK
            if off > limit:
                raw = step1._value(row, self.cols[a])
                out.append("%s (%s) does not fit the rest of this sheet -- "
                           "no past batch is this far from what its other "
                           "readings imply"
                           % (step7._pretty(self.names[a]), step7._num(raw)))

        # Orderings the cellar has never broken.
        for a, b in self.pairs:
            va = step1._value(row, self.cols[a])
            vb = step1._value(row, self.cols[b])
            if va is None or vb is None:
                continue
            slack = CONSTRAINT_MARGIN * (self.sigma[a] + self.sigma[b])
            if slack <= _EPS:
                slack = _EPS
            if va - vb > slack:
                out.append("%s (%s) sits above %s (%s), which has never "
                           "happened on a past sheet -- the two columns look "
                           "swapped"
                           % (step7._pretty(self.names[a]), step7._num(va),
                              step7._pretty(self.names[b]), step7._num(vb)))

        return out


# ------------------------------------------------- the history, as a neighbourhood

class _Space(object):
    """The history as points, with the loneliest batch we have made measured.

    Uses :mod:`step2`'s normalized reading space, so "unlike anything" is
    judged in exactly the space the neighbour predictions are made in.  Rows
    whose ``Quality+`` is still unknown are kept: a batch can be unlike the
    history whether or not the panel has sat.
    """

    def __init__(self, train):
        model = step2._model(train)
        header, data = step1._split(train)
        self.model = model
        self.header = header
        self.d = len(model.features)

        self.vectors = []
        self.clean = True
        for row in data:
            vec = model.vector(row)
            if None in vec:
                self.clean = False
            self.vectors.append(vec)
        self.n = len(self.vectors)

        self.limit = None
        if self.d and self.n >= MIN_FOR_NOVELTY:
            rnd = random.Random(9)
            anchors = list(range(self.n))
            if self.n > MAX_ANCHORS:
                anchors = sorted(rnd.sample(anchors, MAX_ANCHORS))
            spread = []
            for i in anchors:
                far = self.loneliness(self.vectors[i], skip=i)
                if far is not None:
                    spread.append(far)
            if spread:
                spread.sort()
                bar = _quantile(spread, NOVEL_QUANTILE)
                if bar is not None and bar > _EPS:
                    self.limit = bar * NOVEL_SLACK

    def loneliness(self, vec, skip=None):
        """Mean distance to the ``NOVEL_K`` nearest past batches."""
        if not self.n or not self.d:
            return None
        dists = []
        add = dists.append

        if self.clean and None not in vec:
            vectors = self.vectors
            for i in range(self.n):
                if i == skip:
                    continue
                total = 0.0
                for x, y in zip(vec, vectors[i]):
                    e = x - y
                    total += e * e
                add(total)
            if not dists:
                return None
            k = min(NOVEL_K, len(dists))
            return sum(sqrt(t) for t in nsmallest(k, dists)) / float(k)

        for i in range(self.n):
            if i == skip:
                continue
            d = step2._distance(vec, self.vectors[i])
            if d is not None:
                add(d)
        if not dists:
            return None
        k = min(NOVEL_K, len(dists))
        return sum(nsmallest(k, dists)) / float(k)

    def outside(self, row):
        """Readings beyond the range the history shows at all."""
        out = []
        model = self.model
        for pos, i in enumerate(model.features):
            v = step1._value(row, i)
            if v is None:
                continue
            lo, hi = model.ranges[pos]
            span = hi - lo
            if span <= 0.0:
                continue
            u = (v - lo) / span
            if u < -OUTSIDE_RANGE or u > 1.0 + OUTSIDE_RANGE:
                out.append((step1._clean_name(self.header[i]), v, lo, hi))
        return out


# -------------------------------------------------------------------- caching

_AUDITS = {}
_SPACES = {}


def _audit(train):
    """The prepared sheet statistics for these train rows, built once."""
    key = (id(train), len(train))
    hit = _AUDITS.get(key)
    if hit is not None and hit[0] is train:
        return hit[1]
    made = _Audit(train)
    _AUDITS[key] = (train, made)
    return made


def _space(train):
    """The prepared neighbourhood for these train rows, built once."""
    key = (id(train), len(train))
    hit = _SPACES.get(key)
    if hit is not None and hit[0] is train:
        return hit[1]
    made = _Space(train)
    _SPACES[key] = (train, made)
    return made


# ------------------------------------------------------------- the two answers

def odd(train, row):
    """True when this lab sheet looks wrong rather than merely unusual.

    A sheet is called wrong when it contradicts itself or contradicts every
    sheet on record: a lab reading left blank in a column the cellar always
    fills in, a reading at or below zero where the history is strictly
    positive, a reading further from normal than any past batch has been, a
    reading that cannot be squared with the others on the same sheet, or an
    ordering between two columns that no past sheet has broken.  Every bar is
    measured from the history itself, so an honestly unusual batch is not
    called a typo -- for that, see :func:`novel`.

    With too little history to judge (fewer than ``MIN_FOR_STATS`` sheets)
    only the outright impossibilities are reported.
    """
    return bool(_audit(train).complaints(row))


def novel(train, row):
    """True when this batch is unlike any batch in ``train``.

    Loneliness is the mean distance to the five nearest past batches in the
    same normalized reading space the predictions are made in, and the bar is
    set from the history: just past the loneliest batches the cellar has
    actually made.  A reading beyond the range the history shows at all
    counts as novel outright, since there every model is extrapolating.

    True means the neighbour-based answers elsewhere in this assistant
    (``guess``, ``certify``, ``verdict``, ``fix``) have little or nothing to
    go on for this batch and should be treated as guesses.  With no history
    at all everything is novel; with no usable reading there is nothing to
    compare and the answer is False.
    """
    space = _space(train)
    if not space.n:
        return True
    if not space.d:
        return False
    if space.outside(row):
        return True
    if space.limit is None:
        return False
    far = space.loneliness(row)
    return bool(far is not None and far > space.limit)


# ------------------------------------------------------------ putting it in words

def reasons(train, row):
    """Every complaint about this sheet and batch, each as a sentence."""
    out = list(_audit(train).complaints(row))

    space = _space(train)
    if not space.n:
        out.append("there are no past batches to compare this one with")
        return out
    if not space.d:
        return out

    for name, v, lo, hi in space.outside(row):
        out.append("%s reads %s, outside the %s to %s the cellar has ever "
                   "measured" % (step7._pretty(name), step7._num(v),
                                 step7._num(lo), step7._num(hi)))

    if space.limit is not None:
        far = space.loneliness(row)
        if far is not None and far > space.limit:
            out.append("the batch as a whole sits further from its nearest "
                       "neighbours than any of the %d batches on record"
                       % space.n)
    return out


def report(train, row):
    """The verdict on the paperwork, in a sentence or two.

    Says first whether the sheet looks wrong and why, then whether the batch
    is one we have no experience of -- two different problems with two
    different remedies: re-measure, or do not lean on the prediction.
    """
    broken = _audit(train).complaints(row)
    strange = novel(train, row)

    parts = []
    if broken:
        shown = broken[:MAX_COMPLAINTS]
        rest = len(broken) - len(shown)
        tail = (", and %d more like it" % rest) if rest > 0 else ""
        parts.append("This lab sheet looks wrong: %s%s. Worth re-measuring "
                     "before anyone reads anything into it."
                     % (step7._join(shown), tail))
    if strange:
        if broken:
            parts.append("The batch is also unlike anything on record, so "
                         "treat any prediction for it as a guess.")
        else:
            parts.append("Nothing on this sheet looks wrong, but the batch "
                         "is unlike anything we have made before, so treat "
                         "any prediction for it as a guess rather than a "
                         "rating.")
    if not parts:
        parts.append("Nothing on this sheet looks wrong, and the batch sits "
                     "among batches we have made before, so a prediction for "
                     "it stands on the usual footing.")
    return " ".join(parts)


# ------------------------------------------------------------------ self-check

if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.read_csv(sys.argv[1])
        header, rows = step1._split(table)

        # Alternate rows into train and test for a quick honest check.
        train = [header] + rows[0::2]
        test = rows[1::2]

        began = time.time()
        flagged = [r for r in test if odd(train, r)]
        strange = [r for r in test if novel(train, r)]
        took = time.time() - began

        n = float(len(test) or 1)
        print("past sheets          : %d" % (len(train) - 1))
        print("test batches         : %d" % len(test))
        print("sheets flagged wrong : %d (%.1f%%)"
              % (len(flagged), 100.0 * len(flagged) / n))
        print("batches called novel : %d (%.1f%%)"
              % (len(strange), 100.0 * len(strange) / n))
        print("time for %d x (odd + novel): %.1fs" % (len(test), took))

        # Do the checks actually catch a damaged sheet?  Break some on purpose.
        audit = _audit(train)
        labs = [p for p in range(len(audit.cols)) if audit.lab[p]]
        swap = audit.pairs[0] if audit.pairs else None
        trials = test[:60]

        def damaged(kind, row, pick):
            copy = list(row)
            p = labs[pick % len(labs)]
            i = audit.cols[p]
            v = step1._value(row, i)
            if kind == "decimal point":
                if v is not None:
                    copy[i] = v * 10.0
            elif kind == "dead sensor":
                copy[i] = 0.0
            elif kind == "blank cell":
                copy[i] = ""
            elif kind == "swapped columns" and swap is not None:
                a, b = audit.cols[swap[0]], audit.cols[swap[1]]
                copy[a], copy[b] = copy[b], copy[a]
            return copy

        print("\ndamaged sheets caught (of %d):" % len(trials))
        rnd = random.Random(0)
        for kind in ("decimal point", "dead sensor", "blank cell",
                     "swapped columns"):
            if kind == "swapped columns" and swap is None:
                continue
            caught = 0
            for pos, row in enumerate(trials):
                bad = damaged(kind, row, rnd.randrange(len(labs)))
                if odd(train, bad):
                    caught += 1
            print("  %-17s %d" % (kind, caught))

        print("")
        for row in (flagged[:1] + strange[:1] + test[:1]):
            print("  " + report(train, row))
            print("")
