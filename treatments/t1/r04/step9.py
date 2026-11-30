"""Step 9: catching the sheets the assistant should not be trusted on.

Two requests are answered here:

    odd(train, row) -> bool
        "Flag any lab sheet that looks wrong: a typo, a broken sensor, a
        reading that doesn't fit."

    novel(train, row) -> bool
        "Warn me when a batch is unlike anything we've made before, so I
        don't trust a prediction for it."

These are two different failures and they are kept apart on purpose.  A
sheet is *odd* when one of its numbers cannot be right: a sensor that
reported nothing, a decimal point in the wrong place, free SO2 above total
SO2, a density that disagrees with everything else on the same sheet.  The
fault is local -- some one reading is wrong and the rest of the sheet is the
evidence against it.  A batch is *novel* when every number is believable on
its own and in combination, but the sheet as a whole sits somewhere the
cellar has never been; nothing is wrong with it, there is simply no past
batch close enough for a prediction to rest on.  The first is a data-entry
problem for the bench, the second is a confidence problem for the model, and
answering them with one number would hide whichever one the winemaker
happened to be facing.  A badly corrupted sheet will usually trip both, and
that is the right outcome: it is both wrong and not to be predicted from.

What counts as a reading.  Quality+ is the panel's verdict, not a bench
measurement, so it is never inspected here: it is the thing predictions are
about, and a test sheet may well not carry it yet.  Alcohol- is a declared
goal, but it comes off the lab bench like the rest of the sheet, so a typo
in it is still a typo and it still tells us whether a batch is unusual --
it is checked.  The one allowance made for its status as a goal is that a
*blank* goal cell is not treated as a broken sensor, since goal cells are
legitimately empty before the panel sits; a blank plain reading is.

How odd decides, in the order the checks run:

  1. A plain reading that is missing, unparseable, or not a finite number.
     Nothing further needs arguing about a sheet with a hole in it.
  2. A reading at or below zero in a column where every past batch was
     strictly positive.  No volatile acidity of 0.00 or negative chloride
     level is a measurement; it is a sensor that fell over or a blank cell
     read as a zero.
  3. A violated nesting constraint.  Ordered pairs of readings where the
     training set *never* has the first above the second, and where the two
     do come close somewhere (so the ordering is a real coupling rather than
     an artefact of two different scales), are learned from train.  Free SO2
     under total SO2 is the obvious one, and a sheet that breaks it is
     wrong no matter how ordinary each number looks alone.
  4. A reading far outside its column's spread, measured robustly and
     asymmetrically: the distance from the median in units of the gap from
     the median to the quartile on *that* side, so a right-skewed column
     like residual sugar is not flagged for being right-skewed.  This is
     what catches a shifted decimal point: a pH of 33 is three hundred of
     those units away.
  5. A reading that does not fit the rest of its own sheet.  Each reading is
     ridge-regressed on all the others (one small solve per column, from the
     training correlation matrix), and the residual is scored against how
     big residuals usually are for that column.  This is the check that
     finds a broken sensor still reporting plausible numbers -- a density
     that is normal for the cellar but wrong for this batch's alcohol and
     sugar -- which no per-column range check can see.

Thresholds for checks 4 and 5 are not picked out of the air; they are
calibrated on the training sheets themselves, as a high quantile (the 99th)
of what real sheets score on the same statistic, times a margin.  That is
what keeps the flag rate on honest sheets to a percent or two whatever the
cellar's chemistry happens to look like, while leaving gross corruption
orders of magnitude clear of the line.  A cellar's genuinely wild batch will
occasionally be flagged; that is the price of catching the typos, and it is
the cheaper error -- a sheet re-read costs minutes, a sheet trusted wrongly
costs a tank.

How novel decides.  The readings are standardised, then whitened against
the training correlation matrix, so distance accounts for the fact that
density and alcohol move together: a batch can be unremarkable on every
reading one at a time and still be a combination no one has made, and in
whitened space that batch is correctly far away.  Novelty is then the
distance to the 5th nearest past batch -- the 5th rather than the 1st, so
one freak neighbour cannot vouch for a sheet -- compared against how far the
cellar's own batches are from their 5th nearest, again at the 99th
percentile with a margin.  Anything beyond the range the cellar has ever
recorded on a single reading is novel outright, without needing a distance.

Cost: one pass over the training sheets for the per-column statistics, a
12x12 correlation matrix with a dozen small solves, and one calibration pass
over a stride sample of at most 250 training batches against all of them.
All of it is built once per training set and cached, so the 320 calls to
``odd`` and 320 to ``novel`` for one split share a single preparation and
then cost one pass over the training points each -- a few seconds in total,
well inside the 90-second limit.
"""

import heapq
import math
from operator import mul

import step1
import step2

# -- odd: per-reading spread --------------------------------------------

# A reading this many robust units from its column's median is called wrong.
# The live threshold is calibrated from the training sheets; this is the
# floor it may not drop below, so a very tight cellar does not start
# flagging ordinary variation.
DEV_FLOOR = 6.0
DEV_QUANTILE = 0.99
DEV_MARGIN = 1.5

# -- odd: reading-against-sheet consistency -----------------------------

RES_FLOOR = 4.0
RES_QUANTILE = 0.99
RES_MARGIN = 1.5

# A column predicted almost perfectly from the others would otherwise make
# any small wobble look enormous; no residual is judged against a scale
# tighter than this share of the column's own spread.
RES_MIN_SIGMA = 0.05

# -- odd: learned nesting constraints ----------------------------------

# An ordered pair is only trusted as a constraint if the two readings come
# within this share of the second one's range somewhere in the cellar.
PAIR_SLACK = 0.05

# -- novel ---------------------------------------------------------------

# Neighbours counted before a sheet is considered vouched for.
NOVEL_K = 5
NOVEL_QUANTILE = 0.99
NOVEL_MARGIN = 1.3

# Past this far beyond a column's observed range, in that column's standard
# deviations, the batch is something the cellar has never made.
NOVEL_RANGE_SD = 0.5

# Training batches sampled when measuring the cellar's own typical
# neighbour distance.  250 is plenty to place a 99th percentile and keeps
# the calibration to a few hundred thousand distance computations.
CALIB_SAMPLE = 250

# -- shared --------------------------------------------------------------

# Ridge added in correlation coordinates, so it means the same for every
# column.  It keeps the matrix work honest when two readings are nearly the
# same information (free and total SO2).
RIDGE = 0.02

# Below this many training sheets there is nothing to calibrate against, so
# fixed, generous thresholds are used and the fitted checks stand down.
MIN_TRAIN = 12
DEV_FALLBACK = 12.0
NOVEL_FALLBACK = 3.0

EPS = 1e-12


# -- reading the sheet ---------------------------------------------------


def _finite(value):
    """Parse one cell, treating anything non-finite as absent."""
    out = step2._to_float(value)
    if out is None:
        return None
    if out != out or out in (float("inf"), float("-inf")):
        return None
    return out


def _score_index(header):
    """The panel's column: the thing being predicted, never inspected here."""
    for i, name in enumerate(header):
        if str(name).endswith("+"):
            return i
    index, _direction = step2._goal_index(header)
    return index


def _is_plain(name):
    """True for a bench reading, False for a declared goal column."""
    text = str(name)
    return not (text.endswith("+") or text.endswith("-"))


# -- small linear algebra ------------------------------------------------


def _cholesky(matrix):
    """Lower Cholesky factor, or None if the matrix is not positive-definite."""
    n = len(matrix)
    lower = [[0.0] * n for _ in range(n)]
    for i in range(n):
        row_i = lower[i]
        for j in range(i + 1):
            total = matrix[i][j]
            row_j = lower[j]
            for k in range(j):
                total -= row_i[k] * row_j[k]
            if i == j:
                if total <= 1e-10:
                    return None
                row_i[i] = math.sqrt(total)
            else:
                row_i[j] = total / row_j[j]
    return lower


def _pd_solve(matrix, rhs):
    """Solve a symmetric positive-definite system, or None if it is not PD."""
    lower = _cholesky(matrix)
    if lower is None:
        return None
    n = len(rhs)
    y = [0.0] * n
    for i in range(n):
        total = rhs[i]
        row_i = lower[i]
        for k in range(i):
            total -= row_i[k] * y[k]
        y[i] = total / row_i[i]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        total = y[i]
        for k in range(i + 1, n):
            total -= lower[k][i] * x[k]
        x[i] = total / lower[i][i]
    return x


def _invert_lower(lower):
    """Inverse of a lower-triangular matrix: the whitening transform."""
    n = len(lower)
    out = [[0.0] * n for _ in range(n)]
    for i in range(n):
        out[i][i] = 1.0 / lower[i][i]
        for j in range(i):
            total = 0.0
            for k in range(j, i):
                total -= lower[i][k] * out[k][j]
            out[i][j] = total / lower[i][i]
    return out


def _median(values):
    return step1._quantile(sorted(values), 0.5) if values else 0.0


# -- everything known about one training set -----------------------------


class _Sheets(object):
    """The cellar's own idea of a normal lab sheet.

    Built once per training set.  Holds, per reading: the robust centre and
    the spread on each side of it, the observed range, whether the column is
    always positive, and the coefficients that predict it from the other
    readings.  Holds, for the sheet as a whole: the learned nesting
    constraints, the whitening transform, every past batch in whitened
    coordinates, and the three calibrated thresholds.
    """

    def __init__(self, train):
        self.ok = False
        self.header = []
        self.score_index = None
        self.cols = []
        self.names = []
        self.required = []
        self.live = []

        self.med = []
        self.su = []
        self.sl = []
        self.lo = []
        self.hi = []
        self.mean = []
        self.sd = []
        self.positive = []

        self.pairs = []
        self.res_coef = []
        self.res_sigma = []

        self.white = None
        self.points = []
        self.norms = []

        self.dev_cutoff = DEV_FALLBACK
        self.res_cutoff = float("inf")
        self.novel_cutoff = float("inf")
        self.enough = False

        if not train or len(train) < 2:
            return

        self.header = step1._header(train)
        self.score_index = _score_index(self.header)
        self.cols = [
            i for i in range(len(self.header)) if i != self.score_index
        ]
        if not self.cols:
            return
        self.names = [str(self.header[i]) for i in self.cols]
        self.required = [
            pos for pos, name in enumerate(self.names) if _is_plain(name)
        ]

        data = step1._data(train)
        if not data:
            return

        width = len(self.cols)
        table = []
        for row in data:
            values = []
            for i in self.cols:
                values.append(_finite(row[i]) if len(row) > i else None)
            table.append(values)

        self.enough = len(table) >= MIN_TRAIN
        self._column_stats(table, width)
        if not self.live:
            # Nothing on the sheet varies: there is no normal to compare a
            # new sheet against, so only the hard checks can say anything.
            self.ok = True
            return

        complete = [
            values
            for values in table
            if all(values[pos] is not None for pos in self.live)
        ]

        if self.enough:
            self._learn_pairs(complete)

        zrows = [self._standardise(values) for values in complete]
        if self.enough and len(zrows) >= MIN_TRAIN and len(self.live) >= 2:
            self._fit_consistency(zrows)
            self._fit_whitening(zrows)
        self._calibrate_deviation(table)

        self._build_points(table)
        self._calibrate_novelty()

        self.ok = True

    # -- per-column statistics -------------------------------------------

    def _column_stats(self, table, width):
        for pos in range(width):
            values = [row[pos] for row in table if row[pos] is not None]
            if not values:
                self.med.append(0.0)
                self.su.append(float("inf"))
                self.sl.append(float("inf"))
                self.lo.append(0.0)
                self.hi.append(0.0)
                self.mean.append(0.0)
                self.sd.append(0.0)
                self.positive.append(False)
                continue

            ordered = sorted(values)
            med = step1._quantile(ordered, 0.5)
            q25 = step1._quantile(ordered, 0.25)
            q75 = step1._quantile(ordered, 0.75)
            mean = sum(values) / len(values)
            if len(values) > 1:
                var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
                sd = math.sqrt(var)
            else:
                sd = 0.0

            # Spread measured separately above and below the median, so a
            # skewed column is judged against its own shape rather than
            # against a symmetric one it does not have.
            su = q75 - med
            sl = med - q25
            if su <= EPS:
                su = 0.6745 * sd
            if sl <= EPS:
                sl = 0.6745 * sd
            if su <= EPS:
                su = float("inf")
            if sl <= EPS:
                sl = float("inf")

            self.med.append(med)
            self.su.append(su)
            self.sl.append(sl)
            self.lo.append(ordered[0])
            self.hi.append(ordered[-1])
            self.mean.append(mean)
            self.sd.append(sd if sd > EPS else 0.0)
            self.positive.append(len(values) >= MIN_TRAIN and ordered[0] > 0.0)

            if sd > EPS and len(values) >= 2:
                self.live.append(pos)

    # -- learned nesting constraints -------------------------------------

    def _learn_pairs(self, complete):
        """Ordered pairs no past batch ever breaks, and that are not vacuous.

        A constraint is kept only if the two readings actually meet somewhere
        in the cellar -- within PAIR_SLACK of the second one's range -- so
        'density is below pH' (true, and only because of their units) is not
        mistaken for 'free SO2 is below total SO2' (true because one is part
        of the other).
        """
        if len(complete) < MIN_TRAIN:
            return

        for a in self.live:
            for b in self.live:
                if a == b:
                    continue
                span = self.hi[b] - self.lo[b]
                if span <= EPS:
                    continue
                if self.lo[b] > self.hi[a]:
                    # The columns never overlap at all; any ordering between
                    # them is about their units, not about the wine.
                    continue
                holds = True
                min_gap = None
                for values in complete:
                    gap = values[b] - values[a]
                    if gap < 0.0:
                        holds = False
                        break
                    if min_gap is None or gap < min_gap:
                        min_gap = gap
                if not holds or min_gap is None:
                    continue
                if min_gap > PAIR_SLACK * span:
                    continue
                self.pairs.append((a, b, 1e-9 * (abs(span) + 1.0)))

    # -- reading against the rest of the sheet ---------------------------

    def _standardise(self, values):
        """The live readings as z-scores; a gap sits at the column mean."""
        out = []
        for pos in self.live:
            value = values[pos]
            if value is None:
                out.append(0.0)
            else:
                out.append((value - self.mean[pos]) / self.sd[pos])
        return out

    def _correlation(self, zrows):
        d = len(self.live)
        m = len(zrows)
        matrix = [[0.0] * d for _ in range(d)]
        for z in zrows:
            for a in range(d):
                za = z[a]
                row_a = matrix[a]
                for b in range(a + 1):
                    row_a[b] += za * z[b]
        for a in range(d):
            for b in range(a + 1):
                value = matrix[a][b] / m
                matrix[a][b] = value
                matrix[b][a] = value
        return matrix

    def _fit_consistency(self, zrows):
        """Ridge-regress each live reading on all the others.

        This is what gives odd its sense of a reading that 'doesn't fit':
        the other ten readings say what this one should have been, and the
        residual says how far off it is in the units residuals normally have.
        """
        d = len(self.live)
        corr = self._correlation(zrows)
        self.corr = corr

        self.res_coef = [None] * d
        self.res_sigma = [None] * d

        for a in range(d):
            others = [b for b in range(d) if b != a]
            if not others:
                continue
            size = len(others)
            matrix = [[0.0] * size for _ in range(size)]
            rhs = [0.0] * size
            for p, b in enumerate(others):
                rhs[p] = corr[a][b]
                for q, c in enumerate(others):
                    matrix[p][q] = corr[b][c]
                matrix[p][p] += RIDGE
            weights = _pd_solve(matrix, rhs)
            if weights is None:
                continue

            residuals = []
            for z in zrows:
                predicted = 0.0
                for p, b in enumerate(others):
                    w = weights[p]
                    if w:
                        predicted += w * z[b]
                residuals.append(z[a] - predicted)

            # Robust scale, so the handful of sheets that really are wrong in
            # the training set do not widen the bar that catches them.
            sigma = 1.4826 * _median([abs(r) for r in residuals])
            if sigma < RES_MIN_SIGMA:
                sigma = RES_MIN_SIGMA

            self.res_coef[a] = [
                (others[p], weights[p]) for p in range(size) if weights[p]
            ]
            self.res_sigma[a] = sigma

        stats = []
        for z in zrows:
            stat = self._residual_stat(z, [True] * d)
            if stat is not None:
                stats.append(stat)
        if stats:
            cutoff = RES_MARGIN * step1._quantile(sorted(stats), RES_QUANTILE)
            self.res_cutoff = cutoff if cutoff > RES_FLOOR else RES_FLOOR

    def _residual_stat(self, z, present):
        """Worst standardised 'does not fit the sheet' residual, or None."""
        worst = None
        for a, coef in enumerate(self.res_coef):
            if coef is None or not present[a]:
                continue
            predicted = 0.0
            for b, w in coef:
                predicted += w * z[b]
            stat = abs(z[a] - predicted) / self.res_sigma[a]
            if worst is None or stat > worst:
                worst = stat
        return worst

    # -- deviation threshold ---------------------------------------------

    def _deviation(self, values):
        """Worst robust distance from a column's median, in that side's units."""
        worst = 0.0
        for pos in self.live:
            value = values[pos]
            if value is None:
                continue
            centre = self.med[pos]
            if value > centre:
                scale = self.su[pos]
                d = (value - centre) / scale if scale > EPS else 0.0
            else:
                scale = self.sl[pos]
                d = (centre - value) / scale if scale > EPS else 0.0
            if d > worst:
                worst = d
        return worst

    def _calibrate_deviation(self, table):
        if not self.enough:
            self.dev_cutoff = DEV_FALLBACK
            return
        stats = [self._deviation(values) for values in table]
        if not stats:
            self.dev_cutoff = DEV_FALLBACK
            return
        cutoff = DEV_MARGIN * step1._quantile(sorted(stats), DEV_QUANTILE)
        self.dev_cutoff = cutoff if cutoff > DEV_FLOOR else DEV_FLOOR

    # -- whitened space for novelty --------------------------------------

    def _fit_whitening(self, zrows):
        """Transform that turns the cellar's correlations into a round cloud.

        Without it, a batch sitting on the wrong side of the density/alcohol
        relationship looks ordinary, because it is ordinary on each reading
        taken alone.
        """
        corr = getattr(self, "corr", None)
        if corr is None:
            corr = self._correlation(zrows)
        d = len(self.live)
        matrix = [[corr[a][b] for b in range(d)] for a in range(d)]
        for a in range(d):
            matrix[a][a] += RIDGE
        lower = _cholesky(matrix)
        if lower is None:
            return
        self.white = _invert_lower(lower)

    def whiten(self, z):
        if self.white is None:
            return list(z)
        out = []
        for i, row in enumerate(self.white):
            total = 0.0
            for j in range(i + 1):
                w = row[j]
                if w:
                    total += w * z[j]
            out.append(total)
        return out

    def _build_points(self, table):
        """Every past batch in whitened coordinates, plus its squared norm."""
        for values in table:
            z = self.whiten(self._standardise(values))
            self.points.append(z)
            self.norms.append(sum(x * x for x in z))

    def neighbour_distance(self, point, norm, skip=None):
        """Distance to the k-th nearest past batch."""
        points = self.points
        norms = self.norms
        n = len(points)
        if n == 0:
            return float("inf")

        distances = []
        push = distances.append
        for j in range(n):
            if j == skip:
                continue
            push(norm + norms[j] - 2.0 * sum(map(mul, point, points[j])))
        if not distances:
            return float("inf")

        k = NOVEL_K if NOVEL_K < len(distances) else len(distances)
        if k <= 1:
            best = min(distances)
        else:
            best = heapq.nsmallest(k, distances)[-1]
        if best <= 0.0:
            return 0.0
        return math.sqrt(best)

    def _calibrate_novelty(self):
        """How far the cellar's own batches sit from their k-th neighbour.

        Measured on a stride sample rather than every batch: a 99th
        percentile does not need 1279 points to be placed, and the full
        pairwise table would be the only slow thing in this file.
        """
        n = len(self.points)
        if n < NOVEL_K + 2:
            self.novel_cutoff = float("inf")
            return

        stride = 1 if n <= CALIB_SAMPLE else n // CALIB_SAMPLE
        stats = []
        for i in range(0, n, stride):
            stats.append(
                self.neighbour_distance(self.points[i], self.norms[i], skip=i)
            )
            if len(stats) >= CALIB_SAMPLE:
                break

        if not stats:
            self.novel_cutoff = float("inf")
            return
        cutoff = NOVEL_MARGIN * step1._quantile(sorted(stats), NOVEL_QUANTILE)
        if cutoff <= EPS:
            # Every batch has a near-duplicate; fall back to a fixed radius
            # rather than declaring the whole cellar novel.
            cutoff = NOVEL_FALLBACK
        self.novel_cutoff = cutoff

    # -- reading an incoming sheet ---------------------------------------

    def read(self, row):
        """One incoming sheet as [value or None] over the checked readings."""
        values = []
        for i in self.cols:
            values.append(_finite(row[i]) if row is not None and len(row) > i else None)
        return values


_CACHE = {}
_CACHE_LIMIT = 4


def _sheets_for(train):
    """Prepare the cellar's notion of normal once per training set.

    odd and novel are each called 320 times with the same train rows, so the
    statistics, the constraints, the whitening and all three calibrations are
    computed on the first call and reused by the other 639.
    """
    key = id(train)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] is train and cached[1] == len(train):
        return cached[2]

    sheets = _Sheets(train)
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = (train, len(train), sheets)
    return sheets


# -- the two answers -----------------------------------------------------


def odd(train, row):
    """True if this lab sheet looks wrong rather than merely unusual.

    Flagged for: a plain reading that is blank or unreadable; a reading at or
    below zero in a column that is always positive; a violated nesting
    constraint learned from the cellar (free SO2 above total SO2 and its
    kind); a reading implausibly far from its column's robust centre, which
    is what a shifted decimal point looks like; and a reading that
    contradicts the rest of its own sheet, which is what a drifting sensor
    looks like.

    The last two thresholds are calibrated on the training sheets, so on a
    clean set a percent or two of real batches are flagged and genuine
    corruption clears the line by orders of magnitude.  A blank *goal* cell
    is not a fault -- Alcohol- and Quality+ are legitimately empty before the
    panel sits -- so only plain readings are required to be present.
    """
    sheets = _sheets_for(train)
    if not sheets.ok or row is None:
        # No cellar to compare against, or no sheet: nothing can be said,
        # and guessing 'wrong' would send the bench chasing nothing.
        return False

    values = sheets.read(row)

    # 1. A sheet with a hole in it.
    for pos in sheets.required:
        if values[pos] is None:
            return True

    # 2. A reading no sensor produces in a column that is always positive.
    for pos, value in enumerate(values):
        if value is None:
            continue
        if sheets.positive[pos] and value <= 0.0:
            return True

    if not sheets.live:
        return False

    # 3. A broken nesting relation: part of a thing exceeding the whole.
    for a, b, tol in sheets.pairs:
        va = values[a]
        vb = values[b]
        if va is None or vb is None:
            continue
        if va > vb + tol:
            return True

    # 4. A reading far outside its own column's spread.
    if sheets._deviation(values) > sheets.dev_cutoff:
        return True

    # 5. A reading that does not fit the rest of this sheet.
    if sheets.res_cutoff != float("inf") and sheets.res_coef:
        z = sheets._standardise(values)
        present = [values[pos] is not None for pos in sheets.live]
        stat = sheets._residual_stat(z, present)
        if stat is not None and stat > sheets.res_cutoff:
            return True

    return False


def novel(train, row):
    """True if no past batch is close enough to predict this one from.

    Two ways a batch qualifies.  Either some reading lies outside the range
    the cellar has ever recorded for it, by more than half that reading's
    standard deviation -- chemistry nobody here has made.  Or the sheet as a
    whole sits further from its fifth-nearest past batch, in whitened
    coordinates, than the cellar's own batches sit from theirs: every number
    is believable alone, but the combination is new, and the correlations
    between readings are respected when measuring that, so a batch can be
    ordinary on all eleven readings and still be correctly called novel.

    A True here is not a claim that anything is wrong with the batch; it is a
    claim that a prediction for it would be an extrapolation, which is what
    the winemaker asked to be warned about.  A corrupted sheet will usually
    trip this as well as ``odd``, and should: it is both wrong and no basis
    for a forecast.
    """
    if not train or len(train) < 2:
        # Nothing has been made yet, so everything is unlike it.
        return True

    sheets = _sheets_for(train)
    if not sheets.ok or not sheets.live or row is None:
        # No comparable readings to judge by; claiming novelty would be as
        # unfounded as denying it, and the quieter answer does less harm.
        return False

    values = sheets.read(row)

    # Outside the cellar's recorded range on any single reading.
    for pos in sheets.live:
        value = values[pos]
        if value is None:
            continue
        margin = NOVEL_RANGE_SD * sheets.sd[pos]
        if value > sheets.hi[pos] + margin or value < sheets.lo[pos] - margin:
            return True

    if sheets.novel_cutoff == float("inf") or not sheets.points:
        # Too few past batches to say what a normal distance between batches
        # even is; the range check above is all that can be stood behind.
        return False

    point = sheets.whiten(sheets._standardise(values))
    norm = sum(x * x for x in point)
    distance = sheets.neighbour_distance(point, norm)
    return bool(distance > sheets.novel_cutoff)
