"""Step 9 of the winemaker's assistant.

Two requests, and neither one is a prediction -- both are about when to
trust the sheet in front of you:

  "Flag any lab sheet that looks wrong: a typo, a broken sensor, a
   reading that doesn't fit."                        -> odd(train, row)

  "Warn me when a batch is unlike anything we've made before, so I
   don't trust a prediction for it."                 -> novel(train, row)

and the one line the cellar actually gets read out:

  report(train, row)   -- the warning in plain words, or "this is fine"

Input convention (same as steps 1-8)
------------------------------------
`train` is a list of lists.  train[0] is the header (strings); every
later row holds numbers.  A column name ending in '+' is a goal to
maximize, one ending in '-' is a goal to minimize, anything else is a
lab reading.  `row` is one batch in the same column order.

Both questions are about the lab sheet, so both answers look only at the
reading columns.  'Quality+' and 'Alcohol-' are the panel's verdict, not
measurements: a missing or strange score is not a broken sensor, and a
batch is not unprecedented because the panel liked it.  A reading the
sheet simply does not carry (blank, or '?') is never complained about --
there is nothing there to be wrong -- but a cell that cannot be read as a
number at all is exactly the typo this step is for.

Two different warnings
----------------------
They are deliberately separate, and a batch can trip either, both or
neither:

  odd()   says the numbers themselves are suspect -- do not feed this
          sheet to anything until someone has looked at the barrel.
  novel() says the numbers are fine, but we have no precedent: the
          prediction machinery from steps 2, 4 and 7 is an argument from
          similar past batches, and there are no similar past batches.

How odd() decides
-----------------
Four nets, cheapest and most certain first.

  1. A cell that cannot be read -- junk text, NaN, or a sheet that stops
     before the column does.

  2. A reading that contradicts the cellar's own physics: a negative
     value in a column that has never gone below zero, or a flat zero in
     a column that has never read zero (a probe that has come unplugged
     reads nothing, and "nothing" is not a measurement), or a value a
     whole span beyond the entire record.

  3. A single reading far from where that column normally sits, measured
     in median-absolute-deviations rather than standard deviations.  The
     median and the MAD are used on purpose: a decimal point in the
     wrong place would inflate a mean and a standard deviation enough to
     hide itself, and the whole job here is to catch it.

  4. A reading that does not fit the rest of the sheet.  Each reading is
     predicted from the other ten by a ridge fit on the z-scored
     columns, and the leftover is compared with the leftovers the
     cellar's own sheets produce.  This is the net that catches two
     columns entered the wrong way round, or a density that no longer
     agrees with the sugar and the alcohol: every number is plausible on
     its own, and the combination is not.

Bars 3 and 4 are not set by taste.  Each is set at the 99th percentile
of the very same statistic computed on the cellar's own sheets, floored
at four robust deviations, so by construction about one sheet in a
hundred of normal production is queried.  A cellar whose readings have
long tails therefore gets a high bar on purpose: a flag that fires on
one sheet in ten is a flag nobody reads.

How novel() decides
-------------------
Distance to the fifth-nearest past batch, in the z-scored reading space,
against the same distance measured on the past batches themselves: a
batch is unlike anything we have made when it sits further from its five
nearest neighbours than all but 1% of our own batches do, with a small
margin on top.  The fifth rather than the first, so that one freak
barrel in an empty corner cannot vouch for a second one.

Every reading counts equally here, unlike step 2, which weighted
readings by how much they track Quality+.  That weighting is right when
the question is "what will this score"; it is wrong here, because a
batch can be unprecedented in a reading that says nothing about the
score, and that is still a batch no prediction covers.

With fewer than ten past batches novel() is True for everything: there
is no record to recognise anything against, which is itself the warning
the winemaker asked for.  odd(), the other way round, stays False on a
cellar that small -- you cannot call a sheet wrong with nothing to hold
it up against.

Cost
----
Everything derived from one train list is built once and cached on it:
the robust centre and spread of each reading, the eleven-by-eleven
correlation table, the ten-term ridge fit for each reading, the spread
of its leftovers, and the neighbour distances of a sample of past
batches.  That is a handful of passes over the training rows plus eleven
solves of a ten-by-ten system -- about a second on 1279 rows.
Afterwards odd() is ~130 multiply-adds (microseconds) and novel() is one
early-abandoned scan of the training rows (a few milliseconds), so the
stated workload of 320 of each finishes in a couple of seconds, far
inside the 90 allowed.  Only the Python standard library is used.
"""

import math
import random
import sys
import time

import step1
import step2
import step4
import step7

# Below this many past batches there is no record to judge against.
MIN_ROWS = 10

# Share of the cellar's own sheets we are willing to query, which is what
# sets the bars for "far from usual" and "does not fit".
ODD_SHARE = 0.01
ODD_FLOOR = 4.0          # ... but never flag inside four robust deviations

# A reading this many whole spans beyond the record is a typo, not a vintage.
OUTSIDE_SPANS = 1.0

# Ridge penalty for predicting one reading from the others, on the
# correlation scale (the readings are z-scored first).
RIDGE = 0.05

# Novelty: distance to the k-th nearest past batch.
NEAR_K = 5
NOVEL_SHARE = 0.01
NOVEL_MARGIN = 1.25
CAL_SAMPLE = 250         # past batches used to calibrate that distance

SEED = step2.SEED

_EPS = 1e-9
_BLANKS = ("", "?", "-", "na", "n/a", "nan", "none", "null")


# ---------------------------------------------------------------- numbers --

def _cell(row, i):
    """(value, state) for one cell: state is 'ok', 'blank', 'bad' or 'short'.

    'blank' is a reading the sheet does not carry, which is not an error.
    'bad' is a cell that is there and cannot be read as a number, which
    is.
    """
    if i >= len(row):
        return None, "short"
    v = row[i]
    if v is None:
        return None, "blank"
    if isinstance(v, str):
        if v.strip().lower() in _BLANKS:
            return None, "blank"
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None, "bad"
    if f != f or abs(f) == float("inf"):
        return None, "bad"
    return f, "ok"


def _percentile(ordered, q):
    """Linear-interpolated percentile of an already sorted list."""
    n = len(ordered)
    if n == 0:
        return None
    if n == 1:
        return ordered[0]
    pos = q * (n - 1)
    if pos <= 0.0:
        return ordered[0]
    if pos >= n - 1:
        return ordered[-1]
    low = int(math.floor(pos))
    share = pos - low
    return ordered[low] * (1.0 - share) + ordered[low + 1] * share


def _spread(ordered, centre):
    """A robust spread of a sorted column: MAD, then the IQR, then the sd.

    The median absolute deviation first, because one wrong number must
    not be allowed to widen the yardstick that is supposed to catch it.
    A column of mostly-repeated values can have a zero MAD, so the
    inter-quartile range and finally the standard deviation stand behind
    it; a column with no spread at all returns 0 and is simply not used.
    """
    n = len(ordered)
    if n < 2:
        return 0.0
    dev = sorted(abs(v - centre) for v in ordered)
    mad = _percentile(dev, 0.5)
    if mad > 0.0:
        return mad * 1.4826               # MAD -> sd of a normal column
    iqr = _percentile(ordered, 0.75) - _percentile(ordered, 0.25)
    if iqr > 0.0:
        return iqr / 1.349
    mean = sum(ordered) / n
    var = sum((v - mean) ** 2 for v in ordered) / n
    return math.sqrt(var) if var > 0.0 else 0.0


def _say(name):
    """A column name as the cellar says it."""
    return step7._pretty(name)


def _fmt(x):
    """A number as the cellar would write it."""
    return step7._fmt(x)


# ------------------------------------------------------------------ frame --

class _Frame(object):
    """Everything derived from one set of training rows."""

    __slots__ = ("ok", "n", "header", "readings", "fixed",
                 "cols", "name", "med", "scale", "lo", "hi", "mean", "sd",
                 "beta", "rmed", "rscale", "uni_bar", "fit_bar",
                 "points", "near_k", "near_bar", "cal")


def _blank_frame():
    frame = _Frame()
    frame.ok = False
    frame.n = 0
    frame.header = []
    frame.readings = []
    frame.fixed = []
    frame.cols = []
    frame.name = []
    frame.med = []
    frame.scale = []
    frame.lo = []
    frame.hi = []
    frame.mean = []
    frame.sd = []
    frame.beta = []
    frame.rmed = []
    frame.rscale = []
    frame.uni_bar = float("inf")
    frame.fit_bar = float("inf")
    frame.points = []
    frame.near_k = 1
    frame.near_bar = float("inf")
    frame.cal = []
    return frame


def _build(train):
    """Column statistics, the fit of each reading on the others, and the bars."""
    frame = _blank_frame()
    if not train or len(train) < 2:
        return frame

    header = [str(s).strip() for s in train[0]]
    _goals, readings = step1._split_columns(header)
    frame.header = header
    frame.readings = list(readings)

    data = list(train[1:])
    frame.n = len(data)
    if frame.n < MIN_ROWS or not readings:
        return frame

    # --- one column at a time -------------------------------------------
    for i in readings:
        values = step1._column(data, i)
        if len(values) < 2:
            continue                      # nothing measured: nothing to say
        ordered = sorted(values)
        mean = sum(ordered) / len(ordered)
        var = sum((v - mean) ** 2 for v in ordered) / len(ordered)
        if var <= 1e-12:
            # a reading that has never once moved: any departure from it is
            # a broken sensor, and no scale is needed to see that
            frame.fixed.append((i, ordered[0]))
            continue
        scale = _spread(ordered, _percentile(ordered, 0.5))
        if scale <= 0.0:
            continue
        frame.cols.append(i)
        frame.name.append(header[i])
        frame.med.append(_percentile(ordered, 0.5))
        frame.scale.append(scale)
        frame.lo.append(ordered[0])
        frame.hi.append(ordered[-1])
        frame.mean.append(mean)
        frame.sd.append(math.sqrt(var))

    frame.ok = bool(frame.readings)
    if not frame.cols:
        return frame

    # --- the cellar as points, on the familiar z-scale ------------------
    d = len(frame.cols)
    points = []
    for row in data:
        p = []
        for k, i in enumerate(frame.cols):
            v = step1._value(row, i)
            p.append(0.0 if v is None else (v - frame.mean[k]) / frame.sd[k])
        points.append(tuple(p))
    frame.points = points
    frame.near_k = max(1, min(NEAR_K, len(points) - 1))

    # --- each reading predicted from the other ten ----------------------
    n = len(points)
    corr = [[0.0] * d for _ in range(d)]
    for p in points:
        for a in range(d):
            pa = p[a]
            rowa = corr[a]
            for b in range(a, d):
                rowa[b] += pa * p[b]
    for a in range(d):
        for b in range(a, d):
            c = corr[a][b] / n
            corr[a][b] = c
            corr[b][a] = c

    for j in range(d):
        others = [q for q in range(d) if q != j]
        coef = None
        if others:
            b = [corr[q][j] for q in others]
            lam = RIDGE
            for _ in range(6):
                a = [[corr[p][q] + (lam if p == q else 0.0) for q in others]
                     for p in others]
                coef = step4._cholesky_solve(a, b)
                if coef is not None:
                    break
                lam *= 10.0               # near-copies of each other: lean harder
        if coef is None:
            frame.beta.append(None)       # no honest fit: this net stays shut
            frame.rmed.append(0.0)
            frame.rscale.append(0.0)
            continue
        vec = [0.0] * d
        for t, q in enumerate(others):
            vec[q] = coef[t]
        frame.beta.append(vec)

        left = []
        for p in points:
            want = 0.0
            for q, c in enumerate(vec):
                if c:
                    want += c * p[q]
            left.append(p[j] - want)
        left.sort()
        med = _percentile(left, 0.5)
        frame.rmed.append(med)
        frame.rscale.append(_spread(left, med))

    # --- where to put the bars, read off the cellar's own sheets --------
    # The same two statistics odd() thresholds are computed on every past
    # sheet; the bar is their 99th percentile.  The fit is calibrated on
    # the rows it was fitted to, which makes the bar a hair tight with
    # 1279 rows and eleven columns -- not enough to matter, and in the
    # direction of asking rather than assuming.
    uni = []
    fit = []
    for row in data:
        u, _uk, f, _fk, _want = _scores(frame, row)
        uni.append(u)
        fit.append(f)
    uni.sort()
    fit.sort()
    if uni:
        frame.uni_bar = max(_percentile(uni, 1.0 - ODD_SHARE), ODD_FLOOR)
    if fit:
        frame.fit_bar = max(_percentile(fit, 1.0 - ODD_SHARE), ODD_FLOOR)

    # --- how far apart our own batches are ------------------------------
    idxs = list(range(n))
    if n > CAL_SAMPLE:
        random.Random(SEED).shuffle(idxs)
        idxs = idxs[:CAL_SAMPLE]
    gaps = sorted(_far(frame, points[i], skip=i) for i in idxs)
    frame.cal = gaps
    bar = _percentile(gaps, 1.0 - NOVEL_SHARE) * NOVEL_MARGIN
    typical = _percentile(gaps, 0.5) * NOVEL_MARGIN
    if typical is not None and bar < typical:
        bar = typical                     # a near-duplicate cellar
    if bar is None or bar <= 1e-9:
        # every past batch has a twin: fall back to the distance two
        # unrelated batches would sit apart on this many readings
        bar = math.sqrt(float(d))
    frame.near_bar = bar
    return frame


# A small cache, so 320 calls with the same train list build the frame once.
_FRAMES = {}


def _frame(train):
    key = id(train)
    hit = _FRAMES.get(key)
    if hit is not None and hit[0] is train and hit[1] == len(train):
        return hit[2]
    if len(_FRAMES) > 4:
        _FRAMES.clear()
    built = _build(train)
    _FRAMES[key] = (train, len(train), built)
    return built


# ----------------------------------------------------------------- scores --

def _encode(frame, row):
    """One sheet as z-scores; a blank reading becomes 0, the column's normal."""
    out = []
    for k, i in enumerate(frame.cols):
        v = step1._value(row, i)
        out.append(0.0 if v is None else (v - frame.mean[k]) / frame.sd[k])
    return out


def _scores(frame, row):
    """(worst lone reading, its column, worst misfit, its column, expected).

    The first number is how far the most unusual single reading sits from
    its column's median, in robust deviations.  The second is how far the
    worst-fitting reading sits from what the other readings imply, in
    robust deviations of the leftovers the cellar's own sheets produce.
    `expected` is what that reading would have had to be to fit, in the
    column's own units, which is the useful thing to tell the cellar.
    """
    uni = 0.0
    uni_k = -1
    fit = 0.0
    fit_k = -1
    expect = None
    if not frame.cols:
        return uni, uni_k, fit, fit_k, expect

    z = _encode(frame, row)
    for k, i in enumerate(frame.cols):
        v = step1._value(row, i)
        if v is None:
            continue                      # nothing there to be wrong
        s = abs(v - frame.med[k]) / frame.scale[k]
        if s > uni:
            uni = s
            uni_k = k

        vec = frame.beta[k]
        if vec is None or frame.rscale[k] <= 0.0:
            continue
        want = 0.0
        for q, c in enumerate(vec):
            if c:
                want += c * z[q]
        r = abs((z[k] - want) - frame.rmed[k]) / frame.rscale[k]
        if r > fit:
            fit = r
            fit_k = k
            expect = frame.mean[k] + frame.sd[k] * (want + frame.rmed[k])
    return uni, uni_k, fit, fit_k, expect


# ------------------------------------------------------------- neighbours --

def _far(frame, z, skip=-1):
    """Distance to the k-th nearest past batch, in the z-scored space.

    Rows that cannot make the shortlist are abandoned part-way through
    their distance, which is what keeps a scan of the whole cellar down
    to a couple of milliseconds.
    """
    k = frame.near_k
    best = []
    worst = float("inf")
    for idx, p in enumerate(frame.points):
        if idx == skip:
            continue
        d = 0.0
        for q, x in enumerate(p):
            diff = z[q] - x
            d += diff * diff
            if d >= worst:
                break                     # cannot make the shortlist
        else:
            if len(best) < k:
                best.append(d)
                if len(best) == k:
                    best.sort()
                    worst = best[-1]
            else:
                best[-1] = d
                best.sort()
                worst = best[-1]
    if not best:
        return 0.0
    best.sort()
    return math.sqrt(best[-1])


# ------------------------------------------------------------------- odd --

def _fault(frame, row):
    """What is wrong with this lab sheet, in words, or None if nothing is.

    The checks run cheapest and most certain first, so the sentence the
    cellar gets names the clearest thing wrong rather than the subtlest.
    """
    if not frame.ok:
        return None                       # no record: nothing to judge against

    # 1. a cell nobody can read
    for i in frame.readings:
        _v, state = _cell(row, i)
        if state == "short":
            return "the sheet carries no %s at all" % _say(frame.header[i])
        if state == "bad":
            return ("%s reads %r, which is not a number"
                    % (_say(frame.header[i]), row[i]))

    # 2. a reading that has never moved before
    for i, fixed in frame.fixed:
        v = step1._value(row, i)
        if v is None:
            continue
        if abs(v - fixed) > 1e-9 * (1.0 + abs(fixed)):
            return ("%s reads %s where every past batch read %s"
                    % (_say(frame.header[i]), _fmt(v), _fmt(fixed)))

    # 3. a reading the cellar could not physically produce
    for k, i in enumerate(frame.cols):
        v = step1._value(row, i)
        if v is None:
            continue
        if v < 0.0 and frame.lo[k] >= 0.0:
            return "%s reads %s, below zero" % (_say(frame.name[k]), _fmt(v))
        if v == 0.0 and frame.lo[k] > 0.0:
            return ("%s reads nothing at all, and the lowest we have ever"
                    " measured is %s" % (_say(frame.name[k]),
                                         _fmt(frame.lo[k])))
        span = frame.hi[k] - frame.lo[k]
        if v > frame.hi[k] + OUTSIDE_SPANS * span or \
           v < frame.lo[k] - OUTSIDE_SPANS * span:
            return ("%s reads %s; our whole record runs %s to %s"
                    % (_say(frame.name[k]), _fmt(v),
                       _fmt(frame.lo[k]), _fmt(frame.hi[k])))

    # 4. and 5. a lone reading far from usual, or one that contradicts the rest
    uni, uni_k, fit, fit_k, expect = _scores(frame, row)
    if uni_k >= 0 and uni >= frame.uni_bar:
        v = step1._value(row, frame.cols[uni_k])
        return ("%s reads %s, far from the %s we normally see"
                % (_say(frame.name[uni_k]), _fmt(v), _fmt(frame.med[uni_k])))
    if fit_k >= 0 and fit >= frame.fit_bar:
        v = step1._value(row, frame.cols[fit_k])
        return ("%s reads %s, which does not fit the rest of the sheet (the"
                " other readings say about %s)"
                % (_say(frame.name[fit_k]), _fmt(v),
                   _fmt(expect) if expect is not None else "something else"))
    return None


def odd(train, row):
    """True if this lab sheet looks wrong.

    A typo, a sensor reading nothing, a value outside anything the cellar
    has produced, or a reading that contradicts the other ten.  Only the
    reading columns are judged -- the panel's score is not a measurement
    -- and a reading the sheet simply does not carry is never counted
    against it.  False when there is no record to judge against: with
    fewer than %d past batches, nothing can be called wrong.
    """ % MIN_ROWS
    if row is None:
        return False
    return _fault(_frame(train), row) is not None


# ----------------------------------------------------------------- novel --

def novel(train, row):
    """True if this batch is unlike any batch in `train`.

    The test is the distance to the fifth-nearest past batch on the
    z-scored lab readings, against the same distance measured among the
    past batches themselves: unlike means further out than all but 1% of
    our own batches, with a margin on top.  True for everything when
    there are too few past batches to recognise anything against, which
    is the warning itself; False when the record exists but no reading
    tells two batches apart.
    """
    if row is None:
        return True
    frame = _frame(train)
    if frame.n < MIN_ROWS:
        return True                       # no precedent for anything
    if not frame.cols:
        return False                      # a record, but no way to differ
    return _far(frame, _encode(frame, row)) >= frame.near_bar


# ---------------------------------------------------------------- words --

def report(train, row):
    """The warning for this batch in one line, or a line saying it is fine."""
    frame = _frame(train)
    fault = _fault(frame, row) if row is not None else None
    far = novel(train, row)
    if fault and far:
        return ("Check this sheet, and do not lean on a prediction for it: %s"
                " -- and we have made nothing like this batch before." % fault)
    if fault:
        return "Check this sheet: %s." % fault
    if far:
        return ("The sheet reads fine, but we have made nothing like this"
                " batch before -- a prediction for it is a guess.")
    return "The sheet reads fine, and we have made batches like this before."


# ------------------------------------------------------------------- CLI --

def _slip(row, i):
    """A decimal point in the wrong place."""
    out = list(row)
    out[i] = row[i] * 10.0
    return out


def _dead(row, i):
    """A probe that has come unplugged."""
    out = list(row)
    out[i] = 0.0
    return out


def _swapped(row, i, j):
    """Two columns entered the wrong way round."""
    out = list(row)
    out[i], out[j] = row[j], row[i]
    return out


def _chimera(frame, rows, rng):
    """A batch whose every reading is real but borrowed from a different one.

    Nothing on the sheet is strange by itself; the combination may never
    have happened.  This is what novel() is for and odd() is not.
    """
    out = list(rows[rng.randrange(len(rows))])
    for i in frame.readings:
        donor = rows[rng.randrange(len(rows))]
        out[i] = donor[i]
    return out


def _pushed(frame, row, rng, sds=3.0):
    """A batch shifted bodily off the end of the cellar's record."""
    out = list(row)
    for k, i in enumerate(frame.cols):
        way = 1.0 if rng.random() < 0.5 else -1.0
        out[i] = row[i] + way * sds * frame.sd[k]
    return out


def main(argv):
    if len(argv) != 2:
        print("usage: python step9.py data.csv")
        return 1

    rows = step1.load_csv(argv[1])
    train, test = step2._split(rows)

    began = time.time()
    frame = _frame(train)
    setup = time.time() - began
    if not frame.ok:
        print("no usable lab readings in %s" % argv[1])
        return 1

    print("train %d batches, test %d batches, %d readings judged"
          % (len(train) - 1, len(test) - 1, len(frame.cols)))
    print("frame built in %.2f seconds" % setup)
    print("\nbars, read off the cellar's own sheets:")
    print("  lone reading     %.1f robust deviations" % frame.uni_bar)
    print("  misfit reading   %.1f robust deviations" % frame.fit_bar)
    if frame.cal:
        print("  distance to the %dth nearest past batch:" % frame.near_k)
        print("    typical %.2f, 99th percentile %.2f, bar %.2f"
              % (_percentile(frame.cal, 0.5),
                 _percentile(frame.cal, 0.99), frame.near_bar))

    # --- how often each warning fires on honest sheets -------------------
    began = time.time()
    train_odd = sum(1 for r in train[1:] if odd(train, r))
    test_odd = sum(1 for r in test[1:] if odd(train, r))
    test_novel = sum(1 for r in test[1:] if novel(train, r))
    spent = time.time() - began

    n_train = len(train) - 1
    n_test = len(test) - 1
    print("\nhonest sheets:")
    print("  odd() on our own past sheets   %d of %d (%.1f%%)"
          % (train_odd, n_train, 100.0 * train_odd / max(n_train, 1)))
    print("  odd() on unseen sheets         %d of %d (%.1f%%)"
          % (test_odd, n_test, 100.0 * test_odd / max(n_test, 1)))
    print("  novel() on unseen batches      %d of %d (%.1f%%)"
          % (test_novel, n_test, 100.0 * test_novel / max(n_test, 1)))

    # --- and whether it catches faults we plant ourselves ---------------
    rng = random.Random(SEED)
    scored = [r for r in test[1:]]
    caught = {"decimal slip": 0, "dead sensor": 0, "two columns swapped": 0}
    planted = 0
    for row in scored:
        i = frame.cols[rng.randrange(len(frame.cols))]
        if odd(train, _slip(row, i)):
            caught["decimal slip"] += 1
        j = frame.cols[rng.randrange(len(frame.cols))]
        if odd(train, _dead(row, j)):
            caught["dead sensor"] += 1
        a = rng.randrange(len(frame.cols))
        b = rng.randrange(len(frame.cols))
        while b == a:
            b = rng.randrange(len(frame.cols))
        if odd(train, _swapped(row, frame.cols[a], frame.cols[b])):
            caught["two columns swapped"] += 1
        planted += 1

    print("\nfaults planted in those same sheets, one at a time:")
    for name in ("decimal slip", "dead sensor", "two columns swapped"):
        print("  %-22s caught %.1f%%"
              % (name, 100.0 * caught[name] / max(planted, 1)))

    # --- unprecedented batches -------------------------------------------
    rng = random.Random(SEED + 1)
    made = min(100, len(train) - 1)
    chim = 0
    push = 0
    chim_odd = 0
    for _ in range(made):
        c = _chimera(frame, train[1:], rng)
        if novel(train, c):
            chim += 1
        if odd(train, c):
            chim_odd += 1
        p = _pushed(frame, train[1 + rng.randrange(len(train) - 1)], rng)
        if novel(train, p):
            push += 1

    print("\nbatches we have never made:")
    print("  readings borrowed from different batches, called novel  %.1f%%"
          % (100.0 * chim / max(made, 1)))
    print("    (odd() also queries %.1f%% of those sheets)"
          % (100.0 * chim_odd / max(made, 1)))
    print("  every reading pushed 3 sd off the record, called novel   %.1f%%"
          % (100.0 * push / max(made, 1)))

    # --- what the cellar gets told ---------------------------------------
    print("\nwhat the cellar gets told:")
    shown = 0
    for row in scored:
        if odd(train, row) or novel(train, row):
            print("  %s" % report(train, row))
            shown += 1
            if shown >= 4:
                break
    if not shown:
        print("  %s" % report(train, scored[0]))
    print("\n  a planted slip: %s"
          % report(train, _slip(scored[0], frame.cols[0])))
    print("  a borrowed-readings batch: %s"
          % report(train, _chimera(frame, train[1:], random.Random(SEED + 2))))

    print("\n%d odd() and %d novel() calls in %.2f seconds"
          % (n_train + n_test + 3 * planted + made, n_test + 2 * made, spent))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
