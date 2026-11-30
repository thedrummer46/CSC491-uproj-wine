"""Step 10 helpers for the winemaker's AI assistant.

Two questions about the assistant itself, rather than about any batch:

  * ``vs_random(rows, label, budget=20)`` -> ``'better'``, ``'same'`` or
                            ``'worse'``: are the batches :func:`step5.choose`
                            puts in front of the panel better than the same
                            number of batches pulled off the rack at random?
  * ``vs_baseline(train, test)``          -> ``'better'``, ``'same'`` or
                            ``'worse'``: is :func:`step2.guess` more accurate
                            on batches it has never seen than simply quoting
                            the average score of the history?

Both answers are verdicts from a statistical test, not from one lucky run.
A single head-to-head proves nothing: pick twenty batches at random and you
will sometimes stumble on the best wine in the cellar, and a model can beat
the average on one batch by chance.  So each question is turned into a set of
*paired* measurements -- the two methods judged on the same pool, or on the
same batch -- and the pairs are tested for a difference that random luck
would not explain.

The test used
-------------
In both cases the thing measured is a list of per-pair differences, which is
exactly the shape a paired test wants.  Rather than assume those differences
are bell-shaped (tasting scores are lumpy whole numbers, and absolute errors
are skewed by nature), the null hypothesis "the two methods are
interchangeable, so the sign of each difference is a coin toss" is tested
directly by flipping the signs:

  * few pairs (the tasting trials): every one of the 2**n sign patterns is
    enumerated, which gives an exact two-sided p-value;
  * many pairs (the per-batch errors, hundreds of them): the same statistic
    under the same null is normal to a very good approximation, so the
    p-value comes from the paired z-test, with sign flipping kept for the
    awkward middle sizes.

A p-value below ``ALPHA`` reports a winner in whichever direction the mean
difference points; anything else is ``'same'`` -- there is a difference in the
numbers, but not one worth claiming.

How the tasting trial is made to vary
-------------------------------------
:func:`step5.choose` is deterministic: run it twice on the same cellar and it
picks the same batch twice, so repeating it on the whole rack would give one
measurement nine times over.  Each trial therefore draws a fresh random
sub-pool of the rack (``POOL_FRACTION`` of it) and runs *both* methods on that
same sub-pool with the same budget -- the active search against random
tasting, over and over, on a different corner of the cellar each time.  The
two picks are then scored on the goals the panel actually reported, weighed
the way :mod:`step5` weighs them (scoring high leads, low alcohol decides
close calls), and normalized over every batch tasted in the whole experiment
so both arms are judged on one scale.

Reuse: :mod:`step1` reads the header and pulls numbers safely out of a row,
:mod:`step2` supplies the prediction and the cached view of the history,
:mod:`step3` splits a test table that may or may not repeat its header, and
:mod:`step5` supplies the active search, its goal weighting and its "best of
what was tasted" rule -- which is what makes the random arm a fair
comparison: both arms pick their winner with the same function.

Cost: one call each.  The tasting trials run on sub-pools and the surrogates
are the cheap running-totals model of :mod:`step4`, so the nine trials take a
few seconds; the error comparison is one :func:`step2.guess` per test batch.
A hard ``TIME_BUDGET`` stops the trials early (never below ``MIN_TRIALS``) if
an unusually large cellar makes them slow.

Plain Python 3, standard library only.
"""

from math import erfc, sqrt
import random
import time

import step1
import step2
import step3
import step5

# A winner is only reported when luck alone would explain the gap this
# rarely.
ALPHA = 0.05

# Head-to-head tasting trials, and the fewest we will settle for if the
# clock runs short.
TRIALS = 9
MIN_TRIALS = 6

# Each trial runs both methods on this share of the rack (capped, and never
# smaller than the budget itself), which is what makes the deterministic
# search give a different answer each time.
POOL_FRACTION = 0.6
POOL_CAP = 600

# Seconds the tasting trials may take before stopping early.
TIME_BUDGET = 60.0

# Up to this many pairs the sign-flip test is enumerated exactly; beyond
# this many it is sampled; past PLENTY the paired z-test is used instead.
EXACT_MAX = 14
PLENTY = 30
RESAMPLES = 4000

_EPS = step2._EPS


# ------------------------------------------------------------------ statistics

def _mean(vals):
    return sum(vals) / float(len(vals))


def _sd(vals):
    """Sample standard deviation, or ``0.0`` when there is no spread."""
    n = len(vals)
    if n < 2:
        return 0.0
    m = _mean(vals)
    var = sum((v - m) * (v - m) for v in vals) / float(n - 1)
    return sqrt(var) if var > _EPS else 0.0


def _p_normal(diffs):
    """Two-sided p-value of the paired z-test on the differences."""
    n = len(diffs)
    m = _mean(diffs)
    s = _sd(diffs)
    if s <= _EPS:
        return 0.0 if abs(m) > _EPS else 1.0
    z = m / (s / sqrt(n))
    return erfc(abs(z) / sqrt(2.0))


def _p_exact(diffs):
    """Two-sided p-value by enumerating every sign pattern (exact).

    Under the null the two methods are interchangeable, so each difference is
    as likely to have come out negative as positive; the p-value is the share
    of sign patterns whose total is at least as extreme as the one observed.
    """
    n = len(diffs)
    target = abs(sum(diffs)) - _EPS
    hits = 0
    for mask in range(1 << n):
        total = 0.0
        for pos, d in enumerate(diffs):
            total += -d if (mask >> pos) & 1 else d
        if abs(total) >= target:
            hits += 1
    return hits / float(1 << n)


def _p_sampled(diffs, seed=10):
    """The same sign-flip p-value, sampled when enumeration is too wide."""
    rnd = random.Random(seed)
    target = abs(sum(diffs)) - _EPS
    hits = 0
    for _ in range(RESAMPLES):
        total = 0.0
        for d in diffs:
            total += d if rnd.random() < 0.5 else -d
        if abs(total) >= target:
            hits += 1
    return (hits + 1) / float(RESAMPLES + 1)


def pvalue(diffs):
    """Two-sided p-value for a list of paired differences.

    Exact for a handful of pairs, sampled for a few dozen, and the paired
    z-test once there are enough pairs for it to agree with either.
    """
    diffs = [float(d) for d in diffs]
    if not diffs:
        return 1.0
    if all(abs(d) <= _EPS for d in diffs):
        return 1.0
    n = len(diffs)
    if n >= PLENTY:
        return _p_normal(diffs)
    if n <= EXACT_MAX:
        return _p_exact(diffs)
    return _p_sampled(diffs)


def _verdict(diffs, alpha=ALPHA):
    """``'better'``, ``'same'`` or ``'worse'`` from paired differences.

    Differences are written so that a positive number means *this
    assistant* came out ahead.  A gap luck could easily produce is reported
    as ``'same'`` rather than dressed up as a win.
    """
    diffs = [float(d) for d in diffs]
    if not diffs or all(abs(d) <= _EPS for d in diffs):
        return "same"
    if pvalue(diffs) >= alpha:
        return "same"
    return "better" if _mean(diffs) > 0.0 else "worse"


# ------------------------------------------------- picks against random picks

def _score(row, goals, stats):
    """How good one tasted batch is, on step 5's weighting of the goals."""
    vals = dict((g, step1._value(row, g)) for g in goals)
    return step5._scalarize(vals, goals, stats)


def _pool_size(n, budget):
    """How many batches each trial's sub-pool holds."""
    size = int(round(n * POOL_FRACTION))
    size = max(size, budget + 1)
    size = min(size, POOL_CAP, n)
    return max(size, min(n, budget))


def random_trials(rows, label, budget=step5.BUDGET):
    """Run the search against random tasting, several times, paired.

    Returns ``(diffs, detail)``: the per-trial difference in the quality of
    the batch each method ended up recommending (positive means the search
    won), and the ``(search score, random score)`` pairs behind them.  Both
    methods see the same sub-pool and spend the same budget in every trial,
    and both choose their winner with :func:`step5._best`, so the only thing
    being compared is how the tastings were spent.
    """
    header, data = step1._split(rows)
    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = step5.BUDGET
    goals, _labs = step5._columns(header)
    if not data or budget <= 0 or not goals:
        return [], []
    budget = min(budget, len(data))

    rnd = random.Random(10)
    size = _pool_size(len(data), budget)
    tasted_all = []          # every batch tasted in the experiment
    winners = []             # (search pick, random pick) per trial
    began = time.time()

    for trial in range(TRIALS):
        if trial >= MIN_TRIALS and time.time() - began > TIME_BUDGET:
            break

        picked = sorted(rnd.sample(range(len(data)), size))
        pool_rows = [data[i] for i in picked]
        pool = [header] + pool_rows

        def watched(row, keep=tasted_all):
            """The winemaker's labeller, with a note of what came back."""
            got = label(row)
            out = list(got) if got is not None else list(row)
            keep.append(out)
            return out

        search_pick = step5.choose(pool, watched, budget)

        # The same budget spent at random on the same sub-pool.
        chance_rows = []
        for i in rnd.sample(range(size), min(budget, size)):
            got = label(pool_rows[i])
            out = list(got) if got is not None else list(pool_rows[i])
            tasted_all.append(out)
            chance_rows.append(out)
        chance_pick = step5._best(chance_rows, goals)

        if search_pick is None or chance_pick is None:
            continue
        winners.append((search_pick, chance_pick))

    if not winners:
        return [], []

    # One scale for both arms: every goal normalized over everything tasted.
    stats = step5._goal_stats(tasted_all, goals)
    detail = [(_score(a, goals, stats), _score(b, goals, stats))
              for a, b in winners]
    return [mine - theirs for mine, theirs in detail], detail


def vs_random(rows, label, budget=step5.BUDGET):
    """Are the panel's picks better than tasting batches at random?

    The active search of :func:`step5.choose` and plain random tasting are run
    head to head on the same sub-pool of the rack with the same budget,
    ``TRIALS`` times over, and the quality of the batch each ends up
    recommending is compared pair by pair.  ``'better'`` or ``'worse'`` is
    only reported when a sign-flip test on those pairs puts the gap beyond
    what luck explains at ``ALPHA``; otherwise the honest answer is
    ``'same'``.
    """
    diffs, _detail = random_trials(rows, label, budget)
    return _verdict(diffs)


# ------------------------------------------- scoring against the obvious model

def error_pairs(train, test):
    """Per-batch absolute errors of the model and of the flat baseline.

    Returns ``(diffs, mine, flat)``: the per-batch difference in absolute
    error (positive means the model was closer that time), and the two lists
    of errors themselves.  The baseline is the off-the-shelf answer anyone
    can give without a model: always quote the mean ``Quality+`` of the
    history.  Test batches with no readable score are skipped.
    """
    model = step2._model(train)
    data, target = step3._test_rows(test, model)
    if target is None or not data or not model.scores:
        return [], [], []

    flat_guess = _mean(model.scores)
    diffs = []
    mine = []
    flat = []
    for row in data:
        truth = step1._value(row, target)
        if truth is None:
            continue
        a = abs(step2.guess(train, row) - truth)
        b = abs(flat_guess - truth)
        mine.append(a)
        flat.append(b)
        diffs.append(b - a)
    return diffs, mine, flat


def vs_baseline(train, test):
    """Is the model's scoring more accurate than quoting the average?

    Every test batch is scored twice -- once by :func:`step2.guess`, once by
    the flat "mean ``Quality+`` of the history" answer -- and the two
    absolute errors are paired batch by batch.  A paired test on those
    differences decides the verdict: ``'better'`` when the model is closer
    often enough that luck does not explain it, ``'worse'`` when the baseline
    is, and ``'same'`` when the two cannot be separated.
    """
    diffs, _mine, _flat = error_pairs(train, test)
    return _verdict(diffs)


# ------------------------------------------------------------ putting it in words

def report(train, test, rows=None, label=None, budget=step5.BUDGET):
    """Both comparisons in a short paragraph for the winemaker.

    ``train``/``test`` drive the scoring comparison; ``rows``/``label`` -- the
    masked rack and its labeller -- drive the tasting comparison, and are
    skipped when not supplied.
    """
    parts = []

    diffs, mine, flat = error_pairs(train, test)
    call = _verdict(diffs)
    if not diffs:
        parts.append("There are no scored test batches, so the scoring "
                     "cannot be compared with anything.")
    else:
        words = {"better": "beats", "worse": "loses to",
                 "same": "cannot be separated from"}[call]
        parts.append("On %d batches it had never seen, the model is out by "
                     "%.3f points on average against %.3f for always quoting "
                     "the cellar average, so its scoring %s the off-the-shelf "
                     "answer (p = %.4f)."
                     % (len(diffs), _mean(mine), _mean(flat), words,
                        pvalue(diffs)))

    if rows is not None and label is not None:
        tdiffs, detail = random_trials(rows, label, budget)
        if not tdiffs:
            parts.append("There was nothing to taste, so the picks cannot be "
                         "compared with random tasting.")
        else:
            call = _verdict(tdiffs)
            words = {"better": "better than", "worse": "worse than",
                     "same": "no different from"}[call]
            wins = sum(1 for d in tdiffs if d > _EPS)
            parts.append("Over %d trials of %d tastings apiece, the batches "
                         "the assistant chose came out %s the same number "
                         "tasted at random -- it won %d of the %d trials "
                         "(p = %.4f)."
                         % (len(tdiffs), budget, words, wins, len(tdiffs),
                            pvalue(tdiffs)))

    return " ".join(parts)


# ------------------------------------------------------------------ self-check

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        table = step1.read_csv(sys.argv[1])
        header, rows_all = step1._split(table)
        goals, _ = step5._columns(header)

        # Alternate rows into train and test for a quick honest check.
        train = [header] + rows_all[0::2]
        test = rows_all[1::2]

        began = time.time()
        diffs, mine, flat = error_pairs(train, test)
        call = vs_baseline(train, test)
        took = time.time() - began

        print("scoring vs the cellar average")
        print("  test batches   : %d" % len(diffs))
        if diffs:
            print("  model error    : %.3f points" % _mean(mine))
            print("  baseline error : %.3f points" % _mean(flat))
            print("  p-value        : %.5f" % pvalue(diffs))
        print("  verdict        : %s" % call)
        print("  time           : %.1fs" % took)

        # The same cellar with every goal cell hidden, plus a labeller.
        masked = []
        truth = {}
        for row in rows_all:
            copy = list(row)
            for g in goals:
                if g < len(copy):
                    copy[g] = "?"
            masked.append(copy)
            truth[id(copy)] = list(row)

        tally = [0]

        def label(row):
            tally[0] += 1
            return list(truth.get(id(row), row))

        pool = [header] + masked

        began = time.time()
        tdiffs, detail = random_trials(pool, label, step5.BUDGET)
        call = _verdict(tdiffs)
        took = time.time() - began

        print("\npicks vs random tasting")
        print("  trials         : %d of %d" % (len(tdiffs), TRIALS))
        print("  tastings used  : %d" % tally[0])
        for pos, (a, b) in enumerate(detail, 1):
            print("    trial %d: search %.3f  random %.3f" % (pos, a, b))
        if tdiffs:
            print("  mean gap       : %+.3f" % _mean(tdiffs))
            print("  p-value        : %.5f" % pvalue(tdiffs))
        print("  verdict        : %s" % call)
        print("  time           : %.1fs" % took)

        print("")
        pool2 = [header] + masked
        print("  " + report(train, test))
