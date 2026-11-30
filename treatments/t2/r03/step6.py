"""Step 6 helpers for the winemaker's AI assistant.

Two questions about the lab sheet itself, rather than about any one batch:

  * ``blame(train, k=3)`` -> the ``k`` lab readings that matter most for
                            whether a batch scores well, most important
                            first.
  * ``dragging(train)``   -> the readings that sit too high or too low in the
                            poor batches (``Quality+`` below 6), worst first.

Both answer about *lab readings* only.  The goal columns are never returned:
``Quality+`` is the thing being explained, and ``Alcohol-`` is already a goal
the winemaker is steering on, so neither is news.  Everything else on the
sheet is fair game.

How "matters most" is decided
-----------------------------
Readings on a wine sheet are tangled -- density moves with sugar, free SO2
with total SO2 -- so scoring each column on its own would hand back two or
three ways of saying the same thing.  Instead the readings are standardized
(so % alcohol and mg/l of SO2 are on one footing) and chosen *greedily
together*: first the single reading that explains most of the variation in
``Quality+``, then whichever reading adds the most on top of it, and so on.
Each step is a small ridge regression read straight off the correlation
matrix, which is computed once -- 1279 rows and a dozen columns, so the whole
thing is a fraction of a second.

How "dragging them down" is decided
-----------------------------------
The poor batches (``Quality+`` < 6) are put beside the rest and each reading
is compared between the two groups.  Medians are used, not means, so a few
odd barrels cannot invent a problem, and the gap is divided by the reading's
own spread across the cellar -- that makes the gaps comparable between
columns and gives an honest ordering.  A reading whose poor-batch median is
above the healthy one is reported ``'high'``, below it ``'low'``, and gaps
smaller than ``MIN_EFFECT`` of a standard deviation are left out as noise.

Reuse: :mod:`step1` reads the header, pulls numbers safely out of a row and
supplies the robust median; :mod:`step2` locates the column the panel decides;
:mod:`step4` supplies the linear solve, its ridge constant and the winemaker's
quality bar.

Plain Python 3, standard library only.
"""

from math import sqrt

import step1
import step2
import step4

# The winemaker's bar: below this a batch counts as poor.
POOR_BELOW = step4.GOOD_ENOUGH

# How many readings blame reports when not asked otherwise.
DEFAULT_K = 3

# Group gaps smaller than this (in standard deviations of the reading) are
# tasting-room noise rather than something to act on.
MIN_EFFECT = 0.20

# Never diagnose poor batches from fewer than this many of them.
MIN_GROUP = 5

_EPS = step2._EPS


# ------------------------------------------------------------ the shared view

def _standardize(vals):
    """(mean, sd) of a column, or ``(mean, 0.0)`` when it has no spread."""
    n = len(vals)
    mean = sum(vals) / n
    var = sum((v - mean) * (v - mean) for v in vals) / n
    return mean, (sqrt(var) if var > _EPS else 0.0)


def _prepare(train):
    """Everything both answers need, built in one pass over the train rows.

    Returns a dict with the header, the rows that carry a readable
    ``Quality+``, the usable lab-reading columns (``live``), their names and
    per-column statistics, and -- for :func:`blame` -- the correlation matrix
    of the standardized readings plus their correlation with the score.
    """
    header, data = step1._split(train)
    target = step2._target_column(header)
    goals = step1._goal_weights(header)

    labs = [i for i in range(len(header))
            if i != target and i not in goals]

    rows = []
    scores = []
    if target is not None:
        for row in data:
            y = step1._value(row, target)
            if y is not None:
                rows.append(row)
                scores.append(y)

    view = {
        "header": header,
        "target": target,
        "rows": rows,
        "scores": scores,
        "live": [],
        "names": [],
        "mean": [],
        "sd": [],
        "median": [],
        "cols": [],      # standardized readings, one list per live column
        "C": [],
        "r": [],
    }
    if not rows:
        return view

    for i in labs:
        vals = step1._numbers(rows, i)
        if not vals:
            continue
        mean, sd = _standardize(vals)
        if sd <= 0.0:
            continue  # a constant reading cannot explain anything
        view["live"].append(i)
        view["names"].append(step1._clean_name(header[i]))
        view["mean"].append(mean)
        view["sd"].append(sd)
        view["median"].append(step1._median(vals))

    # Standardized readings; an unreadable cell sits at its column's typical
    # value, which after centring is simply zero.
    for pos, i in enumerate(view["live"]):
        mean = view["mean"][pos]
        sd = view["sd"][pos]
        col = []
        for row in rows:
            v = step1._value(row, i)
            col.append(0.0 if v is None else (v - mean) / sd)
        view["cols"].append(col)

    d = len(view["live"])
    n = len(rows)
    ymean, ysd = _standardize(scores)
    ystd = [((y - ymean) / ysd) if ysd else 0.0 for y in scores]

    C = [[0.0] * d for _ in range(d)]
    for a in range(d):
        ca = view["cols"][a]
        for b in range(a, d):
            cb = view["cols"][b]
            total = 0.0
            for x, y in zip(ca, cb):
                total += x * y
            total /= n
            C[a][b] = total
            C[b][a] = total
    r = []
    for a in range(d):
        ca = view["cols"][a]
        total = 0.0
        for x, y in zip(ca, ystd):
            total += x * y
        r.append(total / n)

    view["C"] = C
    view["r"] = r
    return view


# ----------------------------------------------------- joint explaining power

def _explained(C, r, idx):
    """Share of the score's variation a set of readings explains together.

    Ridge regression on standardized readings, solved from the correlation
    matrix alone: with ``b`` the fitted slopes this is ``2*b.r - b'Cb``, which
    is the usual R-squared.  ``None`` when the system cannot be solved.
    """
    m = len(idx)
    if m == 0:
        return 0.0
    aug = [[0.0] * (m + 1) for _ in range(m)]
    for p, a in enumerate(idx):
        row = aug[p]
        for q, b in enumerate(idx):
            row[q] = C[a][b]
        row[p] += step4.RIDGE
        row[m] = r[a]
    sol = step4._solve(aug, m)
    if sol is None:
        return None

    dot = 0.0
    for p, a in enumerate(idx):
        dot += sol[p] * r[a]
    quad = 0.0
    for p, a in enumerate(idx):
        sp = sol[p]
        if not sp:
            continue
        for q, b in enumerate(idx):
            quad += sp * sol[q] * C[a][b]
    return 2.0 * dot - quad


def blame(train, k=DEFAULT_K):
    """The ``k`` lab readings that matter most for ``Quality+``.

    Readings are picked greedily *as a set*: the one that explains most of
    the variation in the panel's score, then the one that adds most on top of
    it, and so on.  That keeps the answer from being filled with three
    different names for the same effect, which is what ranking each column on
    its own would give.  Goal columns are never returned, and names come back
    without their markers, most important first.
    """
    try:
        k = int(k)
    except (TypeError, ValueError):
        k = DEFAULT_K
    if k <= 0:
        return []

    view = _prepare(train)
    names = view["names"]
    if not names:
        return []

    C, r = view["C"], view["r"]
    pool = list(range(len(names)))
    chosen = []
    best_so_far = 0.0

    while pool and len(chosen) < min(k, len(names)):
        pick, gain = None, None
        for cand in pool:
            got = _explained(C, r, chosen + [cand])
            if got is None:
                continue
            step = got - best_so_far
            if gain is None or step > gain:
                pick, gain = cand, step
        if pick is None:
            # Nothing solvable left: fall back on plain strength of signal.
            pool.sort(key=lambda a: (-abs(r[a]), a))
            for cand in pool:
                chosen.append(cand)
                if len(chosen) >= k:
                    break
            break
        chosen.append(pick)
        pool.remove(pick)
        best_so_far += gain

    return [names[a] for a in chosen[:k]]


# ----------------------------------------------------- what the poor batches do

def _effects(view):
    """(name, direction, size) per reading, comparing poor batches with good.

    ``size`` is how far the poor batches' median sits from the healthy
    batches' median, measured in standard deviations of that reading, so the
    columns can be ranked against one another.
    """
    rows = view["rows"]
    scores = view["scores"]
    if not rows:
        return []

    poor = [row for row, y in zip(rows, scores) if y < POOR_BELOW]
    good = [row for row, y in zip(rows, scores) if y >= POOR_BELOW]
    if len(poor) < MIN_GROUP:
        return []
    if len(good) < MIN_GROUP:
        good = rows  # no healthy group to speak of: compare with the cellar

    out = []
    for pos, i in enumerate(view["live"]):
        sd = view["sd"][pos]
        if sd <= 0.0:
            continue
        lo = step1._median(step1._numbers(poor, i))
        hi = step1._median(step1._numbers(good, i))
        if lo is None or hi is None:
            continue
        gap = (lo - hi) / sd
        out.append((view["names"][pos], "high" if gap > 0 else "low",
                    abs(gap)))

    # Worst first; ties settled by column order so the answer is stable.
    order = dict((name, pos) for pos, name in enumerate(view["names"]))
    out.sort(key=lambda t: (-t[2], order[t[0]]))
    return out


def dragging(train):
    """Which readings are dragging the low-scoring batches down.

    Each lab reading is compared between the poor batches (``Quality+`` below
    6) and the rest: ``'high'`` means the poor batches run above the healthy
    ones on that reading, ``'low'`` means below.  Returns ``(name,
    direction)`` pairs, the widest gap first, counting only gaps of at least
    ``MIN_EFFECT`` standard deviations -- anything narrower is noise and not
    worth changing the cellar over.  If no reading clears that bar, the single
    widest gap is still reported, so the winemaker gets a lead rather than
    silence.  Goal columns never appear.
    """
    view = _prepare(train)
    ranked = _effects(view)
    if not ranked:
        return []

    out = [(name, way) for name, way, size in ranked if size >= MIN_EFFECT]
    if not out:
        name, way, size = ranked[0]
        if size > _EPS:
            out = [(name, way)]
    return out


# ------------------------------------------------------------------ self-check

if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.read_csv(sys.argv[1])
        header, rows = step1._split(table)
        train = [header] + rows

        began = time.time()
        top = blame(train, 3)
        bad = dragging(train)
        took = time.time() - began

        print("%d batches, %s" % (len(rows), step1._clean_name(
            header[step2._target_column(header)])))

        print("\nreadings that matter most:")
        for place, name in enumerate(top, 1):
            print("  %d. %s" % (place, name))

        poor = [r for r in rows
                if (step1._value(r, step2._target_column(header)) or 0.0)
                < POOR_BELOW]
        print("\ndragging the %d poor batches down:" % len(poor))
        for name, way in bad:
            print("  %-16s too %s" % (name, way))

        print("\ntotal time: %.2fs" % took)
