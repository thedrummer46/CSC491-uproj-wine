"""Step 10: check the assistant against the two objections anyone would raise.

Data layout (the same as steps 1-9):

    rows[0]  -> header, a list of column-name strings
    rows[1:] -> one list of numbers per batch

A column name ending in ``+`` is a goal to maximise, one ending in ``-`` a
goal to minimise; every other column is a plain lab reading.

Two requests are answered:

* ``vs_random(rows, label, budget)`` -- "are your picks for the panel any
  better than just tasting batches at random?"  Returns ``'better'``,
  ``'same'`` or ``'worse'``.
* ``vs_baseline(train, test)``       -- "how does your scoring stack up
  against a standard off-the-shelf model?"  The plainest model there is --
  always predict the mean ``Quality+`` of the training cellar -- is run
  against step 2's ``guess`` on the test batches.  Returns ``'better'``,
  ``'same'`` or ``'worse'``.

Both answers come from a statistical test, never from one comparison: with a
budget of twenty tastings a single run of either method can win by luck, and
an assistant that claims a win on one lucky run is worse than useless to the
winemaker.

How ``vs_random`` is made fair
------------------------------
``choose`` is deterministic -- the same cellar gives the same pick every
time -- so "run both several times" cannot mean running it twice on the same
rows and hoping for variety.  Instead each repeat draws a fresh sub-cellar
(a random subset of the batches, ``SUB_FRACTION`` of them, capped at
``SUB_CAP`` so the repeats stay affordable), and *both* methods face exactly
that sub-cellar with exactly ``budget`` tastings:

* ``step5.choose`` spends its budget as it sees fit and reports its winner;
* the random taster draws ``budget`` batches uniformly and keeps its best.
  It is run ``RANDOM_TRIALS`` times per sub-cellar and its scores averaged,
  so the comparison is against *the typical random outing* rather than
  against one unusually lucky or unlucky draw -- which is the question the
  winemaker is actually asking.

That gives one paired difference per sub-cellar, and the pairs are compared
with a Wilcoxon signed-rank test (exact when the sample is small and has no
tied magnitudes, normal approximation with a tie correction otherwise).  The
test is paired because the hard part of the comparison -- how good the best
available batch happens to be in this particular sub-cellar -- cancels out
when both methods are given the same one.  If the time budget leaves too few
pairs for a signed-rank test to be able to reject anything, the fall-back is
a Mann-Whitney U test of all the ``choose`` scores against all the random
scores: unpaired, so weaker, but it can still speak with few repeats.

How a tasting outcome is scored
-------------------------------
By the same yardstick step 5 optimises, so the two steps cannot disagree
about what a good batch is: each goal is normalised against the range the
panel actually produced over every tasting in the whole experiment (flipped
so larger is better for both), and a batch's goodness is minus its distance
to "every goal perfect".  One scalar covers high ``Quality+`` and low
``Alcohol-`` at once, and because the normalising range is pooled over all
the repeats before anything is scored, the two methods are measured with one
ruler rather than each with its own.

How ``vs_baseline`` is decided
------------------------------
The baseline is the honest null model a statistician would reach for first:
predict the mean ``Quality+`` of the *training* cellar for every batch,
whatever its lab sheet says.  Both it and ``step2.guess`` are scored on the
same unseen test batches by absolute error, which pairs the two methods
batch by batch -- so the test is a Wilcoxon signed-rank test on the
per-batch error differences, not a comparison of two averages.  A paired
rank test is the right instrument here because panel scores are whole
numbers on a short scale: the error differences are lumpy and far from
normal, and a handful of badly missed batches should not be able to decide
the verdict on their own.

Honesty
-------
The baseline's mean comes from ``train`` only, and no test batch is consulted
for anything but its own verdict.  In ``vs_random`` neither method ever sees
a goal it has not paid a tasting for -- the goals are ``'?'`` until ``label``
is called, and both methods are charged the same ``budget``.

Cost
----
``vs_baseline`` is one step-2 model build plus one prediction per test batch
(a few seconds for a 320-row test split, and the model is cached).
``vs_random`` is the expensive half: each repeat is a full step-5 search over
the sub-cellar.  Repeats are therefore capped twice over -- at ``REPEATS``
and at ``TIME_BUDGET`` seconds, with the elapsed cost of the finished
repeats used to decide whether another one fits -- so the pair of calls lands
inside the 90-second budget on an ordinary laptop however large the cellar
is.
"""

import math
import random
import time

import step2
import step5

MAXIMISE = "+"
MINIMISE = "-"

#: Default tastings available to each method per repeat.
BUDGET = 20

#: A difference is reported only at this significance; otherwise ``'same'``.
ALPHA = 0.05

#: Sub-cellars drawn for ``vs_random``, and the fewest pairs a signed-rank
#: test needs before it can reject anything at ``ALPHA`` (with five pairs the
#: smallest attainable two-sided p is 0.0625, so six is the real floor).
REPEATS = 9
MIN_PAIRS = 6

#: Random tasting runs averaged per sub-cellar, to measure "a typical random
#: outing" rather than one draw.
RANDOM_TRIALS = 5

#: Size of each sub-cellar: a share of the cellar, capped so that a repeat
#: stays affordable, and never smaller than a few budgets' worth of batches.
SUB_FRACTION = 0.7
SUB_CAP = 300
MIN_SUB_BUDGETS = 3

#: Wall-clock allowance for the whole of ``vs_random``.
TIME_BUDGET = 30.0

#: Largest sample for which the exact signed-rank distribution is used.
EXACT_MAX = 25

SEED = 1010
_TINY = 1e-12


# ---------------------------------------------------------------- helpers


def _split(rows):
    """Return ``(header, data)`` with the header as plain strings."""
    if not rows:
        return [], []
    header = [str(name) for name in rows[0]]
    data = [row for row in rows[1:] if row is not None]
    return header, data


def _goals(header):
    """Return ``[(index, +1 or -1), ...]`` for the goal columns.

    The sign is the direction that counts as better, so a minimised goal can
    be treated exactly like a maximised one once multiplied through.
    """
    goals = []
    for i, name in enumerate(header):
        clean = name.strip()
        if clean.endswith(MAXIMISE):
            goals.append((i, 1.0))
        elif clean.endswith(MINIMISE):
            goals.append((i, -1.0))
    return goals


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


def _normal_cdf(z):
    """Standard normal distribution function, via ``math.erf``."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _ranks(values):
    """``(ranks, tie group sizes)`` with tied values sharing their average rank."""
    n = len(values)
    order = sorted(range(n), key=lambda i: values[i])
    ranks = [0.0] * n
    groups = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and values[order[j + 1]] == values[order[i]]:
            j += 1
        shared = (i + j) / 2.0 + 1.0
        for t in range(i, j + 1):
            ranks[order[t]] = shared
        groups.append(j - i + 1)
        i = j + 1
    return ranks, groups


# --------------------------------------------------------------- the tests


def _exact_signed_rank_p(n, w):
    """Exact two-sided p for a signed-rank statistic of ``w`` on ``n`` pairs.

    Under the null every rank is equally likely to carry either sign, so the
    distribution of the positive-rank sum is a simple subset-sum count -- a
    few hundred integer additions at these sizes, and exact rather than
    approximate, which matters when there are only a handful of repeats.
    """
    limit = n * (n + 1) // 2
    counts = [0] * (limit + 1)
    counts[0] = 1
    for rank in range(1, n + 1):
        for s in range(limit, rank - 1, -1):
            if counts[s - rank]:
                counts[s] += counts[s - rank]
    cutoff = int(math.floor(w + 1e-9))
    if cutoff < 0:
        return 1.0
    if cutoff > limit:
        cutoff = limit
    tail = sum(counts[: cutoff + 1])
    return min(1.0, 2.0 * tail / float(2 ** n))


def _wilcoxon(diffs):
    """Paired signed-rank test on ``diffs``; ``(p, sign)``.

    ``sign`` is ``+1`` when the positive differences carry the weight,
    ``-1`` when the negative ones do, ``0`` for a dead heat.  Zero
    differences are dropped, as the test requires; ties among the magnitudes
    switch the exact distribution out for a tie-corrected normal
    approximation with a continuity correction.
    """
    nonzero = [d for d in diffs if abs(d) > _TINY]
    n = len(nonzero)
    if n == 0:
        return 1.0, 0

    ranks, groups = _ranks([abs(d) for d in nonzero])
    total = n * (n + 1) / 2.0
    w_plus = sum(r for r, d in zip(ranks, nonzero) if d > 0.0)
    w_minus = total - w_plus
    if w_plus > w_minus:
        sign = 1
    elif w_minus > w_plus:
        sign = -1
    else:
        sign = 0

    if n <= EXACT_MAX and max(groups) == 1:
        return _exact_signed_rank_p(n, min(w_plus, w_minus)), sign

    mu = total / 2.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - sum(t ** 3 - t for t in groups) / 48.0
    if var <= _TINY:
        return 1.0, sign
    gap = w_plus - mu
    if abs(gap) <= 0.5:
        z = 0.0
    else:
        gap = gap - 0.5 if gap > 0 else gap + 0.5
        z = gap / math.sqrt(var)
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return min(1.0, max(0.0, p)), sign


def _mann_whitney(a, b):
    """Unpaired rank test of ``a`` against ``b``; ``(p, sign)``.

    The fall-back for ``vs_random`` when too few sub-cellars could be
    afforded to pair anything up: it compares the two sets of scores
    wholesale, which is weaker than pairing but still says something when
    one side has only a few runs and the other has many.
    """
    n1, n2 = len(a), len(b)
    if not n1 or not n2:
        return 1.0, 0
    combined = list(a) + list(b)
    ranks, groups = _ranks(combined)
    r1 = sum(ranks[:n1])
    u1 = r1 - n1 * (n1 + 1) / 2.0
    mu = n1 * n2 / 2.0
    total = n1 + n2
    if total < 3:
        return 1.0, 0
    tie = sum(t ** 3 - t for t in groups)
    var = (n1 * n2 / 12.0) * ((total + 1) - tie / float(total * (total - 1)))
    if var <= _TINY:
        return 1.0, 0
    gap = u1 - mu
    if abs(gap) <= 0.5:
        z = 0.0
    else:
        gap = gap - 0.5 if gap > 0 else gap + 0.5
        z = gap / math.sqrt(var)
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    if u1 > mu:
        sign = 1
    elif u1 < mu:
        sign = -1
    else:
        sign = 0
    return min(1.0, max(0.0, p)), sign


def _verdict(p, sign):
    """Turn a test result into the winemaker's answer."""
    if sign == 0 or p >= ALPHA:
        return "same"
    return "better" if sign > 0 else "worse"


# ------------------------------------------------------- scoring a tasting


def _goal_vector(row, goals):
    """A tasted batch's goals, flipped so larger is always better.

    ``None`` if any goal is still unreadable -- an untasted batch tells us
    nothing about how well the tasting went.
    """
    if row is None:
        return None
    values = []
    for index, sign in goals:
        value = step2._value(row, index)
        if value is None:
            return None
        values.append(sign * value)
    return values


def _ranges(vectors):
    """Per-goal (low, high) over every tasting in the whole experiment."""
    count = len(vectors[0]) if vectors else 0
    lows, highs = [], []
    for g in range(count):
        column = [v[g] for v in vectors]
        lows.append(min(column))
        highs.append(max(column))
    return lows, highs


def _goodness(vector, lows, highs):
    """Minus the distance to "every goal perfect"; larger is better.

    The same scalarisation step 5 searches on, so the score used to judge the
    picks is the score the picks were chosen by.  A goal that never varied
    across the experiment carries no information and contributes a neutral
    half.
    """
    if not vector:
        return 0.0
    total = 0.0
    for g, value in enumerate(vector):
        span = highs[g] - lows[g]
        if span <= _TINY:
            norm = 0.5
        else:
            norm = (value - lows[g]) / span
            if norm < 0.0:
                norm = 0.0
            elif norm > 1.0:
                norm = 1.0
        total += (1.0 - norm) ** 2
    return -math.sqrt(total / len(vector))


def _label_rows(rows, label, goals):
    """Taste every row in ``rows``; return the readable goal vectors."""
    out = []
    for row in rows:
        got = label(row)
        if not isinstance(got, (list, tuple)):
            got = row
        vector = _goal_vector(list(got), goals)
        if vector is not None:
            out.append(vector)
    return out


# ---------------------------------------------------------------- answers


def vs_random(rows, label, budget=BUDGET):
    """Are the assistant's picks for the panel better than tasting at random?

    ``'better'``, ``'same'`` or ``'worse'``.  Several sub-cellars are drawn;
    on each one ``step5.choose`` and a random taster are both given exactly
    ``budget`` tastings, the random taster is run a few times and averaged,
    and the paired differences are put through a Wilcoxon signed-rank test.
    ``'same'`` means the difference did not clear ``ALPHA`` -- which is the
    honest answer when twenty tastings are simply not enough to tell the two
    apart, not a dodge.
    """
    header, data = _split(rows)
    if not data or label is None:
        return "same"
    goals = _goals(header)
    if not goals:
        return "same"  # nothing the panel reveals, so nothing to compare on

    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = BUDGET
    if budget <= 0:
        return "same"
    n = len(data)
    if budget > n:
        budget = n

    size = min(SUB_CAP, int(round(n * SUB_FRACTION)))
    if size < MIN_SUB_BUDGETS * budget:
        size = MIN_SUB_BUDGETS * budget
    if size > n:
        size = n
    if size < budget:
        size = budget

    rng = random.Random(SEED)
    started = time.time()
    picks = []   # the goal vector of choose's winner, one per sub-cellar
    draws = []   # the goal vectors of each random run, one list per sub-cellar
    spent = 0.0

    for _repeat in range(REPEATS):
        if picks:
            average = spent / len(picks)
            elapsed = time.time() - started
            if elapsed + average > TIME_BUDGET:
                break  # another repeat would not fit the allowance

        round_started = time.time()
        sub = list(data) if size >= n else rng.sample(data, size)
        sub_rows = [header] + sub

        chosen = step5.choose(sub_rows, label, budget)
        pick = _goal_vector(chosen, goals) if chosen is not None else None

        trials = []
        for _trial in range(RANDOM_TRIALS):
            sample = list(sub) if budget >= len(sub) else rng.sample(sub, budget)
            trials.append(_label_rows(sample, label, goals))

        spent += time.time() - round_started
        if pick is None:
            continue  # the pick came back untasted; nothing to score it by
        picks.append(pick)
        draws.append(trials)

    if not picks:
        return "same"

    # One ruler for everybody: pool every tasting before scoring any of them.
    pool = list(picks)
    for trials in draws:
        for vectors in trials:
            pool.extend(vectors)
    if not pool:
        return "same"
    lows, highs = _ranges(pool)

    pick_scores = []
    random_scores = []
    diffs = []
    for pick, trials in zip(picks, draws):
        mine = _goodness(pick, lows, highs)
        bests = []
        for vectors in trials:
            if not vectors:
                continue
            bests.append(max(_goodness(v, lows, highs) for v in vectors))
        pick_scores.append(mine)
        if not bests:
            continue
        random_scores.extend(bests)
        diffs.append(mine - _mean(bests))

    if len(diffs) >= MIN_PAIRS:
        p, sign = _wilcoxon(diffs)
    else:
        # Too few sub-cellars to pair up: compare the two sets wholesale.
        p, sign = _mann_whitney(pick_scores, random_scores)
    return _verdict(p, sign)


def vs_baseline(train, test):
    """Does the assistant's scoring beat always predicting the training mean?

    ``'better'``, ``'same'`` or ``'worse'``.  The baseline is the standard
    null model -- one number, the mean ``Quality+`` of ``train``, for every
    batch -- and both it and ``step2.guess`` are scored by absolute error on
    the same unseen test batches.  The errors are therefore paired batch by
    batch, and the verdict is a Wilcoxon signed-rank test on the
    differences, so a few badly missed batches cannot decide it on their own.

    Test batches with no readable ``Quality+`` cannot be scored either way
    and are left out.  ``'same'`` means the assistant did not beat the
    baseline at ``ALPHA`` on this split.
    """
    train_header, train_data = _split(train)
    test_header, test_data = _split(test)
    if not train_data or not test_data:
        return "same"

    target = step2._target_index(train_header) if train_header else None
    if target is None:
        return "same"  # no panel score on the sheet: nothing to be right about

    scores = [
        s for s in (step2._value(row, target) for row in train_data) if s is not None
    ]
    if not scores:
        return "same"
    baseline = _mean(scores)

    test_target = step2._target_index(test_header) if test_header else None
    if test_target is None:
        test_target = target

    diffs = []
    for row in test_data:
        truth = step2._value(row, test_target)
        if truth is None:
            continue
        model_error = abs(step2.guess(train, row) - truth)
        base_error = abs(baseline - truth)
        # Positive means the assistant was closer on this batch than the
        # baseline was, so a positive signed-rank sum reads as 'better'.
        diffs.append(base_error - model_error)

    if not diffs:
        return "same"
    p, sign = _wilcoxon(diffs)
    return _verdict(p, sign)
