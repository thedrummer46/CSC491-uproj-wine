"""Step 10 of the winemaker's assistant.

Answers the two questions the winemaker asks before trusting any of it:

  vs_random(rows, label, budget)  -- "are your picks for the panel any better
                                     than just tasting batches at random?"
  vs_baseline(train, test)        -- "how does your scoring stack up against
                                     a standard off-the-shelf model?"

Both are comparisons, so both are answered the same way: measure the two
rivals on the *same* batches, collect one difference per trial (or per
batch), and let a test say whether the difference is real or whether it is
the sort of gap that would turn up by chance.  A single run proving nothing
is exactly the complaint these two questions are about.

What is being compared.

``vs_random`` puts step 5's guided tasting against the obvious alternative:
spend the same ``budget`` of tastings on batches drawn out of the shed at
random, then keep the best of them.  Both arms end up with one chosen batch,
picked by the very same rule -- step 1's notion of exceptional, Pareto front
first and combined goal score breaking the tie -- so the only thing that
differs between them is *which* batches got tasted, which is precisely the
thing being judged.  Each trial draws a fresh pool of batches out of the
cellar and runs both arms on that one pool, so the two are always paired on
the same wine and the trials differ from one another the way two months of
harvest would.  Every tasting either arm pays for is also recorded, and the
whole record fixes the 0..1 scale the two winners are scored on, so a
winner's score means the same thing in every trial.

``vs_baseline`` puts step 2's nearest-past-batches score against the
standard thing to beat: always predicting the mean ``Quality+`` of the
training batches, which is what a model that has learned nothing about the
chemistry would say.  Each unseen batch gives one pair of absolute errors,
so the comparison is paired batch by batch.

How the verdict is reached.  A paired sign-flip (permutation) test on the
mean difference: under the null hypothesis the two rivals are
interchangeable, so flipping the sign of any trial's difference is just as
likely as not.  Enumerating every flip exactly when there are few pairs, and
sampling flips when there are many, gives a two-sided p-value without
assuming the differences are bell-shaped -- which, for a handful of tasting
trials, they are not.  Above the 5% level the honest answer is ``'same'``;
below it, the sign of the mean difference names the winner.

Plain Python 3, standard library only.
"""

from random import Random
from time import monotonic

import step1
import step2
import step5
from step1 import _classify, _column, _number, _split
from step2 import _target_index

# Trials for the tasting comparison, and the fewest we will settle for if the
# clock runs short.
REPEATS = 11
MIN_REPEATS = 5

# Each trial runs on its own draw from the cellar: this share of the batches,
# never more than the cap (which keeps a big table fast) and never so few
# that there is nothing to search.
POOL_SHARE = 0.8
POOL_LIMIT = 800
MIN_POOL = 30

# Two-sided significance level for both verdicts.
ALPHA = 0.05

# Up to this many pairs every sign flip is enumerated; beyond it, flips are
# sampled.
EXACT_LIMIT = 14
MC_SAMPLES = 4000

# Soft ceiling on the tasting trials, well inside the 90 seconds allowed.
TIME_LIMIT = 55.0

SEED = 20250101

_TINY = step2._TINY


# --------------------------------------------------------- the paired test

def _exact_p(diffs, observed):
    """Two-sided p-value from every possible flip of the differences' signs."""
    n = len(diffs)
    hits = 0
    for mask in range(1 << n):
        total = 0.0
        for i, d in enumerate(diffs):
            total = total + d if (mask >> i) & 1 else total - d
        if abs(total) >= observed - _TINY:
            hits += 1
    return hits / float(1 << n)


def _sampled_p(diffs, observed, rng):
    """Two-sided p-value from randomly chosen sign flips."""
    n = len(diffs)
    hits = 0
    for _ in range(MC_SAMPLES):
        bits = rng.getrandbits(n)
        total = 0.0
        for i, d in enumerate(diffs):
            total = total + d if (bits >> i) & 1 else total - d
        if abs(total) >= observed - _TINY:
            hits += 1
    # The observed arrangement is itself one of the possibilities, so it is
    # counted: that keeps the p-value from ever coming out as a flat zero.
    return (hits + 1) / float(MC_SAMPLES + 1)


def _verdict(diffs, rng):
    """``'better'``, ``'same'`` or ``'worse'`` from one difference per pair.

    A difference is written so that a positive number means *our* side did
    better.  ``'same'`` is the answer whenever the differences could plausibly
    have come out either way, which includes the case of no differences at
    all.
    """
    pairs = [float(d) for d in diffs]
    if not pairs:
        return "same"
    if all(abs(d) <= _TINY for d in pairs):
        return "same"

    total = sum(pairs)
    observed = abs(total)
    if len(pairs) <= EXACT_LIMIT:
        p = _exact_p(pairs, observed)
    else:
        p = _sampled_p(pairs, observed, rng)

    if p > ALPHA:
        return "same"
    return "better" if total > 0.0 else "worse"


# ------------------------------------------------------- spending tastings

def _recorder(label, seen):
    """``label`` with a notebook: every tasting it answers is kept.

    The record is what fixes the scale the two winners are scored on, so the
    guided arm and the random arm are marked by the same yardstick.
    """
    def wrapped(row):
        answer = label(row)
        seen.append(list(row if answer is None else answer))
        return answer
    return wrapped


def _best(header, tasted):
    """The best of a handful of tasted batches -- step 5's own winner rule."""
    if not tasted:
        return None
    goals, _ = _classify(header)
    if not goals:
        return tasted[0]
    best = step1.remember([header] + tasted)
    if not best:
        return tasted[0]
    winner = best[0]
    for row in tasted:
        if list(row) == list(winner):
            return row
    return winner


def _random_arm(header, pool, label, budget, rng):
    """Spend the budget on batches drawn at random, and keep the best one."""
    count = min(budget, len(pool))
    if count <= 0:
        return None
    tasted = [step5._ask(label, pool[i])
              for i in rng.sample(range(len(pool)), count)]
    return _best(header, tasted)


def _pool_size(n, budget):
    """How many batches one trial's shed holds."""
    want = int(round(n * POOL_SHARE))
    if want > POOL_LIMIT:
        want = POOL_LIMIT
    want = max(want, min(n, MIN_POOL), min(n, 2 * budget))
    return max(1, min(want, n))


def _winner_scores(header, record, winners):
    """Step 1's combined goal score for each winner, on one common scale.

    Every tasting paid for during the comparison is handed to step 1 along
    with the winners, so the min-max scale behind the scores is the whole
    body of evidence rather than one trial's two rows.
    """
    goals, _ = _classify(header)
    if not goals:
        return [0.5] * len(winners)
    table = step1._oriented(record + winners, goals)
    scores = step1._scores(table, len(goals))
    return scores[len(record):]


# --------------------------------------------------------------- the two asks

def vs_random(rows, label, budget=20):
    """Are our picks for the panel better than the same number of random ones?

    Returns ``'better'``, ``'same'`` or ``'worse'``.  Several trials are run;
    in each, one pool of batches is searched twice -- once by :func:`step5.choose`
    and once by spending the same ``budget`` of tastings at random -- and the
    two winners are scored on the same scale.  The paired differences decide
    the verdict with a sign-flip test, so a lucky single run cannot carry it.
    """
    header, data = _split(rows)
    if not data:
        return "same"
    if not callable(label):
        return "same"
    try:
        budget = int(budget)
    except (TypeError, ValueError):
        return "same"
    if budget <= 0:
        return "same"

    goals, _ = _classify(header)
    if not goals:
        return "same"  # no goals to aim at, so no pick can be the better one

    rng = Random(SEED)
    n = len(data)
    size = _pool_size(n, budget)
    started = monotonic()

    record = []          # every tasting either arm paid for
    ours, theirs = [], []  # the two winners of each trial, paired by position

    watched = _recorder(label, record)
    for trial in range(REPEATS):
        if trial >= MIN_REPEATS and monotonic() - started > TIME_LIMIT:
            break
        pool = [data[i] for i in rng.sample(range(n), size)]

        mine = step5.choose([header] + pool, watched, budget)
        yours = _random_arm(header, pool, watched, budget, rng)
        if not mine or not yours:
            continue
        ours.append(list(mine))
        theirs.append(list(yours))

    if not ours:
        return "same"

    scores = _winner_scores(header, record, ours + theirs)
    half = len(ours)
    diffs = [scores[i] - scores[half + i] for i in range(half)]
    return _verdict(diffs, rng)


def vs_baseline(train, test):
    """Is our score more accurate on unseen batches than predicting the mean?

    Returns ``'better'``, ``'same'`` or ``'worse'``.  The rival is the
    standard thing to beat -- always answering the mean ``Quality+`` of the
    training batches.  Each test batch with a recorded score contributes one
    pair of absolute errors, and the paired differences decide the verdict
    with a sign-flip test.  Batches with no recorded score, and an empty test
    table, teach nothing and leave the answer at ``'same'``.
    """
    header, data = _split(test)
    if not data:
        return "same"

    train_header, train_data = _split(train)
    train_goals, _ = _classify(train_header)
    past = _column(train_data, _target_index(train_header, train_goals))
    if not past:
        return "same"  # no scored history, so no baseline to compare against
    mean = sum(past) / float(len(past))

    goals, _ = _classify(header)
    target = _target_index(header, goals)

    diffs = []
    for row in data:
        truth = _number(row[target]) if target < len(row) else None
        if truth is None:
            continue
        guessed = float(step2.guess(train, row))
        # Positive means our error was the smaller of the two.
        diffs.append(abs(mean - truth) - abs(guessed - truth))

    return _verdict(diffs, Random(SEED))
