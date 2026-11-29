"""step10.py -- marking our own homework, for the winemaker's AI assistant.

Two sceptical questions from the winemaker are answered here:

  * "Are your picks for the panel any better than just tasting batches at
    random?"                                   -> vs_random(rows, label, 20)
  * "How does your scoring stack up against a standard off-the-shelf
    model?"                                    -> vs_baseline(train, test)

Rows always arrive as a list of lists whose first element is the header row
of strings; the remaining rows hold numbers.  A column name ending in "+" is
a goal to maximize, one ending in "-" is a goal to minimize, and every other
column is an ordinary lab reading.  The column being predicted is the panel
score ("Quality+").

Both answers are comparisons, and a comparison made once proves nothing: a
single lucky random draw can beat a careful search, and a single test batch
can embarrass any model.  So each question is settled with a statistical
test on repeated measurements, and the verdict is only "better" or "worse"
when the gap clears the 5% line.  Otherwise the honest answer is "same".

"Better than tasting at random?"
-------------------------------
Both arms are run under the *same* budget on the *same* cellar, several
times over:

  * our arm is step 5's choose() -- spread out first, then hunt -- on a
    reshuffled copy of the cellar, so the tie-breaks inside the search are
    not frozen to one arrangement of the rows;
  * the random arm draws `budget` distinct batches uniformly, tastes them,
    and keeps the best of them, which is what a cellar with no model would
    get for the same month of panel time.

Each arm's answer is then scored the way step 5 scores a batch: distance to
heaven -- top quality at lowest alcohol, each goal scaled by the range the
tastings actually revealed, so neither goal can be bought by sacrificing the
other.  The two sets of distances are independent samples, so they are
compared with a Mann-Whitney rank-sum test (exact for these small samples,
normal-approximated with a tie correction otherwise).  Ranks rather than
means, because one freak batch should not decide the month.

Note that the random arm gets the identical budget and the identical scoring
frame, and that nothing in the hunt can see a goal value it has not paid a
tasting for: the lab-sheet vectors the search works in exclude the goal
columns entirely, so a batch whose goals happen to be filled in already is
no more attractive to it than any other.

"Better than an off-the-shelf model?"
-------------------------------------
The off-the-shelf model is the one every statistician reaches for first and
the one any serious model has to beat: always predict the mean "Quality+" of
the training batches.  Our arm is step 2's guess(), which reads the test
batch's lab sheet only -- its own score cell is never used to form the
estimate, exactly as it would not exist for a batch the panel has not tasted.

Both arms are scored on the same test batches, so the errors are genuinely
paired, and the per-batch absolute errors are compared with a Wilcoxon
signed-rank test on their differences.  Absolute rather than squared error,
so the verdict describes how far out a typical batch is rather than being
decided by a handful of the worst ones; ranks again, for the same reason.

Cost
----
vs_baseline is one fit of the step 2 model (cached, shared with every other
step) plus one estimate per test batch: a few seconds.  vs_random is the
expensive half, since each trial is a whole 20-tasting hunt, so it watches
the clock: it runs at least a handful of trials and then keeps going only
while another trial still fits inside its own time allowance.  A full
train/test split lands well inside 90 seconds.

Plain Python 3 / standard library only.
"""

import math
import random
import time

import step2
import step5

MAXIMIZE = "+"
MINIMIZE = "-"

# The panel's monthly capacity, same as step 5's.
BUDGET = step5.BUDGET

# How sure we insist on being before saying "better" or "worse".
ALPHA = 0.05

# Trials of the tasting comparison: never fewer than this many (seven is
# already enough for a clean sweep to clear the 5% line), never more than
# this many, and never past this many seconds of wall clock.
MIN_TRIALS = 7
MAX_TRIALS = 15
TIME_LIMIT = 40.0

# Sample sizes up to which the rank tests are computed exactly rather than
# approximated; past it the normal approximation is accurate anyway.
EXACT_LIMIT = 20

_SEED = 20241107
_TINY = 1e-12


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

_as_number = step2._as_number


def _header_and_data(rows):
    """Split the incoming table into a header (strings) and the data rows."""
    if not rows:
        return [], []
    header = [str(name).strip() for name in rows[0]]
    data = [row for row in rows[1:] if row]
    return header, data


def _mean(values):
    return sum(values) / float(len(values))


def _goal_columns(header):
    """[(column index, +1 for maximize / -1 for minimize), ...]."""
    goals = []
    for index, name in enumerate(header):
        if name.endswith(MAXIMIZE):
            goals.append((index, 1))
        elif name.endswith(MINIMIZE):
            goals.append((index, -1))
    return goals


def _goal_values(goals, row):
    """The goal cells of a tasted batch; None for any still unreadable."""
    values = []
    for index, _ in goals:
        values.append(_as_number(row[index]) if index < len(row) else None)
    return values


def _ranges(goals, seen):
    """Low and high of every goal, over everything that was tasted."""
    ranges = []
    for position in range(len(goals)):
        values = [values[position] for values in seen
                  if values[position] is not None]
        ranges.append((min(values), max(values)) if values else None)
    return ranges


def _oriented(goals, value, position, ranges):
    """One goal value as 0..1 where 1 is best, using the tasted range."""
    if value is None:
        return 0.0  # never tasted, or unreadable: assume the worst
    bounds = ranges[position]
    if bounds is None:
        return 0.5
    low, high = bounds
    span = high - low
    if span <= _TINY:
        return 0.5  # every tasting agreed, so this goal separates nothing
    scaled = (value - low) / span
    if goals[position][1] < 0:
        scaled = 1.0 - scaled
    return scaled


def _distance_to_heaven(goals, values, ranges):
    """How far a tasted batch sits from top quality at lowest alcohol.

    Smaller is better, and both goals weigh the same -- the identical
    yardstick step 5 uses to choose, so neither arm is scored on a measure
    the other was not aiming at.
    """
    if not goals:
        return 0.0
    total = 0.0
    for position, value in enumerate(values):
        gap = 1.0 - _oriented(goals, value, position, ranges)
        total += gap * gap
    return math.sqrt(total / len(goals))


# --------------------------------------------------------------------------
# the statistics: two rank tests and a verdict
# --------------------------------------------------------------------------

def _phi(z):
    """Standard normal cumulative distribution."""
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _ranked(values):
    """Mid-ranks of a sorted list of (value, group) pairs, plus tie sizes."""
    total = len(values)
    ranks = [0.0] * total
    ties = []
    i = 0
    while i < total:
        j = i
        while j + 1 < total and values[j + 1][0] == values[i][0]:
            j += 1
        average = (i + j + 2) / 2.0  # ranks i+1 .. j+1 share their average
        for k in range(i, j + 1):
            ranks[k] = average
        ties.append(j - i + 1)
        i = j + 1
    return ranks, ties


_U_COUNTS = {}


def _u_counts(m, n):
    """Exact null distribution of the Mann-Whitney U statistic."""
    key = (m, n)
    found = _U_COUNTS.get(key)
    if found is not None:
        return found
    if m == 0 or n == 0:
        counts = [1]
    else:
        shifted = _u_counts(m - 1, n)
        plain = _u_counts(m, n - 1)
        counts = [0] * (m * n + 1)
        for u, c in enumerate(shifted):
            if c:
                counts[u + n] += c
        for u, c in enumerate(plain):
            if c:
                counts[u] += c
    _U_COUNTS[key] = counts
    return counts


def _mann_whitney(a, b):
    """Two independent samples compared by rank.

    Returns (direction, p) where direction is +1 when the `a` values tend to
    be the larger ones, -1 when they tend to be the smaller, and 0 on a dead
    heat.
    """
    m, n = len(a), len(b)
    if m < 1 or n < 1:
        return 0, 1.0

    combined = sorted([(value, 0) for value in a] + [(value, 1) for value in b],
                      key=lambda pair: pair[0])
    ranks, ties = _ranked(combined)
    total = m + n

    rank_a = sum(rank for rank, (_, group) in zip(ranks, combined) if group == 0)
    u_a = rank_a - m * (m + 1) / 2.0
    u_b = m * n - u_a
    if abs(u_a - u_b) <= _TINY:
        return 0, 1.0
    direction = 1 if u_a > u_b else -1

    smaller = min(u_a, u_b)
    if m <= EXACT_LIMIT and n <= EXACT_LIMIT and max(ties) == 1:
        counts = _u_counts(m, n)
        reached = int(round(smaller))
        tail = sum(counts[:reached + 1])
        p = 2.0 * tail / float(sum(counts))
    else:
        average = m * n / 2.0
        tie_term = sum(t ** 3 - t for t in ties)
        variance = (m * n / 12.0) * (
            (total + 1) - tie_term / float(total * (total - 1))
        )
        if variance <= _TINY:
            return direction, 1.0
        z = (abs(u_a - average) - 0.5) / math.sqrt(variance)
        if z < 0.0:
            z = 0.0
        p = 2.0 * (1.0 - _phi(z))
    return direction, min(1.0, max(0.0, p))


_SIGNED_COUNTS = {}


def _signed_rank_counts(n):
    """Exact null distribution of the Wilcoxon W+ statistic."""
    found = _SIGNED_COUNTS.get(n)
    if found is not None:
        return found
    counts = [1]
    for rank in range(1, n + 1):
        fresh = [0] * (len(counts) + rank)
        for total, c in enumerate(counts):
            if c:
                fresh[total] += c
                fresh[total + rank] += c
        counts = fresh
    _SIGNED_COUNTS[n] = counts
    return counts


def _wilcoxon(diffs):
    """Paired differences compared by signed rank.

    Returns (direction, p) where direction is +1 when the differences lean
    positive, -1 when they lean negative, and 0 when they balance.  Exact
    zeroes carry no information about either side, so they are set aside.
    """
    kept = [d for d in diffs if d != 0.0]
    n = len(kept)
    if n < 1:
        return 0, 1.0

    order = sorted(range(n), key=lambda i: abs(kept[i]))
    ranks = [0.0] * n
    ties = []
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(kept[order[j + 1]]) == abs(kept[order[i]]):
            j += 1
        average = (i + j + 2) / 2.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        ties.append(j - i + 1)
        i = j + 1

    w_pos = sum(rank for rank, d in zip(ranks, kept) if d > 0)
    w_neg = sum(rank for rank, d in zip(ranks, kept) if d < 0)
    if abs(w_pos - w_neg) <= _TINY:
        return 0, 1.0
    direction = 1 if w_pos > w_neg else -1

    smaller = min(w_pos, w_neg)
    if n <= EXACT_LIMIT and max(ties) == 1:
        counts = _signed_rank_counts(n)
        reached = int(round(smaller))
        tail = sum(counts[:reached + 1])
        p = 2.0 * tail / float(2 ** n)
    else:
        average = n * (n + 1) / 4.0
        tie_term = sum(t ** 3 - t for t in ties)
        variance = (n * (n + 1) * (2 * n + 1)) / 24.0 - tie_term / 48.0
        if variance <= _TINY:
            return direction, 1.0
        z = (abs(w_pos - average) - 0.5) / math.sqrt(variance)
        if z < 0.0:
            z = 0.0
        p = 2.0 * (1.0 - _phi(z))
    return direction, min(1.0, max(0.0, p))


def _verdict(direction, p):
    """'better' / 'worse' only when the gap clears the 5% line."""
    if direction == 0 or p >= ALPHA:
        return "same"
    return "better" if direction > 0 else "worse"


# --------------------------------------------------------------------------
# "are your picks better than tasting at random?"
# --------------------------------------------------------------------------

def _hunt_once(header, pool, label, budget, goals):
    """One run of step 5's chooser; the goal values of the batch it keeps."""
    table = [list(header)] + list(pool)
    try:
        best = step5.choose(table, label, budget)
    except Exception:
        return None  # the month's tastings ran out on us; stop here
    if best is None:
        return None
    return _goal_values(goals, best)


def _random_once(pool, label, budget, goals, rng):
    """One month of tasting at random; the goal values of everything tasted."""
    room = min(budget, len(pool))
    if room <= 0:
        return None
    tasted = []
    for row in rng.sample(pool, room):
        try:
            given = label(row)
        except Exception:
            return tasted or None
        if given is None:
            given = row  # label() filled the row in place, or told us nothing
        tasted.append(_goal_values(goals, given))
    return tasted


def vs_random(rows, label, budget=BUDGET):
    """'better', 'same' or 'worse' than spending the same budget at random.

    Both arms get `budget` tastings of the same cellar, repeated over several
    trials, and each arm is scored by how close the best batch it ended up
    with sits to heaven -- top quality at lowest alcohol.  The two sets of
    distances are compared with a Mann-Whitney rank-sum test, so one lucky
    random draw cannot carry the day and one unlucky hunt cannot lose it.

    'same' means the trials did not separate the two approaches at the 5%
    level: on this cellar, with this budget, the hunt is not measurably
    ahead of simply tasting at random.
    """
    header, data = _header_and_data(rows)
    goals = _goal_columns(header)
    if not data or label is None or not goals:
        return "same"  # nothing to taste, or no goals to be better about

    try:
        size = max(0, int(budget))
    except (TypeError, ValueError):
        size = BUDGET
    if size <= 0:
        return "same"

    rng = random.Random(_SEED)
    started = time.time()

    ours = []      # goal values of the batch our hunt kept, per trial
    theirs = []    # goal values of everything a random month tasted, per trial
    seen = []      # every tasting either arm made, for the scoring frame

    while len(ours) < MAX_TRIALS:
        elapsed = time.time() - started
        done = len(ours)
        if done >= MIN_TRIALS:
            # Only start another trial if the last ones say it will fit.
            if elapsed + 1.25 * (elapsed / done) > TIME_LIMIT:
                break
        elif elapsed > TIME_LIMIT:
            break

        # A fresh arrangement of the cellar each trial, so the tie-breaks
        # inside the hunt are not frozen to one ordering of the rows.
        pool = list(data)
        rng.shuffle(pool)

        pick = _hunt_once(header, pool, label, size, goals)
        if pick is None:
            break
        drawn = _random_once(pool, label, size, goals, rng)
        if not drawn:
            break

        ours.append(pick)
        theirs.append(drawn)
        seen.append(pick)
        seen.extend(drawn)

    if len(ours) < 3:
        return "same"  # too few trials to call anything a difference

    ranges = _ranges(goals, seen)
    mine = [_distance_to_heaven(goals, values, ranges) for values in ours]
    luck = [
        min(_distance_to_heaven(goals, values, ranges) for values in month)
        for month in theirs
    ]

    # Smaller distance is better, so we are ahead when *their* distances are
    # the larger ones.
    direction, p = _mann_whitney(luck, mine)
    return _verdict(direction, p)


# --------------------------------------------------------------------------
# "how does your scoring stack up against an off-the-shelf model?"
# --------------------------------------------------------------------------

def vs_baseline(train, test):
    """'better', 'same' or 'worse' than always predicting the training mean.

    The baseline is the textbook one: every batch gets the mean "Quality+" of
    the training batches, which is the best constant prediction there is.
    Our arm is step 2's guess(), reading each test batch's lab sheet only.

    Both arms are scored on the same batches, so the per-batch absolute
    errors are paired and compared with a Wilcoxon signed-rank test.  'same'
    means that on this split the difference does not clear the 5% line --
    the lab readings have not been shown to buy anything over the mean.
    """
    train_header, train_data = _header_and_data(train)
    header, data = _header_and_data(test)
    if not train_data or not data:
        return "same"

    train_target = step2._target_index(train_header)
    if train_target is None:
        return "same"
    scores = []
    for row in train_data:
        number = _as_number(row[train_target]) if train_target < len(row) else None
        if number is not None:
            scores.append(number)
    if not scores:
        return "same"  # nothing to take a mean of, so no baseline to beat
    baseline = _mean(scores)

    target = step2._target_index(header)
    if target is None:
        target = train_target

    diffs = []
    for row in data:
        truth = _as_number(row[target]) if target < len(row) else None
        if truth is None:
            continue  # no panel score on record: nothing to mark against
        mine = abs(float(step2.guess(train, row)) - truth)
        theirs = abs(baseline - truth)
        diffs.append(theirs - mine)  # positive when we are the closer one

    if len(diffs) < 2:
        return "same"

    direction, p = _wilcoxon(diffs)
    return _verdict(direction, p)
