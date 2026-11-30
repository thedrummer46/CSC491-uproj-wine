"""Step 10: checking the assistant's own claims.

Two requests are answered here, and both are the winemaker asking the
assistant to prove itself rather than describe itself:

    vs_random(rows, label, budget=20) -> 'better' | 'same' | 'worse'
        "Are your picks for the panel any better than just tasting batches
        at random?"

    vs_baseline(train, test) -> 'better' | 'same' | 'worse'
        "How does your scoring stack up against a standard off-the-shelf
        model?"

Both answers are verdicts from a statistical test, not from one lucky
comparison.  A single head-to-head between step 5's twenty picks and twenty
random tastings says almost nothing: twenty random batches out of 1279 will
sometimes stumble onto a very good one, and a method that is genuinely
better will sometimes lose a round to them.  Reporting that one round as
'better' or 'worse' would be reporting the coin, not the method.  So each
comparison is repeated, the two arms are paired so they face the same
cellar, and the verdict is 'same' unless the difference clears a
conventional two-sided 5% bar.  'same' is the honest default: it means the
evidence gathered here does not separate the two, which is a different claim
from the two being equal.

-- vs_random ------------------------------------------------------------

The two arms per round are:

    ours    step5.choose(), which spends the budget on a deliberate search
    theirs  the same budget spent on batches drawn uniformly at random,
            then the best of them kept

The random arm is allowed to keep its *best* tasting, judged by exactly the
same rule step 5 uses to pick its own winner (``step5._best_of``).  Anything
less would be a straw man: a winemaker who tasted twenty batches at random
would obviously keep the best one they found.

Pairing and repetition.  step5.choose is deterministic -- its opening spread
is farthest-point sampling over the lab readings, which does not roll any
dice -- so running it eleven times on the same cellar would produce eleven
identical answers and the only variation in the comparison would come from
the random arm.  Each round therefore draws a random 80% of the cellar and
gives *both* arms that same sub-cellar.  That is what makes the rounds
paired and the differences meaningful: within a round the two arms face
identical batches and an identical budget, and across rounds the cellar
itself varies, so the verdict is about the method rather than about one
convenient subset.

The common yardstick.  Within a round, the arms' winners are scored against
each other on the goals the header declares -- Quality+ up, Alcohol- down,
combined with step 5's own weights so that "better" here means the same
thing it means there.  Each goal is measured in units of its spread across
every batch tasted in the whole experiment, not per round, so a difference
in round three is comparable with a difference in round nine.  Those spreads
are measured only from tastings actually paid for; nothing in this file
reads a goal cell that has not been labelled.

The test is an exact paired sign-flip permutation test on the eleven
differences: under the null that the two methods are interchangeable, each
round's difference is as likely to have come out with its sign reversed, so
all 2^11 sign assignments are enumerated and the observed total is placed
among them.  It is exact, distribution-free, assumes nothing about the shape
of the differences -- which is just as well, since a search's margin over
random is wildly skewed -- and it is deterministic, so the winemaker gets
the same verdict twice.

Tastings are cached by lab sheet, so a batch both arms land on is paid for
once; that is reuse of a tasting already spent, and it is available to both
arms equally.

-- vs_baseline ----------------------------------------------------------

The off-the-shelf model is the one every regression is measured against
first: predict the mean Quality+ of the training batches, for every batch,
forever.  It is also exactly what step 2's model falls back to when it has
nothing to go on, which makes the comparison a fair question about whether
reading the lab sheet adds anything at all.

Each test batch contributes one paired difference,

    |truth - mean of train|  -  |truth - step2.guess(train, batch)|

so a positive difference is a batch the assistant got closer on.  Absolute
error is used rather than the rounded hit-rate of step 3: the request is a
test on the per-batch errors, and an error of 0.4 and an error of 1.6 are
not the same thing even when both round to a miss.  The test is Wilcoxon's
signed-rank on those differences, with tie correction -- paired, so each
batch is its own control, and rank-based, because prediction errors are
right-skewed and a handful of badly missed batches should not be allowed to
decide a verdict through a mean.  With a few hundred test batches the normal
approximation is used; with a handful the exact sign-flip enumeration is
used instead.

No test score reaches the model: step 2 predicts from the lab readings only,
with every declared goal column excluded, so the figure here is the same
leak-free one step 3 reports.

Cost: vs_baseline is one prepared model (shared with steps 2, 3, 7 and 8
through their cache) plus one prediction per test batch -- a few seconds for
320 batches.  vs_random is eleven searches over an 80% sub-cellar at a few
tenths of a second each, plus at most 440 tastings, most of which hit the
cache.  A wall-clock guard stops adding rounds past 45 seconds once five are
in hand, so the step cannot run a split past the 90-second limit even on a
slow laptop or behind a slow panel.
"""

import math
import random
import time

import step1
import step2
import step5

# Rounds of the paired comparison in vs_random, and the fewest worth a
# verdict.  Eleven keeps the exact permutation test cheap (2^11 sign
# assignments) while still able to reach p = 0.001.
TRIALS = 11
MIN_TRIALS = 5

# Share of the cellar each round draws.  Less than all of it, so the
# deterministic search varies between rounds and the pairing has something
# to average over; enough of it that each round is still the real problem.
SUBSAMPLE = 0.8
MIN_SUBSAMPLE = 50

# One seed for the whole file, so a verdict is reproducible.
SEED = 20261130

# Two-sided significance bar.  Below it the difference is reported; at or
# above it the answer is 'same', which is what "we cannot tell these apart
# from the evidence here" sounds like.
ALPHA = 0.05

# Up to this many non-zero differences, the paired test is enumerated
# exactly instead of approximated.
EXACT_LIMIT = 16

# Wall-clock guard on vs_random's rounds, well inside the 90-second limit.
TIME_BUDGET = 45.0

EPS = 1e-12


# -- statistics ------------------------------------------------------------


def _normal_cdf(z):
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _sign_flip_p(diffs):
    """Exact two-sided paired permutation p-value for the mean difference.

    Under the null the two methods are interchangeable within a pair, so
    every one of the 2^n sign assignments of the observed differences was
    equally likely.  Differences of exactly zero are dropped: flipping a
    zero changes nothing, so it carries no evidence either way.
    """
    kept = [d for d in diffs if abs(d) > EPS]
    n = len(kept)
    if n == 0:
        return 1.0

    observed = abs(sum(kept))
    if n > EXACT_LIMIT:
        # More pairs than are worth enumerating: fall back to the normal
        # approximation of the same statistic.
        mean = 0.0
        var = sum(d * d for d in kept)
        if var <= EPS:
            return 1.0
        z = (observed - mean) / math.sqrt(var)
        return max(0.0, min(1.0, 2.0 * (1.0 - _normal_cdf(z))))

    total = 1 << n
    count = 0
    for mask in range(total):
        running = 0.0
        for i, d in enumerate(kept):
            running += d if (mask >> i) & 1 else -d
        if abs(running) >= observed - 1e-12:
            count += 1
    return count / float(total)


def _signed_rank(diffs):
    """Two-sided Wilcoxon signed-rank test; returns (p, signed statistic).

    The statistic is W+ minus its null expectation, so its sign says which
    way the shift runs.  Zero differences are dropped in the usual way and
    tied magnitudes share an average rank, with the variance corrected for
    those ties.
    """
    kept = [d for d in diffs if abs(d) > EPS]
    n = len(kept)
    if n == 0:
        return 1.0, 0.0
    if n <= EXACT_LIMIT:
        # Too few pairs for the approximation to be trustworthy; the exact
        # paired permutation test answers the same question.
        return _sign_flip_p(kept), sum(kept)

    order = sorted(range(n), key=lambda i: abs(kept[i]))
    ranks = [0.0] * n
    tie_terms = 0.0
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs(kept[order[j + 1]]) - abs(kept[order[i]])) <= EPS:
            j += 1
        average = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = average
        width = j - i + 1
        if width > 1:
            tie_terms += float(width) ** 3 - width
        i = j + 1

    w_pos = sum(ranks[i] for i in range(n) if kept[i] > 0.0)
    mean = n * (n + 1) / 4.0
    var = n * (n + 1) * (2 * n + 1) / 24.0 - tie_terms / 48.0
    statistic = w_pos - mean
    if var <= EPS:
        return 1.0, statistic

    # Continuity correction, pulled toward the null expectation.
    shifted = statistic
    if shifted > 0.5:
        shifted -= 0.5
    elif shifted < -0.5:
        shifted += 0.5
    else:
        shifted = 0.0

    z = shifted / math.sqrt(var)
    p = 2.0 * (1.0 - _normal_cdf(abs(z)))
    return max(0.0, min(1.0, p)), statistic


def _verdict(p, direction):
    """'better'/'worse' only when the test clears the bar, else 'same'."""
    if p >= ALPHA or abs(direction) <= EPS:
        return "same"
    return "better" if direction > 0 else "worse"


# -- spending tastings -----------------------------------------------------


class _Taster(object):
    """A counted, cached wrapper around the winemaker's ``label``.

    Two services.  First, the sheet handed to ``label`` is always a copy, so
    nothing here fills in the winemaker's own rows behind their back --
    whether ``label`` returns a new row or fills the one it was given.
    Second, a batch tasted once is remembered by its lab readings, so the
    two arms of a comparison, and successive rounds, do not pay twice for
    the same tasting.  Every goal value that comes back is kept, and those
    values are the only yardstick the comparison is scored on.
    """

    def __init__(self, label, cols, goals):
        self.label = label
        self.cols = cols
        self.goals = goals
        self.seen = {}
        self.count = 0
        self.pool = dict((index, []) for index, _direction in goals)

    def _key(self, row):
        try:
            return tuple(
                str(row[i]) if len(row) > i else None for i in self.cols
            )
        except TypeError:
            return None

    def taste(self, row):
        key = self._key(row)
        if key is not None:
            cached = self.seen.get(key)
            if cached is not None:
                return list(cached)

        sheet = list(row)
        out = self.label(sheet)
        if out is None:
            out = sheet
        out = list(out)
        self.count += 1

        for index, _direction in self.goals:
            value = step2._to_float(out[index]) if len(out) > index else None
            if value is not None:
                self.pool[index].append(value)

        if key is not None:
            self.seen[key] = list(out)
        return out


def _subsample(data, rng, budget):
    """A random slice of the cellar that both arms of one round will face."""
    n = len(data)
    size = int(round(n * SUBSAMPLE))
    floor = 2 * budget
    if floor < MIN_SUBSAMPLE:
        floor = MIN_SUBSAMPLE
    if size < floor:
        size = floor
    if size > n:
        size = n
    if size <= 0:
        return []
    return [data[i] for i in rng.sample(range(n), size)]


def _random_arm(sub, taster, rng, budget, goals):
    """Spend the budget at random and keep the best batch found.

    The winner is chosen by step 5's own rule, so the random arm is judged
    the same way the search judges itself -- and is credited with the best
    of its tastings, as any winemaker would be.
    """
    n = len(sub)
    k = budget if budget < n else n
    if k < 1:
        return None
    tasted = [taster.taste(sub[i]) for i in rng.sample(range(n), k)]
    return step5._best_of(tasted, goals)


# -- the common yardstick --------------------------------------------------


def _scale(pool, goals):
    """Mean and spread of each goal over every batch tasted in the trial.

    One scale for the whole experiment, so a round's margin is comparable
    with any other round's.  A goal nobody tasted twice, or one that did not
    vary, is left out rather than being divided by nothing.
    """
    out = {}
    for index, _direction in goals:
        values = pool.get(index) or []
        if len(values) < 2:
            continue
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
        if var <= EPS:
            continue
        out[index] = (mean, math.sqrt(var))
    return out


def _combined(row, goals, scale):
    """One batch's standing on the stated goals, or None if unmeasurable.

    Quality+ carries step 5's headline weight and Alcohol- its smaller
    qualifier weight, so "better" here is the same "better" the search was
    chasing.  Both weights are positive, so a batch cannot win this score by
    being worse on every goal.
    """
    total = 0.0
    used = 0
    for index, direction in goals:
        if index not in scale:
            continue
        value = step2._to_float(row[index]) if len(row) > index else None
        if value is None:
            continue
        mean, spread = scale[index]
        weight = (
            step5.MAXIMIZE_WEIGHT if direction > 0 else step5.MINIMIZE_WEIGHT
        )
        total += weight * direction * (value - mean) / spread
        used += 1
    if not used:
        return None
    return total


# -- are the picks better than random? -------------------------------------


def vs_random(rows, label, budget=step5.BUDGET):
    """Whether step 5's picks beat the same budget spent at random.

    Several paired rounds are run: each draws a slice of the cellar, gives
    both arms that slice and the same budget, and records the difference
    between the best batch each arm came away with.  The verdict comes from
    an exact paired permutation test on those differences, so a round won by
    luck does not become a claim.

    'same' means the rounds did not separate the two methods -- either
    because they really are close, or because a budget this small is noisy
    enough to hide the gap.  It is not a claim that random tasting is as
    good.
    """
    if not rows or len(rows) < 2 or not callable(label):
        return "same"

    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = step5.BUDGET
    if budget < 1:
        return "same"

    header = step1._header(rows)
    data = step1._data(rows)
    if len(data) < 2:
        return "same"

    goals = step1._objectives(header)
    if not goals:
        # Nothing is declared a goal, so there is no sense in which either
        # arm could be the better one.
        return "same"

    cols = step5._reading_indices(header)
    taster = _Taster(label, cols if cols else list(range(len(header))), goals)
    rng = random.Random(SEED)
    started = time.time()

    pairs = []
    for trial in range(TRIALS):
        if trial >= MIN_TRIALS and time.time() - started > TIME_BUDGET:
            # Enough rounds to test with, and no appetite for risking the
            # time limit for a twelfth.
            break

        sub = _subsample(data, rng, budget)
        if len(sub) < 2:
            continue

        table = [list(header)] + [list(row) for row in sub]
        ours = step5.choose(table, taster.taste, budget)
        theirs = _random_arm(sub, taster, rng, budget, goals)
        if ours is None or theirs is None:
            continue
        pairs.append((list(ours), list(theirs)))

    if len(pairs) < 2:
        return "same"

    scale = _scale(taster.pool, goals)
    if not scale:
        return "same"

    diffs = []
    for ours, theirs in pairs:
        a = _combined(ours, goals, scale)
        b = _combined(theirs, goals, scale)
        if a is None or b is None:
            continue
        diffs.append(a - b)

    if len(diffs) < 2:
        return "same"

    p = _sign_flip_p(diffs)
    return _verdict(p, sum(diffs) / len(diffs))


# -- is the scoring better than the standard baseline? ---------------------


def _test_goal_index(train_header, goal_index, test_header):
    """Where the panel's score sits in the test sheet.

    The test sheet may be ordered differently from the training sheet, so
    the column is confirmed by name and looked up afresh if it does not
    match.
    """
    if goal_index is None or goal_index >= len(test_header):
        found, _direction = step2._goal_index(test_header)
        return found
    if (
        train_header
        and goal_index < len(train_header)
        and test_header[goal_index] != train_header[goal_index]
    ):
        found, _direction = step2._goal_index(test_header)
        if found is not None:
            return found
    return goal_index


def vs_baseline(train, test):
    """Whether step 2's guess beats always predicting the training mean.

    Each test batch contributes one paired difference between the two
    methods' absolute errors, and the verdict comes from Wilcoxon's
    signed-rank test on those differences.  The model sees the training
    batches only, and each test batch is predicted from its lab readings
    alone, so the comparison is the same leak-free one step 3 reports.

    'same' is returned when the errors do not separate the two -- which for
    a model that reads the lab sheet is itself worth knowing, since the
    baseline reads nothing at all.
    """
    if not train or len(train) < 2 or not test or len(test) < 2:
        return "same"

    train_header = step1._header(train)
    goal_index, _direction = step2._goal_index(train_header)
    if goal_index is None:
        return "same"

    targets = []
    for row in step1._data(train):
        value = step2._to_float(row[goal_index]) if len(row) > goal_index else None
        if value is not None:
            targets.append(value)
    if not targets:
        return "same"

    # The standard baseline: one number, the mean of the scores the panel has
    # already given.  It is also step 2's own fallback, which is what makes
    # this a fair question about whether the lab sheet adds anything.
    baseline = sum(targets) / len(targets)

    test_header = step1._header(test)
    index = _test_goal_index(train_header, goal_index, test_header)
    if index is None:
        return "same"

    diffs = []
    for row in step1._data(test):
        truth = step2._to_float(row[index]) if len(row) > index else None
        if truth is None:
            # No recorded score, so nothing to be right or wrong about.
            continue
        guessed = step2.guess(train, row)
        diffs.append(abs(truth - baseline) - abs(truth - guessed))

    if len(diffs) < 2:
        return "same"

    p, statistic = _signed_rank(diffs)
    return _verdict(p, statistic)
