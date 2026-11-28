"""step10.py -- marking our own homework, for the winemaker's AI assistant.

Data convention (same as :mod:`step1` .. :mod:`step9`)
------------------------------------------------------
``rows`` is a list of lists.  ``rows[0]`` is the header (strings); every later
row holds numbers.  A column name ending in ``+`` is a goal to be maximized,
one ending in ``-`` is a goal to be minimized, and anything else is a lab
reading.  The panel's ``Quality+`` column is the score the other steps predict.

Two requests are answered here, and both are the winemaker asking the fair
question: *is any of this worth the trouble?*

* "Are your picks for the panel any better than just tasting
   batches at random?"                                        -> vs_random()
* "How does your scoring stack up against a standard
   off-the-shelf model?"                                      -> vs_baseline()

Both answers are one of ``'better'``, ``'same'`` or ``'worse'``, and both are
deliberately willing to say ``'same'``.  An assistant that cannot lose a
comparison is not being measured, it is being flattered.

Why one comparison is not enough
--------------------------------
A single run proves nothing.  Twenty random glasses can get lucky, and twenty
of our glasses can land in a dull corner of the cellar; whichever way that one
race falls, the winner could easily be noise.  So each question is settled the
way a trial is settled: many paired contests, then a test that asks how often
a difference this big would appear if the two methods were really equal.

* :func:`vs_random` runs the whole month of tasting repeatedly -- our
  :func:`step5.choose` search against the same number of uniformly random
  tastings -- and pairs the two arms run for run.
* :func:`vs_baseline` pairs the two methods *batch by batch*: for every test
  batch we have the error our model made and the error the baseline made on
  that same wine, which is a much tighter comparison than two overall averages.

The test used
-------------
A paired sign-flip (randomization) test on the differences.  If the two
methods are equivalent, the sign of each paired difference is a coin toss, so
the differences are re-signed at random many times and the observed mean
difference is compared with that distribution.  It assumes nothing about
normality -- which matters, because panel scores are lumpy whole numbers and
absolute errors are skewed -- and when there are few enough pairs the
enumeration is exact rather than sampled.  The verdict is ``'better'`` or
``'worse'`` only when the two-sided p-value falls under ``ALPHA`` (0.05);
otherwise the honest answer is ``'same'``.

What "better" means for the tastings
------------------------------------
The same blended worth the rest of the assistant uses: each goal (``Quality+``
up, ``Alcohol-`` down) is min-max normalized and the two are averaged, 1 being
best-in-cellar on both.  Here the normalization is computed *once over every
batch tasted in the whole trial*, by either arm, so the two arms are scored on
one common ruler rather than each on its own.  An arm's result for a run is
the worth of the best batch it can hand the winemaker: for us, the row
:func:`step5.choose` returns; for the random arm, the best of its glasses.

The panel is not asked to taste the same wine twice: ``label`` is wrapped in a
memo, so a batch that comes up in several runs costs one real tasting.  Each
individual run still spends at most ``budget`` tastings, and the arms always
spend the same number.

Honest caveats
--------------
* Our search is close to deterministic by design, so most of the run-to-run
  variation being tested is the random arm's luck.  That is the right question
  ("is our pick better than a random draw?"), but it means the test is about
  the random arm's spread, not about our own stability.
* ``'same'`` is a statement about *this* cellar and *this* budget.  A method
  can be genuinely better and still fail to prove it on a few hundred batches.
* :func:`vs_baseline` compares against the mean of ``Quality+`` -- the honest
  no-information baseline.  Beating it is necessary, not impressive; losing to
  it would be damning.

Cost
----
``vs_random`` is the expensive one: each repeat is a full :func:`step5.choose`
search (a handful of small Gaussian-process fits per glass), so repeats are
added until ``TIME_BUDGET`` seconds have gone, never fewer than
``MIN_REPEATS`` and never more than ``MAX_REPEATS``.  ``vs_baseline`` is one
memoized step 2 fit plus one prediction per test batch plus a vectorized
permutation test -- a second or two.  Both stay well inside the 90 second
budget for a split.
"""

from __future__ import annotations

import math
import random
import time

import step1
import step2
import step5

try:  # numpy makes the permutation test a single vectorized sweep
    import numpy as np

    _HAVE_NUMPY = True
except Exception:  # pragma: no cover - the pure-Python path below still works
    _HAVE_NUMPY = False

DEFAULT_BUDGET = 20
ALPHA = 0.05  # two-sided; below this we are willing to name a winner
MIN_REPEATS = 5  # fewer paired runs than this cannot settle anything
MAX_REPEATS = 15
TIME_BUDGET = 50.0  # seconds spent adding repeats before we stop
HARD_STOP = 75.0  # ... and the line we never cross, repeats or not
PERM_ROUNDS = 20000  # sampled sign flips when exact enumeration is too big
EXACT_LIMIT = 16  # up to 2**16 sign patterns are enumerated exactly
_EPS = 1e-12


# --------------------------------------------------------------------------
# the paired sign-flip test
# --------------------------------------------------------------------------
def _p_value_exact(diffs, observed):
    """Two-sided p-value by enumerating every sign pattern."""
    n = len(diffs)
    total, hits = 0, 0
    target = abs(observed) - 1e-12
    for pattern in range(1 << n):
        statistic = 0.0
        bits = pattern
        for value in diffs:
            statistic += value if (bits & 1) else -value
            bits >>= 1
        total += 1
        if abs(statistic / n) >= target:
            hits += 1
    return hits / total if total else 1.0


def _p_value_sampled(diffs, observed, seed=0):
    """Two-sided p-value from randomly re-signed differences."""
    n = len(diffs)
    target = abs(observed) - 1e-12

    if _HAVE_NUMPY:
        d = np.asarray(diffs, dtype=float)
        rng = np.random.default_rng(seed)
        hits = 0
        remaining = PERM_ROUNDS
        # drawn in chunks so a long test never needs a big matrix at once
        while remaining > 0:
            block = min(4096, remaining)
            signs = rng.choice((-1.0, 1.0), size=(block, n))
            statistics = (signs * d).mean(axis=1)
            hits += int(np.count_nonzero(np.abs(statistics) >= target))
            remaining -= block
        return (hits + 1) / (PERM_ROUNDS + 1)

    rng = random.Random(seed)  # pragma: no cover - no numpy
    hits = 0
    for _round in range(PERM_ROUNDS):
        statistic = 0.0
        for value in diffs:
            statistic += value if rng.random() < 0.5 else -value
        if abs(statistic / n) >= target:
            hits += 1
    return (hits + 1) / (PERM_ROUNDS + 1)


def _decide(diffs, alpha=ALPHA, seed=0):
    """``'better'``/``'same'``/``'worse'`` for paired differences.

    A difference is written so that *positive means our method won*.  The
    verdict is ``'same'`` unless the mean difference is both non-trivial and
    unlikely to have arisen from equivalent methods.
    """
    usable = [float(v) for v in diffs if v is not None and math.isfinite(v)]
    if len(usable) < 3:
        return "same"  # too few contests to call a winner honestly

    observed = sum(usable) / len(usable)
    if abs(observed) <= _EPS:
        return "same"
    if all(abs(v) <= _EPS for v in usable):
        return "same"

    if len(usable) <= EXACT_LIMIT:
        p = _p_value_exact(usable, observed)
    else:
        p = _p_value_sampled(usable, observed, seed)

    if p >= alpha:
        return "same"
    return "better" if observed > 0 else "worse"


# --------------------------------------------------------------------------
# "are your picks better than tasting at random?"
# --------------------------------------------------------------------------
class _Taster:
    """The panel, asked for each distinct batch only once.

    ``label`` is the expensive call.  Wrapping it means a batch that several
    runs happen to pick costs one afternoon, not five -- while each run still
    spends at most ``budget`` tastings of its own.
    """

    def __init__(self, label):
        self.label = label
        self.memo = {}
        self.calls = 0

    def __call__(self, row):
        try:
            key = tuple(str(cell) for cell in row)
        except TypeError:
            key = None

        if key is not None and key in self.memo:
            return self.memo[key]

        self.calls += 1
        try:
            labelled = self.label(row)
        except Exception:
            labelled = None
        if labelled is None:
            labelled = row
        if key is not None:
            self.memo[key] = labelled
        return labelled


def _found(row, goals):
    """The goal values on one tasted batch, as ``{column index: value}``."""
    out = {}
    if row is None:
        return out
    for index, _name, _direction in goals:
        value = step2._cell(row, index)
        if value is not None:
            out[index] = value
    return out


def _bounds(found_list, goals):
    """Observed low/high per goal, over every batch tasted in the trial."""
    out = {}
    for found in found_list:
        for index, value in found.items():
            lo, hi = out.get(index, (value, value))
            out[index] = (min(lo, value), max(hi, value))
    return out


def _worth(found, bounds, goals):
    """One tasted batch as a 0..1 number: 1 is best-in-trial on every goal."""
    if not found:
        return 0.0
    total, used = 0.0, 0
    for index, _name, direction in goals:
        if index not in found or index not in bounds:
            continue
        lo, hi = bounds[index]
        span = hi - lo
        fraction = 0.5 if span <= 0 else (found[index] - lo) / span
        total += fraction if direction > 0 else 1.0 - fraction
        used += 1
    return total / used if used else 0.0


def _ours(rows, data, taster, budget, seed):
    """One run of the assistant: whatever :func:`step5.choose` hands back.

    The data rows are shuffled first.  Our search is near-deterministic, but
    the opening design and every tie-break see the cellar in a different order
    each run, which is the only honest variation the method itself has.
    """
    order = list(data)
    random.Random(1000 + seed).shuffle(order)
    shuffled = [rows[0]] + order
    try:
        pick = step5.choose(shuffled, taster, budget)
    except Exception:
        pick = None
    return [] if pick is None else [pick]


def _theirs(data, taster, budget, seed):
    """One run of the random arm: `budget` distinct batches, uniformly drawn."""
    rng = random.Random(5000 + seed)
    count = min(budget, len(data))
    picks = rng.sample(range(len(data)), count)
    return [taster(data[index]) for index in picks]


def vs_random(rows, label, budget=DEFAULT_BUDGET):
    """Are our tasting picks better than the same number of random glasses?

    Both arms are given `budget` tastings and run repeatedly; each run's result
    is the worth of the best batch that arm can offer, scored on one ruler
    shared across the whole trial.  The paired differences go through a
    sign-flip test, so the verdict reflects many contests rather than one lucky
    month.  ``'same'`` means the trial could not tell the two apart.
    """
    if not rows or len(rows) < 2 or not callable(label):
        return "same"

    header = [str(h).strip() for h in rows[0]]
    goals, _readings = step1._split_header(header)
    data = [row for row in rows[1:] if row is not None]
    if not goals or len(data) < 2:
        return "same"  # nothing to maximize, or nothing to taste

    try:
        budget = DEFAULT_BUDGET if budget is None else int(budget)
    except (TypeError, ValueError):
        budget = DEFAULT_BUDGET
    budget = max(1, min(budget, len(data)))

    taster = _Taster(label)
    start = time.time()
    runs = []

    for repeat in range(MAX_REPEATS):
        elapsed = time.time() - start
        if repeat >= MIN_REPEATS and elapsed > TIME_BUDGET:
            break
        if repeat >= 1 and elapsed > HARD_STOP:
            break  # never risk the 90 second budget, even for more power
        ours = _ours(rows, data, taster, budget, repeat)
        theirs = _theirs(data, taster, budget, repeat)
        if ours or theirs:
            runs.append((ours, theirs))

    if len(runs) < 3:
        return "same"

    # one common ruler: every goal normalized over everything tasted
    every = []
    for ours, theirs in runs:
        every.extend(_found(row, goals) for row in ours)
        every.extend(_found(row, goals) for row in theirs)
    bounds = _bounds(every, goals)
    if not bounds:
        return "same"  # the panel told us nothing we can compare

    diffs = []
    for ours, theirs in runs:
        best_ours = max(
            (_worth(_found(row, goals), bounds, goals) for row in ours),
            default=0.0,
        )
        best_theirs = max(
            (_worth(_found(row, goals), bounds, goals) for row in theirs),
            default=0.0,
        )
        diffs.append(best_ours - best_theirs)

    return _decide(diffs, ALPHA, seed=7)


# --------------------------------------------------------------------------
# "how does your scoring stack up against an off-the-shelf model?"
# --------------------------------------------------------------------------
def _train_mean(train, y_index):
    """The baseline's one and only answer: the mean ``Quality+`` of `train`."""
    values = step1._column([row for row in train[1:] if row is not None], y_index)
    if not values:
        return None
    return sum(values) / len(values)


def vs_baseline(train, test):
    """Is our scoring more accurate on `test` than always predicting the mean?

    The baseline is the honest no-information model: whatever the batch, say
    the average panel score of `train`.  Our model is :func:`step2.guess`,
    fitted on `train` alone.  Both are scored by absolute error on each test
    batch, which pairs the two methods wine by wine, and the paired errors go
    through a sign-flip test.  ``'better'`` means our errors are smaller by
    more than luck would explain; ``'same'`` means this test set cannot tell
    the two apart.
    """
    if not train or len(train) < 2 or not test or len(test) < 2:
        return "same"

    train_header = [str(h).strip() for h in train[0]]
    y_train = step2._target_index(train_header)
    if y_train is None:
        return "same"  # no panel column to be accurate about

    baseline = _train_mean(train, y_train)
    if baseline is None:
        return "same"  # no scored train batch: no baseline to beat

    # the test file carries its own header; find its score column there
    test_header = [str(h).strip() for h in test[0]]
    y_test = step2._target_index(test_header)
    if y_test is None:
        y_test = y_train

    diffs = []
    for row in test[1:]:
        if row is None:
            continue
        truth = step2._cell(row, y_test)
        if truth is None:
            continue  # an unscored batch cannot grade anybody

        try:
            ours = float(step2.guess(train, row))
        except Exception:
            continue
        if not math.isfinite(ours):
            continue

        # positive means our model was closer on this batch
        diffs.append(abs(baseline - truth) - abs(ours - truth))

    if len(diffs) < 3:
        return "same"

    return _decide(diffs, ALPHA, seed=11)
