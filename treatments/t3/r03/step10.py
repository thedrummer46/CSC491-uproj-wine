"""step10.py -- is the assistant actually worth having?

The winemaker's last two questions are the sceptical ones, and they deserve
a straight answer:

  * "Are your picks for the panel any better than just tasting batches at
    random?"                        ->  vs_random(rows, label, 20)
  * "How does your scoring stack up against a standard off-the-shelf
    model?"                         ->  vs_baseline(train, test)

Column naming convention is the same as in the earlier steps:

    "Name+"   goal, higher is better   (e.g. Quality+)
    "Name-"   goal, lower is better    (e.g. Alcohol-)
    "Name"    ordinary lab reading

Both answers are *comparisons*, and a single comparison proves nothing: the
active tasting plan of :mod:`step5` could beat one unlucky random sample by
chance, and a score model can look good on one test batch and bad on the
next.  So each question is settled with a paired test over many matched
comparisons, and the verdict is only ``'better'`` or ``'worse'`` when the
difference survives that test; otherwise it is an honest ``'same'``.

How "better than random" is decided
-----------------------------------
``step5.choose`` is deterministic, so running it twice on the same table
gives the same answer twice.  To get a spread of comparisons the *cellar's
row order* is shuffled instead: the plan's farthest-first seeding and its
tie-breaks depend on that order, so each shuffle is a genuinely different
(but equally fair) run of the same method on the same wine.  Each repeat
pairs one such run against several random samples of the same tasting
budget drawn from the same shuffled table -- same cellar, same number of
tastings, only the choice of batches differs.

Each arm is judged by what the winemaker asked the budget to buy: the best
batch it found, scored by distance to heaven (high ``Quality+``, low
``Alcohol-``, each goal min-max scaled, combined root-mean-square) exactly
as in :mod:`step5`.  The min-max bounds are pooled over every batch tasted
in the whole experiment, so both arms are measured with one yardstick.

The per-repeat differences then go through a paired sign-flip permutation
test (exact enumeration at these sample sizes): under the null that the
plan is no different from random, the sign of each repeat's difference is a
coin flip, so the null distribution of the mean difference is obtained by
flipping them every possible way.  No normality assumed, no scipy needed.

How "against an off-the-shelf model" is decided
-----------------------------------------------
The baseline the winemaker means is the one every statistician reaches for
first: always predict the mean ``Quality+`` of the training cellar.  Both
it and ``step2.guess`` are scored by absolute error on each test batch --
the same batch, the same truth, two predictions -- and the paired
differences go through the same sign-flip test (sampled rather than
enumerated, since there are a few hundred of them).

Cost
----
``vs_random`` runs ``step5.choose`` a handful of times (each one is at most
``budget`` tastings, two small Gaussian-process fits per tasting) plus some
cheap random samples, and stops early if the clock says it has had enough,
so it degrades to fewer repeats rather than to a timeout.  ``vs_baseline``
fits the panel-score model once -- :mod:`step2` caches it -- and then does
one single-row prediction per test batch.  Both are seconds, far inside the
90 second budget.
"""

from __future__ import annotations

import time

import numpy as np

import step1
import step2
import step5

RANDOM_STATE = step2.RANDOM_STATE

# A difference is only called real at the usual 5% level.
ALPHA = 0.05

# How many matched plan-vs-random comparisons to run, and the fewest we are
# willing to decide on if the clock runs short.
REPEATS = 8
MIN_REPEATS = 4

# Random samples drawn per repeat.  Averaging a few of them per repeat cuts
# the noise of the random arm without another expensive plan run.
RANDOM_DRAWS = 3

# Wall-clock guard for the repeat loop, leaving plenty of the 90 seconds
# spare for whatever else the trial is doing.
TIME_BUDGET = 55.0

# Sign-flip test: enumerate every flip up to this many pairs, sample beyond.
EXACT_MAX_PAIRS = 18
N_PERMUTATIONS = 20000

EPS = 1e-12


# --------------------------------------------------------------------------
# the paired test both answers share
# --------------------------------------------------------------------------

def _sign_flip_test(diffs, seed=RANDOM_STATE, draws=N_PERMUTATIONS):
    """Paired sign-flip permutation test on ``diffs``.

    Returns ``(mean difference, two-sided p-value)``.  Under the null the
    two arms are interchangeable within each pair, so flipping the sign of
    any subset of the differences is equally likely; the p-value is the
    share of those flips whose mean difference is at least as extreme as
    the one observed.  Small samples are enumerated exactly; larger ones are
    sampled with the observed configuration counted in, so the p-value can
    never come back as a flat zero.
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n == 0:
        return 0.0, 1.0

    observed = float(d.mean())
    if np.all(np.abs(d) <= EPS):
        return 0.0, 1.0

    if n <= EXACT_MAX_PAIRS:
        bits = (np.arange(1 << n, dtype=np.int64)[:, None] >> np.arange(n)) & 1
        signs = 1.0 - 2.0 * bits
        means = (signs * d).mean(axis=1)
        p = float(np.mean(np.abs(means) >= abs(observed) - 1e-12))
        return observed, min(max(p, 0.0), 1.0)

    rng = np.random.default_rng(seed)
    extreme = 0
    done = 0
    block = 2048
    while done < draws:
        m = min(block, draws - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(m, n))
        means = (signs * d).mean(axis=1)
        extreme += int(np.sum(np.abs(means) >= abs(observed) - 1e-12))
        done += m
    p = (extreme + 1.0) / (draws + 1.0)
    return observed, min(max(p, 0.0), 1.0)


def _verdict(diffs, seed=RANDOM_STATE):
    """``'better'`` / ``'same'`` / ``'worse'`` from paired differences.

    ``diffs`` is written throughout as "baseline minus us", so a positive
    mean means we did better (less error, or a shorter distance to the
    perfect batch).
    """
    if len(diffs) < 2:
        return "same", 0.0, 1.0
    mean, p = _sign_flip_test(diffs, seed=seed)
    if p >= ALPHA or abs(mean) <= EPS:
        return "same", mean, p
    return ("better" if mean > 0.0 else "worse"), mean, p


# --------------------------------------------------------------------------
# "are your picks better than tasting at random?"
# --------------------------------------------------------------------------

class _Tastings:
    """Wraps ``label`` so every tasting it performs is recorded.

    The wrapper is transparent -- it hands ``step5`` back exactly what the
    real ``label`` returned -- but it keeps the labelled rows, which is how
    both arms end up measured against one pooled yardstick instead of each
    arm's own.
    """

    def __init__(self, label):
        self.label = label
        self.calls = 0
        self.rows = []

    def __call__(self, row):
        result = self.label(row)
        self.calls += 1
        tasted = list(result) if isinstance(result, (list, tuple)) else list(row)
        self.rows.append(tasted)
        return result


def _goal_values(row, goals):
    """This batch's goal readings, ``None`` where one never arrived."""
    return [
        step1._as_float(row[index]) if index < len(row) else None
        for index, _weight in goals
    ]


def _shuffled(header, data, seed):
    """The same cellar with its rows in a different order."""
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(data))
    return [list(header)] + [list(data[i]) for i in order]


def _random_pick(data, budget, taste, seed):
    """Taste ``budget`` batches at random; returns their labelled rows."""
    rng = np.random.default_rng(seed)
    n = len(data)
    size = min(budget, n)
    if size <= 0:
        return []
    picks = rng.choice(n, size=size, replace=False)
    tasted = []
    for i in picks:
        try:
            result = taste(data[int(i)])
        except Exception:
            return tasted
        tasted.append(list(result) if isinstance(result, (list, tuple)) else list(data[int(i)]))
    return tasted


def _best_distance(rows, goals, weights, bounds):
    """Distance to heaven of the best batch among ``rows``; ``None`` if none."""
    best = None
    for row in rows:
        values = _goal_values(row, goals)
        if any(v is None or not np.isfinite(v) for v in values):
            continue
        distance = step5._distance_to_heaven(values, weights, bounds)
        if best is None or distance < best:
            best = distance
    return best


def _compare_random(rows, label, budget):
    """Run both arms several times over; returns the full comparison."""
    blank = {
        "verdict": "same",
        "repeats": 0,
        "mean_gain": 0.0,
        "p_value": 1.0,
        "plan": [],
        "random": [],
        "tastings": 0,
    }

    header, data = step1._split_table(rows)
    if not data or label is None:
        return blank

    try:
        budget = int(budget)
    except Exception:
        budget = step5.BUDGET
    budget = max(0, min(budget, len(data)))
    if budget == 0:
        return blank

    goals = step1.goal_columns(header)
    if not goals:
        # Nothing the header declares as better or worse: there is no sense
        # in which one sample of batches beats another.
        return blank
    weights = [weight for _index, weight in goals]

    taste = _Tastings(label)
    started = time.perf_counter()

    plan_rows = []      # the batch step5.choose settled on, per repeat
    random_rows = []    # the batches each random draw tasted, per repeat

    for repeat in range(REPEATS):
        seed = RANDOM_STATE + 1000 * (repeat + 1)
        table = _shuffled(header, data, seed)

        try:
            picked = step5.choose(table, taste, budget)
        except Exception:
            break
        if not picked:
            break

        draws = []
        for draw in range(RANDOM_DRAWS):
            sample = _random_pick(data, budget, taste, seed + draw + 1)
            if sample:
                draws.append(sample)
        if not draws:
            break

        plan_rows.append(list(picked))
        random_rows.append(draws)

        elapsed = time.perf_counter() - started
        if len(plan_rows) >= MIN_REPEATS and elapsed > TIME_BUDGET:
            # Enough matched comparisons to decide on; stop before the clock
            # becomes the thing that fails.
            break

    if len(plan_rows) < 2:
        return blank

    # One yardstick for both arms: the goal ranges over everything tasted.
    pooled = taste.rows + plan_rows
    columns = [
        [values[g] for values in (_goal_values(row, goals) for row in pooled)]
        for g in range(len(goals))
    ]
    bounds = step5._bounds(columns)

    plan_scores, random_scores, diffs = [], [], []
    for picked, draws in zip(plan_rows, random_rows):
        mine = _best_distance([picked], goals, weights, bounds)
        theirs = [
            _best_distance(sample, goals, weights, bounds) for sample in draws
        ]
        theirs = [t for t in theirs if t is not None]
        if mine is None or not theirs:
            continue
        rival = float(np.mean(theirs))
        plan_scores.append(float(mine))
        random_scores.append(rival)
        # Distance to heaven: smaller is better, so "random minus us" is the
        # amount we gained.
        diffs.append(rival - float(mine))

    if len(diffs) < 2:
        return blank

    verdict, mean, p = _verdict(diffs, seed=RANDOM_STATE + 7)
    return {
        "verdict": verdict,
        "repeats": len(diffs),
        "mean_gain": float(mean),
        "p_value": float(p),
        "plan": plan_scores,
        "random": random_scores,
        "tastings": taste.calls,
    }


def vs_random(rows, label, budget=step5.BUDGET):
    """Are the assistant's tasting picks better than random tastings?

    ``'better'``, ``'same'`` or ``'worse'``.  Each repeat gives the plan of
    :func:`step5.choose` and several random samples the *same* tasting
    budget on the same cellar (its rows shuffled, which is what makes the
    deterministic plan vary), scores each arm by the best batch it found --
    high ``Quality+``, low ``Alcohol-`` -- and the per-repeat differences
    are settled with a paired sign-flip permutation test at the 5% level.
    Without a significant difference the honest answer is ``'same'``.
    """
    return _compare_random(rows, label, budget)["verdict"]


def random_detail(rows, label, budget=step5.BUDGET):
    """The numbers behind :func:`vs_random`.

    ``{'verdict', 'repeats', 'mean_gain', 'p_value', 'plan', 'random',
    'tastings'}``: the verdict, how many matched comparisons it rests on,
    the mean reduction in distance to heaven, the test's p-value, the raw
    per-repeat scores of both arms, and how many tastings the whole
    experiment spent.
    """
    return _compare_random(rows, label, budget)


# --------------------------------------------------------------------------
# "how does your scoring stack up against an off-the-shelf model?"
# --------------------------------------------------------------------------

def _paired_errors(train, test):
    """Per-batch absolute errors of ``step2.guess`` and of the train mean.

    Returns ``(ours, baseline)``, aligned batch by batch.  Test batches with
    no recorded ``Quality+`` cannot be scored either way and are skipped.
    """
    model = step2._model(train)
    _header, data = step1._split_table(test)
    if not data or model.y.size == 0:
        return np.zeros(0), np.zeros(0)

    constant = float(np.mean(model.y))

    ours, theirs = [], []
    for row in data:
        aligned = step2._align(list(row), model.header, model.target)
        actual = step2._value(aligned, model.target, None)
        if actual is None or not np.isfinite(actual):
            continue
        predicted = step2.guess(train, row)
        if not np.isfinite(predicted):
            predicted = model.default
        ours.append(abs(float(predicted) - float(actual)))
        theirs.append(abs(constant - float(actual)))

    return np.asarray(ours, dtype=float), np.asarray(theirs, dtype=float)


def _compare_baseline(train, test):
    blank = {
        "verdict": "same",
        "batches": 0,
        "mean_error": 0.0,
        "baseline_error": 0.0,
        "mean_gain": 0.0,
        "p_value": 1.0,
    }
    if not train or len(train) < 2 or not test:
        return blank

    try:
        ours, theirs = _paired_errors(train, test)
    except Exception:
        return blank
    if ours.size < 2:
        return blank

    # "Baseline minus us": positive means we made the smaller error.
    diffs = theirs - ours
    verdict, mean, p = _verdict(diffs, seed=RANDOM_STATE + 11)
    return {
        "verdict": verdict,
        "batches": int(ours.size),
        "mean_error": float(ours.mean()),
        "baseline_error": float(theirs.mean()),
        "mean_gain": float(mean),
        "p_value": float(p),
    }


def vs_baseline(train, test):
    """Is the assistant's score estimate better than predicting the mean?

    ``'better'``, ``'same'`` or ``'worse'``.  Every test batch is scored
    twice -- once by ``step2.guess`` from its lab sheet, once by the
    off-the-shelf answer of always predicting the mean ``Quality+`` of the
    training cellar -- and the two absolute errors are paired per batch.  A
    sign-flip permutation test on those paired differences at the 5% level
    decides the verdict; anything short of significance is ``'same'``.
    """
    return _compare_baseline(train, test)["verdict"]


def baseline_detail(train, test):
    """The numbers behind :func:`vs_baseline`.

    ``{'verdict', 'batches', 'mean_error', 'baseline_error', 'mean_gain',
    'p_value'}``: the verdict, how many test batches it rests on, the mean
    absolute error of each side, the mean error saved per batch, and the
    test's p-value.
    """
    return _compare_baseline(train, test)


# --------------------------------------------------------------------------
# both answers in words
# --------------------------------------------------------------------------

def report(train, test, rows=None, label=None, budget=step5.BUDGET):
    """The two comparisons as plain sentences for the winemaker.

    ``rows`` and ``label`` are optional: without them only the scoring
    comparison is reported, since the tasting comparison needs a cellar it
    is allowed to taste.
    """
    lines = []

    scoring = _compare_baseline(train, test)
    if scoring["batches"] < 2:
        lines.append(
            "I do not have enough scored test batches to say how my estimates "
            "compare with anything."
        )
    else:
        wording = {
            "better": "better than",
            "same": "no different from",
            "worse": "worse than",
        }[scoring["verdict"]]
        lines.append(
            "On %d batches I had never seen, my score estimates were %s simply "
            "predicting the cellar's average: my average miss was %.2f points "
            "against the average's %.2f (p = %.3f)."
            % (
                scoring["batches"],
                wording,
                scoring["mean_error"],
                scoring["baseline_error"],
                scoring["p_value"],
            )
        )

    if rows is not None and label is not None:
        tasting = _compare_random(rows, label, budget)
        if tasting["repeats"] < 2:
            lines.append(
                "I could not run enough tasting trials to say whether my picks "
                "beat tasting at random."
            )
        else:
            wording = {
                "better": "found better wine than",
                "same": "did no better than",
                "worse": "did worse than",
            }[tasting["verdict"]]
            lines.append(
                "Over %d trials of %d tastings each, my picks %s tasting at "
                "random (p = %.3f)."
                % (tasting["repeats"], int(budget), wording, tasting["p_value"])
            )

    return " ".join(lines)
