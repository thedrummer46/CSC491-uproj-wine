"""step10.py -- checking our own work: against luck, and against the obvious.

Answers the winemaker's two sceptical questions:

  "Are your picks for the panel any better than just tasting batches at
   random?"
        ->  vs_random(rows, label, budget=20) -> 'better' | 'same' | 'worse'

  "How does your scoring stack up against a standard off-the-shelf model?"
        ->  vs_baseline(train, test) -> 'better' | 'same' | 'worse'

Data convention is step1's.  The search being judged is step5's, the score
being judged is step2's `guess`, the grade rounding is step3's, and the goal
bookkeeping -- which columns are goals, which way each one points, how a
batch's goals become one number -- is step1's `_column_kinds`,
`_goal_matrix` and `_distance_to_heaven`.  Nothing is re-derived here, which
matters more in this step than in any other: a benchmark that scored batches
by its own private rule would be marking its own homework.

What each comparison holds fixed
--------------------------------
`vs_random` changes exactly one thing: *which* 20 batches get tasted.  Both
arms spend the same budget, both see the same table, and both pick their
single answer out of their 20 tastings with the same rule -- step1's Pareto
shelling, through step5's `_best`.  So a verdict here is about the search,
not about the final choice.

`vs_baseline` compares step2's `guess` against the standard first thing
anyone tries: always predict the mean Quality+ of the train table.  That is
the honest null for a regression -- it is what R^2 is measured against --
and beating it is the minimum a model has to do to have earned its keep.
Errors are compared per batch and paired, batch by batch, because the test
batches differ enormously in how predictable they are and an unpaired
comparison would drown the model's edge in that variation.

Where the repetitions come from
-------------------------------
A single comparison proves nothing, and `step5.choose` is deterministic: run
twice on the same table it gives the same answer twice.  So each repetition
shuffles the data rows before handing them over.  That is not cosmetic --
k-means on the opening eight, the nearest-to-centre tie-breaks and every
subsequent `argmin` all depend on row order, so each repetition is a
genuinely different month of tasting, while the random arm is redrawn from
scratch.  The pairing is by repetition: our month against a random month on
the same table.

The test
--------
A paired sign-flip permutation test on the differences, two-sided at the 5%
level: under the null that the two arms are interchangeable, the sign of
each paired difference is a coin flip, so the null distribution of the mean
difference is obtained by enumerating (or sampling) those flips.  It is
exact for the dozen repetitions `vs_random` can afford, assumes nothing
about the shape of the differences -- distance-to-heaven is bounded and
absolute errors are strongly right-skewed, so a t-test's normality
assumption is the one thing we know to be false -- and needs no scipy.
'same' is returned whenever p >= 0.05: the honest answer to "any better?"
when the evidence does not separate the two is that it has not been shown.

Cost
----
`vs_random` is dominated by step5's search: about a second and a half per
repetition (one k-means plus a dozen GP-fitted acquisition steps), so a
dozen repetitions are under half a minute, and the loop stops early if the
projected cost would push past TIME_BUDGET.  `vs_baseline` is one cached
step2 fit plus one `guess` per test batch, a few seconds for 320 batches.
Both together sit well inside the 90s a split is allowed.
"""

from __future__ import annotations

import random
import time

import numpy as np

import step1
import step2
import step3
import step5

# Two-sided significance level for both verdicts.
ALPHA = 0.05

BETTER = "better"
SAME = "same"
WORSE = "worse"

# Repetitions of the tasting month.  Eight is the floor because the exact
# sign-flip test on fewer than six pairs cannot reach 5% however one-sided
# the result is, and a benchmark that can only ever say 'same' is useless.
MIN_REPEATS = 8
MAX_REPEATS = 12

# Wall-clock ceiling for the whole of `vs_random`, leaving the rest of the
# 90s to `vs_baseline` and to whatever else the split is doing.
TIME_BUDGET = 55.0

# Sign flips are enumerated exactly up to this many pairs and sampled above
# it (2^16 patterns is a megabyte; 2^320 is not).
EXACT_LIMIT = 16
SAMPLES = 20000

SEED = 0
_TINY = 1e-12


# -------------------------------------------------------------- the test

def _sign_flip_p(diffs):
    """Two-sided p-value for 'the paired differences are symmetric about 0'.

    Exact enumeration of every sign pattern when that is affordable, and a
    random sample of patterns otherwise.  The observed pattern is counted
    among the permutations, as it must be -- it is one of them.
    """
    d = np.asarray(diffs, dtype=float)
    n = len(d)
    if n == 0:
        return 1.0

    observed = abs(float(d.mean()))
    if observed <= _TINY:
        return 1.0

    if n <= EXACT_LIMIT:
        patterns = np.arange(1 << n, dtype=np.int64)
        signs = 1 - 2 * ((patterns[:, None] >> np.arange(n)) & 1).astype(np.int8)
        means = (signs @ d) / n
        hits = int(np.count_nonzero(np.abs(means) >= observed - _TINY))
        return hits / float(len(means))

    rng = np.random.default_rng(SEED)
    hits = 0
    drawn = 0
    block = 2000
    while drawn < SAMPLES:
        take = min(block, SAMPLES - drawn)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(take, n))
        means = (signs @ d) / n
        hits += int(np.count_nonzero(np.abs(means) >= observed - _TINY))
        drawn += take
    return (hits + 1) / float(drawn + 1)


def _verdict(diffs, alpha=ALPHA):
    """(verdict, p, mean difference) for paired differences.

    A positive difference means we did better on that pair, so a significant
    positive mean is 'better' and a significant negative one is 'worse'.
    """
    d = np.asarray([v for v in diffs if np.isfinite(v)], dtype=float)
    if len(d) == 0:
        return SAME, 1.0, 0.0
    mean = float(d.mean())
    if np.all(np.abs(d) <= _TINY):
        # Identical outcomes on every pair: nothing to separate them.
        return SAME, 1.0, 0.0
    p = _sign_flip_p(d)
    if p >= alpha:
        return SAME, p, mean
    return (BETTER if mean > 0 else WORSE), p, mean


# ------------------------------------------------- scoring a chosen batch

def _goodness(header, picks, pool):
    """How good each picked batch is, on one scale shared by both arms.

    Goal values are normalized by step1's own rule -- to [0, 1] with 1.0
    always meaning 'best', a blank goal imputed at the column median -- and
    collapsed by step1's distance-to-heaven, negated so that larger is
    better.  The scale is taken from `pool`, every batch either arm tasted
    across every repetition, so the two arms are never measured against
    different yardsticks.
    """
    kinds = step1._column_kinds(header)
    rows = [list(row) for row in pool] + [list(row) for row in picks]
    matrix, goals = step1._goal_matrix(rows, kinds)
    if not goals or not matrix:
        return [0.0] * len(picks)

    offset = len(pool)
    return [
        -step1._distance_to_heaven(matrix[offset + j])
        for j in range(len(picks))
    ]


def _random_month(data, header, rng, budget, label):
    """One month spent tasting batches picked out of a hat.

    The tasting itself goes through step5's `_take`, so a `label` that works
    in place, or raises, is handled here exactly as it is there; the single
    answer comes out of step5's `_best`, the same rule `choose` uses.
    """
    available = np.ones(len(data), dtype=bool)
    tasted = []
    for index in rng.sample(range(len(data)), min(budget, len(data))):
        step5._take(data, index, label, tasted, available)
    rows = [row for _index, row in tasted]
    return step5._best(header, rows), rows


# ------------------------------------------------------------------ public

def vs_random(rows, label, budget=step5.BUDGET):
    """Are our picks for the panel better than tasting at random?

    Runs the month both ways several times -- step5's search against the
    same number of batches drawn out of a hat -- scores each month by the
    single batch it would hand the winemaker, and compares the two arms
    pair by pair with a two-sided paired sign-flip permutation test at the
    5% level.

    'better' means our search found a better wine than luck did, 'worse'
    that it found a worse one, and 'same' that this many months cannot tell
    the two apart.
    """
    header, data = step1._split(rows)
    if not data or label is None:
        return SAME

    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = step5.BUDGET
    budget = min(max(budget, 0), len(data))
    if budget == 0:
        return SAME

    _kinds, _readings, goals = step5._column_roles(header)
    if not goals:
        # Nothing to be better *at*: no goal column to compare two wines on.
        return SAME

    ours = []
    theirs = []
    pool = []
    started = time.time()

    for repeat in range(MAX_REPEATS):
        if repeat >= MIN_REPEATS:
            elapsed = time.time() - started
            if elapsed + elapsed / repeat > TIME_BUDGET:
                break

        rng = random.Random(SEED + repeat)

        # Row order is what makes each of our months different: it moves
        # k-means, the nearest-to-centre seeds and every later tie-break.
        order = list(range(len(data)))
        rng.shuffle(order)
        shuffled = [list(header)] + [data[i] for i in order]

        # taste_report runs step5's search once and hands back both the
        # month's tastings and the batch `choose` would return -- it is the
        # same `_best` over the same search, so this is choose()'s pick.
        report = step5.taste_report(shuffled, label, budget)
        mine = report["best"]
        pool.extend(report["tasted"])

        yours, tasted = _random_month(data, header, rng, budget, label)
        pool.extend(tasted)

        if mine is None or yours is None:
            continue
        ours.append(mine)
        theirs.append(yours)

    if len(ours) < 2:
        return SAME

    scores = _goodness(header, ours + theirs, pool)
    half = len(ours)
    diffs = [scores[i] - scores[half + i] for i in range(half)]

    return _verdict(diffs)[0]


def vs_baseline(train, test):
    """Is our score more accurate on unseen batches than predicting the mean?

    The baseline is the standard off-the-shelf answer: always say the mean
    Quality+ of the train table, whatever the lab sheet says.  Both are
    scored by absolute error on each scored test batch -- the errors are
    paired batch by batch -- and compared with a two-sided paired sign-flip
    permutation test at the 5% level.

    'better' means our estimates are closer to the panel's scores than the
    mean is, 'worse' that they are further off, and 'same' that this test
    set cannot tell the difference.
    """
    if not train or not test:
        return SAME

    model = step2._model_for(train)
    if model.target is None:
        return SAME

    truths = [item[1] for item in model.labelled]
    if not truths:
        return SAME
    baseline = float(np.mean(np.asarray(truths, dtype=float)))

    _header, data = step1._split(test)
    diffs = []
    for row in data:
        truth = (step1._number(row[model.target])
                 if model.target < len(row) else None)
        if truth is None:
            continue            # an unscored batch has no error to measure
        guessed = step2.guess(train, row)
        diffs.append(abs(baseline - truth) - abs(float(guessed) - truth))

    if len(diffs) < 2:
        return SAME

    return _verdict(diffs)[0]


# ------------------------------------------------------------------ extras

def vs_random_report(rows, label, budget=step5.BUDGET):
    """`vs_random` with the evidence shown, for reporting a comparison.

    {'verdict', 'p', 'repeats', 'wins', 'losses', 'ties', 'mean_gain',
     'ours', 'random'} -- the per-month goodness of each arm's chosen batch
    (larger is better, 0.0 being a wine that is best on every goal at once),
    how many months we won, and the p-value behind the verdict.
    """
    header, data = step1._split(rows)
    blank = {
        "verdict": SAME,
        "p": 1.0,
        "repeats": 0,
        "wins": 0,
        "losses": 0,
        "ties": 0,
        "mean_gain": 0.0,
        "ours": [],
        "random": [],
    }
    if not data or label is None:
        return blank

    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = step5.BUDGET
    budget = min(max(budget, 0), len(data))
    _kinds, _readings, goals = step5._column_roles(header)
    if budget == 0 or not goals:
        return blank

    ours = []
    theirs = []
    pool = []
    started = time.time()

    for repeat in range(MAX_REPEATS):
        if repeat >= MIN_REPEATS:
            elapsed = time.time() - started
            if elapsed + elapsed / repeat > TIME_BUDGET:
                break

        rng = random.Random(SEED + repeat)
        order = list(range(len(data)))
        rng.shuffle(order)
        shuffled = [list(header)] + [data[i] for i in order]

        report = step5.taste_report(shuffled, label, budget)
        pool.extend(report["tasted"])
        yours, tasted = _random_month(data, header, rng, budget, label)
        pool.extend(tasted)

        if report["best"] is None or yours is None:
            continue
        ours.append(report["best"])
        theirs.append(yours)

    if len(ours) < 2:
        return blank

    scores = _goodness(header, ours + theirs, pool)
    half = len(ours)
    mine = scores[:half]
    yours = scores[half:]
    diffs = [mine[i] - yours[i] for i in range(half)]

    verdict, p, mean = _verdict(diffs)
    return {
        "verdict": verdict,
        "p": float(p),
        "repeats": half,
        "wins": int(sum(1 for v in diffs if v > _TINY)),
        "losses": int(sum(1 for v in diffs if v < -_TINY)),
        "ties": int(sum(1 for v in diffs if abs(v) <= _TINY)),
        "mean_gain": float(mean),
        "ours": [float(v) for v in mine],
        "random": [float(v) for v in yours],
    }


def vs_baseline_report(train, test):
    """`vs_baseline` with the numbers shown, for reporting a comparison.

    {'verdict', 'p', 'batches', 'baseline', 'mae', 'mae_baseline',
     'accuracy', 'accuracy_baseline', 'wins', 'losses', 'ties'} -- the mean
    absolute error of each side, and the share of batches whose estimate
    rounds to the panel's actual score (step3's measure) for each side, so
    the verdict can be read next to the accuracy the winemaker was quoted.
    """
    blank = {
        "verdict": SAME,
        "p": 1.0,
        "batches": 0,
        "baseline": 0.0,
        "mae": 0.0,
        "mae_baseline": 0.0,
        "accuracy": 0.0,
        "accuracy_baseline": 0.0,
        "wins": 0,
        "losses": 0,
        "ties": 0,
    }
    if not train or not test:
        return blank

    model = step2._model_for(train)
    if model.target is None:
        return blank

    truths = [item[1] for item in model.labelled]
    if not truths:
        return blank
    baseline = float(np.mean(np.asarray(truths, dtype=float)))
    rounded_baseline = step3._round(baseline)

    _header, data = step1._split(test)
    diffs = []
    ours = []
    base = []
    hits = 0
    base_hits = 0

    for row in data:
        truth = (step1._number(row[model.target])
                 if model.target < len(row) else None)
        if truth is None:
            continue
        guessed = float(step2.guess(train, row))
        ours.append(abs(guessed - truth))
        base.append(abs(baseline - truth))
        diffs.append(base[-1] - ours[-1])
        if step3._round(guessed) == step3._round(truth):
            hits += 1
        if rounded_baseline == step3._round(truth):
            base_hits += 1

    if len(diffs) < 2:
        return blank

    verdict, p, _mean = _verdict(diffs)
    count = float(len(diffs))
    return {
        "verdict": verdict,
        "p": float(p),
        "batches": len(diffs),
        "baseline": baseline,
        "mae": float(np.mean(ours)),
        "mae_baseline": float(np.mean(base)),
        "accuracy": hits / count,
        "accuracy_baseline": base_hits / count,
        "wins": int(sum(1 for v in diffs if v > _TINY)),
        "losses": int(sum(1 for v in diffs if v < -_TINY)),
        "ties": int(sum(1 for v in diffs if abs(v) <= _TINY)),
    }


def report(train, test, rows=None, label=None, budget=step5.BUDGET):
    """Both comparisons in plain sentences, for the end of a season review."""
    lines = []

    scoring = vs_baseline_report(train, test)
    if not scoring["batches"]:
        lines.append("There are no scored batches to test our scoring on.")
    else:
        verdicts = {
            BETTER: "closer to the panel than",
            SAME: "no closer to the panel than",
            WORSE: "further from the panel than",
        }
        lines.append(
            "Our score is {0} always predicting the average of {1:.1f}: "
            "{2:.2f} points off per batch against {3:.2f}, and {4:.0f}% of "
            "estimates land on the right grade against {5:.0f}% (p = {6:.3f} "
            "on {7} batches).".format(
                verdicts[scoring["verdict"]], scoring["baseline"],
                scoring["mae"], scoring["mae_baseline"],
                100.0 * scoring["accuracy"], 100.0 * scoring["accuracy_baseline"],
                scoring["p"], scoring["batches"],
            )
        )

    if rows and label is not None:
        picks = vs_random_report(rows, label, budget)
        if not picks["repeats"]:
            lines.append("There was no table to run a tasting month on.")
        else:
            verdicts = {
                BETTER: "found better wine than tasting at random",
                SAME: "did no better than tasting at random",
                WORSE: "did worse than tasting at random",
            }
            lines.append(
                "Our picks for the panel {0}: we won {1} of {2} months "
                "(p = {3:.3f}).".format(
                    verdicts[picks["verdict"]], picks["wins"],
                    picks["repeats"], picks["p"],
                )
            )

    return " ".join(lines)
