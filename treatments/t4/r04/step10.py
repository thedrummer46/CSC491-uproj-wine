"""step10.py -- the honest comparison: is any of this better than nothing?

Two last questions from the cellar, and they are the sceptical ones:

  vs_random(rows, label, budget=20) -> 'better', 'same' or 'worse':
                       are step5.choose()'s picks better than simply
                       tasting `budget` barrels at random?
  vs_baseline(train, test) -> 'better', 'same' or 'worse': is
                       step2.guess() more accurate on unseen batches
                       than always quoting the cellar's average score?

Rows arrive exactly as in steps 1-9: rows[0] is the header of column
names, rows[1:] are numeric batches, a name ending in '+' is a goal to
maximize and one ending in '-' a goal to minimize, and the panel's
verdict is 'Quality+' (found by step2's own rule).  In vs_random the
goal cells read '?' until tasted and label(row) performs one tasting,
precisely as in step5.

Both answers are the same shape of claim -- "this is better than the
obvious thing you would do instead" -- so both are decided the same
way, by a paired test rather than by a single lucky comparison.

Why paired, and why a permutation test.  The two things being compared
always see the *same* cellar: in vs_random a trial's active picks and
its random tastings come from one table, and in vs_baseline the model
and the house average are scored on the very same test batches.  So the
comparison is per trial (or per batch) and the noise that matters is the
noise in the *difference*, not in either arm's absolute level.  The test
is therefore a sign-flip permutation test on the paired differences: if
the two methods were really equivalent, the sign of each difference
would be a coin toss, so flipping the signs at random says exactly how
often chance alone produces a mean this one-sided.  That needs no
assumption of normal errors -- which matters, since a difference in
rank-based goal scores is bounded and a difference in absolute errors is
skewed -- and with few trials it is enumerated exactly rather than
sampled.  A two-sided p above ALPHA is the honest 'same'; below it, the
sign of the mean difference names the winner.

How the picks are judged (vs_random).  Both arms spend the same budget:
choose() spends it on `budget` guided tastings and reports one batch,
the random arm tastes `budget` barrels drawn uniformly and keeps its
best.  "Best" is step1's own combined goal score -- high '+' goals, low
'-' goals, each goal ranked so a score out of 10 and an alcohol
percentage can be compared -- computed over the two arms' rows pooled
together, so within a trial the two numbers sit on one ranking and are
directly subtractable.  Each trial reshuffles the barrel order before
handing the table to choose(), which is what makes the trials differ:
the seeding and the tie-breaking follow the order of the cellar.

How the scoring is judged (vs_baseline).  The yardstick is absolute
error per batch, the same mean-absolute-error criterion step2's bake-off
used to pick its model, and the comparison is against the only baseline
that needs no features at all: always predicting the mean 'Quality+' of
train.  The predictions are step2.guess's own, taken in one batched
predict through step3's aligner so that a test table whose columns are
ordered differently still lines up.  Batches whose verdict is missing
cannot be marked and are left out.

Budget.  vs_baseline is one fit (already cached by step2 if any earlier
step touched this train set) plus one batched predict and a few
vectorized sign flips -- well under a second.  vs_random is the real
cost: each trial is one full step5.choose() run (a clustering of the
cellar plus a small forest refitted after every tasting, a couple of
seconds) plus `budget` more tastings.  Trials are run until N_TRIALS or
until the measured pace says another one would risk the deadline,
whichever comes first, never fewer than MIN_TRIALS; so the whole split
lands inside the 90 second budget on an ordinary laptop.
"""

from __future__ import annotations

import time
from typing import Any, Callable, List, Optional, Sequence

import numpy as np

import step1
import step2
import step3
import step5

# How many paired trials vs_random would like, and the fewest it will
# settle for when the clock gets tight.  More trials buy a sharper test;
# below MIN_TRIALS a sign-flip test cannot reach ALPHA at all, so there
# is no point running fewer.
N_TRIALS = 7
MIN_TRIALS = 5

# Wall-clock guard rails for vs_random, in seconds.  The deadline is 90
# for everything in a split, so stop well short of it and leave room for
# the trial already in flight.
TIME_CAP = 48.0

# The bar for calling a difference real.  Two-sided, so 'better' and
# 'worse' are held to the same standard.
ALPHA = 0.05

# Paired differences up to this many are tested by enumerating every
# sign pattern (2**n of them); beyond it, sampled.
EXACT_LIMIT = 14
N_FLIPS = 10000
FLIP_BLOCK = 2048

TINY = 1e-12


# --------------------------------------------------------------------------
# the one test behind both answers
# --------------------------------------------------------------------------

def _paired_p(diffs: np.ndarray) -> float:
    """Two-sided p for 'the mean paired difference is zero'.

    Under the null the two methods are interchangeable, so each
    difference is equally likely to have come out with the opposite
    sign.  Flipping the signs -- exhaustively while there are few
    differences, by sampling when there are many -- gives the
    distribution of the mean difference that chance alone produces, and
    p is how often it is at least as far from zero as what was observed.
    """
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    n = d.size
    if n == 0 or not np.any(np.abs(d) > TINY):
        return 1.0  # nothing separates the two methods at all

    observed = abs(float(np.mean(d)))

    if n <= EXACT_LIMIT:
        patterns = np.arange(1 << n, dtype=np.int64)[:, None]
        signs = 1.0 - 2.0 * ((patterns >> np.arange(n)) & 1)
        stats = np.abs(signs @ d) / n
        return float(np.count_nonzero(stats >= observed - TINY) / stats.size)

    rng = np.random.default_rng(0)
    extreme = 0
    done = 0
    while done < N_FLIPS:
        take = min(FLIP_BLOCK, N_FLIPS - done)
        signs = rng.integers(0, 2, size=(take, n)).astype(float) * 2.0 - 1.0
        stats = np.abs(signs @ d) / n
        extreme += int(np.count_nonzero(stats >= observed - TINY))
        done += take
    # The observed arrangement is itself one of the possibilities, hence
    # the +1: a p value of exactly zero would be a claim nobody can make.
    return float((extreme + 1) / (N_FLIPS + 1))


def _verdict(diffs: Sequence[float]) -> str:
    """'better', 'same' or 'worse' from paired differences, ours minus theirs.

    A positive difference means our method won that pair, so a mean
    above zero that survives the test is 'better' and one below it is
    'worse'.  Anything the test cannot separate is 'same', which is the
    honest answer rather than a coin toss dressed up as a result.
    """
    d = np.asarray(list(diffs), dtype=float)
    d = d[np.isfinite(d)]
    if d.size == 0:
        return "same"

    mean = float(np.mean(d))
    if abs(mean) <= TINY:
        return "same"
    if _paired_p(d) > ALPHA:
        return "same"
    return "better" if mean > 0 else "worse"


# --------------------------------------------------------------------------
# one trial of guided tasting against random tasting
# --------------------------------------------------------------------------

def _best_score(header: Sequence[str],
                picked: Sequence[Any],
                random_rows: Sequence[Sequence[Any]]) -> float:
    """How far the guided pick beat the best of the random tastings.

    Both arms are scored in one go by step1's combined goal score, so
    the two numbers come off a single ranking of the pooled batches and
    their difference means something.  step1's score is also what
    remember() and step5.choose() call exceptional, so 'better' here is
    better by the yardstick the rest of the assistant uses.
    """
    pooled = [picked] + list(random_rows)
    scores = step1._exceptional_scores(header, pooled)
    if scores.size < 2:
        return 0.0
    return float(scores[0]) - float(np.max(scores[1:]))


def _trial(rows: Sequence[Sequence[Any]],
           label: Callable[[Sequence[Any]], Sequence[Any]],
           budget: int,
           seed: int) -> Optional[float]:
    """Run both arms once on the same cellar and return their difference.

    The barrels are reshuffled before choose() sees them, which is what
    makes one trial differ from the next: the clustering's seeding and
    every tie-break follow the order of the table.  The random arm draws
    `budget` distinct barrels from the same table, so neither arm gets
    more tastings than the other.  The original row objects are passed
    through untouched (never copies), since label() is the harness's and
    may well identify a barrel by the object it was handed.
    """
    header, data_rows = step1._header_and_data(rows)
    n = len(data_rows)
    if n == 0:
        return None

    spend = min(int(budget), n)
    if spend <= 0:
        return None

    rng = np.random.default_rng(seed)
    order = rng.permutation(n)
    shuffled = [header] + [data_rows[int(i)] for i in order]

    picked = step5.choose(shuffled, label, budget=spend)
    if picked is None:
        return None

    tasted: List[Sequence[Any]] = []
    for index in rng.choice(n, size=spend, replace=False):
        labelled = label(data_rows[int(index)])
        tasted.append(labelled if labelled is not None else data_rows[int(index)])
    if not tasted:
        return None

    return _best_score(header, picked, tasted)


# --------------------------------------------------------------------------
# the two answers
# --------------------------------------------------------------------------

def vs_random(rows: Sequence[Sequence[Any]],
              label: Callable[[Sequence[Any]], Sequence[Any]],
              budget: int = step5.BUDGET) -> str:
    """Are the guided picks better than tasting `budget` barrels at random?

    Several paired trials are run -- in each, choose() spends the budget
    on guided tastings and reports one batch, and the same budget is
    spent on barrels drawn at random with the best of them kept -- and
    the trial-by-trial differences in step1's combined goal score go
    through a sign-flip permutation test.  So the answer is 'better'
    only when the guided picks won consistently across trials, not
    because one trial happened to turn up a good barrel.

    'same' is returned when the trials cannot separate the two, which
    includes the cases where there is nothing to separate: an empty
    table, no budget, no tasting function, or a table with no goal
    columns to call one batch better than another.
    """
    if rows is None or label is None:
        return "same"
    try:
        spend = int(budget)
    except (TypeError, ValueError):
        spend = step5.BUDGET
    if spend <= 0:
        return "same"

    _header, data_rows = step1._header_and_data(rows)
    if not data_rows:
        return "same"

    started = time.time()
    diffs: List[float] = []
    for trial in range(N_TRIALS):
        if trial >= MIN_TRIALS:
            elapsed = time.time() - started
            pace = elapsed / max(trial, 1)
            # Only start another trial if the pace says it will finish
            # inside the cap; a timed-out split is worth nothing.
            if elapsed + pace > TIME_CAP:
                break
        difference = _trial(rows, label, spend, seed=trial)
        if difference is not None:
            diffs.append(difference)

    return _verdict(diffs)


def vs_baseline(train: Sequence[Sequence[Any]],
                test: Sequence[Sequence[Any]]) -> str:
    """Is guess() more accurate on TEST than always quoting train's mean?

    Each unseen batch is scored twice -- once by step2.guess's model,
    once by the mean 'Quality+' of the train batches, which is the best
    anyone can do without looking at a lab sheet at all -- and the two
    absolute errors are paired per batch.  Mean absolute error is the
    yardstick step2's own bake-off used, so this is a report card on the
    model that was actually chosen.  The paired differences then go
    through the same sign-flip permutation test as vs_random, so
    'better' means the model beat the house average reliably across
    batches rather than on average by a hair.

    Batches whose verdict is missing cannot be marked and are left out;
    with nothing markable, no train history, or a model that step2
    already fell back from, the answer is 'same'.
    """
    if train is None or test is None:
        return "same"

    fit = step2._fit(train)
    header, data_rows = step1._header_and_data(test)
    if not data_rows or not fit.features:
        return "same"

    y = fit.y
    labelled = np.isfinite(y) if y.size else np.zeros(0, dtype=bool)
    if not labelled.any():
        return "same"
    house = float(np.mean(y[labelled]))

    feature_sources, target_source = step3._align(fit, header)
    truth = step1._column(data_rows, target_source)
    markable = np.isfinite(truth)
    if not markable.any():
        return "same"

    X = step3._matrix(fit, data_rows, feature_sources)
    predicted = np.asarray(fit.predict(X), dtype=float)

    truth = truth[markable]
    predicted = predicted[markable]

    model_error = np.abs(predicted - truth)
    house_error = np.abs(house - truth)

    # Ours minus theirs, so a positive difference is a batch we called
    # more accurately than the house average did.
    return _verdict(house_error - model_error)
