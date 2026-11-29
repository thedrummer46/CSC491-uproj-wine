"""Step 10 of the winemaker's assistant.

Two questions about the assistant itself, the ones a sceptical winemaker
asks last:

* ``vs_random(rows, label, budget=20)`` -> is the batch :mod:`step5`
  picks really better than the best of twenty glasses poured at random?
* ``vs_baseline(train, test)``          -> is the score :mod:`step2`
  guesses really closer to the panel than simply saying "the usual"?

Both answers are verdicts -- ``'better'``, ``'same'`` or ``'worse'`` --
and neither is read off a single lucky comparison. Each is a *paired*
trial repeated several times and settled with a significance test, so a
``'better'`` here means the assistant beat the sceptic's method more
often than chance would explain, and ``'same'`` honestly means the trial
could not tell the two apart.

How the tasting trial is run
----------------------------

One run is: take a random part of the cellar log, let
``step5.choose`` spend its budget on it, and in the same breath pour
``budget`` glasses chosen at random from that same part of the log. The
random arm is given the same advantage the assistant has -- it keeps the
*best* of what it tasted -- so the comparison is "twenty guided pours
versus twenty blind pours", not "one guided pour versus one blind one".

Runs differ because the slice of the log differs, which is what gives
the test something to be significant about: the search in :mod:`step5`
is deterministic, so re-running it on the same rows would simply hand
back the same batch every time. Each run therefore spends ``budget``
tastings on each arm, and the number of runs is trimmed if the clock
demands it.

Both arms are scored the way :mod:`step5` scores a batch for
``choose``: the goal columns flipped so bigger is always better
(``Quality+`` up, ``Alcohol-`` down), weighed equally, and each divided
by its spread over everything tasted in the whole trial -- one common
ruler for both arms, so the pairing is fair.

How the scoring trial is run
----------------------------

Here the pairing is per batch rather than per run: every test batch
gives one error from the assistant's guess and one from the baseline
(the mean ``Quality+`` of the train rows, the textbook "predict the
average" model). The test is run on those paired absolute errors, so
easy batches and hard batches cancel out and what is left is the
difference the model itself makes.

The verdict rests on a two-sided paired test at the 5% level: a Wilcoxon
signed-rank test where :mod:`scipy` is available, and an exact
sign-flip permutation test otherwise. The direction comes from the
median of the paired differences.

Column naming convention, the table helpers, the choice of the panel's
score column and the definition of the lab sheet all come from
:mod:`step1` / :mod:`step2`; the search and its budget come from
:mod:`step5`. Nothing is fitted from scratch: the arms being judged are
the assistant's own ``step2`` regressor and its own ``step5`` search,
so this step reports on the assistant the winemaker actually uses.
"""

from __future__ import annotations

import math
import time

import numpy as np

import step1
import step2
import step5

# One month of the panel's time, as in step 5.
BUDGET = step5.BUDGET

# Two-sided significance level for every verdict here.
ALPHA = 0.05

# Paired runs of the tasting trial. Six is the fewest that *can* reach
# the 5% level in a two-sided paired test (2 / 2**6 = 0.031), so fewer
# runs than that can only ever answer 'same'.
REPEATS = 8
MIN_REPEATS = 6

# Share of the cellar log one run sees; the variation between runs is
# what the test is run on.
SUB_FRACTION = 0.75

# Clock guards. The whole step has to leave room for the rest of the
# split, so runs stop early rather than overrun.
SOFT_SECONDS = 50.0
HARD_SECONDS = 70.0

# Pairs up to this many are permuted exactly; beyond that, sampled.
PERM_EXACT_MAX = 14
PERM_DRAWS = 20000

RANDOM_STATE = step2.RANDOM_STATE

TINY = 1e-12


# ------------------------------------------------------------ statistics

def _sign_flip_p(diff):
    """Two-sided paired permutation test on the mean difference.

    Under "the two methods are the same" the sign of each paired
    difference is a coin toss, so every assignment of signs is equally
    likely. The p-value is the share of those assignments whose mean is
    at least as far from zero as the one observed -- exact for a handful
    of pairs, sampled for many.
    """
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    n = diff.size
    if n == 0:
        return 1.0

    observed = abs(float(np.mean(diff)))
    if observed <= TINY:
        return 1.0

    if n <= PERM_EXACT_MAX:
        masks = np.arange(1 << n, dtype=np.int64)
        signs = ((masks[:, None] >> np.arange(n)[None, :]) & 1).astype(float)
        signs = 2.0 * signs - 1.0
        means = np.abs(signs @ diff) / n
        return float(np.count_nonzero(means >= observed - 1e-12)) / means.size

    rng = np.random.RandomState(RANDOM_STATE)
    signs = rng.randint(0, 2, size=(PERM_DRAWS, n)).astype(float) * 2.0 - 1.0
    means = np.abs(signs @ diff) / n
    hits = int(np.count_nonzero(means >= observed - 1e-12))
    return float(hits + 1) / float(PERM_DRAWS + 1)


def _paired_p(diff):
    """Two-sided p-value for "these paired differences centre on zero"."""
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return 1.0

    try:
        from scipy.stats import wilcoxon

        nonzero = diff[np.abs(diff) > TINY]
        if nonzero.size:
            p = float(wilcoxon(nonzero, alternative="two-sided").pvalue)
            if math.isfinite(p):
                return p
    except Exception:
        pass

    return _sign_flip_p(diff)


def _verdict(diff):
    """``'better'`` / ``'same'`` / ``'worse'`` from paired differences.

    ``diff`` is "ours minus theirs", positive meaning the assistant did
    the better job on that pair. A difference that the test cannot
    separate from zero is reported ``'same'`` -- the honest answer when
    the trial simply does not show a gap.
    """
    diff = np.asarray(diff, dtype=float)
    diff = diff[np.isfinite(diff)]
    if diff.size == 0:
        return "same"

    p = _paired_p(diff)
    if not math.isfinite(p) or p > ALPHA:
        return "same"

    centre = float(np.median(diff))
    if abs(centre) <= TINY:
        centre = float(np.mean(diff))
    if centre > TINY:
        return "better"
    if centre < -TINY:
        return "worse"
    return "same"


# ----------------------------------------------------------------- goals

def _goal_layout(header):
    """Goal columns oriented so that bigger is always better."""
    maximize, minimize, _ = step1._classify(header)
    return [(i, 1.0) for i in maximize] + [(i, -1.0) for i in minimize]


def _goal_vector(row, goals):
    """Oriented goal vector of a tasted batch, or None if a cell is blank."""
    if row is None:
        return None
    out = []
    for idx, sense in goals:
        value = step1._number(row[idx]) if idx < len(row) else None
        if value is None:
            return None
        out.append(sense * value)
    return np.asarray(out, dtype=float)


def _taste(rows, label):
    """Spend one tasting on each row and collect what came back.

    Copies are handed to ``label``, so a ``label`` that fills the row in
    place cannot write goal values back into the caller's log and leak
    them into a later run.
    """
    out = []
    for row in rows:
        fresh = list(row)
        try:
            answer = label(fresh)
        except Exception:
            answer = None
        out.append(list(answer) if answer is not None else fresh)
    return out


# ------------------------------------------------------------------- API

def vs_random(rows, label, budget=BUDGET):
    """Are ``step5.choose``'s picks better than tasting at random?

    Several paired runs are made. In each, a random three-quarters of
    the cellar log is put in front of ``step5.choose`` with the given
    budget, and the same number of glasses is poured at random from the
    same slice; the random arm keeps the best batch it tasted, so both
    arms end a run with one batch bought for the same number of
    tastings. The two batches are scored on one common ruler (goals
    flipped so bigger is better, weighed equally, divided by the spread
    seen across the whole trial) and the run's difference is recorded.

    The verdict is a two-sided paired test at the 5% level on those
    per-run differences: ``'better'`` if the guided pours win more often
    than chance explains, ``'worse'`` if they lose, ``'same'`` if the
    trial cannot tell. Note that a trial spends ``budget`` tastings per
    arm per run, by design -- a single comparison could not be tested.
    """
    started = time.time()

    header, data = step1._split_rows(rows)
    if not header or not data or label is None:
        return "same"

    goals = _goal_layout(header)
    if not goals:
        return "same"

    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = BUDGET
    if budget <= 0:
        return "same"
    budget = min(budget, len(data))

    n = len(data)
    size = min(n, max(2 * budget, int(round(n * SUB_FRACTION))))
    size = max(size, min(n, budget))
    rng = np.random.RandomState(RANDOM_STATE)

    mine, theirs = [], []
    for run in range(REPEATS):
        elapsed = time.time() - started
        if elapsed > HARD_SECONDS:
            break
        if run >= MIN_REPEATS and run:
            if elapsed + elapsed / run > SOFT_SECONDS:
                break

        if size < n:
            picked = rng.choice(n, size, replace=False)
        else:
            picked = np.arange(n)

        # Our arm: the assistant spends its budget on this slice.
        slice_rows = [list(data[i]) for i in picked]
        try:
            ours = step5.choose([list(header)] + slice_rows, label, budget)
        except Exception:
            ours = None

        # The sceptic's arm: the same number of glasses, poured blind.
        blind = rng.choice(len(picked), min(budget, len(picked)), replace=False)
        tasted = _taste([data[picked[j]] for j in blind], label)

        mine.append(_goal_vector(ours, goals))
        theirs.append([_goal_vector(row, goals) for row in tasted])

    pool = [v for v in mine if v is not None]
    pool += [v for batch in theirs for v in batch if v is not None]
    if not pool:
        return "same"

    seen = np.vstack(pool)
    spread = seen.max(axis=0) - seen.min(axis=0)
    scale = np.where(spread > TINY, spread, 1.0)

    diff = []
    for pick, batch in zip(mine, theirs):
        usable = [v for v in batch if v is not None]
        if pick is None or not usable:
            continue  # a run nobody could score tells us nothing
        best = max(float((v / scale).sum()) for v in usable)
        diff.append(float((pick / scale).sum()) - best)

    return _verdict(diff)


def vs_baseline(train, test):
    """Is ``step2.guess`` more accurate on ``test`` than the train mean?

    The baseline is the textbook one: whatever the batch, predict the
    mean ``Quality+`` of the train rows. Every test batch then yields a
    pair of absolute errors -- the assistant's and the baseline's -- and
    the verdict is a two-sided paired test at the 5% level on those
    pairs, so easy and hard batches cancel and what is tested is the
    model's own contribution.

    The guesses are the step 2 model's, fitted on ``train`` only and
    read in batch (the same numbers ``guess`` returns one row at a
    time). Test batches with no readable ``Quality+`` cannot be scored
    and are left out, as in :func:`step3.accuracy`.
    """
    if not train or not test:
        return "same"

    model = step2._model_for(train)
    if model.target is None or model.y.size == 0:
        return "same"

    header, data = step1._split_rows(test)
    if not data:
        return "same"

    target = step2._target_index(header) if header else None
    if target is None:
        target = model.target
    if target is None:
        return "same"

    rows, truth = [], []
    for row in data:
        value = step1._number(row[target]) if target < len(row) else None
        if value is not None:
            rows.append(row)
            truth.append(value)
    if not rows:
        return "same"
    truth = np.asarray(truth, dtype=float)

    if model.features:
        guesses = model.predict_matrix(step2._matrix(rows, model.features))
        guesses = np.asarray(guesses, dtype=float).ravel()
    else:
        guesses = np.full(len(rows), model.fallback, dtype=float)
    guesses = np.where(np.isfinite(guesses), guesses, model.fallback)

    typical = float(np.mean(model.y))
    if not math.isfinite(typical):
        typical = float(model.fallback)

    ours = np.abs(guesses - truth)
    baseline = np.abs(typical - truth)

    # Positive means the assistant was the closer of the two.
    return _verdict(baseline - ours)
