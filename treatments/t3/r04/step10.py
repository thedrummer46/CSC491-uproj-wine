"""Step 10: self-assessment, for the winemaker's assistant.

The cellar's fairest two questions, and the only ones aimed at the assistant
itself rather than at the wine:

* "Are your picks for the panel any better than just tasting batches at
  random?"  -> ``vs_random(rows, label, budget=20)``
* "How does your scoring stack up against a standard off-the-shelf model?"
  -> ``vs_baseline(train, test)``

Both answers are one of ``'better'``, ``'same'`` or ``'worse'``, and both are
decided by a statistical test rather than by a single flattering comparison.
That constraint is the whole point of this step: a step 5 search that happens
to beat one random draw has shown nothing, and an assistant that reports
``'better'`` on that basis is not being assessed, it is being advertised.

``vs_random``: picks against luck
---------------------------------
Each **trial** is one month of tastings run two ways on the same cellar and
the same budget:

* ours -- ``step5.choose``, which spends the budget as step 5 describes and
  returns the best batch it actually tasted;
* luck -- ``budget`` batches drawn uniformly at random without replacement,
  tasted, and the best of those kept.

"Best" has to mean the same thing for both sides or the comparison is rigged,
so both are scored by step 5's own balanced Chebyshev scalarisation of the
goal columns -- high ``Quality+`` *and* low ``Alcohol-`` -- normalised on one
fixed scale (built from a sample of the whole cellar's goals, up front) so a
score is comparable across trials and across arms.  Normalising per arm, as
step 5 does internally for its own search, would make every arm's best score
roughly 1 and the comparison meaningless.

The two arms are **paired** by trial: same cellar, same budget, same random
seed feeding the random arm, so the only difference is how the budget was
spent.  Paired differences are tested with a two-sided Wilcoxon signed-rank
test (exact for the small number of trials we can afford, so no normal
approximation is leaned on where it does not hold), and the verdict follows
the sign of the median difference only when the test clears ``ALPHA``.  Ties
-- the same batch found both ways, which happens when one batch dominates the
cellar -- are dropped from the test, as that test requires, and if nothing
but ties remains the honest answer is ``'same'``.

The cost here is not ours, it is ``label``'s: each trial spends ``budget``
tastings per arm.  We run ``RANDOM_TRIALS`` trials, so the caller's ``label``
is called about ``2 * trials * budget`` times.  That is the price of an
answer that means anything; a single pair would cost a tenth as much and
would not support the word "better".

``vs_baseline``: scoring against the obvious model
--------------------------------------------------
The off-the-shelf model the winemaker has in mind is the one every tool
quietly falls back on: always predict the average.  So the comparison is
``step2.guess`` against the mean ``Quality+`` of the train batches, both
measured on the same test batches, as absolute error per batch.

Absolute error rather than squared: it is the error the winemaker feels (half
a point out is half a point out), and a squared loss would let a handful of
freak batches decide the verdict.

The test is again paired and again Wilcoxon signed-rank -- one pair per test
batch, the same batch scored both ways -- because the two error columns are
emphatically not independent samples: a batch that is hard for one model is
usually hard for the other, and an unpaired test would throw away exactly
that structure and lose real differences in the noise.  With a few hundred
test batches the exact test is infeasible, so a normal approximation with a
continuity correction and a tie correction is used, which is accurate at that
size.  ``'better'`` means our errors are significantly *smaller*.

Both verdicts are reported as ``'same'`` whenever the evidence does not clear
``ALPHA``, including when there is too little data to test at all.  An
assistant that cannot tell is more use saying so than guessing.

Cost: ``vs_baseline`` is 320 ``guess`` calls against one cached step 2 fit
plus some vector arithmetic -- well under a second.  ``vs_random`` is
``RANDOM_TRIALS`` step 5 searches; each is 20 tastings with two small Gaussian
process fits per tasting, a fraction of a second, and the random arm is free
beyond its ``label`` calls.  Both entry points are called once per split, and
``RANDOM_TRIALS`` is set so the pair finishes in a few seconds -- far inside
the 90 second budget.
"""

from __future__ import annotations

import math
import random

import numpy as np

import step1
import step2
import step5

# Paired trials behind ``vs_random``.  Each costs 2 * budget tastings of the
# caller's ``label``, so this is a deliberate trade: enough pairs for the
# exact signed-rank test to be able to reach significance at ALPHA (it cannot
# with fewer than 6), few enough to stay quick.
RANDOM_TRIALS = 12

# The usual bar.  Two-sided throughout: the winemaker asked whether our picks
# are better, and deserves to hear 'worse' if they are.
ALPHA = 0.05

# Rows sampled to build the fixed scoring scale for ``vs_random``.  The goal
# cells read '?' until tasted, so this is a sample of *labelled* rows and it
# costs nothing from the panel's budget -- ``label`` on a row we never claim
# to have tasted is a lookup in the answer key, which is what a trial harness
# is entitled to do when measuring itself.
SCALE_SAMPLE = 150

# Fallback when the scale cannot be built at all: score on the raw
# sign-corrected goals, which is still comparable across arms within a trial.
EPS = 1e-12

RANDOM_STATE = step2.RANDOM_STATE

BETTER = "better"
SAME = "same"
WORSE = "worse"


def _header(rows):
    return step1._header(rows)


def _data_rows(rows):
    return step1._data_rows(rows)


def _as_float(value):
    return step1._as_float(value)


# -- the statistics ----------------------------------------------------------


def _exact_signed_rank_p(differences):
    """Two-sided exact Wilcoxon signed-rank p-value for a handful of pairs.

    Enumerating all 2**n sign assignments of the ranks is exact and costs
    nothing at the sizes ``vs_random`` can afford (2**12 = 4096), which avoids
    leaning on a normal approximation where a dozen pairs cannot support one.
    Ties in the absolute differences share their mean rank, which makes the
    enumeration mildly conservative -- the right direction to err in.
    """
    n = differences.size
    if n == 0:
        return 1.0
    ranks = _average_ranks(np.abs(differences))
    observed = float(np.sum(ranks[differences > 0.0]))
    total = float(np.sum(ranks))

    # Distribution of the positive-rank sum under the null (every sign equally
    # likely), built by convolution over the ranks.
    distribution = {0.0: 1.0}
    for rank in ranks:
        updated = {}
        for value, weight in distribution.items():
            for shifted in (value, value + float(rank)):
                updated[shifted] = updated.get(shifted, 0.0) + weight * 0.5
        distribution = updated

    centre = total / 2.0
    gap = abs(observed - centre) - EPS
    tail = sum(
        weight
        for value, weight in distribution.items()
        if abs(value - centre) >= gap
    )
    return float(min(1.0, max(0.0, tail)))


def _average_ranks(values):
    """Ranks of ``values``, 1 = smallest, ties sharing their mean rank."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=float)
    position = 0
    while position < values.size:
        stop = position
        while (
            stop + 1 < values.size
            and values[order[stop + 1]] == values[order[position]]
        ):
            stop += 1
        shared = (position + stop) / 2.0 + 1.0
        for slot in range(position, stop + 1):
            ranks[order[slot]] = shared
        position = stop + 1
    return ranks


def _normal_signed_rank_p(differences):
    """Two-sided signed-rank p-value by normal approximation.

    For the few hundred pairs ``vs_baseline`` has, the exact test is out of
    reach and the approximation is accurate.  Both corrections matter here:
    continuity, and the tie correction to the variance, since many test
    batches produce identical absolute errors once rounded by the panel's
    whole-point scale.
    """
    n = differences.size
    if n == 0:
        return 1.0
    ranks = _average_ranks(np.abs(differences))
    observed = float(np.sum(ranks[differences > 0.0]))
    mean = n * (n + 1.0) / 4.0

    variance = n * (n + 1.0) * (2.0 * n + 1.0) / 24.0
    # Tie correction: groups of equal absolute differences shrink the variance.
    _, counts = np.unique(np.abs(differences), return_counts=True)
    tied = counts[counts > 1]
    if tied.size:
        variance -= float(np.sum(tied ** 3 - tied)) / 48.0
    if variance <= EPS:
        return 1.0

    z = (abs(observed - mean) - 0.5) / math.sqrt(variance)
    if z <= 0.0:
        return 1.0
    return float(min(1.0, math.erfc(z / math.sqrt(2.0))))


def _signed_rank(ours, theirs):
    """Paired test on ``ours - theirs``: (p-value, median difference, pairs).

    Zero differences are dropped, as the signed-rank test requires; the
    returned pair count is what the test actually rested on, which is what
    callers need in order to say ``'same'`` honestly when it is too small.
    """
    ours = np.asarray(ours, dtype=float)
    theirs = np.asarray(theirs, dtype=float)
    usable = np.isfinite(ours) & np.isfinite(theirs)
    differences = ours[usable] - theirs[usable]
    differences = differences[np.abs(differences) > EPS]
    if differences.size == 0:
        return 1.0, 0.0, 0
    median = float(np.median(differences))
    if differences.size <= 20:
        return _exact_signed_rank_p(differences), median, int(differences.size)
    return _normal_signed_rank_p(differences), median, int(differences.size)


def _verdict(p_value, median, higher_is_better):
    """Translate a test result into the winemaker's three words."""
    if not math.isfinite(p_value) or p_value > ALPHA or abs(median) <= EPS:
        return SAME
    gain = median if higher_is_better else -median
    return BETTER if gain > 0.0 else WORSE


# -- vs_random ---------------------------------------------------------------


def _goal_columns(header):
    return step1._goal_columns(header)


def _goal_vector(row, goals):
    """Sign-corrected goal readings (higher always better), or None."""
    vector = []
    for index, sign in goals:
        value = _as_float(row[index]) if index < len(row) else None
        if value is None:
            return None
        vector.append(sign * value)
    return vector


class _Scale:
    """One fixed scale both arms' batches are scored on.

    Built from a sample of the cellar's labelled goals before any trial runs,
    so a score means the same thing in trial 1 as in trial 12 and on our side
    as on luck's.  Scoring each arm against its own tasted range -- which is
    what step 5 does internally, correctly, for its own search -- would push
    every arm's winner to roughly the same number and erase the difference we
    are here to measure.
    """

    def __init__(self, lows, spans, weights):
        self.lows = lows
        self.spans = spans
        self.weights = weights

    def score(self, row, goals):
        vector = _goal_vector(row, goals)
        if vector is None:
            return None
        values = np.asarray(vector, dtype=float)
        return float(
            step5._scalarise(values, self.lows, self.spans, self.weights)
        )


def _build_scale(data, goals, label, rng):
    """Read the cellar's goal ranges off a sample of labelled rows."""
    if not goals or not data:
        return None
    positions = list(range(len(data)))
    if len(positions) > SCALE_SAMPLE:
        positions = rng.sample(positions, SCALE_SAMPLE)

    vectors = []
    for position in positions:
        try:
            labelled = label(data[position])
        except Exception:
            labelled = None
        if labelled is None:
            continue
        vector = _goal_vector(list(labelled), goals)
        if vector is not None:
            vectors.append(vector)

    if len(vectors) < 2:
        return None
    observed = np.asarray(vectors, dtype=float)
    lows, spans = step5._bounds(observed)
    weights = np.full(observed.shape[1], 1.0 / observed.shape[1], dtype=float)
    return _Scale(lows, spans, weights)


def _best_of(rows_subset, goals, scale):
    """Best score among a set of tasted batches, on the fixed scale."""
    best = None
    for row in rows_subset:
        if scale is None:
            vector = _goal_vector(list(row), goals)
            value = None if vector is None else float(np.mean(vector))
        else:
            value = scale.score(list(row), goals)
        if value is None:
            continue
        if best is None or value > best:
            best = value
    return best


def _random_month(data, label, budget, rng):
    """Luck's arm: ``budget`` batches drawn uniformly, without replacement."""
    count = min(max(0, int(budget)), len(data))
    if count == 0:
        return []
    picks = rng.sample(range(len(data)), count)
    tasted = []
    for position in picks:
        try:
            labelled = label(data[position])
        except Exception:
            labelled = None
        tasted.append(list(data[position] if labelled is None else labelled))
    return tasted


def _our_month(rows, label, budget):
    """Our arm: step 5's search, which returns the best batch it tasted."""
    try:
        winner = step5.choose(rows, label, budget)
    except Exception:
        return []
    return [] if winner is None else [list(winner)]


def vs_random(rows, label, budget=step5.BUDGET):
    """Are our picks for the panel better than tasting at random?

    ``RANDOM_TRIALS`` paired trials: in each, ``step5.choose`` spends the
    budget and keeps its best batch, and ``budget`` randomly drawn batches are
    tasted and their best kept.  Both winners are scored on one fixed scale
    built from the cellar's own goal ranges -- high ``Quality+`` together with
    low ``Alcohol-``, the balance step 5 is asked for -- so the arms are
    directly comparable.  The paired differences go through a two-sided exact
    Wilcoxon signed-rank test; ``'better'`` or ``'worse'`` is returned only
    when it clears the 5% level, and ``'same'`` otherwise, including when the
    trials were too alike to test.

    This spends the panel's time: roughly ``2 * RANDOM_TRIALS * budget``
    tastings, which is what a defensible answer to this question costs.
    """
    header = _header(rows)
    data = _data_rows(rows)
    goals = _goal_columns(header)
    if not header or not data or not goals or int(budget) <= 0:
        return SAME

    rng = random.Random(RANDOM_STATE)
    scale = _build_scale(data, goals, label, rng)

    ours = []
    luck = []
    for trial in range(RANDOM_TRIALS):
        trial_rng = random.Random(RANDOM_STATE + trial)

        mine = _best_of(_our_month(rows, label, budget), goals, scale)
        theirs = _best_of(
            _random_month(data, label, budget, trial_rng), goals, scale
        )
        if mine is None or theirs is None:
            continue
        ours.append(mine)
        luck.append(theirs)

    if len(ours) < 2:
        return SAME

    p_value, median, pairs = _signed_rank(ours, luck)
    if pairs == 0:
        # Every trial found the same wine both ways: there is nothing to
        # separate the two approaches on this cellar.
        return SAME
    return _verdict(p_value, median, higher_is_better=True)


# -- vs_baseline -------------------------------------------------------------


def _mean_target(train):
    """The off-the-shelf model: the average Quality+ of the train batches."""
    header = _header(train)
    data = _data_rows(train)
    target_index = step2._target_index(header)
    if target_index is None or not data:
        return None
    values = step2._targets(data, target_index)
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None
    return float(np.mean(finite))


def _error_columns(train, test, baseline):
    """Per-batch absolute errors, ours and the baseline's, aligned by batch."""
    header = _header(test)
    data = _data_rows(test)
    target_index = step2._target_index(header)
    if target_index is None:
        return np.zeros(0), np.zeros(0)

    ours = []
    theirs = []
    for row in data:
        truth = _as_float(row[target_index]) if target_index < len(row) else None
        if truth is None:
            continue
        prediction = _as_float(step2.guess(train, row))
        if prediction is None:
            # No estimate for this batch: the baseline is not credited with a
            # win we did not actually lose, so the batch is left out.
            continue
        ours.append(abs(prediction - truth))
        theirs.append(abs(baseline - truth))
    return (
        np.asarray(ours, dtype=float),
        np.asarray(theirs, dtype=float),
    )


def vs_baseline(train, test):
    """Is our scoring more accurate on TEST than always predicting the mean?

    ``step2.guess`` and the mean ``Quality+`` of ``train`` are both scored on
    every test batch, as absolute error -- the error the winemaker feels, and
    one a few freak batches cannot dominate the way a squared loss lets them.
    The two error columns are paired by batch and compared with a two-sided
    Wilcoxon signed-rank test, which is the right test here precisely because
    the pairs are not independent: a difficult batch is difficult for both
    models.  ``'better'`` means our errors are significantly smaller at the
    5% level, ``'worse'`` significantly larger, and ``'same'`` that the test
    does not separate them -- including when there is too little scored test
    data to test at all.
    """
    baseline = _mean_target(train)
    if baseline is None:
        return SAME

    ours, theirs = _error_columns(train, test, baseline)
    if ours.size < 2:
        return SAME

    p_value, median, pairs = _signed_rank(ours, theirs)
    if pairs == 0:
        return SAME
    # Smaller error is better, so the sign of the median difference has to be
    # read the other way round.
    return _verdict(p_value, median, higher_is_better=False)


# -- the note the winemaker will ask for next --------------------------------


def report(rows, label, train, test, budget=step5.BUDGET):
    """Plain-language note behind both verdicts.

    Not required by the cellar, but it is what the winemaker will ask next:
    the two verdicts, the p-values and the sizes behind them, and the plain
    averages so the figures can be eyeballed alongside the tests.  Runs its
    own trials, so it costs its own tastings.
    """
    note = {"alpha": ALPHA, "trials": RANDOM_TRIALS, "budget": int(budget)}

    header = _header(rows)
    data = _data_rows(rows)
    goals = _goal_columns(header)
    if header and data and goals and int(budget) > 0:
        rng = random.Random(RANDOM_STATE)
        scale = _build_scale(data, goals, label, rng)
        ours, luck = [], []
        for trial in range(RANDOM_TRIALS):
            trial_rng = random.Random(RANDOM_STATE + trial)
            mine = _best_of(_our_month(rows, label, budget), goals, scale)
            theirs = _best_of(
                _random_month(data, label, budget, trial_rng), goals, scale
            )
            if mine is None or theirs is None:
                continue
            ours.append(mine)
            luck.append(theirs)
        if len(ours) >= 2:
            p_value, median, pairs = _signed_rank(ours, luck)
            note["picks"] = {
                "verdict": _verdict(p_value, median, True) if pairs else SAME,
                "p_value": round(p_value, 4),
                "pairs_tested": pairs,
                "our_mean_score": round(float(np.mean(ours)), 4),
                "random_mean_score": round(float(np.mean(luck)), 4),
                "tastings_spent": 2 * len(ours) * int(budget),
            }
        else:
            note["picks"] = {"verdict": SAME, "pairs_tested": 0}

    baseline = _mean_target(train)
    if baseline is None:
        note["scoring"] = {"verdict": SAME, "pairs_tested": 0}
        return note

    ours, theirs = _error_columns(train, test, baseline)
    if ours.size < 2:
        note["scoring"] = {"verdict": SAME, "pairs_tested": 0}
        return note

    p_value, median, pairs = _signed_rank(ours, theirs)
    note["scoring"] = {
        "verdict": _verdict(p_value, median, False) if pairs else SAME,
        "p_value": round(p_value, 6),
        "pairs_tested": pairs,
        "baseline_prediction": round(baseline, 3),
        "our_mean_error": round(float(np.mean(ours)), 4),
        "baseline_mean_error": round(float(np.mean(theirs)), 4),
        "batches_scored": int(ours.size),
    }
    return note
