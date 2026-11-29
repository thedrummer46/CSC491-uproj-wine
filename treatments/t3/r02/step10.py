"""Step 10: check the two claims against honest baselines.

The winemaker has heard the pitch; now the two fair questions:

    vs_random(rows, label, budget=20) -> 'better', 'same' or 'worse'
        Are the batches this trial puts in front of the panel actually
        better than the same number of batches picked at random?

    vs_baseline(train, test) -> 'better', 'same' or 'worse'
        Is the score this trial predicts closer to the panel's number
        than simply quoting the cellar's average score every time?

Column conventions are the ones fixed in step 1 and reused from it: a
name ending in ``+`` is a goal to maximise, ``-`` a goal to minimise,
and everything else is a lab reading. The two things being judged are
the real ones -- ``step5.choose`` and the step 2 model that
``step2.guess`` speaks for -- not re-implementations of them, so a
verdict here is a verdict on the code the cellar would actually use.

Why a test and not a single comparison
--------------------------------------
One run of twenty random tastings can beat a careful search by luck, and
one run of the search can beat a weak random draw by luck. A single
comparison therefore tells us almost nothing, so each question is
settled by a *paired* comparison repeated several times and then a
significance test on the differences.

The test is a sign-flip (paired permutation) test on the per-pair
differences. Its null hypothesis is the only one worth testing here --
"the two methods are interchangeable, so the sign of each difference is
a coin toss" -- and it needs no assumption about the shape of those
differences. With eleven repetitions it is computed *exactly*, by
enumerating all 2048 sign patterns, which matters because eleven points
is far too few to lean on a t-test's appeal to normality. On the few
hundred test batches of ``vs_baseline`` the same test is sampled rather
than enumerated, which is the same procedure with a Monte-Carlo p-value.

The verdict is two-sided at the 5% level: ``'better'`` when the
difference is significant and favours this trial, ``'worse'`` when it is
significant and favours the baseline, and ``'same'`` otherwise. Honest
``'same'`` answers matter as much as the other two -- "no evidence of a
difference" is the right report when the evidence is thin, and is not
the same claim as "they are equal".

How the picks are compared (vs_random)
--------------------------------------
Both arms get the same catalogue, the same budget and the same panel, so
the comparison is paired. Variation between repetitions comes from
subsampling the cellar: each round draws a sub-catalogue, which both
arms then search, so the search is being judged over many different
cellars rather than on one lucky layout.

The random arm does what a cellar actually would with twenty random
tastings: taste twenty batches and keep the best of them. The trial arm
is whatever ``choose`` returns. Each pick is then scored on the goals the
panel filled in -- ``Quality+`` up, ``Alcohol-`` down, each divided by
its own observed spread and weighted equally, which is the same reading
of the objective step 5 was built to.

The panel is memoised by lab sheet, since tasting the same wine twice
cannot produce two different verdicts. That keeps the number of real
``label`` calls down while leaving each arm's budget of *distinct*
tastings per repetition exactly as specified.

How the scores are compared (vs_baseline)
-----------------------------------------
The baseline is the standard do-nothing regressor: always predict the
mean ``Quality+`` of the train set, which is what any off-the-shelf
model has to beat to have earned its complexity. Accuracy is the
absolute error per test batch -- the gap between the predicted score and
the one the panel awarded -- and the test is run on the per-batch
differences in that error, so each batch is its own paired comparison
and the two methods are never judged on different wines.

Cost
----
``vs_baseline`` is one training pass (shared with steps 2, 3, 6, 7 and 8
through their cache), one batched forest lookup over the test rows, and
a permutation test that is a few million multiply-adds: well under a
second. ``vs_random`` is eleven budgeted searches over a 400-row
sub-catalogue, each a handful of GP fits on fewer than twenty points --
a few seconds in total. Both together finish in well under the
90-second limit.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

import step1
import step2
import step3
import step5

BETTER = "better"
SAME = "same"
WORSE = "worse"

# Two-sided significance level for both verdicts.
ALPHA = 0.05

SEED = 1234

# -- vs_random ------------------------------------------------------------
# Paired rounds. Eleven gives 2048 sign patterns, so the test is exact and
# can reach p = 0.001; more rounds buy little and cost a search each.
REPEATS = 11
# Rows drawn per round. Small enough to keep eleven searches quick, large
# enough that finding the best batch is still a real search problem.
SUBSAMPLE = 400
# Goal values are standardised; a batch that came back with a goal still
# unreadable is scored at this floor rather than dropped.
CLIP = 6.0

# -- the test -------------------------------------------------------------
# Sign patterns enumerated exactly below this many pairs; sampled above it.
EXACT_LIMIT = 14
N_PERMUTATIONS = 20_000
PERM_CHUNK = 2_000

EPS = 1e-12


# --------------------------------------------------------------------------
# the significance test
# --------------------------------------------------------------------------
def _sign_flip_test(differences: Sequence[float]) -> Tuple[float, float]:
    """Paired permutation test on ``differences``. Returns (mean, p-value).

    Under the null hypothesis that the two methods are interchangeable,
    each difference is as likely to have come out with the opposite sign,
    so the null distribution of the mean difference is obtained by
    flipping signs. Exact (every pattern enumerated) for a handful of
    pairs, sampled for many; either way the p-value is two-sided and
    assumes nothing about the shape of the differences.

    A set of differences that are all zero gives ``p = 1``: the two
    methods did exactly the same thing, which is no evidence of either
    being better.
    """
    d = np.asarray(
        [float(x) for x in differences if math.isfinite(float(x))], dtype=float
    )
    n = int(d.size)
    if n == 0:
        return 0.0, 1.0

    observed = float(d.mean())
    if not bool(np.any(np.abs(d) > EPS)):
        return 0.0, 1.0

    size = abs(observed) - 1e-12

    if n <= EXACT_LIMIT:
        patterns = np.arange(1 << n, dtype=np.int64)
        bits = (patterns[:, None] >> np.arange(n, dtype=np.int64)[None, :]) & 1
        signs = 1.0 - 2.0 * bits.astype(np.float64)
        means = (signs @ d) / n
        return observed, float(np.mean(np.abs(means) >= size))

    rng = np.random.default_rng(SEED)
    extreme = 0
    done = 0
    while done < N_PERMUTATIONS:
        block = min(PERM_CHUNK, N_PERMUTATIONS - done)
        signs = rng.choice(np.array([-1.0, 1.0]), size=(block, n))
        means = (signs @ d) / n
        extreme += int(np.count_nonzero(np.abs(means) >= size))
        done += block
    # Add-one correction: a sampled p-value is never reported as exactly 0.
    return observed, (extreme + 1.0) / (N_PERMUTATIONS + 1.0)


def _verdict(mean: float, p_value: float) -> str:
    """Turn a signed effect and a p-value into the winemaker's three words."""
    if not math.isfinite(mean) or not math.isfinite(p_value):
        return SAME
    if p_value >= ALPHA or abs(mean) <= EPS:
        return SAME
    return BETTER if mean > 0 else WORSE


# --------------------------------------------------------------------------
# the panel, asked no more often than it has to be
# --------------------------------------------------------------------------
class _Panel:
    """``label`` with a memory: one wine, one verdict, one real call.

    Both arms of ``vs_random`` taste from the same cellar over eleven
    rounds, so the same batch comes up repeatedly. Tasting it again could
    not change the answer, so the labelled sheet is remembered and
    handed back. Each arm still gets its full budget of *distinct*
    tastings per round.
    """

    def __init__(self, label: Callable[[Sequence[Any]], Sequence[Any]]) -> None:
        self.label = label
        self.cache: Dict[Tuple[str, ...], List[Any]] = {}
        self.calls = 0

    def __call__(self, row: Sequence[Any]) -> List[Any]:
        key = tuple(str(v) for v in row)
        cached = self.cache.get(key)
        if cached is not None:
            return list(cached)

        try:
            labelled = self.label(row)
        except Exception:
            labelled = None
        if labelled is None:
            labelled = row
        out = list(labelled)

        self.calls += 1
        self.cache[key] = out
        return list(out)


# --------------------------------------------------------------------------
# scoring a pick on the goals the panel filled in
# --------------------------------------------------------------------------
class _Scale:
    """A common footing for the goals, so they can be added up.

    Each goal is centred on the median of everything the panel told us
    during the experiment and divided by its own robust spread, then
    oriented so bigger is better. Equal weights after that -- nothing in
    the data fixes an exchange rate between a quality point and an
    alcohol point, which is the same stance step 5 takes.
    """

    def __init__(self, goals, width: int, labelled: Sequence[Sequence[Any]]) -> None:
        self.goals = list(goals)
        self.width = width
        self.center: Dict[int, float] = {}
        self.spread: Dict[int, float] = {}

        for index, _ in self.goals:
            values = []
            for row in labelled:
                if index < len(row):
                    v = step1._as_float(row[index])
                    if math.isfinite(v):
                        values.append(v)
            if not values:
                self.center[index] = 0.0
                self.spread[index] = 1.0
                continue
            column = np.asarray(values, dtype=float)
            middle = float(np.median(column))
            spread = float(np.median(np.abs(column - middle))) * 1.4826
            if not (math.isfinite(spread) and spread > 1e-12):
                spread = float(np.std(column))
            if not (math.isfinite(spread) and spread > 1e-12):
                spread = max(abs(middle), 1.0)
            self.center[index] = middle
            self.spread[index] = spread

    def utility(self, row: Optional[Sequence[Any]]) -> float:
        """How good a tasted batch is, on the goals, bigger being better."""
        if row is None or not self.goals:
            return float("nan")

        total = 0.0
        for index, direction in self.goals:
            v = step1._as_float(row[index]) if index < len(row) else float("nan")
            if not math.isfinite(v):
                # Still unreadable after tasting: score it at the floor
                # rather than drop the pick, so every round contributes.
                total += -CLIP
                continue
            z = (v - self.center[index]) / self.spread[index]
            total += float(np.clip(direction * z, -CLIP, CLIP))
        return total / len(self.goals)

    def best(self, rows: Sequence[Sequence[Any]]) -> Optional[Sequence[Any]]:
        """The best of a set of tasted batches; ties go to the first tasted."""
        best_row = None
        best_score = -math.inf
        for row in rows:
            score = self.utility(row)
            if math.isfinite(score) and score > best_score:
                best_row, best_score = row, score
        return best_row


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def vs_random(
    rows: Sequence[Sequence[Any]],
    label: Callable[[Sequence[Any]], Sequence[Any]],
    budget: int = step5.BUDGET,
) -> str:
    """Are this trial's panel picks better than tasting at random?

    ``rows`` is the full table (header first, then numbers) with every
    goal cell blank, exactly as step 5 receives it; ``label`` tastes one
    batch and returns it with its goals filled in.

    Eleven paired rounds are run. Each round draws a sub-catalogue of the
    cellar and gives both arms the same catalogue and the same budget:
    one arm is ``step5.choose``, the other tastes ``budget`` batches
    drawn at random and keeps the best of them. The two picks are scored
    on the goals the panel filled in -- ``Quality+`` up, ``Alcohol-``
    down, each on its own scale and weighted equally -- and the eleven
    differences are put through an exact paired sign-flip test.

    Returns ``'better'`` if the trial's picks beat random tasting at the
    5% level, ``'worse'`` if random tasting beats them, and ``'same'`` if
    the rounds do not separate the two -- which is also the answer when
    the budget covers the whole catalogue and both arms must taste
    everything.
    """
    if not rows or len(rows) < 2 or label is None:
        return SAME

    header = step1._header(rows)
    width = len(header)
    goals, _ = step1._classify(header)
    if not goals:
        # Nothing marks a batch as good, so no pick can be called better.
        return SAME

    try:
        cap = max(0, int(budget))
    except (TypeError, ValueError):
        cap = step5.BUDGET
    if cap <= 0:
        return SAME

    catalogue = list(rows[1:])
    n = len(catalogue)
    if n < 2:
        return SAME

    panel = _Panel(label)
    rng = np.random.default_rng(SEED)

    smart: List[Optional[List[Any]]] = []
    lucky: List[List[List[Any]]] = []

    for _ in range(REPEATS):
        if n > SUBSAMPLE:
            picked = rng.choice(n, SUBSAMPLE, replace=False)
        else:
            # Whole cellar, in a fresh order: the order itself breaks ties
            # inside the search, so the rounds are not carbon copies.
            picked = rng.permutation(n)
        sub = [catalogue[int(i)] for i in picked]

        table: List[Sequence[Any]] = [list(header)]
        table.extend(sub)

        try:
            pick = step5.choose(table, panel, cap)
        except Exception:
            pick = None
        smart.append(list(pick) if pick is not None else None)

        take = min(cap, len(sub))
        drawn = rng.choice(len(sub), take, replace=False)
        lucky.append([panel(sub[int(i)]) for i in drawn])

    # Scales are fixed once, from everything the panel said all round, so
    # the eleven differences are measured in the same units.
    scale = _Scale(goals, width, list(panel.cache.values()))

    differences: List[float] = []
    for pick, tasted in zip(smart, lucky):
        ours = scale.utility(pick)
        theirs = scale.utility(scale.best(tasted))
        if math.isfinite(ours) and math.isfinite(theirs):
            differences.append(ours - theirs)

    if len(differences) < 2:
        return SAME

    mean, p_value = _sign_flip_test(differences)
    return _verdict(mean, p_value)


def vs_baseline(
    train: Sequence[Sequence[Any]],
    test: Sequence[Sequence[Any]],
) -> str:
    """Is this trial's scoring more accurate than quoting the cellar average?

    ``train`` and ``test`` are both full tables (header first, then
    numbers). Only ``train`` is learned from. Every test batch is scored
    twice: once by the step 2 model -- the same number ``step2.guess``
    returns -- and once by the standard do-nothing baseline, the mean
    ``Quality+`` of the train set.

    Accuracy is the absolute gap from the score the panel actually gave,
    so each test batch yields one paired difference (baseline error minus
    model error, positive when the model is closer). Those differences go
    through a paired sign-flip test, sampled over 20,000 sign patterns.

    Returns ``'better'`` if the model's errors are smaller at the 5%
    level, ``'worse'`` if the baseline's are, and ``'same'`` if the test
    batches do not separate them. Batches with no recorded quality cannot
    be scored and are left out; ``'same'`` comes back when fewer than two
    remain.
    """
    if not train or len(train) < 2 or not test or len(test) < 2:
        return SAME

    model = step2._model(train)

    # The baseline: the mean panel score on record, nothing more.
    known = [y for y in model.ys if math.isfinite(y)]
    if not known:
        return SAME
    baseline = float(sum(known) / len(known))

    # The quality column is located in the test table's own header, in
    # case the caller hands the columns over in a different order.
    header = step1._header(test)
    goals, _ = step1._classify(header)
    target = step2._target_index(header, goals)

    rows = list(test[1:])
    truths: List[float] = []
    checkable: List[Sequence[Any]] = []
    for row in rows:
        truth = step1._as_float(row[target]) if target < len(row) else float("nan")
        if math.isfinite(truth):
            truths.append(truth)
            checkable.append(row)
    if len(checkable) < 2:
        return SAME

    try:
        guessed = np.asarray(step3._predict_rows(model, checkable), dtype=float)
    except Exception:
        guessed = np.asarray(
            [step2.guess(train, row) for row in checkable], dtype=float
        )

    truth = np.asarray(truths, dtype=float)
    guessed = np.where(np.isfinite(guessed), guessed, float(model.fallback))

    model_error = np.abs(guessed - truth)
    baseline_error = np.abs(baseline - truth)

    # Positive where the model landed closer to the panel than the average.
    mean, p_value = _sign_flip_test(baseline_error - model_error)
    return _verdict(mean, p_value)
