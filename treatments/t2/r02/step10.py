"""step10.py -- checking our own work, for the winemaker's AI assistant.

Two requests are answered here.

    "Are your picks for the panel any better than just tasting batches at
     random?"
        -> vs_random(rows, label, budget=20) -> 'better' | 'same' | 'worse'

    "How does your scoring stack up against a standard off-the-shelf model?"
        -> vs_baseline(train, test) -> 'better' | 'same' | 'worse'

Data layout is step1's throughout: `rows` is a list of lists whose first
element is the header (strings) and whose remaining elements are the batches,
with "Name+" meaning maximize, "Name-" meaning minimize and a bare "Name" a
lab reading.  As in step5, the goal cells of `rows` are '?' until a batch is
tasted and `label(row)` is one tasting.

Nothing is reimplemented here.  Header parsing and goal lookup come from
step1, the target column from step2, the memoized predictor and the
header-tolerant table reader from step3, and the search under test -- its
tasting loop, its Pareto-then-weighted-score ranking and its goal scoring --
from step5.  What is new is only the comparison and the statistics.

Why a single comparison would not do
------------------------------------
Random tasting is random: one run of it can beat a careful search by luck, and
one run can lose badly.  Comparing a single pair of outcomes would therefore
answer "did we get lucky this afternoon", not "is the search worth using".  So
both questions are settled on *paired* evidence and a test.

`vs_random` -- repeated, paired trials
    Each trial draws a random 70% of the cellar as the month's candidate
    batches, and both arms are given that same pool:

      * ours: step5's search spends the budget and names its best batch,
      * random: `budget` batches are drawn uniformly from the same pool,
        tasted, and the best of them is named by *exactly* the same ranking
        step5's `choose` uses (Pareto front first, then the weighted goal
        score) -- so the only difference between the arms is which batches got
        tasted, which is the question asked.

    Both arms see the same pool in the same trial, so the trials are paired and
    the pool's own luck cancels.  The winners are scored on one common scale
    (step5's min-max weighted goal score, with `Quality+` carrying twice the
    weight of `Alcohol-`) built from every goal value tasted anywhere in the
    run, so the trials are commensurable with each other.

    Running several trials means tasting several times over: with a dozen
    trials and a budget of 20, `label` is called a few hundred times.  That is
    unavoidable -- a comparison needs replication -- and it is the only place
    in the assistant that spends more than one budget.

`vs_baseline` -- paired per-batch errors
    The off-the-shelf comparison is the standard one: the mean of the training
    scores, predicted for everything (the null model every regression is
    reported against).  Each test batch gives two absolute errors, ours and
    the baseline's, on the same batch -- so again the pairing is exact and the
    difficulty of each batch cancels.

The test
--------
A paired randomization (sign-flip) test on the differences, which is the
assumption-free version of a paired t-test: if the two methods were really
alike, the sign of each paired difference would be a coin flip, so the
differences are re-signed every possible way and the observed total is placed
in that distribution.  With a dozen trials every one of the 2^n sign patterns
is enumerated, so the p-value is exact; with a few hundred test batches the
same distribution is read off its normal limit (mean 0, variance the sum of
the squared differences), which needs no further assumption about how errors
are spread.  Below 5% the verdict is 'better' or 'worse' by the sign of the
total; otherwise the honest answer is 'same'.

Cost
----
`vs_baseline` is one step2 model fit (cached and shared with every earlier
step) plus one prediction per test batch: a few seconds on a few thousand
rows, and the test itself is one pass over the errors.  `vs_random` is one
step5 search per trial, each "well under a second" on 1279 rows, and the trial
loop stops early if it ever approaches its own 60 second allowance, reporting
on the trials it did finish.  One train/test split is therefore comfortably
inside the 90 second budget.
"""

import math
import random
import time
from statistics import median

import step1
import step2
import step3
import step5

# --- the repeated trials behind `vs_random`
REPEATS = 12                 # paired trials, when there is time for them all
MIN_REPEATS = 5              # ...and never fewer than this before reporting
POOL_FRACTION = 0.7          # share of the cellar offered to both arms per trial
MIN_POOL_ROWS = 40           # a pool smaller than this is not worth splitting
TRIAL_BUDGET = 60.0          # seconds of trials; the rest of the 90 is slack
SEED = 20250211

# --- the test
ALPHA = 0.05                 # below this a difference is called real
EXACT_MAX = 16               # up to this many pairs, every sign pattern is tried
ZERO = 1e-12


# ------------------------------------------------------------------ the test

def _normal_p(z):
    """Two-sided tail of the standard normal at `z`."""
    return math.erfc(abs(z) / math.sqrt(2.0))


def _exact_p(values, observed):
    """Share of sign patterns whose total is at least as extreme as `observed`.

    Re-signing the differences changes the total by twice the sum of whichever
    of them were flipped, so the whole distribution comes from the subset sums
    -- built by doubling a list rather than by looping over patterns.
    """
    sums = [0.0]
    for value in values:
        sums += [existing + value for existing in sums]

    bar = abs(observed) - 1e-9 * (1.0 + abs(observed))
    hits = 0
    for flipped in sums:
        if abs(observed - 2.0 * flipped) >= bar:
            hits += 1
    return hits / len(sums)


def _paired_test(diffs):
    """Randomization test on paired differences; positive means the first wins.

    Differences of exactly zero carry no evidence either way and are set aside,
    which is the usual handling and keeps a cellar full of ties from being read
    as a result.
    """
    values = [float(d) for d in diffs if abs(d) > ZERO]
    n = len(values)
    report = {
        "n": len(diffs),
        "used": n,
        "total": 0.0,
        "mean": 0.0,
        "median": None,
        "p": 1.0,
        "method": "none",
    }
    if not n:
        return report

    observed = sum(values)
    report["total"] = observed
    report["mean"] = observed / n
    report["median"] = median(values)

    if n <= EXACT_MAX:
        report["p"] = _exact_p(values, observed)
        report["method"] = "exact sign-flip over %d patterns" % (1 << n)
        return report

    spread = math.sqrt(sum(value * value for value in values))
    if spread <= ZERO:
        report["p"] = 1.0
        report["method"] = "degenerate"
        return report
    report["p"] = _normal_p(observed / spread)
    report["method"] = "sign-flip, normal limit"
    return report


def _call(result):
    """'better', 'worse' or 'same' from a test result (positive = ours wins)."""
    if result["used"] and result["p"] < ALPHA:
        if result["total"] > 0.0:
            return "better"
        if result["total"] < 0.0:
            return "worse"
    return "same"


# -------------------------------------------------- vs_random: the two arms

def _pool(rows, rng):
    """One trial's candidate batches: a random share of the cellar, in order.

    Both arms are handed this same pool, so whether the month's batches happen
    to hold a great wine affects the two arms alike and cancels in the pair.
    """
    data = rows[1:]
    n = len(data)
    wanted = max(MIN_POOL_ROWS, int(round(n * POOL_FRACTION)))
    if wanted >= n:
        picks = list(range(n))
        rng.shuffle(picks)
    else:
        picks = sorted(rng.sample(range(n), wanted))
    return [list(rows[0])] + [list(data[position]) for position in picks]


def _split_known(pool, goals):
    """(rows already labelled, positions still untasted) within one pool."""
    known = []
    untasted = []
    for position, row in enumerate(pool[1:]):
        if step5._goal_values(row, goals) is not None:
            known.append(list(row))
        else:
            untasted.append(position)
    return known, untasted


def _best_of(table):
    """The best batch in an already-labelled table, by step5's own ranking.

    Handing step5's `choose` a table with nothing left to taste makes it skip
    the search and do only what it does at the end -- prefer the Pareto front,
    then the weighted goal score -- so the random arm's winner is picked by
    exactly the rule that picks ours.  No tasting can happen here, and none is
    offered: the budget is zero and the labeller is None.
    """
    if len(table) < 2:
        return None
    return step5.choose(table, None, 0)


def _random_arm(pool, label, budget, goals, rng):
    """Spend the budget on batches chosen uniformly, and name the best found."""
    data = pool[1:]
    known, untasted = _split_known(pool, goals)
    spend = min(budget, len(untasted))
    picks = rng.sample(untasted, spend) if spend else []

    tasted = [step5._taste_one(label, data[position]) for position in picks]
    winner = _best_of([list(pool[0])] + known + tasted)
    return tasted, winner


def _ours_arm(pool, label, budget):
    """step5's search on the same pool: what it tasted, and the batch it names.

    `plan` runs the one search `choose` runs and reports its answer alongside
    the tastings it spent, so the arm costs one budget rather than two.
    """
    outcome = step5.plan(pool, label, budget)
    return outcome["tasted"], outcome["best"]


# ----------------------------------------------------------- public: vs_random

def _vs_random(rows, label, budget):
    """Everything `vs_random` and `vs_random_report` need."""
    blank = {
        "verdict": "same",
        "trials": 0,
        "budget": budget,
        "ours": None,
        "random": None,
        "diffs": [],
        "test": _paired_test([]),
        "tastings": 0,
        "seconds": 0.0,
        "note": "",
    }
    if not rows or len(rows) < 2:
        return dict(blank, note="there are no batches here to choose between")

    names = step1.column_names(rows)
    goals = step1.goal_columns(names)
    if not goals:
        return dict(blank, note="no goal columns, so there is nothing to compare")

    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = step5.BUDGET
    if budget <= 0:
        return dict(blank, budget=budget,
                    note="no tastings to spend, so both arms taste nothing")

    rng = random.Random(SEED)
    weights = step5._goal_weights(goals)
    started = time.monotonic()
    deadline = started + TRIAL_BUDGET

    pools = []                 # kept alive: the searches cache against them
    pairs = []                 # (our winner's goals, the random winner's goals)
    seen = []                  # every goal vector tasted, for the common scale
    tastings = 0

    for trial in range(REPEATS):
        if trial and time.monotonic() > deadline and len(pairs) >= MIN_REPEATS:
            break

        pool = _pool(rows, rng)
        pools.append(pool)

        ours_tasted, ours_best = _ours_arm(pool, label, budget)
        random_tasted, random_best = _random_arm(pool, label, budget, goals, rng)
        tastings += len(ours_tasted) + len(random_tasted)

        for row in list(ours_tasted) + list(random_tasted):
            values = step5._goal_values(row, goals)
            if values is not None:
                seen.append(values)

        ours_values = (step5._goal_values(ours_best, goals)
                       if ours_best is not None else None)
        random_values = (step5._goal_values(random_best, goals)
                         if random_best is not None else None)
        if ours_values is None or random_values is None:
            continue           # a trial that tasted nothing usable tells us nothing
        pairs.append((ours_values, random_values))

    elapsed = time.monotonic() - started
    if not pairs:
        return dict(blank, tastings=tastings, seconds=elapsed,
                    note="no trial produced a batch with known goals")

    # One scale for every trial, from everything either arm ever tasted, so the
    # per-trial differences can be pooled at all.
    for ours_values, random_values in pairs:
        seen.append(ours_values)
        seen.append(random_values)
    ranges = {}
    for position, (index, _name, _weight) in enumerate(goals):
        column = [values[position] for values in seen]
        ranges[index] = (min(column), max(column))

    ours_scores = []
    random_scores = []
    diffs = []
    for ours_values, random_values in pairs:
        mine = step5._score(ours_values, goals, ranges, weights)
        theirs = step5._score(random_values, goals, ranges, weights)
        ours_scores.append(mine)
        random_scores.append(theirs)
        diffs.append(mine - theirs)

    result = _paired_test(diffs)
    note = ""
    if len(pairs) < MIN_REPEATS:
        note = "only %d trials finished in the time available" % len(pairs)
    elif result["used"] == 0:
        note = "every trial ended in a dead heat"

    return {
        "verdict": _call(result),
        "trials": len(pairs),
        "budget": budget,
        "ours": sum(ours_scores) / len(ours_scores),
        "random": sum(random_scores) / len(random_scores),
        "diffs": diffs,
        "test": result,
        "tastings": tastings,
        "seconds": elapsed,
        "note": note,
    }


def vs_random(rows, label, budget=step5.BUDGET):
    """Are our picks for the panel better than tasting at random?

    Returns 'better' if step5's search finds a better batch than spending the
    same `budget` on batches drawn at random, 'worse' if random tasting wins,
    and 'same' when the difference across the trials is not big enough to tell
    the two apart.

    Several paired trials are run -- each giving both arms the same random
    share of the cellar and the same number of tastings -- and the verdict
    comes from a sign-flip test on the per-trial differences, so one lucky
    afternoon of random tasting cannot carry the answer.  `label` is therefore
    called a few hundred times, once per tasting in every arm of every trial.

    `vs_random_report` gives the trial count, the average score each arm
    reached and the p-value behind the verdict.
    """
    return _vs_random(rows, label, budget)["verdict"]


def vs_random_report(rows, label, budget=step5.BUDGET):
    """`vs_random` plus the numbers behind it, for when the claim is questioned.

    A dict with the `verdict`, how many paired `trials` ran, the mean weighted
    goal score our picks reached (`ours`) against random tasting (`random`),
    the per-trial `difference` list, the `p` value and which test produced it,
    how many tastings the whole comparison spent, how long it took, and a
    `note` when something is worth saying.
    """
    outcome = _vs_random(rows, label, budget)
    result = outcome["test"]
    return {
        "verdict": outcome["verdict"],
        "trials": outcome["trials"],
        "budget": outcome["budget"],
        "ours": outcome["ours"],
        "random": outcome["random"],
        "difference": outcome["diffs"],
        "mean_difference": result["mean"],
        "p": result["p"],
        "test": result["method"],
        "tastings": outcome["tastings"],
        "seconds": outcome["seconds"],
        "note": outcome["note"],
        "sentence": _random_sentence(outcome),
    }


def _random_sentence(outcome):
    """The `vs_random` verdict in one sentence for the cellar floor."""
    if not outcome["trials"]:
        return ("We could not run the comparison: %s."
                % (outcome["note"] or "there was nothing to compare"))
    result = outcome["test"]
    head = ("Over %d paired trials of %d tastings each, our picks averaged "
            "%.3f on the goal scale against %.3f for tasting at random"
            % (outcome["trials"], outcome["budget"], outcome["ours"],
               outcome["random"]))
    if outcome["verdict"] == "better":
        tail = ("-- better, and the gap holds up under a sign-flip test "
                "(p = %.3f)." % result["p"])
    elif outcome["verdict"] == "worse":
        tail = ("-- worse, and the gap holds up under a sign-flip test "
                "(p = %.3f); the search is not earning its keep here."
                % result["p"])
    else:
        tail = ("-- a difference this size is what chance alone produces "
                "(p = %.3f), so on this cellar we cannot claim better than "
                "random." % result["p"])
    return head + " " + tail


# --------------------------------------------------------- vs_baseline pieces

def _baseline_value(train):
    """The off-the-shelf prediction: the mean `Quality+` of the training rows."""
    names = step1.column_names(train)
    if not names:
        return None, 0
    data = step1.data_rows(train)
    if not data:
        return None, step2._target_index(names)
    target = step2._target_index(names)
    return sum(row[target] for row in data) / len(data), target


def _vs_baseline(train, test):
    """Everything `vs_baseline` and `vs_baseline_report` need."""
    blank = {
        "verdict": "same",
        "n": 0,
        "ours": None,
        "baseline": None,
        "mean": None,
        "diffs": [],
        "test": _paired_test([]),
        "note": "",
    }
    names = step1.column_names(train)
    if not names:
        return dict(blank, note="no training data to learn or to average")

    mean, target = _baseline_value(train)
    if mean is None:
        return dict(blank, note="no training rows, so there is no mean to beat")

    rows = step3._table_rows(test)
    if not rows:
        return dict(blank, mean=mean, note="no test batches to score")

    diffs = []
    ours_total = 0.0
    base_total = 0.0
    for row in rows:
        if len(row) <= target:
            continue           # no true score in this row to measure against
        truth = row[target]
        ours = abs(step3._predict(train, row) - truth)
        base = abs(mean - truth)
        ours_total += ours
        base_total += base
        diffs.append(base - ours)          # positive: our error is the smaller

    if not diffs:
        return dict(blank, mean=mean,
                    note="no test batch carried a score to check against")

    result = _paired_test(diffs)
    n = len(diffs)
    return {
        "verdict": _call(result),
        "n": n,
        "ours": ours_total / n,
        "baseline": base_total / n,
        "mean": mean,
        "diffs": diffs,
        "test": result,
        "note": "" if result["used"] else "the two models erred identically",
    }


# --------------------------------------------------------- public: vs_baseline

def vs_baseline(train, test):
    """Is our scoring more accurate on `test` than always predicting the mean?

    The baseline is the standard one every regression is reported against:
    predict the mean `Quality+` of `train` for every batch, whatever its lab
    sheet says.  Each test batch gives two absolute errors on the same batch --
    ours and the baseline's -- so the comparison is paired and the difficulty
    of individual batches cancels.

    Returns 'better' if our errors are smaller by more than chance would
    produce, 'worse' if the mean beats us, and 'same' when the two cannot be
    told apart.  The verdict comes from a sign-flip test on the per-batch
    differences; `vs_baseline_report` gives the two error figures and the
    p-value.
    """
    return _vs_baseline(train, test)["verdict"]


def vs_baseline_report(train, test):
    """`vs_baseline` plus the numbers behind it.

    A dict with the `verdict`, how many batches were scored (`n`), our mean
    absolute error (`ours`) against the baseline's (`baseline`), the training
    `mean` the baseline predicts, the average per-batch improvement, the `p`
    value and which test produced it, and the finished `sentence`.
    """
    outcome = _vs_baseline(train, test)
    result = outcome["test"]
    return {
        "verdict": outcome["verdict"],
        "n": outcome["n"],
        "ours": outcome["ours"],
        "baseline": outcome["baseline"],
        "mean": outcome["mean"],
        "mean_difference": result["mean"],
        "p": result["p"],
        "test": result["method"],
        "note": outcome["note"],
        "sentence": _baseline_sentence(outcome),
    }


def _baseline_sentence(outcome):
    """The `vs_baseline` verdict in one sentence for the cellar floor."""
    if not outcome["n"]:
        return ("We could not run the comparison: %s."
                % (outcome["note"] or "there was nothing to score"))
    result = outcome["test"]
    head = ("On %d batches it had never seen, our scoring was off by %.3f "
            "points on average against %.3f for simply predicting our usual "
            "score of %.2f"
            % (outcome["n"], outcome["ours"], outcome["baseline"],
               outcome["mean"]))
    if outcome["verdict"] == "better":
        tail = "-- better, and comfortably so (p = %.3g)." % result["p"]
    elif outcome["verdict"] == "worse":
        tail = ("-- worse than the plain average (p = %.3g), which means the "
                "model is not reading the lab sheets usefully here."
                % result["p"])
    else:
        tail = ("-- a difference that chance would produce often enough "
                "(p = %.3g), so we cannot claim to beat the plain average."
                % result["p"])
    return head + " " + tail


# ------------------------------------------------------------------ reporting

def report(train, test, rows=None, label=None, budget=step5.BUDGET):
    """Both comparisons together, for when the winemaker wants the whole story.

    `rows` and `label` are optional: without them only the accuracy comparison
    is run, since there is no cellar to spend tastings in.
    """
    out = {"baseline": vs_baseline_report(train, test), "random": None}
    if rows is not None and label is not None:
        out["random"] = vs_random_report(rows, label, budget)
    return out


# ------------------------------------------------------------------ convenience

def load_csv(path):
    """step1's loader, re-exported so a caller needs only this module."""
    return step1.load_csv(path)
