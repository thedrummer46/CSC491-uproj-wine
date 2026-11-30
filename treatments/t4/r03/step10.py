"""
step10.py -- Checking our own work: is the assistant actually earning its keep?

The winemaker's last two questions, and the only two in the whole assistant
that are about the assistant rather than about the wine:

    "Are your picks for the panel any better than just tasting batches at
     random?"
        -> vs_random(rows, label, budget=20) -> 'better' | 'same' | 'worse'

    "How does your scoring stack up against a standard off-the-shelf
     model?"
        -> vs_baseline(train, test) -> 'better' | 'same' | 'worse'

Data convention is step1's: rows[0] is the header, rows[1:] are numbers,
"+" marks a goal to maximize, "-" one to minimize.  Nothing is re-derived
here: header parsing, the goal scales and the distance to heaven come from
step1; the score column and the forest come from step2; the search being
judged -- the seeded, upper-confidence tasting plan -- is step5's, run
through step5.taste and step5.best_of, which together are the body of
step5.choose.  This file adds no model of its own.  It is a referee.

Why one comparison is not an answer
-----------------------------------
Both questions are really questions about *luck*.  Twenty tastings drawn
at random will sometimes land on a very good batch; a forest will
sometimes beat the cellar average on a test split that happened to suit
it.  A single head-to-head run tells you who won once, which is not what
was asked.  So each answer is a paired comparison repeated, and the
verdict comes from a test rather than from a scoreboard.

    vs_random    nine trials.  Each trial draws a sub-cellar (80% of the
                 batches, without replacement), and both arms work on that
                 same sub-cellar with the same tasting budget: step5's
                 search on one side, `budget` batches drawn uniformly at
                 random on the other.  Each arm's answer is the best batch
                 it actually tasted, scored on the panel's real numbers
                 with step1's own yardstick -- distance to the ideal corner
                 of the goal space, smaller being better.  Pairing the two
                 arms on one sub-cellar removes the single biggest source
                 of noise: some sub-cellars simply contain better wine.

    vs_baseline  one split, but 320 paired observations -- one per scored
                 test batch.  The absolute error of step2.guess is set
                 against the absolute error of the off-the-shelf answer
                 every statistics course starts with: always predict the
                 mean Quality+ of the training batches.  That is the
                 honest "standard model" to beat; a model that cannot beat
                 it has learned nothing about wine.

The test
--------
A paired sign-flip permutation test on the per-pair differences, two
sided at 5%.  Under the null -- neither arm better -- the sign of a
difference is a coin flip, so re-flipping the signs and re-measuring the
mean difference maps out exactly how big a lead luck can produce.  With
nine trials every one of the 512 sign patterns is enumerated, so the
vs_random p-value is exact; with a few hundred test batches the patterns
are sampled instead (20,000 of them, fixed seed).

This needs no assumption that errors are normal or that distances are
symmetric, which matters: absolute errors are skewed and bounded below by
zero, and a Student t on them would be testing an assumption rather than
the wine.  'same' is returned whenever the lead does not clear the test --
including when it is the baseline that is ahead but not convincingly so,
which is still an honest "we cannot tell these apart".

A note on spending the panel's time
-----------------------------------
`vs_random` is a measurement, not a month's work: it calls `label` nine
times for each arm's budget, 360 tastings for the default 20.  That is
what answering the question costs -- a comparison nobody paid for is a
comparison nobody should believe.  The real month, step5.choose, still
spends exactly `budget`.

Speed
-----
vs_random: nine runs of step5.taste (each well under a second by step5's
own measure) plus 360 `label` calls and one 512 x 9 sign matrix -- a few
seconds in total.  vs_baseline: step2 fits its forest once and this file
fits nothing, so it is 320 cached-forest predictions plus a 20,000 x 320
sign matrix evaluated in chunks -- a second or two.  Both answers together
land in single-digit seconds, comfortably inside the 90 second budget, and
the trial loop watches the clock and stops early rather than overrunning.
"""

from __future__ import annotations

import math
import time

import numpy as np

import step1
import step2
import step5


# --- how many times to run the comparison ---------------------------------

REPEATS = 9               # paired trials for vs_random; 2**9 exact sign flips
MIN_REPEATS = 7           # below this, no two-sided result can reach 5%
SUBSAMPLE = 0.8           # share of the cellar each trial works on

# --- the test -------------------------------------------------------------

ALPHA = 0.05              # two-sided significance for both verdicts
EXACT_LIMIT = 14          # pairs up to this many are enumerated exactly
DRAWS = 20000             # sign patterns sampled when exact is too big
RANDOM_STATE = 0
EPS = 1e-12

# --- the clock ------------------------------------------------------------

# Leaves most of the 90 seconds to the rest of the split; the loop only
# stops early once it already has enough trials to say something.
TIME_BUDGET = 45.0


# ---------------------------------------------------------------------------
# the paired sign-flip test
# ---------------------------------------------------------------------------

def _exact_p(differences):
    """Two-sided p from every possible re-signing of the differences."""
    n = len(differences)
    bits = (np.arange(1 << n)[:, None] >> np.arange(n)) & 1
    signs = 1.0 - 2.0 * bits.astype(float)
    means = np.abs(signs @ differences) / n
    observed = abs(float(np.mean(differences)))
    return float(np.count_nonzero(means >= observed - EPS)) / (1 << n)


def _sampled_p(differences, draws, seed):
    """Two-sided p from `draws` random re-signings, computed in chunks.

    The count is smoothed by one so a p-value is never reported as exactly
    zero: 20,000 draws cannot distinguish "very unlikely" from
    "impossible", and claiming the latter would be overstating the
    evidence.
    """
    n = len(differences)
    observed = abs(float(np.mean(differences)))
    rng = np.random.default_rng(seed)

    hits = 0
    done = 0
    chunk = max(1, min(draws, 2_000_000 // max(1, n)))
    while done < draws:
        size = min(chunk, draws - done)
        signs = rng.integers(0, 2, size=(size, n)).astype(float) * 2.0 - 1.0
        means = np.abs(signs @ differences) / n
        hits += int(np.count_nonzero(means >= observed - EPS))
        done += size
    return (hits + 1.0) / (done + 1.0)


def _paired_test(differences, seed=RANDOM_STATE):
    """(verdict, lead, p) for a list of paired differences.

    A difference is written so that *positive means the assistant won*.
    The verdict is 'better' or 'worse' only when the mean lead survives
    re-signing at the 5% level; anything else is 'same'.
    """
    values = np.asarray([float(d) for d in differences], dtype=float)
    values = values[np.isfinite(values)]
    n = len(values)
    if n == 0:
        return "same", 0.0, 1.0

    lead = float(np.mean(values))
    if not np.any(np.abs(values) > EPS):
        # Every trial a dead heat; there is nothing for a test to find.
        return "same", 0.0, 1.0

    if n <= EXACT_LIMIT:
        p = _exact_p(values)
    else:
        p = _sampled_p(values, DRAWS, seed)

    if p >= ALPHA:
        return "same", lead, p
    return ("better" if lead > 0 else "worse"), lead, p


# ---------------------------------------------------------------------------
# vs_random: are the picks better than tasting at random?
# ---------------------------------------------------------------------------

def _sub_cellar(header, data, indices):
    """A standalone table over the chosen batches.

    The row objects themselves are passed through, never copied: a
    `label` that recognizes the batch it was handed -- step5's own demo
    labeller identifies rows by identity -- has to see the same objects
    the caller gave us.
    """
    return [header] + [data[i] for i in indices]


def _smart_arm(sub, label, budget):
    """step5's search, and everything it tasted.

    `step5.taste` followed by `step5.best_of` is the body of
    step5.choose; the tasted rows are kept as well so both arms can be
    scored against one common set of goal scales.
    """
    tasted = step5.taste(sub, label, budget)
    if not tasted:
        return None, []
    return step5.best_of(sub[0], tasted), tasted


def _random_arm(sub, label, budget, rng):
    """`budget` batches drawn uniformly, and the best of them.

    The honest version of "just tasting batches at random": distinct
    batches, no lab sheet consulted, the same number of tastings spent.
    """
    data = sub[1:]
    if not data:
        return None, []

    take = min(int(budget), len(data))
    picks = rng.choice(len(data), size=take, replace=False)

    tasted = []
    for index in picks:
        row = data[int(index)]
        result = label(row)
        if result is None:                   # a labeller that mutates in place
            result = row
        tasted.append(list(result))

    return step5.best_of(sub[0], tasted), tasted


def _trials(rows, label, budget, repeats=REPEATS, deadline=TIME_BUDGET):
    """Run the paired trials and return (trial records, label calls).

    Each record holds the sub-cellar's size and both arms' best batch,
    unscored: the scales the batches are judged on depend on everything
    tasted, so scoring waits until all the trials are in.
    """
    header = rows[0]
    data = [row for row in rows[1:]]
    n = len(data)

    rng = np.random.default_rng(RANDOM_STATE)
    size = min(n, max(int(budget) * 2, int(round(SUBSAMPLE * n))))
    size = max(size, min(n, int(budget)))

    started = time.time()
    records = []
    calls = 0

    for trial in range(repeats):
        if (trial >= MIN_REPEATS
                and time.time() - started > deadline):
            # Enough trials to say something, and the clock matters more
            # than the extra power.
            break

        indices = rng.permutation(n)[:size]
        sub = _sub_cellar(header, data, indices)

        smart, smart_tasted = _smart_arm(sub, label, budget)
        random_pick, random_tasted = _random_arm(sub, label, budget, rng)
        calls += len(smart_tasted) + len(random_tasted)

        if smart is None or random_pick is None:
            continue

        records.append({
            "batches": len(sub) - 1,
            "smart": smart,
            "random": random_pick,
            "tasted": smart_tasted + random_tasted,
        })

    return records, calls


def _score_trials(header, records):
    """Distance to heaven for both arms of every trial, on one scale.

    The scales are min-max over every batch either arm tasted, pooled
    across all the trials, so the two arms are measured with the same
    ruler and that ruler does not move between trials.
    """
    _names, goals = step1._split_header(header)
    if not goals or not records:
        return [], []

    pool = []
    for record in records:
        pool.extend(record["tasted"])
    scales = step1._goal_scales(pool, goals)

    smart = []
    chance = []
    for record in records:
        a = step1._distance_to_heaven(record["smart"], goals, scales)
        b = step1._distance_to_heaven(record["random"], goals, scales)
        if not (math.isfinite(a) and math.isfinite(b)):
            continue
        smart.append(a)
        chance.append(b)
    return smart, chance


def trial_record(rows, label, budget=step5.BUDGET):
    """Everything `vs_random` was read off, for a winemaker who asks why.

    A dict: the verdict, how many paired trials were run, each arm's mean
    distance to heaven, how often the search won outright, the mean lead,
    the p-value and how many tastings the comparison itself cost.  Purely
    descriptive; `vs_random` does not depend on it.
    """
    if not rows or len(rows) < 3 or not budget or int(budget) <= 0:
        return {"verdict": "same", "trials": 0, "label_calls": 0,
                "reason": "not enough cellar to compare on"}

    records, calls = _trials(rows, label, int(budget))
    smart, chance = _score_trials(rows[0], records)

    if not smart:
        return {"verdict": "same", "trials": len(records),
                "label_calls": calls,
                "reason": "no goals to judge a tasting by"}

    # Smaller distance is better, so random minus smart is the search's lead.
    differences = [b - a for a, b in zip(smart, chance)]
    verdict, lead, p = _paired_test(differences)

    wins = sum(1 for d in differences if d > EPS)
    losses = sum(1 for d in differences if d < -EPS)

    return {
        "verdict": verdict,
        "trials": len(smart),
        "budget": int(budget),
        "smart_distance": float(np.mean(smart)),
        "random_distance": float(np.mean(chance)),
        "lead": lead,
        "p_value": p,
        "wins": wins,
        "losses": losses,
        "ties": len(differences) - wins - losses,
        "label_calls": calls,
    }


def vs_random(rows, label, budget=step5.BUDGET):
    """Are step5's picks better than spending the same tastings at random?

    Nine paired trials on 80% sub-cellars.  In each, step5's seeded
    upper-confidence search and a uniform random draw are each given
    `budget` tastings, and each is judged on the best batch it actually
    tasted -- step1's distance to the ideal corner of the goal space,
    measured on the panel's real numbers and on one scale shared by both
    arms.  The verdict comes from a two-sided paired sign-flip permutation
    test at 5%: 'better' or 'worse' only when the lead is bigger than
    re-signing the trials can produce, 'same' otherwise.

    'same' is also the answer when there is no cellar to compare on, no
    goal column to judge a tasting by, or no tastings allowed -- in each
    case the comparison was never run, and reporting a winner would be
    inventing one.
    """
    return trial_record(rows, label, budget)["verdict"]


# ---------------------------------------------------------------------------
# vs_baseline: better than always guessing the average?
# ---------------------------------------------------------------------------

def _mean_quality(train):
    """The off-the-shelf model: the mean Quality+ of the training batches.

    None when no training batch carries a score, in which case there is no
    baseline to beat and nothing to test.
    """
    if not train or len(train) < 2:
        return None

    names, _goals = step1._split_header(train[0])
    target = step2._target_index(names)
    if target is None:
        return None

    values = step1._column(train[1:], target)
    if not values:
        return None
    return float(np.mean(np.asarray(values, dtype=float)))


def _paired_errors(train, test):
    """(model errors, baseline errors) over the scored test batches.

    One pair per batch, in test order: the absolute error of step2.guess
    and the absolute error of always predicting the training mean.  A
    batch with no panel score is skipped -- there is nothing to be right
    or wrong about.
    """
    baseline = _mean_quality(train)
    if baseline is None or not test or len(test) < 2:
        return [], [], baseline

    names, _goals = step1._split_header(test[0])
    target = step2._target_index(names)
    if target is None:
        return [], [], baseline

    model_errors = []
    base_errors = []
    for row in test[1:]:
        if target >= len(row) or not step1._is_number(row[target]):
            continue
        truth = float(row[target])
        model_errors.append(abs(step2.guess(train, row) - truth))
        base_errors.append(abs(baseline - truth))
    return model_errors, base_errors, baseline


def baseline_record(train, test):
    """Everything `vs_baseline` was read off, for a winemaker who asks why.

    A dict: the verdict, the number of test batches compared, the mean
    absolute error of each model, the baseline's constant prediction, the
    mean lead in panel points, the p-value, and how often the forest was
    the closer of the two.  Purely descriptive; `vs_baseline` does not
    depend on it.
    """
    model_errors, base_errors, baseline = _paired_errors(train, test)

    if not model_errors:
        return {"verdict": "same", "batches": 0, "baseline": baseline,
                "reason": "no scored test batches to compare on"}

    model = np.asarray(model_errors, dtype=float)
    chance = np.asarray(base_errors, dtype=float)

    # Smaller error is better, so baseline minus model is the forest's lead.
    differences = chance - model
    verdict, lead, p = _paired_test(differences, seed=RANDOM_STATE + 1)

    wins = int(np.count_nonzero(differences > EPS))
    losses = int(np.count_nonzero(differences < -EPS))

    return {
        "verdict": verdict,
        "batches": len(model),
        "baseline": baseline,
        "model_mae": float(np.mean(model)),
        "baseline_mae": float(np.mean(chance)),
        "lead": lead,
        "p_value": p,
        "wins": wins,
        "losses": losses,
        "ties": len(model) - wins - losses,
    }


def vs_baseline(train, test):
    """Is step2.guess more accurate on `test` than the training mean?

    The comparison every model owes its user: against always predicting
    the mean Quality+ of the training batches, which is the standard
    off-the-shelf answer and the thing a model has to beat before it can
    claim to have learned anything.

    Both models are scored on the same held-out batches, one absolute
    error per batch, and the paired differences go through the same
    two-sided sign-flip permutation test at 5% that `vs_random` uses --
    sampled rather than enumerated, because a few hundred batches have
    more sign patterns than anyone needs to look at.  'better' or 'worse'
    only when the lead clears the test; 'same' otherwise, including when
    there is no scored test batch or no training score to average.
    """
    return baseline_record(train, test)["verdict"]


# ---------------------------------------------------------------------------
# convenience: both answers in plain English
# ---------------------------------------------------------------------------

def _verdict_phrase(verdict, better, worse, same):
    return {"better": better, "worse": worse}.get(verdict, same)


def report_random(rows, label, budget=step5.BUDGET):
    """A sentence or two about our picks against random tasting."""
    answer = trial_record(rows, label, budget)
    if not answer.get("trials"):
        return ("There was not enough to compare on, so we cannot say "
                "whether our picks beat random tasting.")

    head = ("Across {} paired trials of {} tastings each, our picks averaged "
            "{:.3f} from the ideal and random tasting averaged {:.3f} "
            "(smaller is better); we won {} of them."
            .format(answer["trials"], answer["budget"],
                    answer["smart_distance"], answer["random_distance"],
                    answer["wins"]))

    tail = _verdict_phrase(
        answer["verdict"],
        " That lead is bigger than luck can explain (p={:.3f}), so yes -- "
        "our picks are better.".format(answer["p_value"]),
        " Random tasting actually did better than we did (p={:.3f}); the "
        "search is not earning its keep on this cellar."
        .format(answer["p_value"]),
        " That is inside what luck can explain (p={:.3f}), so on this "
        "evidence we cannot claim to beat random tasting."
        .format(answer["p_value"]))
    return head + tail


def report_baseline(train, test):
    """A sentence or two about our scoring against the standard model."""
    answer = baseline_record(train, test)
    if not answer.get("batches"):
        return ("There were no scored batches held back, so we cannot say "
                "how our scoring compares.")

    head = ("On {} unseen batches we were off by {:.3f} points on average; "
            "always guessing the cellar average of {:.2f} would be off by "
            "{:.3f}.  We were the closer guess on {} of them."
            .format(answer["batches"], answer["model_mae"],
                    answer["baseline"], answer["baseline_mae"],
                    answer["wins"]))

    tail = _verdict_phrase(
        answer["verdict"],
        " That is a real improvement (p={:.4f}), worth {:.3f} points a batch."
        .format(answer["p_value"], answer["lead"]),
        " The plain average was the better model (p={:.4f}); our scoring is "
        "not pulling its weight.".format(answer["p_value"]),
        " The difference is inside what luck can explain (p={:.4f}), so our "
        "scoring is no better than the plain average."
        .format(answer["p_value"]))
    return head + tail


# ---------------------------------------------------------------------------
# demo / sanity check -- mirrors the stated workload
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        table = step1.load_csv(sys.argv[1])
        names, goals = step1._split_header(table[0])

        body = table[1:]
        cut = int(len(body) * 0.8)
        train = [table[0]] + body[:cut]
        test = [table[0]] + body[cut:]

        started = time.time()

        print("Cellar: {} batches, goals {}\n"
              .format(len(body), ", ".join(names[i] for i, _w in goals)))

        # --- are our picks better than random tasting?
        masked, label, stats = step5._hide_goals(table)
        answer = trial_record(masked, label, step5.BUDGET)
        call = vs_random(masked, label, step5.BUDGET)

        print("vs_random -> {}".format(answer["verdict"]))
        print("  paired trials            : {}".format(answer["trials"]))
        print("  tastings per arm, a trial : {}".format(answer["budget"]))
        print("  our picks, mean distance  : {:.4f}"
              .format(answer["smart_distance"]))
        print("  random,    mean distance  : {:.4f}"
              .format(answer["random_distance"]))
        print("  trials won / lost / tied  : {} / {} / {}"
              .format(answer["wins"], answer["losses"], answer["ties"]))
        print("  p-value                   : {:.4f}".format(answer["p_value"]))
        print("  tastings the check cost   : {}".format(answer["label_calls"]))
        print("  (a second call agrees: {})".format(call))
        print("  " + report_random(masked, label, step5.BUDGET))

        # --- is our scoring better than the standard model?
        evidence = baseline_record(train, test)
        print("\nvs_baseline -> {}".format(evidence["verdict"]))
        print("  trained on / tested on    : {} / {}"
              .format(len(train) - 1, evidence["batches"]))
        print("  our mean error            : {:.4f} points"
              .format(evidence["model_mae"]))
        print("  always-guess-{:.2f}        : {:.4f} points"
              .format(evidence["baseline"], evidence["baseline_mae"]))
        print("  batches won / lost / tied : {} / {} / {}"
              .format(evidence["wins"], evidence["losses"], evidence["ties"]))
        print("  p-value                   : {:.4f}".format(evidence["p_value"]))
        print("  (a second call agrees: {})".format(vs_baseline(train, test)))
        print("  " + report_baseline(train, test))

        print("\nboth checks took {:.1f} seconds".format(time.time() - started))
    else:
        print(__doc__)
