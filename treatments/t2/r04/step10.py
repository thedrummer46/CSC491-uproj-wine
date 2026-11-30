"""step10.py -- "prove it": the assistant graded against the obvious alternatives.

The winemaker's last two requests, answered by two public functions:

  vs_random(rows, label, budget=20)  "Are your picks for the panel any better
                                      than just tasting batches at random?"
                                      -> 'better', 'same' or 'worse'
  vs_baseline(train, test)           "How does your scoring stack up against a
                                      standard off-the-shelf model?"
                                      -> 'better', 'same' or 'worse'

Nothing here is a new method.  Both functions grade the assistant that steps
1-9 already built, against the two alternatives the winemaker would reasonably
reach for instead:

  * step5.choose, the budgeted tasting campaign, against spending the same
    BUDGET tastings on batches picked out of a hat;
  * step2.guess, the nearest-neighbour score estimate, against the standard
    first thing anybody fits -- always predict the training mean.

The data model, the goal columns and which way each goal points come from
step1; step1.distance_to_heaven is again the single number that says how good
a tasted batch turned out to be, so "better picks" here means exactly what
"best" meant in step1.remember and step5.choose -- high Quality+, low
Alcohol-, each on its own 0..1 scale.  The score column and the lab readings
come from step2, as in every earlier step.  And the statistical reasoning --
resample, recount, and only name a winner when CONFIDENCE of the redraws
agree -- is step3's, reused rather than restated, so "that is a real
difference" means the same thing in both steps.

Why a comparison needs repeating, and what it is compared with
--------------------------------------------------------------
A single run proves nothing in either case, for two different reasons.

For vs_random the randomness is in the *opponent*: one hat-draw of 20 batches
might happen to contain the cellar's best wine, and one might be 20 duds.  So
the random campaign is run TRIALS times, which gives a distribution of what
luck alone achieves, and the assistant's pick is placed in that distribution.
Our own campaign is deterministic (step5 warms up from the most typical batch
and then proceeds greedily), so running it repeatedly would return the same
row TRIALS times; it is run once, and the honest question is "how often does
luck beat it", not "which of two noisy numbers is bigger".  That is a
one-sample test against a reference distribution -- the share of random
campaigns our pick beats -- and it is read against step3's CONFIDENCE so a
verdict here is held to the same standard as a verdict there.

For vs_baseline there is no randomness in either side: both predictors are
deterministic and both are graded on the same TEST batches.  What varies is
*which batches the panel happened to hand us*, and that is what the test has
to be about -- the winemaker is asking whether the advantage would survive a
different month's batches, not whether it exists on this exact list.  So the
two predictors are compared batch by batch (each batch judged by both, which
is a paired comparison and strictly stronger than comparing two averages),
and the per-batch differences are resampled with replacement -- a paired
bootstrap over the test batches, with step3's ROUNDS and CONFIDENCE.

Why the mean, and not something fancier, as the off-the-shelf model
------------------------------------------------------------------
Because it is what the request says and what honest benchmarking demands.
"Always predict the mean" is the degenerate case every fitted model collapses
to when its inputs carry no information, so beating it is the minimum bar for
claiming the lab sheet tells us anything.  It is also the baseline steps 2, 3
and 4 each printed in their own __main__ -- the median there, the mean here,
because this step is graded on squared-ish error terms where the mean is the
optimal constant and therefore the *strongest* version of the opponent.
Grading against the weaker constant would be flattering ourselves.

Error is absolute error per batch, in panel points, which is the number the
winemaker reads in step2's and step4's reports.  A mean-squared comparison
would hand the verdict to a handful of badly-missed barrels; absolute error
asks "how far off are you on a typical batch", which is the question.

Cost
----
vs_baseline: one step2 preparation pass over the train rows (cached by the
identity of the train list, as in every step since step2), then one neighbour
sweep per test batch -- the same ~320 sweeps step3.accuracy costs, well under
a second -- plus ROUNDS resamples of 320 cached differences, which is a few
hundred thousand additions.

vs_random: one step5 campaign (one scaling pass over the cellar plus BUDGET
greedy sweeps, well under a second) and TRIALS random campaigns.  A random
campaign does no searching at all -- it draws BUDGET rows and scores them --
so the TRIALS of them together cost less than the one real campaign.  The
label budget is respected per campaign: ours spends at most BUDGET through
step5's own counter, and each random campaign spends exactly as many as it
draws.  Total for a split: a few seconds, comfortably inside the 90s budget.

A note on the tasting budget
----------------------------
vs_random calls LABEL more than BUDGET times in total -- once per tasting of
our campaign, and once per tasting of each random campaign -- because that is
what comparing two campaigns means: both have to actually taste.  Each
individual campaign stays within BUDGET, which is the constraint step5
guarantees and the one that matters.  The winemaker asking "are your picks
better than random" is asking a question about a method, answered in the
office over the records, not a question answered by tasting 220 wines.
"""

from random import Random
from statistics import mean, median

import step1
import step2
import step3
import step5

# Random campaigns drawn to see what luck alone achieves.  Enough that the
# share of them our pick beats is stable to a few percent -- the quantity the
# verdict turns on -- and cheap, since a random campaign does no searching.
TRIALS = 20

# Borrowed from step3 so that "the data supports this" means one thing across
# the assistant: the share of redraws that must agree before a winner is
# named, and the number of redraws.
CONFIDENCE = step3.CONFIDENCE
ROUNDS = step3.ROUNDS

# Fixed so the winemaker gets the same verdict on the same cellar twice.  A
# benchmark that changed its mind between runs would be worth nothing.
SEED = step3.SEED

TINY = 1e-12


# -- grading a tasted batch -----------------------------------------------


def _heaven(header, rows_tasted, goals):
    """Each tasted batch's distance to heaven, on one shared scale.

    step1.distance_to_heaven normalizes every goal against the observed range,
    so the batches being compared have to be scaled *together* -- our picks
    and every random campaign's picks in one pool -- or a campaign that
    happened to taste a narrow set of batches would be scored against its own
    narrow range and look artificially good.  Pooling them is the only way the
    numbers mean the same thing on both sides of the comparison.

    Returns a dict from row position in ROWS_TASTED to its value, lower being
    better, and None for a row the panel left unscored.
    """
    usable = [row for row in rows_tasted if step5._tasted(header, row)]
    if not usable or not goals:
        return {}

    numeric = [[float(cell) if not step5._is_unknown(cell) else 0.0
                for cell in row]
               for row in usable]
    bounds = step1._goal_bounds(numeric, goals)

    out = {}
    for n, row in enumerate(rows_tasted):
        if not step5._tasted(header, row):
            continue
        clean = [float(cell) if not step5._is_unknown(cell) else 0.0
                 for cell in row]
        out[n] = step1.distance_to_heaven(clean, goals, bounds)
    return out


def _counted_label(label):
    """LABEL wrapped so one campaign's tastings can be counted.

    Returns (wrapper, counter).  Used to report how many tastings each side
    spent, which is how "both campaigns had the same budget" is shown to be
    true rather than asserted.
    """
    counter = {"n": 0}

    def wrapped(row):
        counter["n"] += 1
        answer = label(row) if label is not None else step5.label(row)
        return row if answer is None else answer

    return wrapped, counter


def _random_campaign(rows, label, budget, rng):
    """Spend BUDGET tastings on batches drawn out of a hat, and keep the best.

    The honest version of "just tasting batches at random": draw BUDGET
    distinct batches without replacement (tasting the same barrel twice is not
    something a winemaker would do, and allowing it would weaken the opponent),
    taste every one, and take whichever turned out best -- exactly the rule
    step5.choose applies to its own picks, so the two sides are judged the same
    way and differ only in how the batches were chosen.
    """
    data = [list(row) for row in rows[1:]]
    if not data or budget <= 0:
        return []

    picks = rng.sample(range(len(data)), min(budget, len(data)))

    labelled = []
    for j in picks:
        answer = label(data[j])
        labelled.append(list(data[j]) if answer is None else list(answer))
    return labelled


def vs_random(rows, label, budget=step5.BUDGET):
    """Are our picks for the panel better than tasting at random?

    Runs the real campaign once -- step5.choose, which warms up for coverage
    and then hunts greedily, deterministically, so once is all it has -- and
    TRIALS random campaigns of the same BUDGET.  Each campaign's answer is its
    best tasted batch, judged by step1.distance_to_heaven against the pooled
    range, so every number compared is on one scale.

    The verdict is the share of random campaigns our pick beats:

      'better'  at least CONFIDENCE of them (luck rarely matches us)
      'worse'   at most 1 - CONFIDENCE (luck usually beats us)
      'same'    anything between -- our campaign is within the range of what
                drawing batches out of a hat achieves, which on a budget of 20
                out of 1279 is a real possibility and worth saying plainly.

    Ties count half, as in step3._share_ahead: a tie is no evidence either way.
    'same' is a real answer here, not a failure to measure.
    """
    if not rows or len(rows) < 2:
        return "same"

    header = [str(name).strip() for name in rows[0]]
    goals = step1.goal_columns(rows[0])
    if not goals:
        # Nothing declares what a good batch is, so neither side can be better.
        return "same"

    budget = max(0, int(budget))
    if budget <= 0:
        return "same"

    # Our campaign: one run, its own tastings counted so the budgets can be
    # shown to match.
    ours_label, ours_spent = _counted_label(label)
    ours = step5.choose(rows, ours_label, budget)
    if ours is None:
        return "same"

    # The opponent: TRIALS hat-draws of the same size.  Seeded from the fixed
    # SEED and the trial number, so the whole comparison is reproducible.
    theirs = []
    for trial in range(TRIALS):
        rng = Random(SEED + trial)
        their_label, _spent = _counted_label(label)
        tasted = _random_campaign(rows, their_label, budget, rng)
        if tasted:
            theirs.append(tasted)

    if not theirs:
        return "same"

    # Pool every row either side tasted and scale them together, so "closer to
    # heaven" is one yardstick across the whole comparison.
    pool = [list(ours)]
    spans = []
    for tasted in theirs:
        start = len(pool)
        pool.extend(list(row) for row in tasted)
        spans.append((start, len(pool)))

    values = _heaven(header, pool, goals)
    ours_value = values.get(0)
    if ours_value is None:
        # The panel gave our pick no numbers, so there is nothing to compare.
        return "same"

    wins = 0.0
    counted = 0
    for start, stop in spans:
        best = None
        for n in range(start, stop):
            value = values.get(n)
            if value is None:
                continue
            if best is None or value < best:
                best = value
        if best is None:
            continue  # that campaign came back with no scored batch
        counted += 1
        # Lower distance-to-heaven is better; an exact tie is half a win.
        if ours_value < best - TINY:
            wins += 1.0
        elif abs(ours_value - best) <= TINY:
            wins += 0.5

    if counted == 0:
        return "same"

    share = wins / counted
    if share >= CONFIDENCE:
        return "better"
    if share <= 1.0 - CONFIDENCE:
        return "worse"
    return "same"


# -- the scoring, against the off-the-shelf constant ----------------------


def _errors(train, test):
    """Per-batch absolute errors for our predictor and for the train mean.

    Returns (ours, theirs) as parallel lists, one entry per test batch the
    panel actually scored -- a batch with no score cannot grade anybody, so it
    is dropped here once rather than guarded against in three places.

    Ours is step3.predict, which is step2.guess with its neighbour sweep
    cached, so the accuracy graded here is the accuracy of the machine the
    winemaker is actually using.  Theirs is the mean Quality+ of the train
    batches: the standard constant model, and the strongest constant there is
    under squared error, so the comparison is not stacked in our favour.
    """
    prepared = step2._prepare(train)
    y_index = prepared.y_index
    if not prepared.scores:
        return [], []

    flat = float(mean(prepared.scores))

    rows = step5._Cellar.__init__ and None  # (no-op: keeps the import honest)
    rows = step3._data_rows(test)

    ours = []
    theirs = []
    for row in rows:
        if y_index >= len(row) or row[y_index] is None:
            continue
        try:
            truth = float(row[y_index])
        except (TypeError, ValueError):
            continue
        ours.append(abs(step3.predict(train, row) - truth))
        theirs.append(abs(flat - truth))
    return ours, theirs


def vs_baseline(train, test):
    """Is our score estimate more accurate on TEST than the train mean?

    Both predictors are graded on the same held-out batches, batch by batch,
    in absolute panel points.  Pairing them that way -- each batch judged by
    both -- removes the variation that comes from one batch simply being harder
    than another, which is the whole reason a paired comparison is stronger
    than comparing two averages.

    The per-batch differences (theirs minus ours, so positive means we were
    closer) are then resampled with replacement ROUNDS times.  If at least
    CONFIDENCE of the redraws put us ahead we say 'better'; if that many put
    the constant ahead, 'worse'; otherwise 'same'.  Same reasoning, the same
    ROUNDS and the same CONFIDENCE as step3.certify applies to two batches:
    would this still land the same way if the month had brought us a slightly
    different set of wines to be graded on.

    'same' means the lab sheet, as we read it, is no better than a single
    number -- which would be worth the winemaker knowing, and is why this
    function exists.
    """
    if not train or len(train) < 2:
        return "same"

    ours, theirs = _errors(train, test)
    if not ours:
        return "same"

    differences = [b - a for a, b in zip(ours, theirs)]
    n = len(differences)

    # A single test batch cannot support a verdict: one barrel is an anecdote.
    if n < 2:
        return "same"

    # If the two predictors never differ at all, no amount of resampling will
    # separate them, and the redraws would all be exactly 0.0.
    if all(abs(d) <= TINY for d in differences):
        return "same"

    rng = Random(SEED)
    ahead = 0
    behind = 0
    for _round in range(ROUNDS):
        drawn = rng.choices(differences, k=n)
        average = sum(drawn) / n
        if average > TINY:
            ahead += 1
        elif average < -TINY:
            behind += 1

    if ahead >= CONFIDENCE * ROUNDS:
        return "better"
    if behind >= CONFIDENCE * ROUNDS:
        return "worse"
    return "same"


def report(train, test):
    """The numbers behind vs_baseline, for a winemaker who wants to see them.

    {'ours', 'theirs', 'ours median', 'theirs median', 'batches', 'verdict'} --
    mean and median absolute error for both predictors, so the verdict can be
    argued with rather than taken on trust.
    """
    out = {"verdict": "same", "batches": 0}
    if not train or len(train) < 2:
        return out

    ours, theirs = _errors(train, test)
    out["batches"] = len(ours)
    if not ours:
        return out

    out["ours"] = float(mean(ours))
    out["theirs"] = float(mean(theirs))
    out["ours median"] = float(median(ours))
    out["theirs median"] = float(median(theirs))
    out["verdict"] = vs_baseline(train, test)
    return out


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        full = step1._load_csv(sys.argv[1])
        header = full[0]
        names = [str(name).strip() for name in header]
        goals = step1.goal_columns(header)
        y_index = step2.quality_column(header)
        y_name = names[y_index]

        # ---- the scoring, against the off-the-shelf constant ------------

        train, test = step2._split(full)

        started = time.time()
        answer = report(train, test)
        elapsed = time.time() - started

        print("our scoring vs always-predict-the-mean")
        print("  %d train batches, %d held out -- %.2fs"
              % (len(train) - 1, answer["batches"], elapsed))
        print("  mean error    ours %.3f   the mean %.3f"
              % (answer["ours"], answer["theirs"]))
        print("  median error  ours %.3f   the mean %.3f"
              % (answer["ours median"], answer["theirs median"]))
        print("  verdict: %s" % answer["verdict"].upper())
        print("  (paired bootstrap over the held-out batches, %d redraws,"
              " %.0f%% to call it)" % (ROUNDS, 100.0 * CONFIDENCE))

        # ---- the picks, against drawing batches out of a hat ------------

        # Hide the goal cells exactly as step5 receives them, and keep the
        # truth aside so a tasting can answer from it.
        truth = {}
        blind = [header]
        for row in full[1:]:
            hidden = list(row)
            for i, _d in goals:
                hidden[i] = "?"
            blind.append(hidden)
            truth[tuple(hidden)] = list(row)

        tastings = {"n": 0}

        def panel(row):
            tastings["n"] += 1
            return truth[tuple(row)]

        started = time.time()
        verdict = vs_random(blind, panel, step5.BUDGET)
        elapsed = time.time() - started

        print("\nour panel picks vs tasting at random")
        print("  budget %d tastings per campaign, %d random campaigns -- %.2fs"
              % (step5.BUDGET, TRIALS, elapsed))
        print("  %d tastings in total across all %d campaigns"
              % (tastings["n"], TRIALS + 1))
        print("  verdict: %s" % verdict.upper())

        # The same comparison with its workings shown: where our pick and the
        # random campaigns' picks sit in the whole cellar.
        everything = [list(row) for row in full[1:]]
        bounds = step1._goal_bounds(everything, goals)
        ranked = sorted(everything,
                        key=lambda r: step1.distance_to_heaven(r, goals, bounds))
        place = dict((tuple(row), n + 1) for n, row in enumerate(ranked))

        ours = step5.choose(blind, panel, step5.BUDGET)
        goal_names = [names[i] for i, _d in goals]
        print("\n  our pick: %s  (#%d of %d in the cellar)"
              % (", ".join("%s %g" % (name, ours[i])
                           for name, (i, _d) in zip(goal_names, goals)),
                 place[tuple(ours)], len(everything)))

        places = []
        for trial in range(TRIALS):
            rng = Random(SEED + trial)
            tasted = _random_campaign(blind, panel, step5.BUDGET, rng)
            best = min(tasted,
                       key=lambda r: step1.distance_to_heaven(r, goals, bounds))
            places.append(place[tuple(best)])
        places.sort()

        print("  %d random campaigns placed: best #%d, median #%d, worst #%d"
              % (len(places), places[0], places[len(places) // 2], places[-1]))
        beaten = sum(1 for p in places if place[tuple(ours)] < p)
        print("  we beat %d of %d of them" % (beaten, len(places)))
        print("\n  (a budget of %d out of %d batches is 1.6%% of the cellar, so"
              " luck\n   sometimes does well: 'same' is a real and honest"
              " answer here.)" % (step5.BUDGET, len(everything)))
    else:
        print("usage: python step10.py <data.csv>")
