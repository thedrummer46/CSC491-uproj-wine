"""Step 10 of the winemaker's assistant.

Two questions about the assistant itself, and both of them are fair:

  "Are your picks for the panel any better than just tasting batches at
   random?"                                   -> vs_random(rows, label, 20)

  "How does your scoring stack up against a standard off-the-shelf
   model?"                                    -> vs_baseline(train, test)

Each answer is one word -- 'better', 'same' or 'worse' -- and each is
the answer to a statistical test, not to a single lucky run.

Input convention
----------------
`rows`, `train` and `test` are lists of lists.  Row 0 is the header
(strings); every later row holds numbers.  A column name ending in '+'
is a goal to maximize, one ending in '-' is a goal to minimize, anything
else is a lab reading.

vs_random() lives in step 5's world: the goal cells of `rows` are '?',
`label(row)` hands back that same batch with its goals filled in, and
every call to it is one tasting.  No single search is allowed more than
`budget` tastings.

vs_baseline() lives in step 2's world: `train` and `test` are both fully
scored, and nothing in `test` is ever used to predict.

What is being compared, and against what
----------------------------------------
vs_random -- step 5's choose() against the cellar's honest alternative:
    pour `budget` batches picked out of the hat and keep the best one.
    Both arms are scored the same way, by distance to heaven (high
    Quality+, low Alcohol-, combined root-mean-square, low is good), on
    one pooled yardstick built from every batch tasted anywhere in the
    trial, so neither arm is judged on a scale of its own making.

vs_baseline -- step 2's guess() against the standard thing to beat: the
    mean Quality+ of the training batches, predicted for every batch
    regardless.  That is the baseline every regression is reported
    against, and a model that cannot beat it has learned nothing.  The
    comparison is on absolute error per batch, because a point of score
    missed is what the cellar actually feels.

Why several runs
----------------
A single comparison of two numbers says nothing: choose() could have
landed on a good barrel, or the hat could have.  So vs_random draws a
random sub-cellar, runs both arms on that same sub-cellar, and records
the pair -- then does it again.  Pairing within a sub-cellar removes the
luck of the draw that both arms share (a sub-cellar with no good wine in
it is hard for everybody), which is what makes a handful of replicates
enough to decide anything.

The verdict is a paired two-sided 95% t test on the replicate
differences, using step 3's critical values: 'better' or 'worse' only
when the gap is larger than the scatter between replicates can explain,
and 'same' otherwise.  'same' is a real answer here -- with 20 tastings
out of a few hundred barrels, random sampling is not a weak opponent.

vs_baseline needs no replication: it already has one difference per test
batch, so the paired test runs straight over those (320 of them on the
usual split, where the normal approximation is sound).

Honest notes on the design
--------------------------
  * choose() is deterministic, so running it twice on the same cellar
    gives the same answer twice.  The variation across replicates comes
    from the sub-cellar draw -- which is a real source of variation, the
    cellar being one sample of the wine this estate makes.

  * choose() may stop early, and is not given back the tastings it saved;
    the random arm always spends the whole budget.  That handicap is
    deliberate: the winemaker asked about the picks as the assistant
    actually makes them.

  * A batch is never paid for twice.  The same barrel turning up in two
    replicates is one tasting, cached, because the panel does not forget
    a wine between runs.  Each individual search is still capped at
    `budget` distinct batches.

Cost
----
vs_baseline is one guess() per test batch -- one early-abandoned scan of
the training rows each, a few seconds for a 320-row test set.  vs_random
is `REPS` runs of step 5's search over a sub-cellar of at most SUB_MAX
batches, a second or two apiece, and it stops adding replicates once
TIME_BUDGET seconds have gone (never below MIN_REPS), so a slow laptop
gets a smaller trial rather than a missed deadline.  A whole split lands
in well under the 90 seconds allowed.  Only the Python standard library
is used.
"""

import math
import random
import sys
import time

import step1
import step2
import step3
import step5

# The panel's capacity for the month, as in step 5.
BUDGET = step5.BUDGET

# How many paired runs vs_random tries for, and the fewest it will settle
# for when the clock is against it.
REPS = 9
MIN_REPS = 4

# Batches in one sub-cellar.  Smaller than the whole record on purpose:
# it is what gives the two arms something to differ about from replicate
# to replicate, and it keeps each run quick.
SUB_MAX = 400

# Seconds vs_random may spend on replicates before it stops adding them.
TIME_BUDGET = 45.0

SEED = step2.SEED

# A difference smaller than this is arithmetic noise, not an effect.
MIN_EFFECT = 1e-9


# ------------------------------------------------------------------ test --

def _ttest(diffs):
    """(mean difference, standard error, t, degrees of freedom).

    Paired: each entry of `diffs` is one replicate's (ours - theirs), so
    whatever both arms faced together has already cancelled out.
    """
    n = len(diffs)
    if n == 0:
        return 0.0, 0.0, 0.0, 0.0
    mean = sum(diffs) / n
    if n < 2:
        return mean, 0.0, 0.0, 0.0

    var = sum((d - mean) ** 2 for d in diffs) / (n - 1.0)
    df = float(n - 1)
    if var <= 0.0:
        # every replicate gave the identical difference: either no effect
        # at all, or one with no scatter to explain it away
        if abs(mean) <= MIN_EFFECT:
            return mean, 0.0, 0.0, df
        return mean, 0.0, math.copysign(float("inf"), mean), df

    se = math.sqrt(var / n)
    return mean, se, mean / se, df


def _call(diffs):
    """'better', 'same' or 'worse' from paired differences where low is good.

    `diffs` holds ours minus theirs on a scale where smaller is better
    (distance to heaven, or error), so a mean below zero is a win for us.
    The verdict is only named when a two-sided 95% paired t test clears.
    """
    if len(diffs) < 2:
        return "same"
    mean, _se, t, df = _ttest(diffs)
    if abs(mean) <= MIN_EFFECT:
        return "same"
    if abs(t) < step3._critical(df):
        return "same"                     # inside the replicate scatter
    return "better" if mean < 0.0 else "worse"


def _signs(diffs):
    """(replicates we won, replicates we lost, replicates that tied)."""
    wins = sum(1 for d in diffs if d < -MIN_EFFECT)
    losses = sum(1 for d in diffs if d > MIN_EFFECT)
    return wins, losses, len(diffs) - wins - losses


# ---------------------------------------------------------------- tasting --

class _Taster(object):
    """label() with a memory, so one barrel is never paid for twice.

    Each distinct batch costs one call to the winemaker's label(); asking
    again returns the tasting note already taken.  A copy of the filled-in
    sheet is kept, so a label() that writes into the row in place and one
    that returns a fresh row both behave the same from here on.
    """

    def __init__(self, label):
        self._label = label
        self._seen = {}
        self.calls = 0

    def ask(self, row):
        key = id(row)
        hit = self._seen.get(key)
        if hit is not None and hit[0] is row:
            return hit[1]                 # already tasted this month
        got = self._label(row)
        if got is None:
            got = row                     # a label() that fills in place
        full = list(got)
        self.calls += 1
        self._seen[key] = (row, full)
        return full

    def tasted(self):
        """Every filled-in sheet seen so far, in no particular order."""
        return [full for _row, full in self._seen.values()]


def _subcellar(data, rng, cap):
    """A random slice of the cellar for one replicate.

    Sampling without replacement, so no barrel appears twice and both
    arms face exactly the same batches.  When the record is smaller than
    the cap the whole of it is used, shuffled, which still varies the
    tie-breaking and the kernel's length-scale sample from run to run.
    """
    n = len(data)
    if n <= cap:
        sub = list(data)
        rng.shuffle(sub)
        return sub
    return [data[i] for i in rng.sample(range(n), cap)]


def _random_pick(sub, taster, rng, budget, goals):
    """The best of `budget` batches pulled out of the hat.

    The best is chosen the same way choose() chooses its own -- nearest
    heaven on the tasting record in hand -- so the two arms differ only
    in which batches they poured.
    """
    count = min(int(budget), len(sub))
    if count < 1:
        return None
    picks = rng.sample(range(len(sub)), count)
    poured = [taster.ask(sub[i]) for i in picks]
    return step5._best(poured, goals)


# -------------------------------------------------------------- vs_random --

def _vs_random(rows, label, budget):
    """(verdict, details) for choose() against random tasting."""
    info = {"reps": 0, "ours": [], "theirs": [], "diffs": [],
            "calls": 0, "mean": 0.0, "t": 0.0, "df": 0.0,
            "wins": 0, "losses": 0, "ties": 0, "seconds": 0.0}

    if not rows or len(rows) < 2:
        return "same", info
    header = rows[0]
    data = list(rows[1:])
    goals, _readings = step1._split_columns([str(s).strip() for s in header])
    if not goals or len(data) < 2:
        return "same", info               # nothing to search for

    budget = int(budget)
    if budget < 1:
        return "same", info               # no tastings: both arms learn nothing
    if budget > len(data):
        budget = len(data)

    taster = _Taster(label)
    rng = random.Random(SEED)
    began = time.time()
    pairs = []

    while len(pairs) < REPS:
        if len(pairs) >= MIN_REPS and time.time() - began > TIME_BUDGET:
            break                         # a smaller trial beats a late one
        sub = _subcellar(data, rng, SUB_MAX)
        mine = step5.choose([header] + sub, taster.ask, budget)
        theirs = _random_pick(sub, taster, rng, budget, goals)
        if mine is None or theirs is None:
            break
        pairs.append((mine, theirs))

    info["calls"] = taster.calls
    info["seconds"] = time.time() - began
    if not pairs:
        return "same", info

    # One yardstick for everybody, built from every batch tasted in the
    # trial, so neither arm is scored on a scale it chose itself.
    lohi = step5._ranges(taster.tasted(), goals)
    ours = [step5._d2h(mine, goals, lohi) for mine, _t in pairs]
    theirs = [step5._d2h(other, goals, lohi) for _m, other in pairs]
    diffs = [a - b for a, b in zip(ours, theirs)]

    mean, _se, t, df = _ttest(diffs)
    wins, losses, ties = _signs(diffs)
    info.update({"reps": len(pairs), "ours": ours, "theirs": theirs,
                 "diffs": diffs, "mean": mean, "t": t, "df": df,
                 "wins": wins, "losses": losses, "ties": ties})
    return _call(diffs), info


def vs_random(rows, label, budget=BUDGET):
    """Are choose()'s picks better than tasting at random?

    'better' if the batch choose() hands back is nearer heaven -- higher
    Quality+, lower Alcohol- -- than the best of `budget` batches pulled
    out of the hat; 'worse' if it is further; 'same' if the gap is inside
    what the luck of the draw explains.

    Both arms are run on several random sub-cellars and compared pair by
    pair on those same sub-cellars, and the verdict comes from a paired
    two-sided 95% t test on the differences.  No single search tastes
    more than `budget` batches.
    """
    verdict, _info = _vs_random(rows, label, budget)
    return verdict


# ------------------------------------------------------------ vs_baseline --

def _vs_baseline(train, test):
    """(verdict, details) for guess() against always saying the mean."""
    info = {"n": 0, "ours": 0.0, "theirs": 0.0, "mean": 0.0, "t": 0.0,
            "df": 0.0, "wins": 0, "losses": 0, "ties": 0, "baseline": None,
            "seconds": 0.0}

    if not train or len(train) < 2 or not test or len(test) < 2:
        return "same", info

    header = [str(s).strip() for s in train[0]]
    goals, _readings = step1._split_columns(header)
    target = step2._target_index(header, goals)
    if target is None:
        # the training header does not name the score; try the test header
        theads = [str(s).strip() for s in test[0]]
        target = step2._target_index(theads, step1._split_columns(theads)[0])
    if target is None:
        return "same", info               # no score to be accurate about

    ys = step1._column(train[1:], target)
    if not ys:
        return "same", info
    base = sum(ys) / len(ys)              # the off-the-shelf answer
    info["baseline"] = base

    began = time.time()
    diffs = []
    ours = 0.0
    theirs = 0.0
    for row in test[1:]:
        actual = step1._value(row, target)
        if actual is None:
            continue                      # an unscored batch cannot be marked
        mine = abs(step2.guess(train, row) - actual)
        flat = abs(base - actual)
        ours += mine
        theirs += flat
        diffs.append(mine - flat)
    info["seconds"] = time.time() - began

    n = len(diffs)
    if n < 2:
        return "same", info

    mean, _se, t, df = _ttest(diffs)
    wins, losses, ties = _signs(diffs)
    info.update({"n": n, "ours": ours / n, "theirs": theirs / n,
                 "mean": mean, "t": t, "df": df,
                 "wins": wins, "losses": losses, "ties": ties})
    return _call(diffs), info


def vs_baseline(train, test):
    """Is guess() more accurate on `test` than always saying the mean?

    The off-the-shelf model is the one every regression is reported
    against: predict the mean Quality+ of the training batches for every
    batch, whatever its lab sheet says.  Each test batch gives one
    absolute error from each method, and the verdict is a paired
    two-sided 95% t test on those per-batch differences -- 'better' when
    guess() errs by less, 'worse' when it errs by more, 'same' when the
    difference is inside the batch-to-batch scatter.

    Nothing in `test` is used to predict, and test batches with no
    recorded score are skipped; with nothing to mark, the answer is
    'same'.
    """
    verdict, _info = _vs_baseline(train, test)
    return verdict


# -------------------------------------------------------------------- CLI --

def main(argv):
    if len(argv) != 2:
        print("usage: python step10.py data.csv")
        return 1

    rows = step1.load_csv(argv[1])
    header = rows[0]
    train, test = step2._split(rows)
    goals, _readings = step1._split_columns([str(s).strip() for s in header])
    if not goals:
        print("no goal columns ('+' / '-') in %s" % argv[1])
        return 1

    began = time.time()
    print("train %d batches, test %d batches" % (len(train) - 1, len(test) - 1))

    # --- the scoring, against the standard thing to beat -----------------
    verdict, info = _vs_baseline(train, test)
    print("\nguess() against always predicting the training mean:")
    if info["baseline"] is None or not info["n"]:
        print("  (nothing to mark)")
    else:
        print("  baseline is Quality+ %.3f for every batch" % info["baseline"])
        print("  mean error, guess()      %.3f" % info["ours"])
        print("  mean error, the mean     %.3f" % info["theirs"])
        print("  paired difference        %+.3f per batch (t = %.2f, df = %.0f,"
              " 95%% bar %.2f)"
              % (info["mean"], info["t"], info["df"],
                 step3._critical(info["df"])))
        print("  better on %d of %d batches, worse on %d, level on %d"
              % (info["wins"], info["n"], info["losses"], info["ties"]))
        print("  %d batches marked in %.2f seconds" % (info["n"],
                                                       info["seconds"]))
    print("\n  vs_baseline(train, test) -> %s" % verdict)

    # --- the picks, against tasting out of the hat -----------------------
    masked, truth, _g = step5._mask(train)
    tally = [0]
    label = step5._labeller(truth, tally)
    verdict, info = _vs_random(masked, label, BUDGET)

    print("\nchoose() against %d random tastings, %d paired runs:"
          % (BUDGET, info["reps"]))
    if not info["reps"]:
        print("  (no runs completed)")
    else:
        print("  %-5s %-12s %-12s %s" % ("run", "choose()", "random", "gap"))
        for pos in range(info["reps"]):
            print("  %-5d %-12.3f %-12.3f %+.3f"
                  % (pos + 1, info["ours"][pos], info["theirs"][pos],
                     info["diffs"][pos]))
        print("  mean distance to heaven, choose()  %.3f"
              % (sum(info["ours"]) / info["reps"]))
        print("  mean distance to heaven, random    %.3f"
              % (sum(info["theirs"]) / info["reps"]))
        print("  paired difference  %+.3f (t = %.2f, df = %.0f, 95%% bar %.2f)"
              % (info["mean"], info["t"], info["df"],
                 step3._critical(info["df"])))
        print("  choose() nearer heaven in %d runs, further in %d, level in %d"
              % (info["wins"], info["losses"], info["ties"]))
        print("  %d distinct batches tasted (%d calls to label())"
              % (info["calls"], tally[0]))
        print("  %d runs in %.2f seconds" % (info["reps"], info["seconds"]))
    print("\n  vs_random(rows, label, %d) -> %s" % (BUDGET, verdict))

    print("\nwhole split in %.2f seconds" % (time.time() - began))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
