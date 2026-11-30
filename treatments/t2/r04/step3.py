"""step3.py -- "is that a real difference?" and "how often are you right?"

Two more requests from the winemaker, two public functions:

  certify(train, a, b)   "When you say batch A will beat batch B, tell me
                          whether that's a real difference or just tasting
                          noise."  -> 'A', 'B' or 'same'
  accuracy(train, test)  "How often are your score estimates right on
                          batches you've never seen before?" -> share in 0..1

Both sit on top of step2's predictor, so the verdicts and the scoreboard
describe the same machine the winemaker is already using: step2.guess finds
the handful of past batches whose lab sheet looks most like the new one and
averages what the panel gave them.

What "just tasting noise" means here
------------------------------------
A prediction for one batch is an average of real panel scores from a few
similar past batches.  Those scores already carry every wobble the winemaker
cares about: the same wine scored 5 by one sitting and 6 by the next, one
barrel in a group that nobody liked.  So the honest question is not "are the
two averages different" but "would they still land the same way if we had
happened to pull a slightly different handful of similar batches".

That is answered by resampling: draw the neighbours again, with replacement
and with the same closeness weights step2 uses, re-average, and see how often
A still comes out ahead of B.  ROUNDS redraws give a distribution of plausible
scores per batch; if at least CONFIDENCE of all the pairings agree on a
winner, the gap survives the noise and we name it, otherwise 'same'.

No extra error term is bolted on top of that spread.  The neighbour scores are
the panel's own numbers, so their variation *is* the tasting noise -- adding a
separate residual term on top would count the same uncertainty twice and make
every pair look identical.  (noise_level() below reports that residual
separately, for the winemaker who wants the number.)

Cost
----
step2's per-train-set preparation is cached and reused, and the expensive part
per batch -- the sweep that finds its neighbours, plus its ROUNDS redraws -- is
cached by batch as well.  The 500 pairs are drawn from the same 320 test
batches, so they cost ~320 sweeps, not 1000: a few hundred rows times a dozen
columns, a few seconds for the whole split.  Comparing two cached
distributions is a binary search per redraw, microseconds.
"""

from bisect import bisect_left, bisect_right
from math import floor
from random import Random
from statistics import mean, median

import step1
import step2

# Redraws of the neighbour set per batch.  Enough that the share crossing the
# CONFIDENCE line is stable to a few tenths of a percent, cheap enough that
# every test batch can have its own.
ROUNDS = 400

# Share of redraws that must agree before we name a winner.  One-sided: "A
# will beat B" is a directional claim, so 95% of the redraws putting A ahead
# is the bar, and anything less confident is reported as 'same'.
CONFIDENCE = 0.95

# Fixed so the winemaker gets the same verdict on the same two batches twice.
SEED = 20260401

# An exact lab-sheet match has distance 0; give it an enormous but finite
# weight rather than dividing by zero, so it dominates its redraws.
TINY = 1e-12


def _better_is_higher(header):
    """Does a bigger number on the panel's column mean a better batch?

    The panel's column is the maximized goal ("Quality+"), so normally yes.
    A header that marks its score column with "-" instead flips the verdict.
    """
    i = step2.quality_column(header)
    for j, direction in step1.goal_columns(header):
        if j == i:
            return direction > 0
    return True


# One entry per train set: (train, step2's prepared view, neighbour cache,
# redraw cache).  Keyed by identity like step2's own cache, and the train
# object is kept in the value so a recycled id() can be detected.
_sessions = {}


def _session(train):
    key = id(train)
    entry = _sessions.get(key)
    if entry is None or entry[0] is not train:
        entry = (train, step2._prepare(train), {}, {}, _better_is_higher(train[0]))
        _sessions[key] = entry
    return entry


def _scan(prepared, target, skip=None):
    """The step2.NEIGHBOURS closest train batches to one lab sheet.

    Returns [(squared distance, panel score)], closest first.  `skip` leaves
    one train row out, which is what noise_level needs to grade the predictor
    on a batch it has not already memorized.
    """
    k = min(step2.NEIGHBOURS, len(prepared.points))
    if k <= 0:
        return []

    best = []  # kept sorted, length <= k
    worst = float("inf")
    for j, (point, score) in enumerate(zip(prepared.points, prepared.scores)):
        if j == skip:
            continue
        d = step2._squared_distance(target, point)
        if len(best) < k:
            best.append((d, score))
            best.sort()
            worst = best[-1][0]
        elif d < worst:
            best[-1] = (d, score)
            best.sort()
            worst = best[-1][0]
    return best


def _blend(best, fallback):
    """Inverse-distance average of neighbour scores -- step2.guess's number."""
    if not best:
        return float(fallback)

    total = 0.0
    total_weight = 0.0
    for d, score in best:
        if d <= 0.0:
            return float(score)
        weight = 1.0 / d
        total += weight * score
        total_weight += weight

    if total_weight == 0.0:
        return float(mean([score for _d, score in best]))
    return float(total / total_weight)


def _neighbours(session, row):
    """Cached neighbour list for one batch, keyed by its readings."""
    _train, prepared, ncache, _bcache, _higher = session
    key = tuple(row)
    found = ncache.get(key)
    if found is None:
        found = _scan(prepared, prepared._vector(list(row)))
        ncache[key] = found
    return key, found


def predict(train, row):
    """Our score estimate for one batch -- step2.guess, with the sweep cached.

    Kept public because certify's verdict and this number should never
    disagree: both come from the same neighbour list.
    """
    if not train or len(train) < 2:
        return 0.0
    session = _session(train)
    prepared = session[1]
    if not prepared.points:
        return 0.0
    _key, best = _neighbours(session, row)
    return _blend(best, prepared.fallback)


def _redraws(session, row):
    """ROUNDS plausible scores for one batch, sorted.

    Each redraw pulls the same number of neighbours again, with replacement
    and weighted by closeness, and averages their panel scores.  The spread of
    the result is how much the estimate depends on which similar batches we
    happen to have in the cellar -- i.e. how much of it is noise.
    """
    _train, prepared, _ncache, bcache, _higher = session
    key, best = _neighbours(session, row)

    cached = bcache.get(key)
    if cached is not None:
        return cached

    if not best:
        bcache[key] = []
        return []

    scores = [float(score) for _d, score in best]
    weights = [1.0 / max(d, TINY) for d, _s in best]
    k = len(scores)

    # Seeded from the batch itself, so the same two batches always get the
    # same verdict however the 500 pairs happen to be ordered.
    rng = Random(SEED ^ hash(key))
    draws = []
    for _round in range(ROUNDS):
        sample = rng.choices(scores, weights=weights, k=k)
        draws.append(sum(sample) / k)
    draws.sort()

    bcache[key] = draws
    return draws


def _share_ahead(da, db):
    """Share of all redraw pairings in which A's score beats B's.

    Both lists are sorted, so each of A's draws needs one binary search to
    learn how many of B's it beats.  Exact ties split evenly: a tie is no
    evidence either way.
    """
    pairs = len(da) * len(db)
    if pairs == 0:
        return 0.5

    wins = 0
    ties = 0
    for value in da:
        low = bisect_left(db, value)
        high = bisect_right(db, value)
        wins += low
        ties += high - low
    return (wins + 0.5 * ties) / pairs


def certify(train, a, b):
    """Which of two batches will score better -- or 'same' if it is noise.

    Returns 'A' if batch a is the better one, 'B' if batch b is, and 'same'
    when the two batches' plausible-score distributions overlap too much to
    call.  'same' is a real answer, not a failure: it means the winemaker
    should pick between those two on cost or taste, because the panel is as
    likely as not to put them the other way round.
    """
    if not train or len(train) < 2:
        return "same"

    session = _session(train)
    prepared = session[1]
    higher_is_better = session[4]
    if not prepared.points:
        return "same"

    da = _redraws(session, a)
    db = _redraws(session, b)
    if not da or not db:
        return "same"

    share = _share_ahead(da, db)
    if not higher_is_better:
        share = 1.0 - share

    if share >= CONFIDENCE:
        return "A"
    if share <= 1.0 - CONFIDENCE:
        return "B"
    return "same"


def _data_rows(table):
    """Accept test rows with or without a header row in front."""
    if not table:
        return []
    first = table[0]
    if isinstance(first, (list, tuple)) and any(isinstance(cell, str) for cell in first):
        return [list(row) for row in table[1:]]
    return [list(row) for row in table]


def _nearest_point(value):
    """Round to the panel's own granularity: whole points, half rounds up."""
    return floor(float(value) + 0.5)


def accuracy(train, test):
    """Share of unseen batches whose guessed score rounds to the true one.

    The panel awards whole points, so "right" means right to the point: the
    estimate for a batch that scored 6 has to land in [5.5, 6.5).  Test
    batches with no recorded score are not counted either way; with nothing
    left to count the answer is 0.0.
    """
    if not train or len(train) < 2:
        return 0.0

    rows = _data_rows(test)
    if not rows:
        return 0.0

    session = _session(train)
    prepared = session[1]
    y_index = prepared.y_index

    hits = 0
    counted = 0
    for row in rows:
        if y_index >= len(row) or row[y_index] is None:
            continue
        counted += 1
        _key, best = _neighbours(session, row)
        guessed = _blend(best, prepared.fallback)
        if _nearest_point(guessed) == _nearest_point(row[y_index]):
            hits += 1

    if counted == 0:
        return 0.0
    return hits / counted


def noise_level(train, every=4):
    """Our typical error on a batch we have not already seen, in panel points.

    Each probed train batch is predicted with itself left out, which is the
    nearest thing to a fresh batch that the train set can offer.  Returns
    (mean error, median error).  Every `every`-th row is probed rather than
    all of them: this is a report for the winemaker, and the full version is
    quadratic in the number of batches.
    """
    if not train or len(train) < 2:
        return (0.0, 0.0)

    prepared = _session(train)[1]
    errors = []
    for j in range(0, len(prepared.points), max(1, every)):
        best = _scan(prepared, prepared.points[j], skip=j)
        guessed = _blend(best, prepared.fallback)
        errors.append(abs(guessed - prepared.scores[j]))

    if not errors:
        return (0.0, 0.0)
    return (float(mean(errors)), float(median(errors)))


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        rows = step1._load_csv(sys.argv[1])
        train, test = step2._split(rows)
        y_index = step2.quality_column(rows[0])
        name = str(rows[0][y_index]).strip()

        print("%d train batches, %d held out" % (len(train) - 1, len(test)))
        print("\nhow often the estimate is right")
        print("  within half a point of %-10s %.1f%%" % (name, 100.0 * accuracy(train, test)))

        baseline = [[r[i] for i in range(len(r))] for r in test]
        flat = float(median([float(r[y_index]) for r in train[1:]]))
        same = sum(1 for r in test if _nearest_point(flat) == _nearest_point(r[y_index]))
        print("  always-guess-%.0f                %.1f%%" % (flat, 100.0 * same / len(test)))

        bad_mean, bad_median = noise_level(train)
        print("  typical error (batch left out)  mean %.3f, median %.3f" % (bad_mean, bad_median))

        # Pair up the held-out batches and see how the verdicts land.
        print("\nverdicts on %d pairs of held-out batches" % (len(test) // 2))
        tally = {"A": 0, "B": 0, "same": 0}
        right = 0
        called = 0
        for a, b in zip(test[0::2], test[1::2]):
            verdict = certify(train, a, b)
            tally[verdict] += 1
            if verdict == "same":
                continue
            called += 1
            truth = float(a[y_index]) - float(b[y_index])
            if (verdict == "A" and truth > 0) or (verdict == "B" and truth < 0):
                right += 1

        for verdict in ("A", "B", "same"):
            print("  %-5s %4d" % (verdict, tally[verdict]))
        if called:
            print("  named a winner %d times, panel agreed %.1f%%"
                  % (called, 100.0 * right / called))
        print("  (the 'same' pairs are the ones where the gap is tasting noise)")
    else:
        print("usage: python step3.py <data.csv>")
