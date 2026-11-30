"""step6.py -- "what is actually driving the score, and what is going wrong?"

Two last requests from the winemaker, two public functions:

  blame(train, k=3)  "Which two or three readings matter most for whether a
                      batch scores well?"  -> K reading names, most important
                      first.
  dragging(train)    "Our low-scoring batches: which lab readings are dragging
                      them down?"  -> [(reading, 'high'|'low')], worst first.

The data model, which columns are goals and which way each goal points come
from step1; which column the panel scores (Quality+) and which columns are mere
lab readings come from step2, so a goal column can never be named as an answer
here -- step2.reading_columns is the only source of candidates in both
functions.  step2._spread supplies the robust scale, as it did in steps 2 and
5, so "too high" means high against the same yardstick the rest of the
assistant measures readings with.

Why these two questions need two different methods
--------------------------------------------------
They sound like one question asked twice, and answering them with one number
would be the easy mistake.  They are not the same:

  * blame() asks which readings carry information about the score across the
    *whole* range -- the levers worth pulling in the cellar.
  * dragging() asks what is wrong with one particular group, the poor batches
    (Quality+ below 6).  A reading can matter enormously overall and be
    perfectly normal in the poor batches, and a reading can be badly off in the
    poor batches while being a weak lever overall because it is off in the good
    ones too.

So blame() measures association with the score, and dragging() measures the gap
between poor batches and the rest.

How blame() ranks a reading
---------------------------
Not a fitted coefficient.  step2 already explained why a straight line is the
wrong instrument on this data -- volatile acidity is "fine until it isn't" --
and a linear coefficient on a reading that only hurts past a threshold reports
a small number for a reading that matters a lot.  A rank correlation has the
same blind spot: it only sees monotone effects.

Instead each reading is scored by how much knowing it narrows the spread of the
panel's scores.  Split the batches into BINS groups by that reading alone, and
compare the variance of Quality+ within those groups against its variance
overall.  A reading that tells us nothing leaves the within-group spread equal
to the whole -- a score near 0.  A reading that separates good batches from bad
ones, in *any* shape, monotone or not, U-shaped or threshold-like, shrinks it.
This is the correlation ratio (eta-squared); it costs one sort per column and
catches the curvature a coefficient misses.

One correction on top of that: readings are correlated with each other (free
and total SO2, density and alcohol), and the raw ranking happily names three
readings that are three views of the same fact.  So the top choices are picked
one at a time, and a reading that largely duplicates one already chosen is
discounted by its correlation with it.  "Which three matter most" is a request
for three levers, not for the same lever three times.

How dragging() ranks a reading
------------------------------
For each reading, the poor batches' median is compared against the rest's,
measured in robust spreads (step2._spread) so chlorides and total SO2 are
comparable -- a standardized median gap, the same quantity a winemaker means by
"runs high in the bad ones".  Direction is reported as the reading sits in the
poor batches: 'high' when they run above the rest, 'low' when below.

Only gaps big enough to be worth acting on are reported (MIN_GAP), and only
those the data actually supports: a gap is also required to survive resampling
the two groups, so a reading that looks off because of four odd barrels is left
out.  That resampling reuses step3's reasoning about tasting noise -- the same
"would this still land the same way with a slightly different draw" test, with
step3's ROUNDS and CONFIDENCE, so the two steps hold answers to the same
standard.  The list is therefore as long as the evidence supports and no
longer; an empty list is a real answer meaning the poor batches are not poor
because of any single reading.

Cost
----
blame: BINS-way grouping per reading, one sort each -- 11 columns times 1279
rows, plus a K x 11 correlation pass.  dragging: one median and one spread per
column, then ROUNDS cheap resamples per candidate column.  Both are a few
million operations on 1279 rows: well under a second each, so the 90s budget is
never in play.
"""

from random import Random
from statistics import median, mean

import step1
import step2
import step3

# The winemaker's own line between a poor batch and an acceptable one -- the
# same bar step4 uses to decide whether a batch is worth the panel's time.
POOR_BELOW = step4_threshold = 6.0

# Groups a reading is split into when measuring how much it narrows the score.
# Enough that a threshold effect lands in a group of its own, few enough that
# every group still holds ~100 of 1279 batches and its mean score means
# something.
BINS = 8

# Smallest number of batches a group may hold before it is folded into its
# neighbour: a group of two tells us about two barrels, not about a reading.
MIN_BIN = 15

# How much a candidate reading is discounted for duplicating one already
# chosen.  At 1.0 a reading perfectly correlated with a chosen one is worth
# nothing; the squared correlation is used, so mild overlap barely matters.
REDUNDANCY = 1.0

# Standardized median gap a reading must show in the poor batches before it is
# worth naming -- a fifth of a spread.  Below this the winemaker would be
# chasing a difference they cannot act on.
MIN_GAP = 0.2

# Resamples when checking a gap is not an accident of a few barrels, and the
# share that must agree on its direction.  Borrowed from step3 so that "the
# data supports this" means the same thing in both steps.
ROUNDS = step3.ROUNDS
CONFIDENCE = step3.CONFIDENCE
SEED = step3.SEED

TINY = 1e-12


def _names(header):
    return [str(name).strip() for name in header]


def _columns(train):
    """The lab readings and the panel's scores, as parallel numeric lists.

    Returns (names, columns, scores) where names[s] and columns[s] describe
    the s-th reading and scores[j] is batch j's Quality+.  Batches with no
    recorded score teach nothing about the score, so they are dropped here
    once rather than guarded against in four places; a reading that was not
    recorded on a batch is filled in with that reading's median, which is the
    least opinionated stand-in (step2 and step5 fill gaps the same way).
    """
    if not train or len(train) < 2:
        return [], [], []

    header = train[0]
    names = _names(header)
    y_index = step2.quality_column(header)
    x_indices = step2.reading_columns(header)

    rows = []
    scores = []
    for row in train[1:]:
        if y_index >= len(row) or row[y_index] is None:
            continue
        try:
            scores.append(float(row[y_index]))
        except (TypeError, ValueError):
            continue
        rows.append(row)

    if not rows:
        return [], [], []

    out_names = []
    columns = []
    for i in x_indices:
        raw = []
        for row in rows:
            value = row[i] if i < len(row) else None
            if value is None:
                raw.append(None)
            else:
                try:
                    raw.append(float(value))
                except (TypeError, ValueError):
                    raw.append(None)
        known = [v for v in raw if v is not None]
        if not known:
            continue  # a reading nobody recorded cannot be blamed for anything
        middle = median(known)
        columns.append([middle if v is None else v for v in raw])
        out_names.append(names[i] if i < len(names) else "column %d" % i)

    return out_names, columns, scores


def _variance(values):
    if len(values) < 2:
        return 0.0
    average = mean(values)
    return sum((v - average) ** 2 for v in values) / len(values)


def _bin_groups(column, scores):
    """Scores grouped into BINS bands of roughly equal size by one reading.

    Equal counts rather than equal widths: the readings are skewed (chlorides
    and residual sugar carry long right tails, which is why step1 chose the
    median and step2 the MAD), and equal-width bands on a skewed reading put
    nearly every batch in one band and learn nothing.  Bands are cut on sorted
    values, and a band that would hold fewer than MIN_BIN batches -- which is
    what happens when a reading takes only a handful of distinct values -- is
    merged into the previous one, so no band's mean rests on three barrels.
    """
    pairs = sorted(zip(column, scores), key=lambda pair: pair[0])
    n = len(pairs)
    if n == 0:
        return []

    groups = []
    current = []
    target = max(MIN_BIN, n // max(1, BINS))
    for index, (value, score) in enumerate(pairs):
        current.append(score)
        if len(current) >= target and index + 1 < n:
            # Never cut in the middle of a run of identical readings: the
            # same value must not land in two different bands.
            if pairs[index + 1][0] != value:
                groups.append(current)
                current = []
    if current:
        if groups and len(current) < MIN_BIN:
            groups[-1].extend(current)
        else:
            groups.append(current)
    return groups


def _strength(column, scores, total_variance):
    """How much knowing this reading narrows the spread of the panel's scores.

    The correlation ratio: 1 minus the share of score variance left inside the
    bands.  0.0 means the reading says nothing about the score; bigger means
    the score depends on it more strongly, in whatever shape -- a reading that
    only hurts past a threshold shows up here and would not in a slope.
    """
    if total_variance <= TINY:
        return 0.0

    groups = _bin_groups(column, scores)
    if len(groups) < 2:
        return 0.0

    n = len(scores)
    within = 0.0
    for group in groups:
        within += len(group) * _variance(group)
    within /= n

    strength = 1.0 - (within / total_variance)
    return strength if strength > 0.0 else 0.0


def _correlation(a, b):
    """Plain linear correlation between two readings, 0..1 in magnitude.

    Only used to notice that two readings are two views of the same fact
    (free and total SO2), which is a linear enough question for this.
    """
    n = len(a)
    if n < 2:
        return 0.0
    mean_a = mean(a)
    mean_b = mean(b)
    cov = 0.0
    var_a = 0.0
    var_b = 0.0
    for x, y in zip(a, b):
        dx = x - mean_a
        dy = y - mean_b
        cov += dx * dy
        var_a += dx * dx
        var_b += dy * dy
    if var_a <= TINY or var_b <= TINY:
        return 0.0
    return cov / ((var_a * var_b) ** 0.5)


def blame(train, k=3):
    """The K lab readings that matter most for Quality+, most important first.

    Each reading is scored by how much knowing it narrows the spread of the
    panel's scores (any shape, not just a slope), then the K are picked one at
    a time with a discount for duplicating a reading already chosen -- so the
    answer is K distinct levers rather than one lever named K times.

    Never names a goal column: the candidates are step2.reading_columns, i.e.
    the lab sheet alone, because "my readings" is what the winemaker can act
    on and the goals are what they are trying to move.
    """
    if k is None:
        k = 3
    k = int(k)
    if k <= 0:
        return []

    names, columns, scores = _columns(train)
    if not columns or len(scores) < 2:
        return []

    total_variance = _variance(scores)
    strengths = [_strength(column, scores, total_variance) for column in columns]

    chosen = []
    remaining = list(range(len(columns)))
    while remaining and len(chosen) < min(k, len(columns)):
        best = None
        best_score = None
        for s in remaining:
            value = strengths[s]
            # Discount for overlap with what has already been named.
            for picked in chosen:
                overlap = _correlation(columns[s], columns[picked]) ** 2
                value -= REDUNDANCY * overlap * strengths[picked]
            if best_score is None or value > best_score:
                best_score = value
                best = s
        if best is None:
            break
        chosen.append(best)
        remaining.remove(best)

    # Report in the order chosen: that order *is* "most important first",
    # since each pick is the strongest reading given the ones above it.
    return [names[s] for s in chosen]


def _median_gap(poor, rest, scale):
    """How far the poor batches' median sits from the rest's, in spreads.

    Positive means the poor batches run high on this reading.  Medians rather
    than means, for the same reason step1 reports a median typical batch: one
    freak barrel should not define what is wrong with the poor ones.
    """
    if not poor or not rest or scale <= TINY:
        return 0.0
    return (median(poor) - median(rest)) / scale


def _gap_holds(poor, rest, scale, sign, rng):
    """Would this gap still point the same way on a slightly different draw?

    Both groups are resampled with replacement ROUNDS times and the gap
    recomputed; the reading is reported only if at least CONFIDENCE of the
    redraws agree on its direction.  Same test as step3.certify applies to a
    pair of batches, for the same reason: the winemaker should not be sent to
    adjust a reading that four odd barrels made look off.
    """
    if scale <= TINY:
        return False

    agree = 0
    n_poor = len(poor)
    n_rest = len(rest)
    for _round in range(ROUNDS):
        a = median(rng.choices(poor, k=n_poor))
        b = median(rng.choices(rest, k=n_rest))
        gap = (a - b) / scale
        if sign > 0 and gap >= MIN_GAP:
            agree += 1
        elif sign < 0 and gap <= -MIN_GAP:
            agree += 1
    return agree >= CONFIDENCE * ROUNDS


def dragging(train):
    """Readings that are too high or too low in the poor batches, worst first.

    A batch is poor when the panel scored it below 6 -- the winemaker's own
    bar.  For each lab reading the poor batches' median is compared with the
    rest's, in units of that reading's robust spread, so the readings are
    comparable to each other.  'high' means the poor batches run above the
    rest on that reading, 'low' means below.

    Only readings whose gap is both large enough to act on (MIN_GAP spreads)
    and stable under resampling are listed, biggest gap first.  An empty list
    means no single reading explains the poor batches -- a real answer, and
    better than naming the least innocent reading as though it were guilty.
    """
    names, columns, scores = _columns(train)
    if not columns or not scores:
        return []

    poor_rows = [j for j, score in enumerate(scores) if score < POOR_BELOW]
    good_rows = [j for j, score in enumerate(scores) if score >= POOR_BELOW]
    if not poor_rows or not good_rows:
        # Every batch is poor (or none is), so nothing separates them: there is
        # no comparison to make and no reading to blame.
        return []

    rng = Random(SEED)
    found = []
    for s, column in enumerate(columns):
        # One spread per reading, over all batches, so the yardstick does not
        # depend on which group happens to be wider.
        scale = step2._spread(column)
        poor = [column[j] for j in poor_rows]
        rest = [column[j] for j in good_rows]

        gap = _median_gap(poor, rest, scale)
        if abs(gap) < MIN_GAP:
            continue
        sign = 1 if gap > 0 else -1
        if not _gap_holds(poor, rest, scale, sign, rng):
            continue
        found.append((abs(gap), names[s], "high" if sign > 0 else "low"))

    found.sort(key=lambda item: -item[0])
    return [(name, direction) for _size, name, direction in found]


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        rows = step1._load_csv(sys.argv[1])
        train, _test = step2._split(rows)
        names, columns, scores = _columns(train)
        y_name = _names(rows[0])[step2.quality_column(rows[0])]

        print("%d scored train batches, %d lab readings" % (len(scores), len(columns)))

        print("\nwhat matters most for %s:" % y_name)
        for n, name in enumerate(blame(train, 3), 1):
            print("  %d. %s" % (n, name))

        # The full ranking behind that answer, before the overlap discount.
        total_variance = _variance(scores)
        ranking = sorted(
            ((_strength(column, scores, total_variance), name)
             for name, column in zip(names, columns)),
            reverse=True)
        print("\n  every reading, by how much it narrows %s:" % y_name)
        for strength, name in ranking:
            print("    %-16s %.3f" % (name, strength))

        poor = [s for s in scores if s < POOR_BELOW]
        print("\ndragging the %d poor batches down (%s below %.0f):"
              % (len(poor), y_name, POOR_BELOW))
        verdicts = dragging(train)
        if verdicts:
            for name, direction in verdicts:
                print("  %-16s runs too %s" % (name, direction))
        else:
            print("  no single reading: the poor batches are poor for mixed reasons")
    else:
        print("usage: python step6.py <data.csv>")
