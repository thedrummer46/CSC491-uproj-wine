"""Step 3 helpers for the winemaker's AI assistant.

Two last questions are answered here:

  * ``certify(train, a, b)`` -> ``'A'``, ``'B'`` or ``'same'``: which of two
                               batches will score better, or ``'same'`` when
                               the gap is smaller than tasting noise.
  * ``accuracy(train, test)`` -> how often the guessed score, rounded to the
                               nearest whole point, matches the score the
                               panel actually awarded on batches the model
                               has never seen.

Both ride on the earlier steps: :mod:`step1` for reading the header and for
pulling numbers safely out of a row, :mod:`step2` for the prediction itself
(``guess``) and for the cached, normalized view of the train rows.

How "real difference or just noise" is decided
----------------------------------------------
Nothing is assumed about how noisy the panel is; it is measured.  Every train
batch is re-scored with itself left out (leave-one-out), which gives an honest
set of errors for batches the model had not seen.  Those leave-one-out scores
are then put head to head in pairs: for each pair we know what the model would
have claimed and what the panel really said.  Walking the pairs from the
widest predicted gap down to the narrowest shows how small a gap can get
before the model starts calling the winner wrong; the threshold kept is the
smallest gap that still gets the direction right ``TARGET_PRECISION`` of the
time among pairs that genuinely differed.  Gaps narrower than that are
reported as ``'same'`` -- the model cannot tell those two batches apart.

The threshold is worked out once per train table and cached, so the 500
``certify`` calls cost two predictions each.

Plain Python 3, standard library only.
"""

from heapq import nsmallest
from math import floor, sqrt

import step1
import step2

# A claimed winner is only reported when the direction has been right at
# least this often, in testing, for gaps that wide.
TARGET_PRECISION = 0.80

# Never calibrate a threshold on fewer than this many head-to-head pairs.
MIN_SUPPORT = 40

# Fallback width (in standard errors of a difference) when there is too
# little data to calibrate properly.
CONFIDENCE_Z = 1.0

# Cap on the head-to-head pairs examined, to keep calibration quick.
MAX_PAIRS = 60000

_EPS = step2._EPS


# ------------------------------------------------------------------- plumbing

def _looks_like_header(row):
    """True when a row carries column names rather than readings."""
    if row is None:
        return False
    for cell in row:
        if step1._value([cell], 0) is None:
            return True
    return False


def _test_rows(test, model):
    """Split a test table into (data_rows, target_column_index).

    The test table may or may not repeat the header row; both shapes are
    accepted, and the column the panel decides is located in whichever
    header is available.
    """
    rows = [r for r in (test or []) if r is not None]
    if rows and _looks_like_header(rows[0]):
        header = list(rows[0])
        return rows[1:], step2._target_column(header)
    return rows, model.target


def _vote(pairs, baseline):
    """The step 2 verdict from already-measured (distance, score) pairs.

    Same rule as :func:`step2.guess`: the closest handful vote, weighted by
    ``1/distance^2``, and an exact match settles it outright.
    """
    if not pairs:
        return baseline
    k = min(step2.K_NEIGHBOURS, len(pairs))
    near = nsmallest(k, pairs, key=lambda p: p[0])

    exact = [s for d, s in near if d <= _EPS]
    if exact:
        return sum(exact) / len(exact)

    total_w = 0.0
    total = 0.0
    for d, s in near:
        w = 1.0 / (d * d)
        total += w * s
        total_w += w
    if total_w <= 0.0:
        return baseline
    return total / total_w


def _round(value):
    """Round to the nearest whole score point, halves upward."""
    return int(floor(float(value) + 0.5))


# ------------------------------------------------- honest leave-one-out scores

def _loo_scores(model):
    """Re-score every train batch with itself held out.

    This is what the model would have said about each past batch had it never
    seen it, so the gap between these and the real scores is the error to
    expect on a brand new batch.
    """
    vectors = model.vectors
    scores = model.scores
    out = []
    for i, vec in enumerate(vectors):
        pairs = []
        for j, other in enumerate(vectors):
            if j == i:
                continue
            d = step2._distance(vec, other)
            if d is not None:
                pairs.append((d, scores[j]))
        out.append(_vote(pairs, model.baseline))
    return out


def _residual_sigma(residuals):
    """Typical size of a prediction error, robust to a few wild batches."""
    if not residuals:
        return None
    mad = step1._median([abs(r) for r in residuals])
    sigma = 1.4826 * mad if mad else 0.0
    if sigma <= _EPS:  # many exact hits: fall back on the plain spread
        sigma = sqrt(sum(r * r for r in residuals) / len(residuals))
    return sigma if sigma > _EPS else None


# ------------------------------------------------------------- noise threshold

def _pair_indices(n, rnd):
    """All head-to-head pairs, or a fixed random sample when there are many."""
    if n * (n - 1) // 2 <= MAX_PAIRS:
        return [(i, j) for i in range(n) for j in range(i + 1, n)]
    pairs = set()
    while len(pairs) < MAX_PAIRS:
        i = rnd.randrange(n)
        j = rnd.randrange(n)
        if i != j:
            pairs.add((i, j) if i < j else (j, i))
    return sorted(pairs)


def _calibrate(model):
    """Smallest predicted gap worth believing, measured on the train rows."""
    import random

    scores = model.scores
    n = len(scores)
    if n < 3:
        return float("inf")  # nothing to learn from: call everything a tie

    loo = _loo_scores(model)
    sigma = _residual_sigma([p - s for p, s in zip(loo, scores)])
    fallback = (CONFIDENCE_Z * sqrt(2.0) * sigma) if sigma else 0.0

    # Head-to-head: what the model claimed versus what the panel said.
    judged = []
    for i, j in _pair_indices(n, random.Random(3)):
        truth = scores[i] - scores[j]
        if truth == 0.0:
            continue  # a true tie says nothing about direction
        gap = loo[i] - loo[j]
        judged.append((abs(gap), (gap > 0.0) == (truth > 0.0)))

    if len(judged) < MIN_SUPPORT:
        return fallback

    # Widest gaps first, then widen the net one pair at a time and keep the
    # loosest threshold whose direction is still right often enough.
    judged.sort(key=lambda p: -p[0])
    hits = 0
    chosen = None
    for idx, (gap, correct) in enumerate(judged):
        if correct:
            hits += 1
        count = idx + 1
        if count >= MIN_SUPPORT and hits >= TARGET_PRECISION * count:
            chosen = gap
    if chosen is None:
        return fallback
    return chosen


_CACHE = {}


def noise_floor(train):
    """The gap (in score points) below which two batches are indistinguishable.

    Calibrated once per train table and cached, since ``certify`` is called
    many times with the same history.
    """
    key = (id(train), len(train))
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is train:
        return hit[1]
    model = step2._model(train)
    floor_ = 0.0 if not model.scores else _calibrate(model)
    _CACHE[key] = (train, floor_)
    return floor_


# -------------------------------------------------------------- the two answers

def certify(train, a, b):
    """Say which batch scores better, or ``'same'`` if that is just noise.

    Both batches are scored by :func:`step2.guess`, then the gap between the
    two predictions is compared with the model's own measured resolution (see
    :func:`noise_floor`).  A gap at or above that width has been shown to
    point the right way at least ``TARGET_PRECISION`` of the time on batches
    the model had not seen; anything narrower is reported as a tie rather
    than dressed up as a verdict.
    """
    model = step2._model(train)
    if not model.scores:
        return "same"

    diff = step2.guess(train, a) - step2.guess(train, b)
    width = noise_floor(train)
    if diff >= width and diff > _EPS:
        return "A"
    if -diff >= width and -diff > _EPS:
        return "B"
    return "same"


def accuracy(train, test):
    """Share of test batches whose guessed score rounds to the true score.

    The model is built from ``train`` only, so every test batch is one it has
    never seen.  A batch counts as right when the prediction, rounded to the
    nearest whole point, equals the ``Quality+`` the panel awarded.  Test rows
    without a readable score are skipped; with nothing scorable the answer is
    ``0.0``.
    """
    model = step2._model(train)
    data, target = _test_rows(test, model)
    if target is None:
        return 0.0

    right = 0
    scored = 0
    for row in data:
        truth = step1._value(row, target)
        if truth is None:
            continue
        scored += 1
        if _round(step2.guess(train, row)) == _round(truth):
            right += 1
    if not scored:
        return 0.0
    return right / float(scored)


# ------------------------------------------------------------------ self-check

if __name__ == "__main__":
    import random
    import sys

    if len(sys.argv) > 1:
        table = step1.read_csv(sys.argv[1])
        header, rows = step1._split(table)

        # Alternate rows into train and test for a quick honest check.
        train = [header] + rows[0::2]
        test = rows[1::2]
        tgt = step2._target_column(header)

        print("test batches     : %d" % len(test))
        print("accuracy (+/-0.5): %.3f" % accuracy(train, test))
        print("noise floor      : %.3f score points" % noise_floor(train))

        # 500 pairs of test batches, as the winemaker would ask them.
        rnd = random.Random(0)
        calls = []
        while len(calls) < 500 and len(test) > 1:
            i = rnd.randrange(len(test))
            j = rnd.randrange(len(test))
            if i != j:
                calls.append((test[i], test[j]))

        tally = {"A": 0, "B": 0, "same": 0}
        right = 0
        claimed = 0
        for a, b in calls:
            verdict = certify(train, a, b)
            tally[verdict] += 1
            ya, yb = step1._value(a, tgt), step1._value(b, tgt)
            if verdict == "same" or ya is None or yb is None or ya == yb:
                continue
            claimed += 1
            if (verdict == "A") == (ya > yb):
                right += 1

        print("\n%d pairs certified: %d A, %d B, %d same"
              % (len(calls), tally["A"], tally["B"], tally["same"]))
        if claimed:
            print("called a winner on %d pairs that really differed, "
                  "right %.1f%% of the time" % (claimed, 100.0 * right / claimed))
