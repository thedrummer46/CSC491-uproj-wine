"""step3.py -- confidence and self-assessment for the winemaker's AI assistant.

Two requests are answered here.

    "When you say batch A will beat batch B, tell me whether that's a real
     difference or just tasting noise."
        -> certify(train, a, b) -> 'A' | 'B' | 'same'

    "How often are your score estimates right on batches you've never
     seen before?"
        -> accuracy(train, test) -> float

Data layout is step1's: `rows` is a list of lists whose first element is the
header (strings) and whose remaining elements are numeric rows, with "Name+"
meaning maximize, "Name-" meaning minimize and a bare "Name" being a lab
reading.  Header parsing and CSV loading come from step1; the predictor itself
is step2's `guess` -- nothing about the model is rewritten here.

How `certify` decides
---------------------
Two predictions are never exactly equal, so a bare comparison of `guess(a)`
against `guess(b)` would always name a winner, even when the gap is smaller
than our own typical error.  So the gap is measured against a *calibrated*
noise threshold:

  1.  Out-of-fold predictions are made for the training rows, reusing the
      settings (k, ridge penalty, blend) step2 already chose -- every
      prediction comes from rows outside its own fold, so the errors are
      honest hold-out errors rather than fitted residuals.
  2.  Those errors give the scale of the noise on a *difference* of two
      predictions (mean absolute error, times sqrt(2) for the two
      independent predictions being subtracted).
  3.  A grid of thresholds around that scale is scored on a few thousand
      sampled training pairs, where the truth is 'A', 'B', or 'same' when the
      two panel scores are indistinguishable on the scale the panel actually
      reports (for integer `Quality+`, that means equal).  The threshold that
      calls the most pairs correctly is kept.

So "just tasting noise" is not a hand-picked constant: it is the gap at which
this model, on this cellar, stops being able to tell the two batches apart.

Cost
----
The one-off calibration is a single extra hold-out pass over the training rows
(capped at 600 hold-out points on big cellars), cached against the identity of
the `train` list, so the 500 `certify` calls of a split share it.  Individual
predictions are memoized by row contents, so the 500 pairs drawn from 320 test
batches cost at most 320 model queries, not 1000.  A whole split -- model fit,
calibration, 500 certifications and one accuracy run -- is a few seconds of
work on a few thousand rows, well inside the 90 second budget.
"""

import math
import random
from statistics import median

import step1
import step2

# --- calibration settings
CAL_FOLDS = step2.CV_FOLDS       # same fold count step2 validates with
CAL_MAX_POINTS = 600             # hold-out points used to size the noise
PAIR_SAMPLES = 4000              # training pairs scored per candidate threshold
CAL_SEED = 20240713

# Candidate thresholds, as multiples of the noise scale of a difference.
# 0.0 is included on purpose: if the data says every gap is meaningful, we
# should be willing to say so.
THRESHOLD_FACTORS = (0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.65, 0.8, 1.0, 1.25, 1.5, 2.0)

_CALIBRATION_CACHE = {}
_GUESS_CACHE = {}


# ------------------------------------------------------------------ small bits

def _round_half_up(value):
    """Round to the nearest whole score, .5 going away from zero.

    The panel reports whole numbers, and a batch predicted at 5.5 is as close
    to 6 as to 5; Python's built-in `round` would send it to the even number,
    which is a fine statistical habit but an odd thing to explain to a
    winemaker.
    """
    if value >= 0.0:
        return int(math.floor(value + 0.5))
    return -int(math.floor(-value + 0.5))


def _looks_like_header(row):
    return any(isinstance(value, str) for value in row)


def _table_rows(table):
    """Numeric rows of a table that may or may not carry a header row."""
    if not table:
        return []
    if _looks_like_header(table[0]):
        return step1.data_rows(table)
    return [[float(value) for value in row] for row in table]


def _tie_tolerance(ys):
    """Half the smallest real step between distinct panel scores.

    With whole-number `Quality+` this is 0.5, i.e. "the same score".  On a
    finer scale it shrinks accordingly, so the notion of a genuine tie follows
    the resolution of the scores themselves instead of being assumed.
    """
    distinct = sorted(set(ys))
    if len(distinct) < 2:
        return 0.0
    gap = min(b - a for a, b in zip(distinct, distinct[1:]))
    return gap / 2.0


def _truth_verdict(ya, yb, tolerance):
    if ya - yb > tolerance:
        return "A"
    if yb - ya > tolerance:
        return "B"
    return "same"


def _verdict(difference, threshold):
    if difference > threshold:
        return "A"
    if difference < -threshold:
        return "B"
    return "same"


# ------------------------------------------------------------ cached prediction

def _predict(train, row):
    """step2.guess, memoized on the contents of `row` for this `train` list.

    The cache value keeps a reference to `train`, which both pins the entry for
    the life of the split and stops the id() key being recycled onto a
    different list -- the same trick step2 uses for its model cache.
    """
    values = tuple(float(value) for value in row)
    key = (id(train), len(train), values)
    hit = _GUESS_CACHE.get(key)
    if hit is not None:
        return hit[1]
    value = float(step2.guess(train, list(values)))
    _GUESS_CACHE[key] = (train, value)
    return value


# -------------------------------------------------------- honest hold-out pass

def _out_of_fold(model, points, folds):
    """{row index: prediction} where each prediction excludes its own fold.

    step2's chosen settings are reused rather than re-searched, so this is one
    extra pass over the training rows, not a second nested cross-validation.
    """
    xs = model["xs"]
    ys = model["ys"]
    weights = model["weights"]
    size = model["size"]
    k = max(1, int(model.get("k") or 1))
    penalty = model.get("penalty", 1.0)
    blend = model.get("blend", 1.0)
    low = model["low"]
    high = model["high"]
    n = len(xs)

    by_fold = {}
    for j in points:
        by_fold.setdefault(j % folds, []).append(j)

    out = {}
    for fold, members in by_fold.items():
        learn = [i for i in range(n) if i % folds != fold]
        if not learn:
            continue
        fallback = median([ys[i] for i in learn])
        coef = None
        if blend < 1.0:
            coef = step2._fit_ridge(xs, ys, learn, size, penalty)
        keep = min(k, len(learn))
        for j in members:
            value = 0.0
            if blend > 0.0:
                close = step2._neighbours(xs, ys, learn, xs[j], weights, size, keep)
                value += blend * step2._knn_value(close, k, fallback)
            if blend < 1.0:
                value += (1.0 - blend) * step2._ridge_predict(coef, xs[j])
            out[j] = min(max(value, low), high)
    return out


def _sample_pairs(ids, rng, budget):
    """Up to `budget` distinct unordered pairs drawn from `ids`."""
    m = len(ids)
    if m < 2:
        return []
    possible = m * (m - 1) // 2
    budget = min(budget, possible)
    pairs = []
    seen = set()
    attempts = 0
    limit = max(20 * budget, 100)
    while len(pairs) < budget and attempts < limit:
        attempts += 1
        i = ids[rng.randrange(m)]
        j = ids[rng.randrange(m)]
        if i == j:
            continue
        key = (i, j) if i < j else (j, i)
        if key in seen:
            continue
        seen.add(key)
        pairs.append((i, j))
    return pairs


def _build_calibration(train):
    """Work out, from the training rows alone, how big a gap has to be."""
    model = step2._model_for(train, "full")
    blank = {
        "usable": False,
        "threshold": 0.0,
        "noise": 0.0,
        "error": None,
        "pair_accuracy": None,
        "pairs": 0,
        "tolerance": 0.0,
    }
    if not model.get("usable"):
        return blank

    ys = model["ys"]
    n = len(ys)
    tolerance = _tie_tolerance(ys)
    folds = min(CAL_FOLDS, n)
    if n < 4 or folds < 2:
        # Too few batches to hold anything out: treat anything inside the
        # resolution of the panel's own scale as noise and nothing more.
        blank = dict(blank, usable=True, threshold=tolerance, tolerance=tolerance)
        return blank

    rng = random.Random(CAL_SEED)
    points = list(range(n))
    if n > CAL_MAX_POINTS:
        points = sorted(rng.sample(points, CAL_MAX_POINTS))

    oof = _out_of_fold(model, points, folds)
    if not oof:
        return dict(blank, usable=True, threshold=tolerance, tolerance=tolerance)

    ids = sorted(oof)
    error = sum(abs(oof[i] - ys[i]) for i in ids) / len(ids)
    # Two independent predictions are being subtracted, so the noise on their
    # difference is the single-prediction noise times sqrt(2).
    noise = error * math.sqrt(2.0)

    pairs = _sample_pairs(ids, rng, PAIR_SAMPLES)
    if not pairs:
        threshold = max(noise * 0.5, tolerance)
        return {
            "usable": True,
            "threshold": threshold,
            "noise": noise,
            "error": error,
            "pair_accuracy": None,
            "pairs": 0,
            "tolerance": tolerance,
        }

    truths = [_truth_verdict(ys[i], ys[j], tolerance) for i, j in pairs]
    gaps = [oof[i] - oof[j] for i, j in pairs]

    best_hits = -1
    best_threshold = 0.0
    for factor in THRESHOLD_FACTORS:
        candidate = factor * noise
        hits = 0
        for gap, truth in zip(gaps, truths):
            if _verdict(gap, candidate) == truth:
                hits += 1
        if hits > best_hits:      # strict: ties keep the more decisive (smaller) gap
            best_hits = hits
            best_threshold = candidate

    return {
        "usable": True,
        "threshold": best_threshold,
        "noise": noise,
        "error": error,
        "pair_accuracy": best_hits / len(pairs),
        "pairs": len(pairs),
        "tolerance": tolerance,
    }


def _calibration(train):
    """Cached calibration for this exact `train` list (built at most once)."""
    key = (id(train), len(train))
    hit = _CALIBRATION_CACHE.get(key)
    if hit is not None:
        return hit[1]
    result = _build_calibration(train)
    _CALIBRATION_CACHE[key] = (train, result)
    return result


# ------------------------------------------------------------ public: certify

def certify(train, a, b):
    """Which of two batches will score better -- or 'same' if it is just noise.

    Returns 'A' when batch `a` is predicted to beat `b` by more than this
    model's own margin of error, 'B' for the reverse, and 'same' when the
    predicted gap is inside that margin: the honest answer there is that the
    two batches cannot be told apart from their lab sheets.

    `a` and `b` are data rows in the usual shape (a full row's `Quality+` is
    ignored -- the point is to judge before the panel sits -- or just the lab
    readings).  The margin is learned from `train` only.
    """
    names = step1.column_names(train)
    if not names:
        return "same"

    calibration = _calibration(train)
    difference = _predict(train, a) - _predict(train, b)
    return _verdict(difference, calibration["threshold"])


def margin(train, a, b):
    """Signed predicted gap (A minus B) and the noise threshold it is judged against.

    Handy when the winemaker wants the numbers behind a `certify` verdict:
    `(gap, threshold)`, in points of `Quality+`.
    """
    names = step1.column_names(train)
    if not names:
        return 0.0, 0.0
    calibration = _calibration(train)
    gap = _predict(train, a) - _predict(train, b)
    return gap, calibration["threshold"]


def noise_level(train):
    """What counts as noise for this cellar.

    A dict with the typical hold-out error of a single prediction (`error`),
    the noise scale of a difference of two predictions (`noise`), the gap a
    difference must clear to be called real (`threshold`), and how often that
    threshold got sampled training pairs right (`pair_accuracy`).
    """
    calibration = _calibration(train)
    return {
        "error": calibration["error"],
        "noise": calibration["noise"],
        "threshold": calibration["threshold"],
        "pair_accuracy": calibration["pair_accuracy"],
    }


# ----------------------------------------------------------- public: accuracy

def accuracy(train, test):
    """Share of unseen batches whose guessed score rounds to the true `Quality+`.

    `test` rows are scored one at a time with a model fitted on `train` alone,
    so this is how often the assistant would have been exactly right -- to the
    whole point the panel awards -- on batches it had never seen.  Returns a
    number in 0.0..1.0 (0.0 when there is nothing to score).

    `test` may be given with or without a header row.  Rows too narrow to
    carry a true score are skipped rather than counted as misses.
    """
    names = step1.column_names(train)
    if not names:
        return 0.0
    target = step2._target_index(names)
    width = len(names)

    rows = _table_rows(test)
    if not rows:
        return 0.0

    hits = 0
    scored = 0
    for row in rows:
        if len(row) == width:
            truth = row[target]
        elif len(row) > target:
            # Wider or narrower than the header but still reaching the score
            # column: trust the header's position.
            truth = row[target]
        else:
            continue  # no true score in this row -- nothing to check against
        scored += 1
        prediction = _predict(train, row)
        if _round_half_up(prediction) == _round_half_up(truth):
            hits += 1

    if not scored:
        return 0.0
    return hits / scored


def accuracy_report(train, test):
    """`accuracy` plus the surrounding detail, for when "how often" needs context.

    Returns a dict with the exact-match share (`accuracy`), the share landing
    within one point (`within_one`), the mean absolute error (`error`), the
    number of batches scored (`n`), and the noise threshold `certify` uses.
    """
    names = step1.column_names(train)
    if not names:
        return {"accuracy": 0.0, "within_one": 0.0, "error": None, "n": 0,
                "threshold": 0.0}
    target = step2._target_index(names)

    exact = 0
    close = 0
    total_error = 0.0
    scored = 0
    for row in _table_rows(test):
        if len(row) <= target:
            continue
        truth = row[target]
        prediction = _predict(train, row)
        scored += 1
        total_error += abs(prediction - truth)
        if _round_half_up(prediction) == _round_half_up(truth):
            exact += 1
        if abs(prediction - truth) <= 1.0:
            close += 1

    if not scored:
        return {"accuracy": 0.0, "within_one": 0.0, "error": None, "n": 0,
                "threshold": _calibration(train)["threshold"]}
    return {
        "accuracy": exact / scored,
        "within_one": close / scored,
        "error": total_error / scored,
        "n": scored,
        "threshold": _calibration(train)["threshold"],
    }


# ------------------------------------------------------------------ convenience

def load_csv(path):
    """step1's loader, re-exported so a caller needs only this module."""
    return step1.load_csv(path)
