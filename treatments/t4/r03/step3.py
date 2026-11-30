"""
step3.py -- "Is that a real difference?" and "How often are you right?"

Two more requests from the winemaker, answered on top of step1 (memory and
summaries) and step2 (the forest that guesses the panel's score):

    "When you say batch A will beat batch B, tell me whether that's a real
     difference or just tasting noise."
        -> certify(train, a, b) -> 'A' | 'B' | 'same'

    "How often are your score estimates right on batches you've never
     seen before?"
        -> accuracy(train, test) -> float

Data convention is step1's: rows[0] is the header, rows[1:] are numbers,
"+" marks a goal to maximize, "-" one to minimize.  The model, the feature
handling, the median fills and the score column are all step2's -- nothing
here re-fits or re-derives them.

How "real difference" is decided
--------------------------------
Two things have to be true before this file is willing to separate two
batches:

  1. The gap has to be big enough to matter.  The panel scores in whole
     points, so a predicted gap of a tenth of a point is not a claim about
     wine, it is a claim about rounding.  The minimum believable gap `tau`
     is *learned*, not guessed (see below).

  2. The gap has to be bigger than the model's own wobble.  A random
     forest is 200 trees that each saw a different bootstrap of the
     cellar; the spread of their opinions about a batch is a direct,
     honest measure of how much of that batch's score the data actually
     pins down.  The gap is divided by the two batches' combined spread,
     giving a z-like statistic that must clear a learned cutoff `zmin`.

Both thresholds are calibrated once per training set, out of fold: the
training batches are split 5 ways, each fifth is predicted by a forest
that never saw it, and thousands of training *pairs* are then replayed
through the rule above.  The (tau, zmin) that call the most pairs
correctly -- counting a true tie as a correct 'same' -- are the ones used.
That way "just tasting noise" means "a gap this small, on wine like
yours, has historically not survived contact with the panel", rather than
a constant someone typed in.  On ties between settings the more cautious
(larger) thresholds win.

Speed
-----
* Calibration: 5 small forests, fitted once per training set and cached.
  Well under two seconds on a few hundred rows.
* certify: the per-batch mean and spread are cached by feature vector, so
  500 pairs drawn from 320 test batches cost ~320 cached evaluations, not
  1000 fresh ones.  A couple of seconds.
* accuracy: 320 calls into step2.guess, which reuses step2's one cached
  forest.  About a second.

A whole train/test split therefore lands in the single-digit seconds,
comfortably inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

import step1
import step2


# --- calibration knobs -----------------------------------------------------

CV_FOLDS = 5          # folds used to get out-of-fold predictions
CV_TREES = 120        # trees per fold forest (smaller than step2's: 5 fits)
SPREAD_TREES = 100    # trees sampled when measuring the ensemble's spread
CAL_PAIRS = 4000      # training pairs replayed to choose the thresholds
RANDOM_STATE = 0

# Minimum believable gap, in panel points.  0 .. 1.0 covers everything from
# "trust every difference" to "only trust a whole point".
TAU_GRID = tuple(round(0.05 * i, 3) for i in range(0, 21))

# Minimum gap measured in units of the model's own uncertainty.
Z_GRID = (0.0, 0.2, 0.4, 0.6, 0.8, 1.0, 1.5)

# Used only when there is too little data to calibrate on: half a point and
# half a standard deviation, i.e. deliberately cautious.
DEFAULT_TAU = 0.5
DEFAULT_ZMIN = 0.5

EPS = 1e-9

# Caches, keyed on step2's training-set signature so a new split can never
# reuse a stale calibration or a stale per-batch score.
_CALIBRATION = {}
_CALIBRATION_LIMIT = 4
_ROW_STATS = {}
_ROW_STATS_LIMIT = 8000


# ---------------------------------------------------------------------------
# out-of-fold behaviour of the model
# ---------------------------------------------------------------------------

def _out_of_fold(X, y):
    """Predict every training batch with a forest that never saw it.

    Returns (mean, spread): for each row, the average of the tree opinions
    and their standard deviation.  These are the honest, unseen-batch
    numbers the thresholds get calibrated on -- re-using step2's forest
    here would calibrate against memorized training scores.
    """
    n = len(y)
    mean = np.zeros(n, dtype=float)
    spread = np.zeros(n, dtype=float)

    folds = max(2, min(CV_FOLDS, n))
    splitter = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)

    for train_idx, test_idx in splitter.split(X):
        if len(train_idx) < 2:
            mean[test_idx] = float(np.mean(y))
            spread[test_idx] = float(np.std(y))
            continue
        forest = RandomForestRegressor(
            n_estimators=CV_TREES,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
        )
        forest.fit(X[train_idx], y[train_idx])
        # trees x held-out rows: one batched call per tree keeps this cheap
        per_tree = np.asarray([tree.predict(X[test_idx])
                               for tree in forest.estimators_], dtype=float)
        mean[test_idx] = per_tree.mean(axis=0)
        spread[test_idx] = per_tree.std(axis=0)

    return mean, spread


def _choose_thresholds(mean, spread, y):
    """Pick (tau, zmin) by replaying training pairs out of fold.

    A pair is called correctly when the rule's verdict matches the sign of
    the true score difference, with a genuine tie counting as a correct
    'same'.  Among settings that tie on accuracy the most cautious one is
    kept, so the winemaker is never told a difference is real on the
    strength of a coin flip.
    """
    n = len(y)
    if n < 4:
        return DEFAULT_TAU, DEFAULT_ZMIN

    rng = np.random.default_rng(RANDOM_STATE)
    wanted = min(CAL_PAIRS, max(1, n * (n - 1) // 2))
    left = rng.integers(0, n, wanted * 2)
    right = rng.integers(0, n, wanted * 2)
    keep = left != right
    left, right = left[keep][:wanted], right[keep][:wanted]
    if len(left) == 0:
        return DEFAULT_TAU, DEFAULT_ZMIN

    gap = mean[left] - mean[right]
    size = np.abs(gap)
    noise = np.sqrt(spread[left] ** 2 + spread[right] ** 2) + EPS
    z = size / noise
    direction = np.sign(gap)
    truth = np.sign(y[left] - y[right])

    best_score = -1.0
    best = (DEFAULT_TAU, DEFAULT_ZMIN)
    for tau in TAU_GRID:
        big_enough = size > tau
        for zmin in Z_GRID:
            verdict = np.where(big_enough & (z > zmin), direction, 0.0)
            score = float(np.mean(verdict == truth))
            # ">= best" with an ascending grid keeps the most cautious tie
            if score + 1e-12 >= best_score:
                best_score, best = score, (tau, zmin)
    return best


def _calibrate(bundle):
    """(tau, zmin) for this training set, computed once and cached."""
    signature = bundle["signature"]
    cached = _CALIBRATION.get(signature)
    if cached is not None:
        return cached

    X = bundle.get("X")
    y = bundle.get("y")
    if bundle["forest"] is None or X is None or y is None or len(y) < 2 * CV_FOLDS:
        thresholds = (DEFAULT_TAU, DEFAULT_ZMIN)
    else:
        mean, spread = _out_of_fold(np.asarray(X, dtype=float),
                                    np.asarray(y, dtype=float))
        thresholds = _choose_thresholds(mean, spread, np.asarray(y, dtype=float))

    if len(_CALIBRATION) >= _CALIBRATION_LIMIT:
        _CALIBRATION.clear()
    _CALIBRATION[signature] = thresholds
    return thresholds


# ---------------------------------------------------------------------------
# what the ensemble thinks of one batch, and how firmly
# ---------------------------------------------------------------------------

def _row_stats(bundle, rows):
    """[(mean, spread), ...] for the given batches, cached by lab sheet.

    `mean` is the full ensemble's prediction -- identical to step2.guess.
    `spread` is the standard deviation across a sample of the trees: the
    model's own statement of how much it is guessing.
    """
    features = bundle["features"]
    fills = bundle["fills"]
    forest = bundle["forest"]

    vectors = [step2._vector(row, features, fills) for row in rows]
    keys = [(bundle["signature"], tuple(vector)) for vector in vectors]

    missing = [i for i, key in enumerate(keys) if key not in _ROW_STATS]
    if missing and forest is not None:
        batch = np.asarray([vectors[i] for i in missing], dtype=float)
        trees = forest.estimators_
        stride = max(1, len(trees) // SPREAD_TREES)
        sampled = trees[::stride]
        per_tree = np.asarray([tree.predict(batch) for tree in sampled],
                              dtype=float)
        means = np.asarray(forest.predict(batch), dtype=float)
        spreads = per_tree.std(axis=0)
        if len(_ROW_STATS) >= _ROW_STATS_LIMIT:
            _ROW_STATS.clear()
        for slot, i in enumerate(missing):
            _ROW_STATS[keys[i]] = (float(means[slot]), float(spreads[slot]))

    baseline = float(bundle["baseline"])
    return [_ROW_STATS.get(key, (baseline, 0.0)) for key in keys]


# ---------------------------------------------------------------------------
# certify: a real difference, or tasting noise?
# ---------------------------------------------------------------------------

def certify(train, a, b):
    """Say which of two batches will score better, or 'same' if it is noise.

    Returns 'A', 'B' or 'same'.  Only the lab readings of `a` and `b` are
    consulted -- step2 keeps the panel's score out of the feature list, so
    a test row carrying its true Quality+ cannot leak into the verdict.

    'same' is returned whenever the predicted gap is smaller than the
    learned minimum believable gap, or smaller than the two batches'
    combined model uncertainty, or when there is no model to ask at all.
    """
    bundle = step2._fit(train)
    if bundle is None or bundle.get("forest") is None:
        return "same"

    tau, zmin = _calibrate(bundle)
    (mean_a, spread_a), (mean_b, spread_b) = _row_stats(bundle, [a, b])

    gap = mean_a - mean_b
    size = abs(gap)
    noise = math.sqrt(spread_a * spread_a + spread_b * spread_b) + EPS

    if size <= tau or size / noise <= zmin:
        return "same"
    return "A" if gap > 0 else "B"


def gap(train, a, b):
    """The evidence behind one certify() call, for a winemaker who asks why.

    Returns a dict: the predicted scores, the gap, the model's uncertainty,
    the gap in units of that uncertainty, the two learned thresholds and
    the verdict.  Purely descriptive; certify() does not depend on it.
    """
    bundle = step2._fit(train)
    if bundle is None or bundle.get("forest") is None:
        return {"verdict": "same", "reason": "no model to ask"}

    tau, zmin = _calibrate(bundle)
    (mean_a, spread_a), (mean_b, spread_b) = _row_stats(bundle, [a, b])
    difference = mean_a - mean_b
    noise = math.sqrt(spread_a * spread_a + spread_b * spread_b) + EPS
    return {
        "a": mean_a,
        "b": mean_b,
        "gap": difference,
        "noise": noise,
        "z": abs(difference) / noise,
        "min_gap": tau,
        "min_z": zmin,
        "verdict": certify(train, a, b),
    }


# ---------------------------------------------------------------------------
# accuracy: how often the guess lands on the panel's number
# ---------------------------------------------------------------------------

def _round_half_up(value):
    """Round to the nearest whole point, .5 going up.

    Python's built-in round() goes to the nearest *even* number, so
    round(6.5) is 6; a panel score is a count of points and the winemaker
    expects 6.5 to read as 7.
    """
    return int(math.floor(float(value) + 0.5))


def accuracy(train, test):
    """Share of unseen batches whose guessed score rounds to the true one.

    The model is built from `train` only; every row of `test` is scored as
    if it had just arrived from the cellar.  Batches with no panel score
    are skipped -- there is nothing to be right or wrong about.  Returns
    0.0 when `test` holds no scored batches.
    """
    if not test or len(test) < 2:
        return 0.0

    names, _goals = step1._split_header(test[0])
    target = step2._target_index(names)
    if target is None:
        return 0.0

    hits = 0
    counted = 0
    for row in test[1:]:
        if target >= len(row) or not step1._is_number(row[target]):
            continue
        counted += 1
        if _round_half_up(step2.guess(train, row)) == _round_half_up(row[target]):
            hits += 1

    return hits / counted if counted else 0.0


def accuracy_within(train, test, slack=1):
    """Share of unseen batches guessed within `slack` whole points.

    The strict accuracy() above is harsh on a panel that argues over single
    points; this is the companion number a winemaker usually wants next to
    it.  slack=0 reproduces accuracy().
    """
    if not test or len(test) < 2:
        return 0.0

    names, _goals = step1._split_header(test[0])
    target = step2._target_index(names)
    if target is None:
        return 0.0

    hits = 0
    counted = 0
    for row in test[1:]:
        if target >= len(row) or not step1._is_number(row[target]):
            continue
        counted += 1
        error = abs(_round_half_up(step2.guess(train, row))
                    - _round_half_up(row[target]))
        if error <= slack:
            hits += 1

    return hits / counted if counted else 0.0


# ---------------------------------------------------------------------------
# demo / sanity check
# ---------------------------------------------------------------------------

def _sample_pairs(count, n, seed=RANDOM_STATE):
    """`count` distinct-index pairs drawn from 0..n-1."""
    rng = np.random.default_rng(seed)
    pairs = []
    while len(pairs) < count and n > 1:
        i, j = int(rng.integers(0, n)), int(rng.integers(0, n))
        if i != j:
            pairs.append((i, j))
    return pairs


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.load_csv(sys.argv[1])
        names, _ = step1._split_header(table[0])
        target = step2._target_index(names)

        body = table[1:]
        cut = len(body) // 2
        train = [table[0]] + body[:cut]
        test = [table[0]] + body[cut:]

        started = time.time()

        print("Score estimates on batches never seen before:")
        print("  trained on {} batches, tested on {}"
              .format(len(train) - 1, len(test) - 1))
        print("  exactly right        : {:.1%}".format(accuracy(train, test)))
        print("  within one point     : {:.1%}"
              .format(accuracy_within(train, test, 1)))

        tau, zmin = _calibrate(step2._fit(train))
        print("\nWhen is A-beats-B a real difference?")
        print("  smallest believable gap : {:.2f} points".format(tau))
        print("  ... and at least        : {:.2f} x the model's own wobble"
              .format(zmin))

        rows = test[1:]
        pairs = _sample_pairs(500, len(rows))
        verdicts = {"A": 0, "B": 0, "same": 0}
        right = 0
        called = 0
        ties = 0
        for i, j in pairs:
            verdict = certify(train, rows[i], rows[j])
            verdicts[verdict] += 1
            if target is None:
                continue
            truth = float(rows[i][target]) - float(rows[j][target])
            actual = "same" if truth == 0 else ("A" if truth > 0 else "B")
            if actual == "same":
                ties += 1
            if verdict == actual:
                right += 1
            if verdict != "same":
                called += 1

        print("  on {} test pairs        : {} A, {} B, {} same"
              .format(len(pairs), verdicts["A"], verdicts["B"], verdicts["same"]))
        print("  verdict matches panel   : {:.1%}  ({} of the pairs truly tied)"
              .format(right / max(1, len(pairs)), ties))
        print("  differences called      : {}".format(called))
        print("\nwhole split took {:.1f} seconds".format(time.time() - started))
    else:
        print(__doc__)
