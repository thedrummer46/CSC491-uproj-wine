"""
step6.py -- Why the poor batches are poor, and what really moves the score.

The winemaker's last two questions, asked after a disappointing flight:

    "Which two or three readings matter most for whether a batch scores
     well?"
        -> blame(train, k=3) -> ['Alcohol-free lab reading', ...]

    "Our low-scoring batches: which lab readings are dragging them down?"
        -> dragging(train) -> [(column name, 'high' | 'low'), ...]

Data convention is step1's: rows[0] is the header, rows[1:] are numbers,
"+" marks a goal to maximize, "-" one to minimize, everything else is a
lab reading.  Header parsing, the "is this a number?" test, the median
blank-filling and the row-to-vector step all come from step1/step2; the
lab-sheet-only column list comes from step5; the "poor batch" cutoff comes
from step4, so the line drawn here is the same line the winemaker already
uses to decide what goes in front of the panel.

Only lab readings are ever named
--------------------------------
step2 happily feeds "Alcohol-" to its forest, because alcohol is measured
long before the panel sits and it is the most informative number on the
sheet.  That is the right call for *predicting* a score, and the wrong one
for *explaining* it: telling a winemaker "lower the alcohol" when alcohol
is itself one of the two things being optimized is advice about the
scoreboard, not about the wine.  So this file models Quality+ from the lab
readings alone -- step5._feature_indices drops every goal column -- and
neither answer can ever name a goal.

How "matters most" is decided
-----------------------------
Not by the forest's built-in importances: those reward columns with many
distinct values and are measured on data the trees have already
memorized.  Instead, permutation importance measured *out of fold*.  The
training batches are split five ways; each fifth is scored by a forest
that never saw it; then one column at a time is shuffled and the drop in
that held-out score is recorded.  A column is important exactly when
scrambling it costs the model real accuracy on batches it has not seen.
Fold results are averaged, weighted by how many batches each fold held
back.

How "dragging them down" is decided
-----------------------------------
A counterfactual, asked of the same out-of-fold forests.  For every poor
batch (Quality+ below 6) and every lab reading, the reading is moved to
the value it typically takes in a *good* batch -- everything else left
exactly as it is -- and the forest is asked again.  The average rise in
predicted score is how much that one reading is costing the poor batches.

That is a stronger claim than "poor batches differ here".  Two readings
can both differ from the good batches while only one of them changes the
predicted score; this ranks them by the score, which is what the
winemaker actually wants back.  The direction is read off the same
arithmetic: if the improvement comes from bringing the reading *down* to
the good-batch level, the reading is reported 'high'; if from bringing it
up, 'low'.  Readings worth less than a hundredth of a panel point are not
reported at all -- that is rounding, not a lever.

Speed
-----
Five forests of 200 trees on ~1,000 batches x 10 readings: a couple of
seconds, fitted once and shared by both answers (they are each called
once, and the second call reuses the first's cache).  Permutation
importance adds 10 columns x 5 shuffles of ~256-row predictions, and the
counterfactual adds 10 columns x ~150-row predictions per fold -- both a
few hundred milliseconds.  The whole of step6 lands in single-digit
seconds, well inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import KFold

import step1
import step2
import step4
import step5


# --- what counts as a poor batch -------------------------------------------

# The winemaker's own line, borrowed from step4: a batch worth tasting
# scores 6 or better, so "poor" is anything below that.
POOR_BELOW = step4.WORTH_THRESHOLD

# --- modelling knobs -------------------------------------------------------

N_TREES = 200             # trees per fold forest
MIN_LEAF = 2              # a leaf of one batch explains only that batch
CV_FOLDS = 5              # folds used to hold batches back
MIN_FOLD_ROWS = 10        # a fold smaller than this teaches nothing
N_REPEATS = 5             # shuffles per column in the importance measure
RANDOM_STATE = 0

# Smallest counterfactual worth repeating out loud, in panel points.
MIN_GAIN = 0.01

EPS = 1e-9

# One fitted explanation per training set.  blame() and dragging() are each
# called once on the same rows, so the second of them pays nothing.
_CACHE = {}
_CACHE_LIMIT = 2


# ---------------------------------------------------------------------------
# columns: lab readings only
# ---------------------------------------------------------------------------

def _reading_indices(names, goals):
    """The columns this file is allowed to talk about.

    step5 already draws exactly this line -- everything that is not a goal
    -- for the opposite reason (there, goals are unknown until paid for;
    here, naming one would be useless advice).
    """
    return step5._feature_indices(names, goals)


def _splits(n):
    """(train, held-back) index pairs for measuring unseen-batch behaviour.

    With too few batches to hold any back, the single degenerate split is
    returned: the numbers are then in-sample and optimistic, but a handful
    of rows cannot support anything better and silence would be worse.
    """
    everything = np.arange(n)
    if n < 2 * MIN_FOLD_ROWS:
        return [(everything, everything)]
    folds = max(2, min(CV_FOLDS, n // MIN_FOLD_ROWS))
    splitter = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    return list(splitter.split(everything))


def _forest():
    """A forest for explaining rather than for squeezing out accuracy."""
    return RandomForestRegressor(
        n_estimators=N_TREES,
        min_samples_leaf=MIN_LEAF,
        random_state=RANDOM_STATE,
    )


# ---------------------------------------------------------------------------
# the shared explanation, computed once per training set
# ---------------------------------------------------------------------------

def _good_targets(X, y, n_features):
    """The value each reading typically takes in a batch that scores well.

    Falls back to the median over all batches when the cellar has no good
    batch at all -- then "where a good batch sits" is unknowable and the
    typical batch is the only honest reference point.
    """
    good = X[y >= POOR_BELOW] if len(y) else X
    if len(good) == 0:
        good = X
    targets = np.zeros(n_features, dtype=float)
    for j in range(n_features):
        column = good[:, j]
        targets[j] = step1._median([float(v) for v in column]) if len(column) else 0.0
    return targets


def _explain(train):
    """Fit the out-of-fold forests and measure both answers at once.

    Returns a bundle holding, per lab reading:
        importance -- mean drop in held-out accuracy when it is shuffled
        gain       -- mean rise in a poor batch's predicted score when it
                      is moved to its typical good-batch value
        direction  -- 'high' or 'low': which way that move went
    """
    if not train or len(train) < 2:
        return None

    signature = step2._signature(train)
    cached = _CACHE.get(signature)
    if cached is not None:
        return cached

    names, goals = step1._split_header(train[0])
    target = step2._target_index(names)
    readings = _reading_indices(names, goals)

    bundle = {
        "signature": signature,
        "names": names,
        "target": target,
        "readings": readings,
        "importance": np.zeros(len(readings), dtype=float),
        "gain": np.zeros(len(readings), dtype=float),
        "direction": ["high"] * len(readings),
        "n_poor": 0,
        "n_scored": 0,
        "oof_mae": float("nan"),
    }

    if target is None or not readings:
        return _remember(signature, bundle)

    # Only scored batches can explain a score.
    scored = [row for row in train[1:]
              if target < len(row) and step1._is_number(row[target])]
    if len(scored) < 4:
        return _remember(signature, bundle)

    fills = step2._fill_values(train, names, readings)
    X = np.asarray([step2._vector(row, readings, fills) for row in scored],
                   dtype=float)
    y = np.asarray([float(row[target]) for row in scored], dtype=float)

    bundle["n_scored"] = len(y)
    bundle["n_poor"] = int(np.count_nonzero(y < POOR_BELOW))

    good_targets = _good_targets(X, y, len(readings))
    bundle["good_targets"] = good_targets

    importance = np.zeros(len(readings), dtype=float)
    weight_total = 0.0
    gain_sum = np.zeros(len(readings), dtype=float)
    side_sum = np.zeros(len(readings), dtype=float)
    poor_total = 0
    errors = []

    for train_idx, test_idx in _splits(len(y)):
        if len(train_idx) < 2 or len(test_idx) < 1:
            continue

        forest = _forest()
        forest.fit(X[train_idx], y[train_idx])

        held_X, held_y = X[test_idx], y[test_idx]
        errors.extend(np.abs(forest.predict(held_X) - held_y).tolist())

        # --- which readings matter: shuffle one, lose how much accuracy?
        if len(held_y) >= 2 and len(set(held_y.tolist())) > 1:
            result = permutation_importance(
                forest, held_X, held_y,
                n_repeats=N_REPEATS,
                random_state=RANDOM_STATE,
                n_jobs=1,
            )
            importance += result.importances_mean * len(held_y)
            weight_total += len(held_y)

        # --- what drags the poor batches: move one reading, re-ask.
        poor = held_X[held_y < POOR_BELOW]
        if len(poor) == 0:
            continue
        poor_total += len(poor)
        baseline = forest.predict(poor)
        for j in range(len(readings)):
            moved = poor.copy()
            moved[:, j] = good_targets[j]
            gains = forest.predict(moved) - baseline
            gain_sum[j] += float(np.sum(gains))
            # Which way did the helpful move go?  Weighted by how much it
            # helped, so the direction describes the batches it helped.
            side_sum[j] += float(np.sum(gains * np.sign(poor[:, j]
                                                        - good_targets[j])))

    if weight_total > 0:
        bundle["importance"] = importance / weight_total
    if poor_total > 0:
        bundle["gain"] = gain_sum / poor_total
        bundle["direction"] = ["high" if side >= 0 else "low"
                               for side in side_sum]
    if errors:
        bundle["oof_mae"] = float(np.mean(errors))

    return _remember(signature, bundle)


def _remember(signature, bundle):
    """Keep one explanation per training set, forgetting the old ones."""
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[signature] = bundle
    return bundle


# ---------------------------------------------------------------------------
# blame: the two or three readings that decide a score
# ---------------------------------------------------------------------------

def blame(train, k=3):
    """The k lab readings that matter most for Quality+, best first.

    Importance is the loss of accuracy on *held-out* batches when that one
    reading is scrambled, averaged over five folds.  Only lab readings are
    candidates: a goal column can never be returned, however predictive it
    is, because "lower the alcohol" is advice about the goal and not about
    the wine.

    Fewer than k names come back when the cellar has fewer readings than
    that, or when no reading survives as even slightly informative --
    inventing a third name to fill the list would be a claim this file
    cannot support.
    """
    bundle = _explain(train)
    if bundle is None:
        return []

    try:
        k = int(k)
    except (TypeError, ValueError):
        k = 3
    if k <= 0:
        return []

    names = bundle["names"]
    readings = bundle["readings"]
    importance = bundle["importance"]
    if len(readings) == 0:
        return []

    # Column order breaks ties deterministically, keeping CSV order.
    ranked = sorted(range(len(readings)),
                    key=lambda j: (-float(importance[j]), j))

    out = []
    for j in ranked:
        if len(out) >= k:
            break
        if float(importance[j]) <= 0.0 and out:
            # Scrambling it cost nothing; stop rather than pad the list.
            break
        out.append(names[readings[j]])

    # Belt and braces: a goal must never be named here.
    _names, goals = step1._split_header(train[0]) if train else ([], [])
    forbidden = set(_names[i] for i, _w in goals)
    return [name for name in out if name not in forbidden]


# ---------------------------------------------------------------------------
# dragging: what is wrong with the poor batches
# ---------------------------------------------------------------------------

def dragging(train):
    """Readings that sit too high or too low in the poor batches, worst first.

    A batch is poor when its Quality+ is below 6 -- the same cutoff step4
    uses to decide what is worth a tasting.  For each lab reading, every
    poor batch is asked a counterfactual: with this one reading moved to
    where a good batch keeps it and everything else untouched, what would
    the panel have given?  The average rise in that predicted score is the
    reading's severity, and whether the helpful move was downward or
    upward is reported as 'high' or 'low'.

    Returns [] when there are no poor batches, no scores, no lab readings,
    or when no single reading is worth as much as a hundredth of a point:
    all five are honest answers to "what is dragging them down?".
    """
    bundle = _explain(train)
    if bundle is None:
        return []

    names = bundle["names"]
    readings = bundle["readings"]
    gain = bundle["gain"]
    direction = bundle["direction"]

    if not len(readings) or bundle["n_poor"] == 0:
        return []

    ranked = sorted(range(len(readings)),
                    key=lambda j: (-float(gain[j]), j))

    out = []
    for j in ranked:
        if float(gain[j]) < MIN_GAIN:
            break
        out.append((names[readings[j]], direction[j]))
    return out


# ---------------------------------------------------------------------------
# convenience: the evidence behind the two answers
# ---------------------------------------------------------------------------

def why(train):
    """Everything the two answers were read off, for a winemaker who asks.

    A list of dicts, one per lab reading, ordered by importance: the name,
    the held-out importance, the counterfactual gain in a poor batch, the
    direction, and where a good batch keeps that reading.  Purely
    descriptive -- blame() and dragging() do not depend on it.
    """
    bundle = _explain(train)
    if bundle is None:
        return []

    names = bundle["names"]
    readings = bundle["readings"]
    targets = bundle.get("good_targets")

    order = sorted(range(len(readings)),
                   key=lambda j: (-float(bundle["importance"][j]), j))
    out = []
    for j in order:
        out.append({
            "reading": names[readings[j]],
            "importance": float(bundle["importance"][j]),
            "gain_in_poor_batches": float(bundle["gain"][j]),
            "direction": bundle["direction"][j],
            "typical_in_good_batches": (float(targets[j])
                                        if targets is not None else None),
        })
    return out


def report(train, k=3):
    """A few lines of plain English, for pinning up in the cellar."""
    bundle = _explain(train)
    if bundle is None:
        return "No batches to look at."

    lines = []
    lines.append("{} scored batches, {} of them poor (below {:g})."
                 .format(bundle["n_scored"], bundle["n_poor"], POOR_BELOW))
    if not math.isnan(bundle["oof_mae"]):
        lines.append("Score estimates on unseen batches are off by {:.2f} "
                     "points on average.".format(bundle["oof_mae"]))

    top = blame(train, k)
    if top:
        lines.append("What decides a score: " + ", ".join(top) + ".")
    else:
        lines.append("No single reading stands out as deciding a score.")

    problems = dragging(train)
    if problems:
        lines.append("What is dragging the poor batches down:")
        details = {entry["reading"]: entry for entry in why(train)}
        for name, side in problems:
            entry = details.get(name, {})
            lines.append("  {} is too {} -- bringing it to {:.3g} is worth "
                         "{:+.2f} points".format(
                             name, side,
                             entry.get("typical_in_good_batches", float("nan")),
                             entry.get("gain_in_poor_batches", 0.0)))
    else:
        lines.append("Nothing in the lab sheet explains the poor batches.")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# demo / sanity check -- mirrors the stated workload
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.load_csv(sys.argv[1])
        names, goals = step1._split_header(table[0])

        body = table[1:]
        cut = int(len(body) * 0.8)
        train = [table[0]] + body[:cut]
        test = [table[0]] + body[cut:]

        started = time.time()

        print("Trained on {} batches, {} held back.\n"
              .format(len(train) - 1, len(test) - 1))

        top = blame(train, 3)
        print("The readings that matter most for the panel's score:")
        for n, name in enumerate(top, start=1):
            print("  {}. {}".format(n, name))
        if not top:
            print("  (none stood out)")

        print("\nWhat is dragging the poor batches down (worst first):")
        for name, side in dragging(train):
            print("  {:<18} too {}".format(name, side))

        print("\nFull evidence:")
        print("  {:<18} {:>10} {:>10} {:>6} {:>12}"
              .format("reading", "importance", "gain", "way", "good batch"))
        for entry in why(train):
            print("  {:<18} {:>10.4f} {:>10.3f} {:>6} {:>12.4g}"
                  .format(entry["reading"], entry["importance"],
                          entry["gain_in_poor_batches"], entry["direction"],
                          entry["typical_in_good_batches"]))

        print("\n" + report(train, 3))
        print("\nboth requests took {:.1f} seconds".format(time.time() - started))
    else:
        print(__doc__)
