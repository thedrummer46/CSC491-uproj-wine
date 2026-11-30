"""
step5.py -- Choosing what to taste, when tasting is the expensive part.

The last two requests from the winemaker, and the first ones where the
answer costs something to find out:

    "The panel can only taste 20 batches this month.  Which 20 should they
     taste to find our best wine?"
        -> taste(rows, label, budget=20) -> the batches it chose, in order

    "Find me a batch that scores high but stays low in alcohol, while
     tasting as few batches as possible."
        -> choose(rows, label, budget=20) -> the best batch found

What is different about this step
---------------------------------
In steps 1-4 the goal columns were already filled in.  Here they are not:
every data row arrives with '?' in "Quality+" and "Alcohol-", and the only
way to learn a batch's goals is to spend one of the month's tastings:

    label(row) -> the same batch with its goals filled in

So this file never gets to see a goal it has not paid for.  The lab sheet
-- everything that is not a goal -- is free and known for all 1279 rows,
and that is what the choosing is done from.

Data convention is step1's: rows[0] is the header, "+" marks a goal to
maximize, "-" one to minimize, the rest are lab readings.  The header
parsing, the "is this a number?" test, the median blank-filling, the
feature vectors and the notion of "distance to heaven" all come from
step1/step2 -- '?' simply fails step1._is_number, so the existing
machinery already does the right thing with an untasted cell.

How the 20 tastings are spent
-----------------------------
1. Seven *seed* tastings, spread deliberately wide.  The lab sheets are
   clustered (step2's KMeans idea, reused) and the batch nearest each
   centroid is tasted.  With nothing learned yet, the most useful thing a
   tasting can do is cover the cellar rather than confirm a hunch; this
   also gives the two goals an honest scale before anything is ranked.

2. Thirteen *guided* tastings, one at a time.  After each tasting two
   random forests are refitted on everything tasted so far -- one for
   Quality+, one for Alcohol- -- from the lab sheet alone.  Every untasted
   batch is then scored by the winemaker's own yardstick from step1:
   distance to the ideal corner (high Quality, low Alcohol), with both
   goals min-max normalized so neither unit shouts down the other.

   The forests are fitted on the same rows with the same seed, so tree k
   of the Quality forest and tree k of the Alcohol forest saw the same
   bootstrap of the tasted batches.  Tree k is therefore one coherent
   opinion about the whole cellar, and running the distance through each
   tree gives a spread, not just a number: the model's own statement of
   how much it is guessing about that batch (the same idea step3 used to
   decide when a difference was real).

   The next batch tasted is the one maximizing

        -(expected distance) + kappa x (spread of that distance)

   -- an upper-confidence rule, so a batch is worth a tasting either
   because it looks good or because nobody knows.  `kappa` is walked down
   to zero across the month: on the final tasting there is no future left
   to inform, so it is spent on the best-looking batch outright.

`choose` runs exactly that search and then returns the tasted batch
closest to heaven, scored on the real panel numbers rather than on any
prediction -- the answer it hands back is a batch that was genuinely
tasted and genuinely good, not a hope.

Speed
-----
Per guided round: two forests of 60 trees on at most 20 rows (milliseconds)
and 120 single-tree predictions over 1279 rows (a few milliseconds).
Thirteen rounds plus one KMeans over 1279x10 lands the whole of `taste`
in well under a second; `choose` is one `taste`.  Both calls together are
a rounding error inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

import step1
import step2


# --- the month's allowance -------------------------------------------------

BUDGET = 20               # tastings the panel can sit through

# --- search knobs ----------------------------------------------------------

SEED_SHARE = 0.35         # share of the budget spent covering the cellar
MAX_SEEDS = 8             # ...but never more than this many seeds
N_TREES = 60              # trees per goal forest; 20 training rows is small
KAPPA = 1.0               # how loudly uncertainty speaks, at the start
RANDOM_STATE = 0
EPS = 1e-9


# ---------------------------------------------------------------------------
# columns: the lab sheet is free, the goals are not
# ---------------------------------------------------------------------------

def _feature_indices(names, goals):
    """Every column that is known before tasting: the sheet minus the goals.

    step2._feature_indices drops only the score column, because in step2
    the rest of the sheet really was available.  Here *every* goal cell is
    '?' until paid for, so all of them are dropped.
    """
    goal_columns = set(index for index, _weight in goals)
    return [i for i in range(len(names)) if i not in goal_columns]


def _design(rows, names, features):
    """The whole cellar as a feature matrix, blanks filled with medians.

    Reuses step2's per-column median fills and step2's row-to-vector, so a
    batch is described here exactly as it would be in step2.
    """
    data = [row for row in rows[1:]]
    if not features:
        return data, np.zeros((len(data), 0), dtype=float)
    fills = step2._fill_values(rows, names, features)
    X = np.asarray([step2._vector(row, features, fills) for row in data],
                   dtype=float)
    return data, X


def _scaled(X):
    """Lab sheets on a common scale, for measuring "spread deliberately wide"."""
    if X.shape[1] == 0 or len(X) < 2:
        return X
    return StandardScaler().fit_transform(X)


# ---------------------------------------------------------------------------
# seeding: cover the cellar before trying to beat it
# ---------------------------------------------------------------------------

def _seed_count(budget):
    """How many tastings to spend on coverage rather than on a hunch."""
    return max(2, min(MAX_SEEDS, int(round(SEED_SHARE * budget)), budget))


def _seed_indices(scaled, count):
    """One representative batch per cluster of lab sheets.

    Returns up to `count` distinct row positions, each the member sitting
    closest to its cluster's centre -- the most ordinary example of its
    kind, which is what makes it a good thing to learn from.
    """
    n = len(scaled)
    if count >= n or scaled.shape[1] == 0 or n < 2:
        return list(range(min(count, n)))

    model = KMeans(n_clusters=count, n_init=10,
                   random_state=RANDOM_STATE).fit(scaled)

    picks = []
    for label in range(count):
        members = np.flatnonzero(model.labels_ == label)
        if len(members) == 0:
            continue
        offset = scaled[members] - model.cluster_centers_[label]
        nearest = members[int(np.argmin(np.einsum("ij,ij->i", offset, offset)))]
        picks.append(int(nearest))

    seen = set()
    out = []
    for index in picks:
        if index not in seen:
            seen.add(index)
            out.append(index)
    # A collapsed cluster would leave us short; top up in CSV order.
    for index in range(n):
        if len(out) >= count:
            break
        if index not in seen:
            seen.add(index)
            out.append(index)
    return out[:count]


def _farthest_untasted(scaled, tasted):
    """The untasted batch least like anything tasted so far.

    Used only when there is nothing to model yet -- a pure coverage move.
    """
    n = len(scaled)
    untasted = [i for i in range(n) if i not in tasted]
    if not untasted:
        return None
    if not tasted or scaled.shape[1] == 0:
        return untasted[0]

    known = scaled[sorted(tasted)]
    best_index, best_distance = untasted[0], -1.0
    for i in untasted:
        offset = known - scaled[i]
        distance = float(np.min(np.einsum("ij,ij->i", offset, offset)))
        if distance > best_distance:
            best_index, best_distance = i, distance
    return best_index


# ---------------------------------------------------------------------------
# the winemaker's yardstick, vectorized
# ---------------------------------------------------------------------------

def _scales_from(values, weights):
    """Per-goal (low, span) over a pile of observed and predicted values.

    Same min-max normalization step1._goal_scales performs, but the pool
    includes the model's predictions for the untasted batches: after six
    tastings the observed range is too narrow to scale two goals against
    each other, while the predicted range already spans the cellar.
    """
    lows = np.zeros(len(weights), dtype=float)
    spans = np.ones(len(weights), dtype=float)
    for g in range(len(weights)):
        pool = values[g]
        if len(pool) == 0:
            continue
        low, high = float(np.min(pool)), float(np.max(pool))
        lows[g] = low
        spans[g] = (high - low) if (high - low) > EPS else 1.0
    return lows, spans


def _distance(predictions, lows, spans, weights):
    """Distance to heaven for a stack of predicted goal vectors.

    `predictions` has shape (..., n_goals).  Each goal is min-max
    normalized and flipped so 1.0 is always the desirable end, and the
    result is the root-mean-square gap to the all-ones ideal -- exactly
    step1._distance_to_heaven, evaluated on many rows at once.  Smaller is
    better, and a batch must do well on *every* goal to score well.
    """
    norm = (predictions - lows) / spans
    oriented = np.where(weights > 0, norm, 1.0 - norm)
    gap = 1.0 - oriented
    return np.sqrt(np.mean(gap * gap, axis=-1))


# ---------------------------------------------------------------------------
# what to taste next
# ---------------------------------------------------------------------------

def _usable_goals(goals, tasted):
    """Goals that enough tasted batches have actually revealed."""
    usable = []
    for index, weight in goals:
        known = sum(1 for row in tasted.values()
                    if index < len(row) and step1._is_number(row[index]))
        if known >= 2:
            usable.append((index, weight))
    return usable


def _next_pick(X, goals, tasted, kappa):
    """The untasted batch most worth a tasting, or None if nothing to model.

    Fits one forest per goal on the batches tasted so far -- same rows,
    same seed, so tree k across the forests is a single coherent opinion
    about the cellar -- then ranks every untasted batch by an upper
    confidence bound on how close to heaven it is.
    """
    if X.shape[1] == 0:
        return None

    usable = _usable_goals(goals, tasted)
    if not usable:
        return None

    # Train on the batches whose every usable goal is known, so all the
    # forests share one training set and their trees stay paired.
    train_idx = []
    for i, row in sorted(tasted.items()):
        if all(index < len(row) and step1._is_number(row[index])
               for index, _weight in usable):
            train_idx.append(i)
    if len(train_idx) < 2:
        return None

    Xtrain = X[train_idx]
    weights = np.asarray([weight for _index, weight in usable], dtype=float)

    per_goal = []
    observed = []
    for index, _weight in usable:
        y = np.asarray([float(tasted[i][index]) for i in train_idx], dtype=float)
        observed.append(y)
        forest = RandomForestRegressor(
            n_estimators=N_TREES,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
        )
        forest.fit(Xtrain, y)
        # one batched call per tree: trees x cellar
        per_tree = np.asarray([tree.predict(X) for tree in forest.estimators_],
                              dtype=float)
        per_goal.append(per_tree)

    # (trees, batches, goals)
    predictions = np.stack(per_goal, axis=-1)

    typical = predictions.mean(axis=0)
    pool = [np.concatenate([observed[g], typical[:, g]])
            for g in range(len(usable))]
    lows, spans = _scales_from(pool, weights)

    distances = _distance(predictions, lows, spans, weights)
    expected = distances.mean(axis=0)
    wobble = distances.std(axis=0)

    score = -expected + kappa * wobble
    score[sorted(tasted)] = -np.inf          # never pay for the same batch twice

    best = int(np.argmax(score))
    if not np.isfinite(score[best]):
        return None
    return best


# ---------------------------------------------------------------------------
# taste: spend the month's tastings
# ---------------------------------------------------------------------------

def _spend(data, index, label, tasted, order):
    """Taste one batch: one call to `label`, recorded in tasting order."""
    row = data[index]
    result = label(row)
    if result is None:                       # a labeller that mutates in place
        result = row
    tasted[index] = list(result)
    order.append(index)


def taste(rows, label, budget=BUDGET):
    """Choose which batches the panel should taste, and taste them.

    Returns the labelled batches in the order they were tasted, so the
    winemaker can see how the month unfolded.  `label` is called at most
    `budget` times -- once per returned row, never twice on the same batch
    -- and only on rows drawn from `rows`.

    The first few tastings deliberately spread across the cellar; the rest
    chase whichever untasted batch has the best chance of beating what has
    been found, counting both how good it looks and how little is known
    about it.
    """
    if not rows or len(rows) < 2 or not budget or budget <= 0:
        return []

    header = rows[0]
    names, goals = step1._split_header(header)
    features = _feature_indices(names, goals)
    data, X = _design(rows, names, features)
    if not data:
        return []

    budget = min(int(budget), len(data))
    scaled = _scaled(X)

    tasted = {}
    order = []

    for index in _seed_indices(scaled, _seed_count(budget)):
        if len(order) >= budget:
            break
        if index not in tasted:
            _spend(data, index, label, tasted, order)

    seeded = len(order)
    rounds = max(1, budget - seeded)

    while len(order) < budget:
        # Exploration fades to nothing: the last tasting has no future to
        # inform, so it is spent on the best-looking batch outright.
        left = budget - len(order)
        kappa = KAPPA * (left - 1) / max(1, rounds - 1) if rounds > 1 else 0.0

        pick = _next_pick(X, goals, tasted, kappa)
        if pick is None or pick in tasted:
            pick = _farthest_untasted(scaled, set(tasted))
        if pick is None:
            break
        _spend(data, pick, label, tasted, order)

    return [tasted[i] for i in order]


# ---------------------------------------------------------------------------
# choose: the one batch to show the winemaker
# ---------------------------------------------------------------------------

def best_of(header, labelled):
    """The batch closest to heaven among already-tasted batches.

    Scored on the panel's real numbers with step1's own yardstick, so the
    answer is a batch that was measured, not predicted.  Ties keep the
    earlier tasting, which is the cheaper evidence.
    """
    if not labelled:
        return None

    _names, goals = step1._split_header(header)
    if not goals:
        return list(labelled[0])

    scales = step1._goal_scales(labelled, goals)
    scored = [(step1._distance_to_heaven(row, goals, scales), n, row)
              for n, row in enumerate(labelled)]
    scored.sort(key=lambda item: (item[0], item[1]))
    return list(scored[0][2])


def choose(rows, label, budget=BUDGET):
    """Find a batch that scores high while staying low in alcohol.

    Runs the same search as `taste` -- at most `budget` tastings -- and
    hands back the best of what it tasted: the batch nearest the ideal
    corner of the goal space, judged on its real Quality+ and Alcohol-.

    With no tastings allowed there is nothing to compare, so the first
    batch is returned unchanged; that is an honest "you gave me no
    information", not a recommendation.
    """
    if not rows or len(rows) < 2:
        return []

    tasted = taste(rows, label, budget)
    if not tasted:
        return list(rows[1])

    best = best_of(rows[0], tasted)
    return best if best is not None else list(tasted[0])


# ---------------------------------------------------------------------------
# convenience: the trade-off curve behind the single answer
# ---------------------------------------------------------------------------

def front(header, labelled):
    """The non-dominated tasted batches: the quality/alcohol trade-off.

    `choose` returns one point from this set; a winemaker who wants to see
    the alternatives -- half a point of quality for a point less alcohol --
    can look at the whole of it.
    """
    _names, goals = step1._split_header(header)
    if not goals or not labelled:
        return [list(row) for row in labelled]

    def oriented(row):
        out = []
        for index, weight in goals:
            if index >= len(row) or not step1._is_number(row[index]):
                return None
            out.append(weight * float(row[index]))   # bigger is always better
        return out

    points = [(oriented(row), row) for row in labelled]
    points = [(values, row) for values, row in points if values is not None]

    keep = []
    for values, row in points:
        dominated = any(
            all(other >= mine for other, mine in zip(rival, values))
            and any(other > mine for other, mine in zip(rival, values))
            for rival, _row in points)
        if not dominated:
            keep.append(list(row))
    return keep


# ---------------------------------------------------------------------------
# demo / sanity check -- the cellar with its goals hidden again
# ---------------------------------------------------------------------------

def _hide_goals(table):
    """Mask every goal cell with '?' and return (masked_rows, label, stats).

    This is the harness the winemaker's month really is: the lab sheets are
    all visible, and a goal can only be read by spending a tasting.
    """
    _names, goals = step1._split_header(table[0])
    goal_columns = set(index for index, _weight in goals)

    masked = [list(table[0])]
    truth = {}
    for row in table[1:]:
        shown = ["?" if i in goal_columns else cell
                 for i, cell in enumerate(row)]
        masked.append(shown)
        truth[id(shown)] = list(row)

    stats = {"calls": 0}

    def label(row):
        stats["calls"] += 1
        full = truth.get(id(row))
        return list(full) if full is not None else list(row)

    return masked, label, stats


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.load_csv(sys.argv[1])
        names, goals = step1._split_header(table[0])
        goal_names = [names[i] for i, _w in goals]

        # What a clairvoyant winemaker would pick, for comparison only.
        scales = step1._goal_scales(table[1:], goals)
        ranked = sorted(table[1:],
                        key=lambda r: step1._distance_to_heaven(r, goals, scales))
        ideal = ranked[0]

        print("Cellar: {} batches, goals {}"
              .format(len(table) - 1, ", ".join(goal_names)))
        print("Tasting budget: {}\n".format(BUDGET))

        started = time.time()

        masked, label, stats = _hide_goals(table)
        picked = taste(masked, label, BUDGET)
        print("Which {} to taste (in order):".format(BUDGET))
        print("  tastings spent: {}".format(stats["calls"]))
        for n, row in enumerate(picked, start=1):
            print("  {:>2}. ".format(n) + ", ".join(
                "{}={:g}".format(names[i], float(row[i])) for i, _w in goals))

        masked, label, stats = _hide_goals(table)
        best = choose(masked, label, BUDGET)
        print("\nBest batch found (tastings spent: {}):".format(stats["calls"]))
        print("  " + ", ".join("{}={:g}".format(names[i], float(best[i]))
                               for i, _w in goals))
        print("  the whole cellar's best would have been:")
        print("  " + ", ".join("{}={:g}".format(names[i], float(ideal[i]))
                               for i, _w in goals))

        found = step1._distance_to_heaven(best, goals, scales)
        beaten = sum(1 for row in table[1:]
                     if step1._distance_to_heaven(row, goals, scales) > found)
        print("  it beats {:.1%} of the cellar, having tasted {:.1%} of it"
              .format(beaten / max(1, len(table) - 1),
                      stats["calls"] / max(1, len(table) - 1)))

        print("\nTrade-off among the batches tasted:")
        for row in front(masked[0], picked):
            print("  " + ", ".join("{}={:g}".format(names[i], float(row[i]))
                                   for i, _w in goals))

        print("\nboth requests took {:.1f} seconds".format(time.time() - started))
    else:
        print(__doc__)
