"""Step 5 helpers for the winemaker's AI assistant.

The last two requests, both about spending a scarce tasting panel wisely.  In
this step the goal cells of every batch (``Alcohol-``, ``Quality+``) arrive as
``'?'``: nobody has tasted them yet.  ``label(row)`` hands back that same
batch with its goals filled in, and each call is one tasting -- the expensive
thing we are rationing.

  * ``taste(rows, label, budget=20)``  -> the batches to put in front of the
                                          panel this month, in tasting order.
  * ``choose(rows, label, budget=20)`` -> one batch that scores high while
                                          staying low in alcohol.

How the budget is spent
-----------------------
Two phases, the usual shape of an active search:

  1. *Look around.*  The first few tastings go to batches that are as unlike
     each other as possible -- a farthest-point sweep over the lab readings,
     which every batch has whether or not it has been tasted.  This buys a
     picture of the whole cellar instead of twenty samples of one corner.

  2. *Close in.*  After that, each remaining tasting is aimed.  One cheap
     surrogate per goal column is grown from the batches tasted so far
     (:mod:`step4`'s running-totals model, fed one new batch at a time, never
     refitted from scratch), every untasted batch is scored by those
     surrogates, and the most promising one goes to the panel.  Promise is
     the predicted goal score plus a novelty bonus for sitting far from
     anything tasted yet; the bonus fades to nothing as the budget runs down,
     so the last tastings are pure exploitation.

Nothing here is wine-specific: the goals are whatever the header marks with
``+`` and ``-``, and everything else on the sheet is evidence.  Because the
winemaker asks for a batch that *scores high* but stays low in alcohol, the
goals being maximized carry more weight than the ones being minimized -- see
``PRIMARY_WEIGHT``.

Rows arrive in the shape used throughout: a list of lists whose first element
is the header row of strings.  :mod:`step1` reads the header and pulls numbers
safely out of a row, :mod:`step2` supplies the squared distance used for
spreading the first picks, and :mod:`step4` is the surrogate.

Plain Python 3, standard library only.
"""

from math import sqrt

import step1
import step2
import step4

# The panel's month: twenty tastings.
BUDGET = 20

# Share of the budget spent looking around before any modelling, held between
# MIN_INIT and MAX_INIT so that neither phase is starved.
INIT_FRACTION = 0.4
MIN_INIT = 3
MAX_INIT = 8

# Weight of the novelty bonus at the first aimed tasting; it decays to 0.
BETA = 0.5

# Goals we maximize lead ("scores high"); goals we minimize are the brake
# ("stays low in alcohol").
PRIMARY_WEIGHT = 2.0

_EPS = step2._EPS


# ---------------------------------------------------------------- header info

def _plain(name):
    """Column name with every goal marker stripped off."""
    name = str(name).strip()
    while name.endswith("+") or name.endswith("-"):
        name = name[:-1]
    return name.strip() or "reading"


def _columns(header):
    """Return (goals, labs): goal index -> +1/-1, and the lab reading indices."""
    goals = step1._goal_weights(header)
    labs = [i for i in range(len(header)) if i not in goals]
    return goals, labs


def _lab_space(header, data, labs):
    """The lab readings as 0..1 vectors, one per batch.

    Only columns with some spread are kept -- a constant reading cannot tell
    two batches apart.  A reading that cannot be read sits at mid-range.
    """
    live = []
    ranges = []
    for i in labs:
        vals = step1._numbers(data, i)
        if not vals:
            continue
        lo, hi = min(vals), max(vals)
        if hi <= lo:
            continue
        live.append(i)
        ranges.append((lo, hi))

    points = []
    for row in data:
        vec = []
        for i, (lo, hi) in zip(live, ranges):
            v = step1._value(row, i)
            vec.append(0.5 if v is None else (v - lo) / (hi - lo))
        points.append(vec)
    return live, points


# ------------------------------------------------------------ looking around

def _spread_picks(points, k):
    """``k`` batches as unlike one another as possible (farthest-point sweep).

    Starts from the most ordinary batch -- the one nearest the middle of the
    cellar -- then repeatedly takes whichever batch is farthest from
    everything picked so far.  Deterministic, and cheap: ``k`` passes.
    """
    n = len(points)
    k = max(0, min(k, n))
    if k == 0:
        return []
    dim = len(points[0]) if points[0] else 0
    if dim == 0:
        return list(range(k))

    centroid = [sum(p[j] for p in points) / float(n) for j in range(dim)]
    first, best = 0, None
    for i, p in enumerate(points):
        d = step2._sq(p, centroid)
        if best is None or d < best:
            first, best = i, d

    picks = [first]
    chosen = set(picks)
    far = [step2._sq(p, points[first]) for p in points]

    while len(picks) < k:
        nxt, best = None, None
        for i, d in enumerate(far):
            if i in chosen:
                continue
            if best is None or d > best:
                nxt, best = i, d
        if nxt is None:
            break
        picks.append(nxt)
        chosen.add(nxt)
        here = points[nxt]
        for i, p in enumerate(points):
            d = step2._sq(p, here)
            if d < far[i]:
                far[i] = d
    return picks


# ------------------------------------------------------------- the surrogates

def _surrogate_header(header, live, goal):
    """Header for a one-goal surrogate: the lab readings, then that goal.

    The lab names are stripped of any marker and the goal column is put last,
    so :func:`step2._target_column` lands on the goal whichever marker it
    carries -- which lets :mod:`step4` be reused unchanged, one model per goal.
    """
    return [_plain(header[i]) for i in live] + [str(header[goal]).strip()]


def _sheet(row, live, goal=None):
    """One batch as a surrogate row: lab readings, optionally plus the goal."""
    out = [step1._value(row, i) for i in live]
    if goal is not None:
        out.append(step1._value(row, goal))
    return out


# -------------------------------------------------------------------- scoring

def _goal_values(rows, goals):
    """Goal index -> the readable values of that goal across ``rows``."""
    out = {}
    for g in goals:
        vals = [step1._value(r, g) for r in rows]
        out[g] = [v for v in vals if v is not None]
    return out


def _goal_stats(rows, goals):
    """Goal index -> (lo, hi) over ``rows``, for min-max normalizing."""
    stats = {}
    for g, vals in _goal_values(rows, goals).items():
        if vals:
            stats[g] = (min(vals), max(vals))
    return stats


def _scalarize(values, goals, stats):
    """How good one batch is: weighted mean of its normalized goals, 0..1.

    Each goal is min-max normalized against ``stats`` and flipped when it is
    a goal to minimize, so 1.0 is always "best".  Values outside the known
    range are left unclipped: a surrogate promising better than anything
    tasted should be rewarded for it.  Goals with no spread (or no value)
    carry no information and are skipped.
    """
    total = 0.0
    weight_sum = 0.0
    for g, w in goals.items():
        v = values.get(g)
        if v is None:
            continue
        lo, hi = stats.get(g, (None, None))
        if lo is None or hi <= lo:
            continue
        norm = (v - lo) / (hi - lo)
        weight = PRIMARY_WEIGHT if w > 0 else 1.0
        total += weight * (norm if w > 0 else 1.0 - norm)
        weight_sum += weight
    if weight_sum <= 0.0:
        return 0.0
    return total / weight_sum


def _best(picked, goals):
    """The best of the batches actually tasted, judged on their real goals."""
    if not picked:
        return None
    if not goals:
        return picked[0]

    stats = _goal_stats(picked, goals)
    best_row, best_key = None, None
    for pos, row in enumerate(picked):
        vals = dict((g, step1._value(row, g)) for g in goals)
        score = _scalarize(vals, goals, stats)
        # Ties go to the batch the panel scored highest, then to the earlier
        # tasting, so the answer never depends on dictionary order.
        up = [v for g, v in vals.items() if goals[g] > 0 and v is not None]
        key = (score, sum(up) if up else 0.0, -pos)
        if best_key is None or key > best_key:
            best_row, best_key = row, key
    return best_row


# --------------------------------------------------------------- the search

def _search(rows, label, budget=BUDGET):
    """Spend the tasting budget and return the labelled rows, in order tasted.

    ``label`` is called at most ``budget`` times (and never more often than
    there are batches), always on a row from ``rows`` itself.
    """
    header, data = step1._split(rows)
    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = BUDGET
    if not data or budget <= 0:
        return []
    budget = min(budget, len(data))

    goals, labs = _columns(header)
    live, points = _lab_space(header, data, labs)
    modelling = bool(goals) and bool(live)

    picked = []                 # labelled rows, in tasting order
    done = set()                # pool indices already tasted
    near = [None] * len(data)   # squared distance to the nearest tasted batch

    def taste_one(idx):
        got = label(data[idx])
        picked.append(list(got) if got is not None else list(data[idx]))
        done.add(idx)
        if points and points[0]:
            here = points[idx]
            for j, p in enumerate(points):
                d = step2._sq(p, here)
                if near[j] is None or d < near[j]:
                    near[j] = d

    # Phase 1: look around.  With nothing to model, the whole budget goes here.
    init = int(round(budget * INIT_FRACTION))
    init = min(MAX_INIT, max(MIN_INIT, init), budget)
    if not modelling:
        init = budget
    for idx in _spread_picks(points, init):
        taste_one(idx)
    init = len(picked)

    if not modelling or len(picked) >= budget:
        return picked

    # Phase 2: close in.  Lab readings are pulled out once; the surrogates are
    # grown batch by batch, never refitted from scratch.
    raw = [_sheet(row, live) for row in data]
    models = {}
    for g in goals:
        models[g] = step4.start(_surrogate_header(header, live, g))

    fed = 0
    while True:
        while fed < len(picked):
            row = picked[fed]
            for g, model in models.items():
                step4.learn(model, _sheet(row, live, g))
            fed += 1
        if len(picked) >= budget:
            break

        cand = [i for i in range(len(data)) if i not in done]
        if not cand:
            break

        pred = {}
        for g, model in models.items():
            pred[g] = [step4.predict(model, raw[i]) for i in cand]

        # Normalize each goal over what has been tasted plus what is predicted,
        # so neither scale (score points, % alcohol) can drown out the other.
        known = _goal_values(picked, goals)
        stats = {}
        for g in models:
            vals = list(known.get(g, [])) + pred[g]
            if vals:
                stats[g] = (min(vals), max(vals))

        novel = [sqrt(near[i]) if near[i] else 0.0 for i in cand]
        top = max(novel)
        if top <= _EPS:
            top = 1.0
        spent = len(picked) - init
        left = max(1, budget - init - 1)
        beta = BETA * (1.0 - min(1.0, spent / float(left)))

        best_i, best_acq = None, None
        for pos, i in enumerate(cand):
            vals = dict((g, pred[g][pos]) for g in models)
            acq = _scalarize(vals, goals, stats) + beta * (novel[pos] / top)
            if best_acq is None or acq > best_acq:
                best_i, best_acq = i, acq

        taste_one(best_i if best_i is not None else cand[0])

    return picked


# ------------------------------------------------------------- the two answers

def taste(rows, label, budget=BUDGET):
    """Pick the batches the panel should taste this month, in tasting order.

    Returns the labelled rows -- the batches chosen, each with its goals
    filled in by the tasting -- and calls ``label`` at most ``budget`` times.
    The first few picks are spread as widely as the lab readings allow; the
    rest are aimed by surrogates grown from the tastings already done, so the
    month is spent hunting the cellar's best wine rather than surveying it.
    """
    return _search(rows, label, budget)


def choose(rows, label, budget=BUDGET):
    """Find a batch that scores high while staying low in alcohol.

    Runs the same budgeted search as :func:`taste` and hands back the best of
    the batches it actually tasted -- a batch whose goals the panel has
    confirmed, not a prediction.  "Best" weighs every goal in the header after
    min-max normalizing over the tasted batches, with the goals being
    maximized weighted ``PRIMARY_WEIGHT`` to one: scoring high leads, low
    alcohol decides between the batches that score well.  ``None`` comes back
    only when there is nothing to taste.
    """
    header, _ = step1._split(rows)
    goals, _ = _columns(header)
    return _best(_search(rows, label, budget), goals)


# ------------------------------------------------------------------ self-check

if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.read_csv(sys.argv[1])
        header, rows = step1._split(table)
        goals, _ = _columns(header)
        tgt = step2._target_column(header)

        def blind():
            """The same cellar with every goal cell hidden, plus a labeller."""
            masked = []
            truth = {}
            for row in rows:
                copy = list(row)
                for g in goals:
                    if g < len(copy):
                        copy[g] = "?"
                masked.append(copy)
                truth[id(copy)] = list(row)

            tally = [0]

            def label(row):
                tally[0] += 1
                return list(truth.get(id(row), row))

            return [header] + masked, label, tally

        all_stats = _goal_stats(rows, goals)

        def standing(row):
            """Share of the cellar this batch beats on the goals."""
            mine = _scalarize(dict((g, step1._value(row, g)) for g in goals),
                              goals, all_stats)
            better = 0
            for other in rows:
                vals = dict((g, step1._value(other, g)) for g in goals)
                if _scalarize(vals, goals, all_stats) > mine:
                    better += 1
            return 100.0 * (1.0 - better / float(len(rows)))

        pool, label, tally = blind()
        began = time.time()
        panel = taste(pool, label, BUDGET)
        took = time.time() - began
        scores = [step1._value(r, tgt) for r in panel]
        scores = [s for s in scores if s is not None]
        print("taste : %d batches from %d, %d tastings, %.1fs"
              % (len(panel), len(rows), tally[0], took))
        print("        %s scored: %s"
              % (step1._clean_name(header[tgt]),
                 " ".join("%g" % s for s in scores)))
        if scores:
            print("        best found %g, best in the cellar %g"
                  % (max(scores),
                     max(step1._value(r, tgt) for r in rows
                         if step1._value(r, tgt) is not None)))

        pool, label, tally = blind()
        began = time.time()
        pick = choose(pool, label, BUDGET)
        took = time.time() - began
        print("\nchoose: %d tastings, %.1fs" % (tally[0], took))
        if pick is not None:
            for g in sorted(goals):
                print("        %-16s %g"
                      % (step1._clean_name(header[g]), step1._value(pick, g)))
            print("        beats %.1f%% of the cellar" % standing(pick))
