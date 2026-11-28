"""Step 8 of the winemaker's assistant.

Answers the two requests that come up once a batch has been judged poor and
the question turns from *why* to *what do we do about it*:

  fix(train, row)                  -- "this batch is heading for a poor
                                      score; what is the smallest change to
                                      its chemistry that would lift it?"
  fix(train, row, only=[...])      -- "if we can only adjust sulphates and
                                      acidity, how should we change them to
                                      move this batch up a grade?"

Both are the same ask with a different set of taps the cellar can actually
turn, so both are the same function.

What "lift it" means.  The score is predicted by step 2's model of the
cellar -- the same nearest-past-batches reasoning that steps 3, 4 and 7 all
speak with, so a fix is never advice the rest of the assistant disagrees
with -- and the panel awards that score on a grid (whole points, for
``Quality+``), read off the training scores with step 3's ``_scale``.  A
batch is lifted when its predicted score rounds onto the next grade up.
Anything smaller than that could never change the score the panel writes
down.

What may be changed.  Lab readings only.  The goal columns (``Quality+``,
``Alcohol-``) are the outcome and the declared aims, not taps on the wall,
so step 1's reading of the ``+``/``-`` markers excludes them by
construction -- a name handed to ``only`` that resolves to a goal column is
quietly skipped rather than obeyed.

What "smallest" means.  Each reading is moved in units of its own observed
range across the cellar, so a nudge in density and a nudge in total sulphur
dioxide are measured on the same footing, and the cost of a fix is the sum
of those normalized moves.  Among the fixes that reach the next grade the
cheapest one is returned; a fix already known to be dearer than the best one
found is never even evaluated.

How the fix is found.  One reading at a time, starting from the batch as it
stands: every candidate value of every permitted reading is predicted, and
if none of them reaches the next grade on its own, the one that buys the
most lift per unit of change is locked in and the search repeats on what is
left -- at most three readings, because a fix the cellar cannot follow is no
fix.  Readings are tried in step 6's order of what actually matters to the
score, and moved first in the direction step 6 says poor batches are out of
line, so the useful answers come up early.  Moving one reading changes only
that reading's term in the distance to each remembered batch, so a candidate
costs one pass over the cellar rather than a full redraw, and fifty poor
batches are fixed in a few seconds.

Plain Python 3, standard library only.
"""

from heapq import nsmallest

import step2
import step3
import step6
from step1 import _classify, _column, _number, _split
from step2 import (_distance2, _model, _neighbour_guess, _target_index,
                   _vector)
from step3 import _scale, _snap

# At most this many readings may appear in one fix: more than three taps to
# turn at once is not a recipe the cellar can follow.
MAX_CHANGES = 3

# Candidate moves, as fractions of a reading's observed range, tried in both
# directions.  Small ones first, since the ask is for the smallest change.
NUDGES = (0.05, 0.1, 0.2, 0.35, 0.6, 1.0)

# Also offered: the value a batch this far into each tail of the column has,
# so a reading can be taken right out to where the cellar's best wine sits.
EDGE_SHARE = 0.02

# Quartile values are offered as well once the budget is comfortable.
QUARTILES = (1, 2, 3)
QUARTILE_COUNT = 8

# Softens "lift per unit of change" so a vanishing change with a vanishing
# gain cannot look infinitely efficient.
COST_FLOOR = 0.05

# How many readings step 6 is asked to rank; the rest follow in header order.
PRIORITY_K = 5

# Two predicted scores count as the same score within this slack.
TOL = step3.SAME_SCORE_TOL

_TINY = step2._TINY


# ------------------------------------------------------------------ the budget

def _budget(n):
    """How many candidate fixes one batch may be allowed to evaluate.

    Each evaluation is one pass over the remembered cellar, so the ceiling
    falls as the cellar grows; fifty batches stay well inside the time the
    winemaker is willing to wait either way.
    """
    if n <= 2000:
        return 360
    if n <= 6000:
        return 180
    return 90


# ------------------------------------------------------------- reading the table

def _key(name):
    """A column name boiled down so the winemaker can spell it loosely."""
    text = str(name).strip().rstrip("+-").strip().lower()
    for ch in (" ", "_", "-", "."):
        text = text.replace(ch, "")
    return text


def _priority(train, columns):
    """Permitted readings in step 6's order of what matters to the score."""
    by_name = {}
    for index in sorted(columns):
        by_name.setdefault(columns[index]["name"], index)

    ranked = []
    taken = set()
    for name in step6.blame(train, k=min(PRIORITY_K, len(columns))):
        index = by_name.get(name)
        if index is not None and index not in taken:
            ranked.append(index)
            taken.add(index)
    for index in sorted(columns):
        if index not in taken:
            ranked.append(index)
            taken.add(index)
    return ranked


def _directions(train):
    """Which way step 6 says each reading is out of line in poor batches.

    ``-1`` for a reading that runs too high in poor wine (so try lowering it
    first), ``+1`` for one that runs too low.  Only an ordering hint: every
    direction still gets evaluated if the budget allows.
    """
    push = {}
    for name, where in step6.dragging(train):
        push[name] = -1.0 if where == "high" else 1.0
    return push


def _build(train):
    """Everything a fix needs from the training table, read once."""
    model = _model(train)
    header, data = _split(train)
    goals, readings = _classify(header)
    target = _target_index(header, goals)
    indices = model["indices"]
    slot = {index: j for j, index in enumerate(indices)}

    columns = {}
    for index in readings:
        if index == target or index not in slot:
            continue
        values = _column(data, index)
        if not values:
            continue
        ordered = sorted(values)
        low, high = ordered[0], ordered[-1]
        width = high - low
        columns[index] = {
            "name": header[index],
            "ordered": ordered,
            "lo": low,
            "hi": high,
            "span": width if width > _TINY else 1.0,
            "flat": width <= _TINY,
        }

    points = model["points"]
    coords = [[p[j] for p in points] for j in range(len(indices))]
    origin, grid = _scale(model["targets"])

    return {
        "model": model,
        "slot": slot,
        "columns": columns,
        "coords": coords,
        "origin": origin,
        "grid": grid,
        "lookup": dict((_key(info["name"]), index)
                       for index, info in columns.items()),
        "goal_keys": set(_key(header[i]) for i, _ in goals),
        "order": _priority(train, columns),
        "push": _directions(train),
        "budget": _budget(len(points)),
    }


# fix() is called once per poor test batch with the same train rows, so the
# table is read -- and step 6 consulted -- only on the first call.
_CACHE = {}


def _context(train):
    key = (id(train), len(train))
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is train:
        return hit[1]
    if len(_CACHE) > 4:
        _CACHE.clear()
    ctx = _build(train)
    _CACHE[key] = (train, ctx)
    return ctx


# --------------------------------------------------------- which taps may turn

def _allowed(ctx, only):
    """The readings this fix is permitted to change.

    ``only=None`` means every lab reading.  Otherwise each requested name is
    matched against the readings -- exactly if possible, else loosely, so
    ``"acidity"`` reaches both acidity columns -- and a name that resolves to
    a goal column is skipped, since a goal is an aim and not an adjustment.
    """
    if only is None:
        return set(ctx["columns"])
    if isinstance(only, str):
        only = [only]

    allowed = set()
    for want in only:
        key = _key(want)
        if not key:
            continue
        hit = ctx["lookup"].get(key)
        if hit is not None:
            allowed.add(hit)
            continue
        if key in ctx["goal_keys"]:
            continue  # never a goal column
        for other, index in ctx["lookup"].items():
            if key in other or other in key:
                allowed.add(index)
    return allowed


def _current(ctx, row):
    """This batch's reading values, gaps filled as step 2 would fill them."""
    fallbacks = ctx["model"]["fallbacks"]
    values = {}
    for index in ctx["columns"]:
        x = _number(row[index]) if index < len(row) else None
        values[index] = fallbacks[ctx["slot"][index]] if x is None else x
    return values


def _moves(info, current, count, push):
    """Candidate new values for one reading, most promising first.

    Nudges of growing size in both directions, plus the value found at each
    tail of the column (and the quartiles, when the budget is comfortable),
    all held inside the range the cellar has actually recorded -- advice to
    brew a wine unlike any ever made here would not be advice.
    """
    span = info["span"]
    ordered = info["ordered"]
    n = len(ordered)
    out, seen = [], set()

    def offer(value):
        if value < info["lo"]:
            value = info["lo"]
        if value > info["hi"]:
            value = info["hi"]
        value = round(value, 6)
        if abs(value - current) <= span * 1e-6 or value in seen:
            return
        seen.add(value)
        out.append(value)

    for fraction in NUDGES[:max(1, count // 2)]:
        offer(current + fraction * span)
        offer(current - fraction * span)

    edge = min(n - 1, int(n * EDGE_SHARE))
    offer(ordered[edge])
    offer(ordered[n - 1 - edge])
    if count >= QUARTILE_COUNT:
        for q in QUARTILES:
            offer(ordered[min(n - 1, (q * n) // 4)])

    def rank(value):
        toward = 0 if push and (value - current) * push > 0.0 else 1
        return (toward, abs(value - current))

    out.sort(key=rank)
    return out


# ------------------------------------------------------- predicting one change

def _moved_guess(points, targets, gaps, already, column, u, k, base):
    """The score we would predict after moving one reading to ``u``.

    ``gaps`` holds the squared distance from the batch as it stands to every
    remembered batch and ``already`` the part of each of those distances that
    the reading being moved contributes; swapping that one term out is all a
    new value changes.  The neighbours are then weighted exactly as step 2
    weights them, so this is the number ``step2.guess`` would report for the
    edited lab sheet.
    """
    dists = [g - o + (x - u) * (x - u)
             for g, o, x in zip(gaps, already, column)]
    order = nsmallest(k, ((d, i) for i, d in enumerate(dists)))
    return _neighbour_guess(points, targets, order, None, k, base)


def _apply(row, plan):
    """The batch's lab sheet as it would read after the fix."""
    out = list(row)
    for index, value in plan.items():
        while len(out) <= index:
            out.append(None)
        out[index] = value
    return out


# ------------------------------------------------------------------- the ask

def fix(train, row, only=None):
    """The smallest change to this batch's chemistry that lifts its score.

    Returns a dict mapping lab-reading column names -- exactly as they appear
    in the header -- to the values to move them to.  The fix is the cheapest
    one found whose predicted ``Quality+`` rounds onto the next grade up; if
    no change within the cellar's own experience reaches that, the best lift
    available is returned instead.  An empty dict is the honest answer when
    nothing we can turn is predicted to help -- and when ``only`` names
    nothing adjustable, since a goal column is never a tap to turn.
    """
    ctx = _context(train)
    model = ctx["model"]
    if not model["points"] or not model["indices"] or not ctx["columns"]:
        return {}

    allowed = _allowed(ctx, only)
    pool = [i for i in ctx["order"]
            if i in allowed and not ctx["columns"][i]["flat"]]
    if not pool:
        return {}

    points = model["points"]
    targets = model["targets"]
    k = model["k"]
    base = model["base"]
    slot, coords = ctx["slot"], ctx["coords"]

    start = float(step2.guess(train, row))
    goal = _snap(start, ctx["origin"], ctx["grid"]) + ctx["grid"]

    origin_values = _current(ctx, row)
    state = _vector(row, model["indices"], model["fallbacks"],
                    model["lo"], model["span"])
    gaps = [_distance2(p, state) for p in points]

    changes = {}
    cost_now = 0.0
    reached = None   # (cost, plan) for the cheapest fix that makes the grade
    best = None      # (predicted score, cost, plan) as a fallback
    spent = 0
    budget = ctx["budget"]

    for _ in range(MAX_CHANGES):
        if not pool or spent >= budget:
            break

        count = max(2, min(2 * len(NUDGES), (budget - spent) // len(pool)))
        pick = None

        for index in pool:
            info = ctx["columns"][index]
            j = slot[index]
            column = coords[j]
            here = state[j]
            already = [(x - here) * (x - here) for x in column]
            was = origin_values[index]

            for value in _moves(info, was, count,
                                ctx["push"].get(info["name"], 0.0)):
                if spent >= budget:
                    break
                cost = cost_now + abs(value - was) / info["span"]
                if reached is not None and cost >= reached[0] - _TINY:
                    continue  # already dearer than the best fix we have

                u = (value - model["lo"][j]) / model["span"][j]
                pred = _moved_guess(points, targets, gaps, already, column,
                                    u, k, base)
                spent += 1

                if pred >= goal - TOL and (reached is None
                                           or cost < reached[0]):
                    plan = dict(changes)
                    plan[index] = value
                    reached = (cost, plan)

                gain = pred - start
                if gain <= _TINY:
                    continue
                worth = gain / (cost + COST_FLOOR)
                if pick is None or worth > pick[0]:
                    pick = (worth, index, value, cost, u, j)
                if (best is None or pred > best[0] + TOL
                        or (pred > best[0] - TOL and cost < best[1])):
                    plan = dict(changes)
                    plan[index] = value
                    best = (pred, cost, plan)

        if reached is not None:
            break
        if pick is None:
            break  # nothing we can turn helps from here

        _worth, index, value, cost, u, j = pick
        changes[index] = value
        cost_now = cost
        state[j] = u
        pool.remove(index)
        gaps = [_distance2(p, state) for p in points]

    plan = reached[1] if reached is not None else (
        best[2] if best is not None else None)
    if not plan:
        return {}

    # Final word from step 2 itself, on the edited sheet: advice we cannot
    # confirm is a lift is not advice worth giving.
    if float(step2.guess(train, _apply(row, plan))) <= start + _TINY:
        return {}

    return dict((ctx["columns"][index]["name"], value)
                for index, value in plan.items())
