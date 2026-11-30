"""
step8.py -- The smallest change that would lift a batch.

The winemaker's two closing requests, both about a batch that has already
been judged and found wanting:

    "This batch is heading for a poor score.  What's the smallest change to
     its chemistry that would lift it?"
        -> fix(train, row)

    "If we can only adjust sulphates and acidity, how should we change them
     to move this batch up a grade?"
        -> fix(train, row, only=["Sulphates", "Volatileacidity"])

Both are answered by one function:

    fix(train, row, only=None) -> {column name: new value, ...}

An empty dict is the honest answer when nothing in the cellar's history
suggests a change that would lift this batch -- see "When nothing works"
below.

Data convention is step1's: rows[0] is the header, rows[1:] are numbers,
"+" marks a goal to maximize, "-" one to minimize, everything else is a
lab reading.  Nothing here is re-derived: the header parsing and the "is
this a number?" test come from step1; the score column, the feature list,
the median blank-filling, the row-to-vector step and the cached forest
come from step2; "a grade" is step3's whole-point rounding; the lab-sheet
only column list is step5's; the premium line is step4's, so a batch this
file lifts over the line is exactly a batch step4.worth would then send to
the panel.

What may be changed, and what may not
-------------------------------------
Only lab readings.  Every goal column is off limits -- Quality+ because
changing it would be writing the answer in rather than earning it, and
Alcohol- because it is the other thing the winemaker is trying to
minimize: "add two degrees of alcohol" trades one goal away for the other
and is not a fix, it is a swap.  step5._feature_indices already draws
exactly this line, so it is reused.  A column named in ONLY that turns out
to be a goal is dropped, silently and deliberately; if that leaves nothing
to turn, the answer is {}.

The reading stays on the model's input list either way: alcohol still
informs the prediction, it just does not get touched.

What "smallest" means
---------------------
Readings live in different units -- a tenth of a point of pH is an
upheaval, a tenth of a milligram of SO2 is nothing -- so the size of a
change is measured in robust spreads of that column across the training
batches (median absolute deviation, scaled to compare with a standard
deviation).  The cost of a whole recommendation is the sum of those
normalized moves, and fewer dials turned always beats more: the search
accepts a second reading only when one on its own cannot do the job.

What "up a grade" means
-----------------------
The panel scores in whole points, so the target is read off step3's
rounding: whatever the batch is predicted to score now, the fix has to
make it round to at least one point higher.  A batch predicted 5.1 has to
be brought to 5.5; a batch predicted 5.6 (rounding to 6) has to be brought
to 6.5.  That single rule answers both requests -- it is the smallest
change that visibly lifts the score, and it is a grade.

How the change is found
-----------------------
Greedy coordinate search against step2's forest, then two passes that
shrink the answer back down:

1. Grow.  Each turnable reading has a grid of candidate values taken from
   the 2nd to 98th percentile of that column in the training batches, so
   no recommendation sends the cellar somewhere it has never been.  Every
   (reading, value) pair is predicted at once -- one batched forest call
   per round -- and if any single move already reaches the target grade the
   cheapest of them wins outright.  Otherwise the move with the best score
   gained per unit of change is kept and the search tries a second reading
   on top of it, up to three (or up to however many readings ONLY allows).

2. Drop.  Any reading whose change is no longer needed -- the target still
   holds without it -- is put back, most expensive first.  Greedy growth
   can earn its first move and then make it redundant.

3. Shrink.  Each surviving change is walked back toward the batch's
   original reading, twenty steps at a time, and stopped at the smallest
   move that still clears the target.  This is what turns a grid value
   into a number the cellar can actually aim at.

Finally the numbers are rounded to three significant figures *away* from
the original reading, so the pretty number still delivers the grade, and
the whole recommendation is re-predicted to confirm it.  A rounding that
would undo the fix is discarded in favour of the raw number.

When nothing works
------------------
If no combination within the budget reaches the next grade, the best
genuine improvement found is returned instead, provided it is worth at
least a twentieth of a point; below that the dict is empty.  A reading
that no longer helps once rounded, a cellar with no scored batches, an
ONLY list naming nothing turnable, a batch whose readings are all blank --
all of these come back as {}.  Promising a lift this file cannot predict
would be worse than admitting there isn't one.

Speed
-----
step2 fits its forest once per training set and this file never fits
anything.  Per call: at most three growth rounds of ~250 single-row
candidates, each a single batched `predict`, plus a dozen small batches
for dropping, shrinking and rounding -- a few tens of milliseconds.  The
stated workload, 50 poor batches against one training set, finishes in a
couple of seconds; the grids and spreads are computed once and cached, so
the second call onward pays nothing for setup.  Comfortably inside the 90
second budget.
"""

from __future__ import annotations

import math

import numpy as np

import step1
import step2
import step3
import step4
import step5


# --- the winemaker's line --------------------------------------------------

# Kept in one place for the whole assistant: a batch at or above this is
# worth the panel's time (step4) and is what a buyer is told is premium
# (step7).  Used here only for reporting -- the target is "a grade up".
PREMIUM = step4.WORTH_THRESHOLD

# --- search knobs ----------------------------------------------------------

MAX_DIALS = 3             # readings a recommendation may turn, unrestricted
HARD_DIAL_CAP = 5         # ...and never more than this, even with ONLY

# Candidate values per reading: 2nd to 98th percentile of the training
# column.  Staying inside the observed range keeps the advice to chemistry
# the cellar has actually made wine with.
QUANTILES = tuple(round(0.02 + 0.04 * i, 2) for i in range(25))

SHRINK_STEPS = 20         # how finely a change is walked back toward the row
MIN_GAIN = 0.05           # smallest lift worth reporting when a grade is out of reach
SIG_FIGS = 3              # round numbers, so the cellar can aim at them
EPS = 1e-9

# One prepared set of dials per training set; all 50 calls share it.
_CACHE = {}
_CACHE_LIMIT = 2


# ---------------------------------------------------------------------------
# the dials, prepared once per training set
# ---------------------------------------------------------------------------

def _spread(column):
    """Robust scale of one training column: MAD, with sane fallbacks.

    The median absolute deviation is scaled by 1.4826 so it reads like a
    standard deviation on well-behaved data, but it does not let one stuck
    fermentation decide what counts as a big change.
    """
    values = [float(v) for v in column]
    if not values:
        return 1.0
    centre = step1._median(values)
    mad = step1._median([abs(v - centre) for v in values])
    scale = 1.4826 * mad
    if scale > EPS:
        return float(scale)
    scale = float(np.std(column))
    return scale if scale > EPS else 1.0


def _dials(train):
    """Everything the search needs, computed once and cached.

    Returns a dict with step2's fitted bundle, the feature-vector slot of
    every turnable lab reading, a candidate grid and a robust spread per
    slot, and the name lookup used to interpret ONLY.  None when there is
    no model to ask.
    """
    bundle = step2._fit(train)
    if bundle is None or bundle.get("forest") is None:
        return None

    signature = bundle["signature"]
    cached = _CACHE.get(signature)
    if cached is not None:
        return cached

    names = bundle["names"]
    _names, goals = step1._split_header(train[0])

    # Lab readings only: every goal column is off limits as a dial.
    readings = step5._feature_indices(names, goals)
    features = bundle["features"]
    slot_of = {index: slot for slot, index in enumerate(features)}

    X = np.asarray(bundle["X"], dtype=float)

    grids = {}
    spreads = {}
    turnable = []
    for index in readings:
        slot = slot_of.get(index)
        if slot is None:                     # the score column, not a dial
            continue
        column = X[:, slot]
        if len(column) == 0:
            continue
        grid = np.unique(np.asarray(np.quantile(column, QUANTILES), dtype=float))
        if len(grid) < 2:                    # a constant reading is no dial
            continue
        grids[slot] = grid
        spreads[slot] = _spread(column)
        turnable.append(slot)

    goal_names = set(_names[i] for i, _w in goals)

    lookup = {}
    for slot in turnable:
        name = names[features[slot]]
        lookup.setdefault(_normalized(name), slot)

    know = {
        "signature": signature,
        "bundle": bundle,
        "names": names,
        "features": features,
        "fills": bundle["fills"],
        "forest": bundle["forest"],
        "turnable": turnable,
        "grid": grids,
        "spread": spreads,
        "lookup": lookup,
        "goal_names": goal_names,
    }

    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[signature] = know
    return know


# ---------------------------------------------------------------------------
# reading the ONLY list the way a winemaker wrote it
# ---------------------------------------------------------------------------

def _normalized(name):
    """A column name reduced to something worth matching on.

    Suffixes, spaces, underscores and case all go; "Volatile acidity",
    "volatileacidity" and "Volatileacidity" are the same dial.
    """
    text = str(name).strip()
    while text and text[-1] in "+-":
        text = text[:-1]
    return text.strip().lower().replace(" ", "").replace("_", "")


def _requested_slots(know, only):
    """Which dials ONLY allows, in the order the winemaker named them.

    Exact (normalized) names match first.  A name that matches nothing is
    then tried as a fragment -- "acidity" turns every acidity reading the
    cellar measures -- which is how the request actually gets phrased.
    Goal columns named here are dropped: they are never dials.
    """
    if only is None:
        return list(know["turnable"])

    wanted = []
    for raw in only:
        key = _normalized(raw)
        if not key:
            continue
        if raw in know["goal_names"] or key in {_normalized(g)
                                                for g in know["goal_names"]}:
            continue                          # a goal is not something we turn
        slot = know["lookup"].get(key)
        if slot is not None:
            if slot not in wanted:
                wanted.append(slot)
            continue
        for other, candidate in know["lookup"].items():
            if key in other and candidate not in wanted:
                wanted.append(candidate)
    return wanted


# ---------------------------------------------------------------------------
# predicting a changed batch
# ---------------------------------------------------------------------------

def _predict(know, vectors):
    """Forest scores for a stack of feature vectors (one batched call)."""
    matrix = np.asarray(vectors, dtype=float)
    if matrix.ndim == 1:
        matrix = matrix.reshape(1, -1)
    return np.asarray(know["forest"].predict(matrix), dtype=float)


def _one(know, vector):
    """Forest score for a single feature vector."""
    return float(_predict(know, [vector])[0])


def _cost(know, base, vector, slots):
    """Size of a change, in robust spreads summed over the dials turned."""
    total = 0.0
    for slot in slots:
        total += abs(float(vector[slot]) - float(base[slot])) / know["spread"][slot]
    return total


def _tolerance(know, slot):
    """Smaller than this is not a change, it is arithmetic noise."""
    return 1e-9 + 1e-6 * know["spread"][slot]


# ---------------------------------------------------------------------------
# the search
# ---------------------------------------------------------------------------

def _grow(know, base, slots, target, budget):
    """Add dials one at a time until the target grade is reached.

    Returns (vector, changed slots, prediction, reached).  Each round
    predicts every (dial, candidate value) pair at once.  A single move
    that already reaches the target wins immediately and cheaply; failing
    that, the move earning the most score per unit of change is kept and
    the search tries another dial on top of it.
    """
    current = np.array(base, dtype=float)
    changed = []
    score = _one(know, current)

    while len(changed) < budget:
        free = [slot for slot in slots if slot not in changed]
        if not free:
            break

        candidates = []
        meta = []
        for slot in free:
            tol = _tolerance(know, slot)
            for value in know["grid"][slot]:
                value = float(value)
                if abs(value - current[slot]) <= tol:
                    continue
                trial = current.copy()
                trial[slot] = value
                candidates.append(trial)
                meta.append((slot, value))
        if not candidates:
            break

        scores = _predict(know, candidates)
        costs = np.asarray(
            [_cost(know, base, candidates[i], changed + [meta[i][0]])
             for i in range(len(meta))], dtype=float)

        reaching = np.flatnonzero(scores >= target - EPS)
        if len(reaching):
            # Cheapest way to the grade, with the better score breaking ties.
            pick = min(reaching, key=lambda i: (round(float(costs[i]), 9),
                                                -float(scores[i])))
            slot, value = meta[pick]
            current = candidates[pick]
            changed.append(slot)
            return current, changed, float(scores[pick]), True

        here = _cost(know, base, current, changed)
        gains = scores - score
        steps = np.maximum(costs - here, 1e-6)
        ratio = gains / steps
        ratio[gains <= 1e-6] = -np.inf       # a move that does not help is not a move

        pick = int(np.argmax(ratio))
        if not np.isfinite(ratio[pick]):
            break

        slot, value = meta[pick]
        current = candidates[pick]
        changed.append(slot)
        score = float(scores[pick])

    return current, changed, score, bool(score >= target - EPS)


def _drop(know, base, vector, changed, threshold):
    """Put back any dial the recommendation no longer needs.

    Greedy growth can earn its first move and then render it pointless;
    the most expensive redundant dial goes first, and the pass repeats
    until every remaining change is load-bearing.
    """
    current = np.array(vector, dtype=float)
    keep = list(changed)

    while len(keep) > 1:
        trials = []
        meta = []
        for slot in keep:
            trial = current.copy()
            trial[slot] = base[slot]
            trials.append(trial)
            meta.append(slot)

        scores = _predict(know, trials)
        savings = [abs(float(current[slot]) - float(base[slot]))
                   / know["spread"][slot] for slot in meta]

        best = None
        for i, slot in enumerate(meta):
            if scores[i] < threshold - EPS:
                continue
            if best is None or savings[i] > savings[best]:
                best = i
        if best is None:
            break

        current = trials[best]
        keep.remove(meta[best])

    return current, keep


def _shrink(know, base, vector, changed, threshold):
    """Walk each change back toward the batch's own reading.

    The grid gave a value that works; this finds the smallest move in that
    direction that still works, so the cellar is asked for the least it
    can get away with.  Dials are shrunk most-expensive first, each in one
    batched call.
    """
    current = np.array(vector, dtype=float)
    order = sorted(changed,
                   key=lambda slot: -abs(float(current[slot]) - float(base[slot]))
                   / know["spread"][slot])

    fractions = np.linspace(1.0 / SHRINK_STEPS, 1.0, SHRINK_STEPS)

    for slot in order:
        start = float(base[slot])
        full = float(current[slot])
        if abs(full - start) <= _tolerance(know, slot):
            continue

        trials = []
        for fraction in fractions:
            trial = current.copy()
            trial[slot] = start + float(fraction) * (full - start)
            trials.append(trial)

        scores = _predict(know, trials)
        ok = np.flatnonzero(scores >= threshold - EPS)
        if len(ok):
            current = trials[int(ok[0])]     # fractions ascend: first is smallest

    return current


def _round_away(value, origin):
    """Three significant figures, rounded away from the original reading.

    Rounding toward the reading could quietly give back the lift the
    change was asked for, so the pretty number is always the slightly
    braver one.
    """
    if value == origin:
        return float(value)
    return step1 and _round_sig(value, up=value > origin)


def _round_sig(value, up):
    """Round to SIG_FIGS significant figures, up or down as asked."""
    value = float(value)
    if value == 0.0 or not math.isfinite(value):
        return 0.0
    magnitude = math.floor(math.log10(abs(value)))
    scale = 10.0 ** (SIG_FIGS - 1 - magnitude)
    scaled = value * scale
    stepped = math.ceil(scaled) if up else math.floor(scaled)
    return round(stepped / scale, 10)


def _tidy(know, base, vector, changed, threshold):
    """Round the recommended values, keeping the lift intact.

    Each change is rounded away from the batch's own reading and the whole
    recommendation re-predicted; if rounding costs the target the raw
    numbers are kept instead.
    """
    rounded = np.array(vector, dtype=float)
    for slot in changed:
        rounded[slot] = _round_away(float(vector[slot]), float(base[slot]))

    if _one(know, rounded) >= threshold - EPS:
        return rounded
    return np.asarray(vector, dtype=float)


# ---------------------------------------------------------------------------
# fix
# ---------------------------------------------------------------------------

def _plan(know, row, only):
    """The whole search for one batch, as a dict of evidence.

    Shared by `fix` (which returns just the changes) and `plan` (which
    returns the reasoning behind them).
    """
    base = np.asarray(step2._vector(row, know["features"], know["fills"]),
                      dtype=float)
    before = _one(know, base)
    target = step3._round_half_up(before) + 0.5

    slots = _requested_slots(know, only)
    # A batch can only be lifted by a reading it actually has: nobody can
    # act on "bring the chlorides to 0.07" when they were never measured.
    present = []
    for slot in slots:
        index = know["features"][slot]
        if index < len(row) and step1._is_number(row[index]):
            present.append(slot)

    empty = {
        "changes": {},
        "before": before,
        "after": before,
        "target": target,
        "grade_up": False,
        "dials_offered": len(present),
    }
    if not present:
        return empty

    budget = min(len(present), HARD_DIAL_CAP,
                 len(present) if only is not None else MAX_DIALS)

    vector, changed, after, reached = _grow(know, base, present, target, budget)
    if not changed:
        return empty

    if not reached and after <= before + MIN_GAIN:
        # Nothing on offer lifts this batch by even a twentieth of a point.
        return empty

    # Hold on to whatever was actually achieved while trimming the change.
    threshold = target if reached else after

    vector, changed = _drop(know, base, vector, changed, threshold)
    vector = _shrink(know, base, vector, changed, threshold)
    vector = _tidy(know, base, vector, changed, threshold)

    after = _one(know, vector)
    if after <= before + EPS:
        return empty

    changes = {}
    for slot in changed:
        if abs(float(vector[slot]) - float(base[slot])) <= _tolerance(know, slot):
            continue
        name = know["names"][know["features"][slot]]
        changes[name] = float(vector[slot])

    if not changes:
        return empty

    if not reached and after <= before + MIN_GAIN:
        return empty

    return {
        "changes": changes,
        "before": before,
        "after": after,
        "target": target,
        "grade_up": bool(step3._round_half_up(after) > step3._round_half_up(before)),
        "dials_offered": len(present),
    }


def fix(train, row, only=None):
    """The smallest change to this batch's chemistry that lifts its score.

    Returns {column name: new value} -- only the readings worth changing,
    biggest lever first, with the value the cellar should aim for.  Every
    key is a lab reading: a goal column is never returned, so the advice is
    about the wine and not about the scoreboard.

    `only` restricts the dials.  Names are matched loosely -- case,
    spacing and "+"/"-" suffixes are ignored, and a fragment such as
    "acidity" turns every acidity reading the cellar measures -- so the
    winemaker's own phrasing works.  Goal columns named in `only` are
    dropped rather than honoured.

    The change is sized to move the batch up a whole grade: whatever the
    forest predicts now, the fixed batch is predicted to round at least one
    point higher.  When no combination of the available dials can manage
    that, the best genuine improvement found is returned instead; when even
    that is worth less than a twentieth of a point, the answer is {}.
    """
    know = _dials(train)
    if know is None or not row:
        return {}
    return _plan(know, row, only)["changes"]


# ---------------------------------------------------------------------------
# convenience: the reasoning behind one fix
# ---------------------------------------------------------------------------

def plan(train, row, only=None):
    """Everything `fix` was read off, for a winemaker who asks why.

    A dict: the recommended changes, the predicted score before and after,
    the score the fix was aiming at, whether it got the batch up a grade,
    how many dials were available, and the size of the change in robust
    spreads of each reading.  Purely descriptive; `fix` does not depend on
    it.
    """
    know = _dials(train)
    if know is None or not row:
        return {"changes": {}, "reason": "nothing learned yet"}

    answer = _plan(know, row, only)

    moves = []
    for name, value in answer["changes"].items():
        index = know["names"].index(name)
        now = float(row[index]) if (index < len(row)
                                    and step1._is_number(row[index])) else None
        slot = know["features"].index(index)
        moves.append({
            "reading": name,
            "from": now,
            "to": float(value),
            "direction": "raise" if (now is None or value > now) else "lower",
            "size_in_spreads": (abs(value - now) / know["spread"][slot]
                                if now is not None else None),
        })

    answer["moves"] = moves
    answer["premium"] = PREMIUM
    return answer


def apply_fix(train, row, changes):
    """`row` with the recommended changes made: the batch as it would be.

    Handy for checking a fix with step2.guess or step7.explain -- the
    whole point of a recommendation is that it survives being handed back
    to the rest of the assistant.
    """
    know = _dials(train)
    out = [cell for cell in row]
    if know is None:
        return out
    for name, value in (changes or {}).items():
        if name in know["names"]:
            index = know["names"].index(name)
            while len(out) <= index:
                out.append(0.0)
            out[index] = float(value)
    return out


def report(train, row, only=None):
    """A sentence or two the cellar can act on."""
    answer = plan(train, row, only)
    moves = answer.get("moves") or []

    if not moves:
        restricted = " with only those dials" if only else ""
        return ("We expect about {:.1f} for this batch and nothing{} would "
                "reliably lift it -- the change is not in the chemistry we "
                "can adjust.".format(float(answer.get("before", 0.0)),
                                     restricted))

    parts = ["{} from {:g} to {:g}".format(
        move["reading"],
        move["from"] if move["from"] is not None else float("nan"),
        move["to"]) for move in moves]
    joined = (parts[0] if len(parts) == 1
              else ", ".join(parts[:-1]) + " and " + parts[-1])

    grade = ("that should take it up a grade, from about {:.1f} to about "
             "{:.1f}".format(answer["before"], answer["after"])
             if answer["grade_up"] else
             "that is the most we can promise: about {:.1f}, up from {:.1f}"
             .format(answer["after"], answer["before"]))

    return "Bring {} -- {}.".format(joined, grade)


# ---------------------------------------------------------------------------
# demo / sanity check -- mirrors the stated workload
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.load_csv(sys.argv[1])
        names, goals = step1._split_header(table[0])
        target_column = step2._target_index(names)
        goal_names = set(names[i] for i, _w in goals)

        body = table[1:]
        cut = int(len(body) * 0.8)
        train = [table[0]] + body[:cut]
        test = [table[0]] + body[cut:]

        started = time.time()

        # The ~50 poorly scoring test batches the winemaker would ask about.
        poor = [row for row in test[1:]
                if step2.guess(train, row) < PREMIUM][:50]

        print("Trained on {} batches; fixing {} poor ones.\n"
              .format(len(train) - 1, len(poor)))

        lifted = 0
        graded = 0
        dials = 0
        answered = 0
        for row in poor:
            changes = fix(train, row)
            if not changes:
                continue
            answered += 1
            dials += len(changes)
            before = step2.guess(train, row)
            after = step2.guess(train, apply_fix(train, row, changes))
            if after > before:
                lifted += 1
            if step3._round_half_up(after) > step3._round_half_up(before):
                graded += 1
            for name in changes:
                assert name not in goal_names, name

        print("fix, unrestricted:")
        print("  batches with a change     : {} of {}".format(answered, len(poor)))
        print("  score actually rises      : {} of {}".format(lifted, answered))
        print("  rises a whole grade       : {} of {}".format(graded, answered))
        print("  readings changed per fix  : {:.2f}".format(dials / max(1, answered)))

        print("\nfix, sulphates and acidity only:")
        restricted = ["Sulphates", "acidity"]
        answered = graded = dials = 0
        for row in poor:
            changes = fix(train, row, only=restricted)
            if not changes:
                continue
            answered += 1
            dials += len(changes)
            after = step2.guess(train, apply_fix(train, row, changes))
            if step3._round_half_up(after) > step3._round_half_up(
                    step2.guess(train, row)):
                graded += 1
            for name in changes:
                assert name not in goal_names, name
        print("  batches with a change     : {} of {}".format(answered, len(poor)))
        print("  rises a whole grade       : {} of {}".format(graded, answered))
        print("  readings changed per fix  : {:.2f}".format(dials / max(1, answered)))

        print("\nWhat the cellar would be told:")
        for row in poor[:3]:
            print("  " + report(train, row))
            print("    (only sulphates and acidity) "
                  + report(train, row, only=restricted))

        print("\nall {} fixes took {:.1f} seconds"
              .format(len(poor) * 2, time.time() - started))
    else:
        print(__doc__)
