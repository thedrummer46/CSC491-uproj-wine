"""step8.py -- what to change in the cellar, for the winemaker's AI assistant.

Two requests are answered here.

    "This batch is heading for a poor score.  What's the smallest change to
     its chemistry that would lift it?"
        -> fix(train, row) -> {column name: new value}

    "If we can only adjust sulphates and acidity, how should we change them
     to move this batch up a grade?"
        -> fix(train, row, only=["Sulphates", "acidity"])

Data layout is step1's: `rows` is a list of lists whose first element is the
header (strings) and whose remaining elements are numeric rows, with "Name+"
meaning maximize, "Name-" meaning minimize and a bare "Name" being a lab
reading.  Header parsing comes from step1, the predictor is step2's (reached
through step3's memoized `_predict`, so repeated trials cost nothing), the
6-point line for "good" is step4's, the sense of which readings matter is
step6's `importance`, and the row-shape handling, the three-figure rounding and
the spoken column names are step7's.  Nothing about the model is rewritten.

What counts as "lifted"
-----------------------
The panel awards whole points, so a lift means its whole point goes up: the
target is the smallest prediction that rounds to one more point than this
batch's own prediction (step3's rounding, the same one `accuracy` scores
against).  The one exception is a batch sitting just under the 6 the rest of
the assistant calls good -- predicted 5.6, say, which already rounds to 6 but
which step4 and step7 would still turn away.  For those the nearer and more
useful bar is 6.0 itself, so that is the target instead.

If no change within the cellar's own experience reaches that bar, `fix` does
not pretend: it returns the biggest honest lift it found, and `fix_report` says
`reached` is False.  An empty dict means nothing we can turn moves this batch.

What counts as "smallest"
-------------------------
Changes are measured in standard deviations of each reading across `train`, so
a 0.1 shift in pH and a 5 mg shift in sulphur dioxide are comparable, and a
change is scored as the total of those distances plus a small penalty per
reading touched -- two knobs a cellar hand has to turn is a bigger change than
one, even when the numbers are smaller.  Every suggested value is kept inside
the 2nd..98th percentile of what the cellar has actually achieved: advice to
make a wine no one here has ever made is not advice.

Only lab readings are ever suggested.  `Quality+` is the thing being lifted and
`Alcohol-` is a goal of its own, not a knob -- exactly the columns step1's
`lab_columns` keeps.  A goal column named in `only` is ignored rather than
obeyed.

How the search works
--------------------
Greedy coordinate search against the real model, never a surrogate of it:

  1.  *Probe.*  Each adjustable reading is nudged half a standard deviation
      each way to see which direction helps and how steeply.
  2.  *Walk.*  The most promising readings are walked out along a ladder of
      0.25 .. 3 standard deviations until the target is cleared, then the
      successful change is bisected back towards the batch's own value so the
      answer is the smallest step that still works.
  3.  *Combine.*  If no single reading can do it, the best partial change is
      kept and the probe repeated in that context, up to three readings.
  4.  *Prune and round.*  Any part of the winning change the target does not
      need is dropped or shrunk, and the numbers are rounded to three figures
      (away from the batch's own value, so rounding never weakens the advice)
      and re-checked against the model.

Cost
----
Every trial is one `step2.guess` on the fitted model -- a few milliseconds -- so
each `fix` is capped at 180 trials and 0.8 seconds of searching, and stops with
the best change found so far if it runs out.  The 50 poor batches of a split
are therefore at most ~40 seconds of search on top of the one-off model fit,
inside the 90 second budget.
"""

import math
import time
from statistics import median

import step1
import step2
import step3
import step4
import step6
import step7

POSITIVE_THRESHOLD = step4.QUALITY_THRESHOLD   # 6.0: the line we call good
MIN_LIFT = 0.05              # below this a "lift" is floating-point dust

# --- the search
PROBE = 0.5                  # standard deviations used to find a direction
MULTIPLIERS = (0.25, 0.5, 1.0, 1.75, 3.0)      # the ladder, in deviations
LOW_QUANTILE = 0.02          # suggestions stay inside the cellar's own range
HIGH_QUANTILE = 0.98
MAX_CHANGES = 3              # never more knobs than a cellar hand can turn
PROBE_WIDTH = 12             # readings probed in the first round
COMBO_WIDTH = 5              # readings walked out per round
CARRY_MAX_SD = 1.5           # a partial change carried forward stays modest
SPARSITY_COST = 0.3          # price, in deviations, of touching one more reading
REFINE_STEPS = 3             # bisections used to shrink a successful change
MAX_EVALS = 180              # model trials per `fix`
TIME_BUDGET = 0.8            # seconds of searching per `fix`

_STATS_CACHE = {}


# ------------------------------------------------------------------ small bits

def _quantile(sorted_values, fraction):
    """Linear-interpolated quantile of an already sorted list."""
    if not sorted_values:
        return 0.0
    position = fraction * (len(sorted_values) - 1)
    low = int(math.floor(position))
    high = min(len(sorted_values) - 1, low + 1)
    weight = position - low
    return sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight


def _norm(name):
    """A column name squashed for matching: letters and digits, lower case."""
    bare = name[:-1] if name[-1:] in "+-" else name
    return "".join(character for character in bare.lower() if character.isalnum())


def _grade_bar(score):
    """The prediction this batch needs for the panel's whole point to go up.

    step3's rounding is what `accuracy` is scored against, so a grade is up
    exactly when the prediction crosses the half point above it.
    """
    return float(step3._round_half_up(score)) + 0.5


def _target_for(score):
    """The bar `fix` aims at: one grade up, or the 6-point line when that is nearer."""
    bar = _grade_bar(score)
    if score < POSITIVE_THRESHOLD < bar:
        return POSITIVE_THRESHOLD
    return bar


def _quantum(value):
    """The size of the last digit kept by step7's three-figure rounding."""
    if value == 0.0:
        return 1e-6
    magnitude = math.floor(math.log10(abs(value)))
    return 10.0 ** (-min(6, max(0, 2 - magnitude)))


def _round_out(value, start, low, high):
    """`value` rounded to three figures *away* from `start`, inside the bounds.

    Rounding outwards means the printed advice is never a weaker change than
    the one the model actually approved; the result is re-checked all the same.
    """
    quantum = _quantum(value)
    if value >= start:
        rounded = math.ceil(value / quantum - 1e-9) * quantum
    else:
        rounded = math.floor(value / quantum + 1e-9) * quantum
    return round(min(max(rounded, low), high), 9)


# ---------------------------------------------------------------- the analysis

def _importance(train, names, adjustable, data, ys):
    """{column index -> 0..1 relevance}: step6's ranking, with a plain fallback.

    Used only to order the search and to break ties, so a reading the cellar
    already believes in is tried first and the answer is deterministic.
    """
    try:
        ranking = dict(step6.importance(train))
    except Exception:
        ranking = {}

    out = {}
    missing = {}
    peak = 0.0
    for index in adjustable:
        score = ranking.get(names[index])
        if score is None:
            correlation = abs(step2._pearson([row[index] for row in data], ys))
            missing[index] = correlation
            peak = max(peak, correlation)
        else:
            out[index] = float(score)
    for index, correlation in missing.items():
        out[index] = correlation / peak if peak > 0.0 else 0.0
    return out


def _build_stats(train):
    """Column roles, the spread and plausible range of every adjustable reading."""
    names = step1.column_names(train)
    data = step1.data_rows(train) if names else []
    target = step2._target_index(names) if names else 0

    stats = {
        "names": names,
        "target": target,
        "lab_indices": [index for index, _name in step1.lab_columns(names)
                        if index != target] if names else [],
        "typical": {},
        "sd": {},
        "low": {},
        "high": {},
        "adjustable": [],
        "priority": [],
        "rank": {},
        "importance": {},
        "y_low": None,
        "y_high": None,
        "usable": False,
    }
    if not data or len(names) < 2:
        return stats

    stats["typical"] = {index: median(row[index] for row in data)
                        for index in range(len(names))}
    ys = [row[target] for row in data]
    stats["y_low"] = min(ys)
    stats["y_high"] = max(ys)

    adjustable = []
    for index in stats["lab_indices"]:
        column = sorted(row[index] for row in data)
        if column[0] == column[-1]:
            continue                      # a flat reading is not a knob
        mu = sum(column) / len(column)
        variance = sum((value - mu) ** 2 for value in column) / len(column)
        sd = math.sqrt(variance)
        if sd <= 1e-12:
            continue
        stats["sd"][index] = sd
        stats["low"][index] = _quantile(column, LOW_QUANTILE)
        stats["high"][index] = _quantile(column, HIGH_QUANTILE)
        adjustable.append(index)

    if not adjustable:
        return stats

    stats["adjustable"] = adjustable
    stats["importance"] = _importance(train, names, adjustable, data, ys)
    stats["priority"] = sorted(
        adjustable,
        key=lambda index: (-stats["importance"].get(index, 0.0), index),
    )
    stats["rank"] = {index: position
                     for position, index in enumerate(stats["priority"])}
    stats["usable"] = True
    return stats


def _stats(train):
    """Cached analysis for this exact `train` list (built at most once).

    The cache value keeps a reference to `train`, which both pins the entry for
    the life of the split and stops the id() key being recycled onto a
    different list -- the same trick steps 2, 3, 6 and 7 use.
    """
    key = (id(train), len(train))
    hit = _STATS_CACHE.get(key)
    if hit is not None:
        return hit[1]
    result = _build_stats(train)
    _STATS_CACHE[key] = (train, result)
    return result


# ------------------------------------------------------------- which columns

def _columns(stats, only):
    """The readings we may adjust, in search order; `only` narrows them.

    A name in `only` is matched against the header (case and punctuation are
    ignored), then against the way the cellar says it aloud ("free sulphur
    dioxide" for "FreeSO2", step7's phrasing), then as a word inside a column
    name -- so "acidity" picks out both acidity readings, which is what a
    winemaker who says "sulphates and acidity" means.  Goal columns are never
    adjustable, so naming one has no effect.
    """
    adjustable = list(stats["priority"])
    if only is None:
        return adjustable
    if isinstance(only, str):
        only = [only]
    try:
        wanted = [str(item) for item in only]
    except TypeError:
        return adjustable

    names = stats["names"]
    chosen = []
    for item in wanted:
        token = _norm(item)
        if not token:
            continue
        hits = [index for index in adjustable if _norm(names[index]) == token]
        if not hits:
            hits = [index for index in adjustable
                    if _norm(step7._phrase(names[index])) == token]
        if not hits and len(token) >= 3:
            hits = [index for index in adjustable
                    if token in _norm(names[index])
                    or token in _norm(step7._phrase(names[index]))
                    or _norm(names[index]) in token]
        for index in hits:
            if index not in chosen:
                chosen.append(index)
    return [index for index in adjustable if index in chosen]


# ------------------------------------------------------------ trying a change

def _apply(base, assignment):
    row = list(base)
    for index, value in assignment.items():
        row[index] = value
    return row


def _key(assignment):
    return tuple(sorted(assignment.items()))


def _cost(search, assignment):
    """How big a change this is: deviations moved, plus a price per reading."""
    sd = search["stats"]["sd"]
    base = search["base"]
    total = 0.0
    touched = 0
    for index, value in assignment.items():
        distance = abs(value - base[index]) / sd[index]
        if distance > 1e-9:
            total += distance
            touched += 1
    return total + SPARSITY_COST * touched


def _evaluate(search, assignment):
    """Predicted `Quality+` with this change applied (step2's model, memoized)."""
    key = _key(assignment)
    hit = search["seen"].get(key)
    if hit is not None:
        return hit
    value = float(step3._predict(search["train"], _apply(search["base"], assignment)))
    search["seen"][key] = value
    search["evals"] += 1
    if assignment and value > search["baseline"] + 1e-12:
        search["found"].append((value, _cost(search, assignment), dict(assignment)))
    return value


def _spent(search):
    return (search["evals"] >= search["cap"]
            or time.monotonic() > search["deadline"])


def _clip(stats, index, value):
    return min(max(value, stats["low"][index]), stats["high"][index])


def _step_value(stats, index, start, direction, multiplier):
    """A candidate value `multiplier` deviations along `direction`, or None.

    None means the move is impossible: the plausible range stops us, or the
    batch already sits at that end of it.
    """
    value = _clip(stats, index, start + direction * multiplier * stats["sd"][index])
    if direction > 0.0 and value <= start + 1e-12:
        return None
    if direction < 0.0 and value >= start - 1e-12:
        return None
    return value


def _ladder(stats, index, start, direction):
    """Candidate values along one direction, cheapest change first."""
    out = []
    for multiplier in MULTIPLIERS:
        value = _step_value(stats, index, start, direction, multiplier)
        if value is None:
            continue
        if out and abs(value - out[-1]) <= 1e-12:
            continue                      # the range pinned us: no new rung
        out.append(value)
    return out


# --------------------------------------------------------------- the search

def _refine(search, assignment, index, miss, hit, hit_pred, target):
    """Shrink a successful change back towards the batch's own value.

    `miss` is the largest change known *not* to clear the target and `hit` the
    smallest known to clear it; a few bisections between them give the smallest
    step we can actually stand behind.
    """
    best_value = hit
    best_pred = hit_pred
    low, high = miss, hit
    for _step in range(REFINE_STEPS):
        if _spent(search):
            break
        middle = (low + high) / 2.0
        if abs(middle - high) <= 1e-12 or abs(middle - low) <= 1e-12:
            break
        trial = dict(assignment)
        trial[index] = middle
        pred = _evaluate(search, trial)
        if pred >= target - 1e-12:
            best_value, best_pred, high = middle, pred, middle
        else:
            low = middle
    return best_value, best_pred


def _best_addition(search, assignment, columns, target):
    """One round: probe every reading, then walk out the promising ones.

    Returns whether the target was cleared, the best modest change to carry
    forward if it was not, and the readings in the order this round found them
    promising (which orders the next round).
    """
    stats = search["stats"]
    context = _apply(search["base"], assignment)

    probes = {}
    for index in columns:
        if _spent(search):
            break
        start = context[index]
        for direction in (1.0, -1.0):
            value = _step_value(stats, index, start, direction, PROBE)
            if value is None:
                continue
            trial = dict(assignment)
            trial[index] = value
            pred = _evaluate(search, trial)
            best = probes.get(index)
            if best is None or pred > best[0]:
                probes[index] = (pred, direction, value)

    if not probes:
        return None

    order = sorted(probes, key=lambda index: (-probes[index][0],
                                              search["rank"][index]))
    partial = None
    for index in order:
        pred, _direction, value = probes[index]
        if partial is None or pred > partial[0]:
            partial = (pred, index, value)

    base_cost = _cost(search, assignment) + SPARSITY_COST
    reached = False
    cheapest = None
    for index in order[:COMBO_WIDTH]:
        if _spent(search):
            break
        _pred, direction, _value = probes[index]
        start = context[index]
        previous = start
        for value in _ladder(stats, index, start, direction):
            distance = abs(value - start) / stats["sd"][index]
            if cheapest is not None and distance + base_cost >= cheapest:
                break                     # already have a cheaper way in hand
            trial = dict(assignment)
            trial[index] = value
            pred = _evaluate(search, trial)
            if pred >= target - 1e-12:
                kept, _kept_pred = _refine(search, assignment, index, previous,
                                           value, pred, target)
                cost = abs(kept - start) / stats["sd"][index] + base_cost
                cheapest = cost if cheapest is None else min(cheapest, cost)
                reached = True
                break
            previous = value
            if distance <= CARRY_MAX_SD + 1e-12:
                if partial is None or pred > partial[0]:
                    partial = (pred, index, value)
            if _spent(search):
                break

    return {"reached": reached, "partial": partial, "order": order}


def _run(search, columns, target):
    """Spend the budget: one reading at a time, up to MAX_CHANGES of them."""
    assignment = {}
    used = set()
    pool = list(columns)
    for round_number in range(MAX_CHANGES):
        if _spent(search):
            break
        available = [index for index in pool if index not in used]
        if not available:
            break
        width = PROBE_WIDTH if not round_number else COMBO_WIDTH
        outcome = _best_addition(search, assignment, available[:width], target)
        if outcome is None:
            break
        if outcome["order"]:
            pool = outcome["order"] + [index for index in pool
                                       if index not in outcome["order"]]
        if outcome["reached"] or outcome["partial"] is None:
            break
        _pred, index, value = outcome["partial"]
        assignment[index] = value
        used.add(index)
    return assignment


# -------------------------------------------------------- choosing an answer

def _pick(search, bar):
    """The smallest change among everything tried that clears `bar`."""
    reaching = [item for item in search["found"] if item[0] >= bar - 1e-12]
    if not reaching:
        return None
    reaching.sort(key=lambda item: (round(item[1], 6), -item[0], _key(item[2])))
    return reaching[0]


def _best_lift(search):
    """The biggest honest lift found, for when no bar is within reach."""
    improving = [item for item in search["found"]
                 if item[0] >= search["baseline"] + MIN_LIFT]
    if not improving:
        return None
    improving.sort(key=lambda item: (-round(item[0], 6), round(item[1], 6),
                                     _key(item[2])))
    return improving[0]


def _prune(search, changes, pred, target):
    """Drop or shrink any part of the change the target does not need."""
    best = dict(changes)
    best_pred = pred
    sd = search["stats"]["sd"]
    base = search["base"]

    for index in sorted(best, key=lambda i: abs(best[i] - base[i]) / sd[i]):
        if _spent(search) or len(best) <= 1:
            break
        trial = dict(best)
        trial.pop(index)
        value = _evaluate(search, trial)
        if value >= target - 1e-12:
            best, best_pred = trial, value

    for index in list(best):
        if _spent(search):
            break
        context = {key: value for key, value in best.items() if key != index}
        value, moved = _refine(search, context, index, base[index], best[index],
                               best_pred, target)
        best[index] = value
        best_pred = moved
    return best, best_pred


def _clean(search, changes):
    """Drop entries that no longer ask for anything, and keep values in range."""
    stats = search["stats"]
    base = search["base"]
    out = {}
    for index, value in changes.items():
        value = _clip(stats, index, value)
        if abs(value - base[index]) > 1e-12:
            out[index] = value
    return out


def _tidied(search, changes, pred, required):
    """Round the suggested values to figures a person can read back.

    Three candidates are tried in order -- rounded away from the batch's own
    value, plainly rounded, and the raw numbers -- and the first that still
    clears `required` on the model is the one we give.
    """
    stats = search["stats"]
    base = search["base"]

    outward = {}
    plain = {}
    for index, value in changes.items():
        outward[index] = _round_out(value, base[index], stats["low"][index],
                                    stats["high"][index])
        plain[index] = step7._tidy(value)

    for candidate in (_clean(search, outward), _clean(search, plain),
                      _clean(search, changes)):
        if not candidate:
            continue
        value = _evaluate(search, candidate)
        if value >= required - 1e-12:
            return candidate, value
    return dict(changes), pred


# ------------------------------------------------------------- the whole job

def _fix(train, row, only=None, budget=TIME_BUDGET, cap=MAX_EVALS):
    """Everything `fix`, `fix_report` and `advice` need about one batch."""
    stats = _stats(train)
    outcome = {
        "stats": stats,
        "base": [],
        "changes": {},
        "baseline": None,
        "predicted": None,
        "target": None,
        "grade": None,
        "reached": False,
        "evals": 0,
        "columns": [],
        "note": "",
    }
    if not stats["usable"]:
        return dict(outcome, note="there are no lab readings here to adjust")

    columns = _columns(stats, only)
    base = step7._model_row(stats, row)
    baseline = float(step3._predict(train, base))
    outcome.update(
        base=base,
        baseline=baseline,
        predicted=baseline,
        target=_target_for(baseline),
        grade=_grade_bar(baseline),
        columns=[stats["names"][index] for index in columns],
    )
    if not columns:
        return dict(outcome, note="none of the readings named can be adjusted")
    if baseline >= stats["y_high"] - 1e-9:
        return dict(outcome,
                    note="already at the best score the panel has ever awarded")

    search = {
        "train": train,
        "stats": stats,
        "base": base,
        "baseline": baseline,
        "rank": stats["rank"],
        "seen": {},
        "found": [],
        "evals": 0,
        "cap": max(1, int(cap)),
        "deadline": time.monotonic() + max(0.0, float(budget)),
    }

    target = outcome["target"]
    # The model never predicts outside the scores the panel has awarded, so
    # steer at the highest bar that is actually reachable.
    steer = min(target, stats["y_high"])
    _run(search, columns, steer)

    choice = _pick(search, target)
    reached = choice is not None
    bar = target
    if choice is None:
        grade = outcome["grade"]
        if grade < target:
            choice = _pick(search, grade)   # at least a whole point up
            if choice is not None:
                reached = True
                bar = grade
    if choice is None:
        choice = _best_lift(search)

    outcome["evals"] = search["evals"]
    if choice is None:
        return dict(outcome,
                    note="no change we can make to these readings lifts this batch")

    pred, _cost_value, changes = choice
    if reached:
        changes, pred = _prune(search, changes, pred, bar)
    required = bar if reached else min(pred, baseline + MIN_LIFT)
    changes, pred = _tidied(search, changes, pred, required)

    outcome.update(
        changes=changes,
        predicted=pred,
        reached=pred >= target - 1e-12,
        evals=search["evals"],
        note="" if pred >= target - 1e-12
             else "the best lift we found; it falls short of a full grade",
    )
    return outcome


# ---------------------------------------------------------------- public: fix

def fix(train, row, only=None):
    """The smallest change to this batch's chemistry that we expect to lift it.

    Returns `{column name: new value}` -- only the readings that need to move,
    in the order they appear on the lab sheet.  The change is aimed at taking
    the predicted `Quality+` up a whole grade (or over the 6 we call good, when
    that line is nearer), using at most three readings, each kept inside the
    range this cellar has actually achieved.

    `only` narrows what may move: a list of column names, matched loosely, so
    `only=["Sulphates", "acidity"]` adjusts sulphates and both acidity
    readings and nothing else.  Goal columns -- `Quality+` and `Alcohol-` --
    are never changed, named or not: the score is what we are lifting and the
    alcohol target is a goal of its own.

    An empty dict means no change to the readings we can turn is predicted to
    help; `fix_report` says how close we got and why.
    """
    outcome = _fix(train, row, only)
    names = outcome["stats"]["names"]
    return {names[index]: outcome["changes"][index]
            for index in sorted(outcome["changes"])}


# ------------------------------------------------------------------ reporting

def fix_report(train, row, only=None):
    """`fix` plus the numbers behind it, for when the advice is questioned.

    A dict with the suggested `changes` as `{name: (from, to)}`, the predicted
    score now (`baseline`) and after the change (`predicted`), the bar we aimed
    at (`target`) and the one grade up (`grade`), whether we `reached` it, the
    size of the change in standard deviations (`distance`), how many readings
    it touches, which `columns` were allowed to move, the model trials spent
    (`evals`), a `note` when something is worth saying, and the finished
    `sentence`.
    """
    outcome = _fix(train, row, only)
    names = outcome["stats"]["names"]
    base = outcome["base"]
    sd = outcome["stats"]["sd"]
    changes = outcome["changes"]

    distance = sum(abs(value - base[index]) / sd[index]
                   for index, value in changes.items()) if changes else 0.0
    lift = ((outcome["predicted"] - outcome["baseline"])
            if outcome["baseline"] is not None else None)
    return {
        "changes": {names[index]: (base[index], changes[index])
                    for index in sorted(changes)},
        "baseline": outcome["baseline"],
        "predicted": outcome["predicted"],
        "lift": lift,
        "target": outcome["target"],
        "grade": outcome["grade"],
        "reached": outcome["reached"],
        "distance": distance,
        "readings": len(changes),
        "columns": outcome["columns"],
        "evals": outcome["evals"],
        "note": outcome["note"],
        "sentence": _sentence(outcome),
    }


def _sentence(outcome):
    """The advice in one plain sentence for the cellar floor."""
    baseline = outcome["baseline"]
    if baseline is None:
        return "There is nothing in these readings we can adjust."

    names = outcome["stats"]["names"]
    base = outcome["base"]
    changes = outcome["changes"]
    if not changes:
        return ("We expect the panel to score this batch about %.1f, and no "
                "change to the readings we can turn is predicted to lift it -- "
                "the trouble is not in the chemistry we can reach."
                % baseline)

    pieces = []
    for index in sorted(changes):
        start = base[index]
        new = changes[index]
        phrase = step7._phrase(names[index])
        if new > start:
            pieces.append("lift %s from %s to %s"
                          % (phrase, step7._number_text(start),
                             step7._number_text(new)))
        else:
            pieces.append("bring %s from %s down to %s"
                          % (phrase, step7._number_text(start),
                             step7._number_text(new)))

    clause = step7._join(pieces)
    clause = clause[0].upper() + clause[1:]
    tail = ("that should take it from about %.1f to about %.1f"
            % (baseline, outcome["predicted"]))
    if outcome["reached"]:
        if outcome["target"] >= POSITIVE_THRESHOLD > baseline:
            tail += " -- over the 6 we call good."
        else:
            tail += " -- a grade up."
    else:
        tail += (", which is the best we can find; it stops short of a full "
                 "grade.")
    return "%s: %s" % (clause, tail)


def advice(train, row, only=None):
    """`fix` put into words: what to change, and what we expect it to buy."""
    return _sentence(_fix(train, row, only))


# ------------------------------------------------------------------ convenience

def load_csv(path):
    """step1's loader, re-exported so a caller needs only this module."""
    return step1.load_csv(path)
