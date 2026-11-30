"""step8.py -- advice: the smallest change that lifts a batch.

Two last requests from the cellar, one function:

  fix(train, row)                  -> the smallest change to this
                                      batch's chemistry that the model
                                      says would raise its 'Quality+'
  fix(train, row, only=[...])      -> the same, but allowed to touch
                                      only the named readings

Rows arrive exactly as in steps 1-7: rows[0] is the header of column
names, rows[1:] are numeric batches, a name ending in '+' is a goal to
maximize and one ending in '-' a goal to minimize, and the panel's
verdict is 'Quality+' (found by step2's own rule).

What may be changed.  Only lab readings -- step5 already draws that
line, and it is the right one here for a physical reason: a goal is not
a knob.  'Quality+' is what the panel decides and 'Alcohol-' is an
outcome of the ferment the winemaker is already steering down, so
neither is something to "set" in a work order.  A name in ONLY that
resolves to a goal column is therefore dropped, not honoured.

What "move it up a grade" means.  The panel scores in whole points
(step3 measures the scale rather than assuming it), so the goal is the
next whole point above this batch's predicted score: a batch predicted
5.4 is aimed at 6.  The prediction is step2.guess's own model, so the
advice cannot disagree with what step2, step4 and step7 already told
the winemaker about this batch.  If no reachable change buys a whole
grade, the search settles for half a grade, and failing that for any
honest improvement at all -- an empty dict is the answer when the model
sees no change that would help.

What "smallest" means.  A change is costed in two parts: how far each
reading has to move, measured in that reading's own robust spread
across the cellar (so 0.1 of volatile acidity and 10 of total SO2 are
comparable), plus a flat penalty per reading touched, because two
cellar adjustments are more than twice the trouble of one.  Candidate
values are quantiles of what the cellar has actually produced, clipped
to the 1st-99th percentile, so the advice is a batch that really exists
somewhere in the cellar rather than an extrapolation off the end of the
data.  Single-reading fixes are tried first and the answer is shrunk
back toward the original value until it only just works, so what comes
back is the least the cellar has to do.

Budget.  fix() is called about 50 times with the same train rows.  The
model (step2), the reading ranking (step6) and the candidate grids are
each built once per train set and cached; one call is then a handful of
batched predicts over a few hundred candidate rows -- tens of
milliseconds.  The one-off costs are step2's bake-off and step6's
importance pass, a few seconds together, so a whole split lands well
inside the 90 second budget.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import step1
import step2
import step3
import step5
import step6
import step7

# At most this many readings in one piece of advice.  Beyond three, it
# stops being a change to the chemistry and becomes a different wine.
MAX_CHANGES = 3

# The trouble of touching one more reading, in units of a reading's own
# spread.  Above zero so a one-reading fix wins any near tie.
CHANGE_PENALTY = 0.25

# Candidate values for a reading: quantiles of what the cellar has made.
CAND_QUANTILES = tuple(float(q) for q in np.linspace(0.02, 0.98, 21))

# Never advise a reading past the far ends of the cellar's own range.
SAFE_LOW, SAFE_HIGH = 0.01, 0.99

# How finely a chosen change is shrunk back toward the original value.
REFINE_STEPS = 21
PRUNE_STEPS = 11

# Decimals a new value is quoted to, when the rounding does not undo it.
ROUND_TO = 4

# Don't spend step6's importance pass on an unexpectedly huge table.
MAX_ROWS_FOR_RANKING = 5000

TINY = 1e-12


# --------------------------------------------------------------------------
# the train table, prepared once
# --------------------------------------------------------------------------

class _Plan:
    """Everything one train set needs in order to advise on a batch.

    The lists `lab`, `slots`, `names`, `scale`, `cands` and `rank` are
    parallel: position `a` in each describes the same adjustable
    reading.  `slots[a]` is where that reading sits in the feature
    vector step2's model expects, which is what lets a candidate value
    be dropped into a row and scored.
    """

    __slots__ = ("header", "fit", "lab", "slots", "names", "scale",
                 "cands", "rank", "step", "ready")

    def __init__(self, train: Sequence[Sequence[Any]]) -> None:
        fit = step2._fit(train)
        self.fit = fit
        self.header: List[str] = list(fit.header)

        slot_of = {column: slot for slot, column in enumerate(fit.features)}
        # Only lab readings are knobs (step5's rule), and a knob has to
        # be a feature of the model or turning it would change nothing.
        candidates = [i for i in step5._lab_indices(self.header)
                      if i in slot_of] if self.header else []

        self.lab: List[int] = []
        self.slots: List[int] = []
        self.names: List[str] = []
        self.scale: List[float] = []
        self.cands: List[np.ndarray] = []

        for column in candidates:
            values = step1._column(fit.rows, column) if fit.rows else \
                np.zeros(0, dtype=float)
            values = values[np.isfinite(values)]
            if values.size < 4 or np.unique(values).size < 2:
                continue  # a reading the cellar never varies is no knob

            grid = np.unique(np.quantile(values, CAND_QUANTILES))
            low = float(np.quantile(values, SAFE_LOW))
            high = float(np.quantile(values, SAFE_HIGH))
            grid = grid[(grid >= low - TINY) & (grid <= high + TINY)]
            if grid.size == 0:
                continue

            self.lab.append(column)
            self.slots.append(slot_of[column])
            self.names.append(str(self.header[column]))
            self.scale.append(_spread(values))
            self.cands.append(grid.astype(float))

        # The panel's own scale, so "up a grade" means a whole point here
        # and something sensible on a finer target.
        y = fit.y
        step = step3._resolution(y[np.isfinite(y)]) if y.size else 0.0
        self.step: float = step if step > 0 else 1.0

        self.rank: List[int] = _ranking(train, self.names)
        self.ready: bool = bool(self.lab)


def _spread(values: np.ndarray) -> float:
    """A reading's robust spread, used as the unit its change is costed in.

    The interquartile range (rescaled to compare with a standard
    deviation) rather than the standard deviation itself, so one freak
    barrel does not make a reading look cheap to move.
    """
    q25, q75 = np.percentile(values, [25.0, 75.0])
    spread = float(q75 - q25) / 1.349
    if not np.isfinite(spread) or spread <= 0.0:
        spread = float(np.std(values))
    if not np.isfinite(spread) or spread <= 0.0:
        spread = max(abs(float(np.median(values))), 1.0)
    return spread


def _ranking(train: Sequence[Sequence[Any]], names: Sequence[str]) -> List[int]:
    """Position of each reading in step6's importance order, best = 0.

    Used only to order the advice and to break ties between equally
    cheap changes, so that when two fixes cost the same the one on a
    reading measured to drive quality is the one offered.  step6 already
    did this work; its answer is reused rather than recomputed.
    """
    order: List[str] = []
    header, data_rows = step1._header_and_data(train)
    if names and len(data_rows) <= MAX_ROWS_FOR_RANKING:
        try:
            order = list(step6.blame(train, k=len(header) if header else 0))
        except Exception:
            order = []
    position = {name: i for i, name in enumerate(order)}
    return [position.get(name, len(position) + i)
            for i, name in enumerate(names)]


_CACHE: "Dict[Tuple[Any, ...], _Plan]" = {}
_CACHE_LIMIT = 8


def _plan(train: Sequence[Sequence[Any]]) -> _Plan:
    """Prepare one train set once, then reuse it for all 50 calls."""
    key = step2._fingerprint(train)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    built = _Plan(train)
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = built
    return built


# --------------------------------------------------------------------------
# which readings this call is allowed to touch
# --------------------------------------------------------------------------

def _norm(text: Any) -> str:
    """A column name boiled down for matching: 'Volatileacidity' -> 'volatileacidity'."""
    raw = str(text).strip()
    if raw.endswith("+") or raw.endswith("-"):
        raw = raw[:-1].strip()
    return raw.lower().replace(" ", "").replace("_", "").replace("-", "")


def _match(plan: _Plan, request: Any) -> List[int]:
    """Which adjustable readings one name in ONLY refers to.

    Exact names first, then the way the cellar says them out loud
    (step7's own translation, so 'free SO2' finds 'FreeSO2'), and only
    then a loose match -- which is what makes `only=['sulphates',
    'acidity']` mean both acidity columns, as the winemaker intends.  A
    name that lands on a goal column matches nothing, since goals are
    not in this list at all.
    """
    wanted = _norm(request)
    if not wanted:
        return []

    exact = [a for a, name in enumerate(plan.names)
             if _norm(name) == wanted or _norm(step7._readable(name)) == wanted]
    if exact:
        return exact

    loose = []
    for a, name in enumerate(plan.names):
        spellings = (_norm(name), _norm(step7._readable(name)))
        if any(wanted in s or s in wanted for s in spellings):
            loose.append(a)
    return loose


def _allowed(plan: _Plan, only: Optional[Sequence[Any]]) -> List[int]:
    """The readings this call may change, in importance order.

    With ONLY unset that is every lab reading; with ONLY given it is
    those of them the names pick out, and nothing else -- a goal column
    named in ONLY is simply not available to change.
    """
    if only is None:
        picked = list(range(len(plan.lab)))
    else:
        requests = list(only) if isinstance(only, (list, tuple, set)) else [only]
        found: List[int] = []
        for request in requests:
            for a in _match(plan, request):
                if a not in found:
                    found.append(a)
        picked = found
    picked.sort(key=lambda a: (plan.rank[a], a))
    return picked


# --------------------------------------------------------------------------
# scoring candidate changes
# --------------------------------------------------------------------------

def _vector(plan: _Plan, x0: np.ndarray,
            changes: Dict[int, float]) -> np.ndarray:
    """ROW's lab sheet with a set of proposed changes applied."""
    x = x0.copy()
    for a, value in changes.items():
        x[plan.slots[a]] = value
    return x


def _score(plan: _Plan, x: np.ndarray) -> float:
    """The model's predicted 'Quality+' for one proposed lab sheet."""
    return float(plan.fit.predict(x.reshape(1, -1))[0])


def _meets(plan: _Plan, x0: np.ndarray,
           changes: Dict[int, float], target: float) -> bool:
    """Would this set of changes get the batch to the target score?"""
    return _score(plan, _vector(plan, x0, changes)) >= target - TINY


def _cost(plan: _Plan, x0: np.ndarray, a: int, value: float) -> float:
    """How big a change this is, in the reading's own spread."""
    return abs(float(value) - float(x0[plan.slots[a]])) / plan.scale[a]


def _sweep(plan: _Plan, x: np.ndarray,
           allowed: Sequence[int]) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Score every candidate value of every allowed reading, one at a time.

    All the candidate lab sheets go through the model in a single batched
    predict -- a few hundred rows -- which is what keeps 50 calls cheap.
    """
    rows: List[np.ndarray] = []
    index: List[Tuple[int, float]] = []
    for a in allowed:
        slot = plan.slots[a]
        for value in plan.cands[a]:
            row = x.copy()
            row[slot] = value
            rows.append(row)
            index.append((a, float(value)))
    if not rows:
        return {}

    predicted = plan.fit.predict(np.vstack(rows))
    gathered: Dict[int, List[Tuple[float, float]]] = {}
    for (a, value), score in zip(index, predicted):
        gathered.setdefault(a, []).append((value, float(score)))
    return {a: (np.array([v for v, _s in items], dtype=float),
                np.array([s for _v, s in items], dtype=float))
            for a, items in gathered.items()}


# --------------------------------------------------------------------------
# the search: one reading if possible, a few if not
# --------------------------------------------------------------------------

def _shrink(plan: _Plan, x0: np.ndarray, changes: Dict[int, float],
            a: int, target: float) -> Dict[int, float]:
    """Pull one change back toward the original value, as far as it will go.

    The candidate grid is coarse on purpose, so the value it picked is
    usually more than the batch needs.  Walking from the original value
    out to the chosen one and taking the first point that still hits the
    target turns "set sulphates to 0.74" into the smaller "set it to
    0.66" whenever that is enough -- and drops the change entirely when
    even the original value turns out to do.
    """
    slot = plan.slots[a]
    old = float(x0[slot])
    new = float(changes[a])
    out = dict(changes)
    if abs(new - old) <= TINY:
        out.pop(a, None)
        return out

    held = _vector(plan, x0, changes)
    fractions = np.linspace(0.0, 1.0, REFINE_STEPS)
    ladder = old + fractions * (new - old)
    rows = np.repeat(held.reshape(1, -1), ladder.size, axis=0)
    rows[:, slot] = ladder
    predicted = plan.fit.predict(rows)

    reached = np.flatnonzero(predicted >= target - TINY)
    if reached.size == 0:
        return out  # keep the change as chosen
    value = float(ladder[int(reached[0])])
    if abs(value - old) <= TINY:
        out.pop(a, None)
    else:
        out[a] = value
    return out


def _tidy(plan: _Plan, x0: np.ndarray, changes: Dict[int, float],
          target: float) -> Dict[int, float]:
    """Drop what the advice does not need and shrink what is left.

    A greedy search can pick up a change that a later one made
    redundant; and once the set is settled, each surviving change is
    still probably larger than necessary.  Both are fixed here, biggest
    change first, so the work order is as small as the model allows.
    """
    keep = dict(changes)
    for a in sorted(keep, key=lambda a: -_cost(plan, x0, a, keep[a])):
        if a not in keep:
            continue
        trial = {k: v for k, v in keep.items() if k != a}
        if trial and _meets(plan, x0, trial, target):
            keep = trial
    for a in sorted(keep, key=lambda a: (plan.rank[a], a)):
        if a in keep:
            keep = _shrink(plan, x0, keep, a, target)
    return keep


def _single(plan: _Plan, x0: np.ndarray,
            sweep: Dict[int, Tuple[np.ndarray, np.ndarray]],
            target: float) -> Optional[Dict[int, float]]:
    """The cheapest change to one reading that reaches the target, if any."""
    best: Optional[Tuple[float, int, int, float]] = None
    for a, (values, scores) in sweep.items():
        reached = scores >= target - TINY
        if not reached.any():
            continue
        options = values[reached]
        distance = np.abs(options - float(x0[plan.slots[a]])) / plan.scale[a]
        j = int(np.argmin(distance))
        candidate = (float(distance[j]), plan.rank[a], a, float(options[j]))
        if best is None or candidate[:2] < best[:2]:
            best = candidate
    if best is None:
        return None
    _distance, _rank, a, value = best
    return _shrink(plan, x0, {a: value}, a, target)


def _greedy(plan: _Plan, x0: np.ndarray, allowed: Sequence[int],
            target: float, base: float) -> Optional[Dict[int, float]]:
    """Add changes one at a time until the target is reached.

    At each round every remaining candidate is scored: a candidate that
    reaches the target on its own ends the search at the cheapest such
    change, and otherwise the one buying the most predicted quality per
    unit of trouble is taken and the round repeats.  Greedy rather than
    exhaustive because the advice is capped at MAX_CHANGES readings
    anyway, and because the winemaker wants an answer, not every answer.
    """
    current = x0.copy()
    changes: Dict[int, float] = {}
    score = base

    for _round in range(MAX_CHANGES):
        remaining = [a for a in allowed if a not in changes]
        sweep = _sweep(plan, current, remaining)
        if not sweep:
            break

        best: Optional[Tuple[int, float, int, int, float]] = None
        for a, (values, scores) in sweep.items():
            trouble = (np.abs(values - float(x0[plan.slots[a]]))
                       / plan.scale[a]) + CHANGE_PENALTY
            reached = scores >= target - TINY
            if reached.any():
                # Reaching the target wins outright; among those, cheapest.
                priced = np.where(reached, trouble, np.inf)
                j = int(np.argmin(priced))
                candidate = (0, float(priced[j]), plan.rank[a], a,
                             float(values[j]))
            else:
                gain = scores - score
                worthwhile = gain > TINY
                if not worthwhile.any():
                    continue
                value_per_trouble = np.where(worthwhile, gain / trouble, -np.inf)
                j = int(np.argmax(value_per_trouble))
                candidate = (1, -float(value_per_trouble[j]), plan.rank[a], a,
                             float(values[j]))
            if best is None or candidate[:3] < best[:3]:
                best = candidate

        if best is None:
            break
        _rank, _price, _importance, a, value = best
        changes[a] = value
        current = _vector(plan, x0, changes)
        score = _score(plan, current)
        if score >= target - TINY:
            return _tidy(plan, x0, changes, target)

    if changes and score >= target - TINY:
        return _tidy(plan, x0, changes, target)
    return None


# --------------------------------------------------------------------------
# the answer
# --------------------------------------------------------------------------

def _answer(plan: _Plan, x0: np.ndarray, changes: Dict[int, float],
            target: float) -> Dict[str, float]:
    """The advice as column names and new values, nothing superfluous.

    Values are rounded to something a cellar worker can dial in, and the
    rounded advice is then checked against the model again: if rounding
    would undo the fix, the exact value is quoted instead.  Readings come
    out in step6's importance order, so the first line of the work order
    is the one that matters most.
    """
    real = {a: float(value) for a, value in changes.items()
            if abs(float(value) - float(x0[plan.slots[a]])) > TINY}
    if not real:
        return {}

    rounded = {a: float(round(value, ROUND_TO)) for a, value in real.items()}
    usable = all(abs(rounded[a] - float(x0[plan.slots[a]])) > TINY
                 for a in rounded)
    if usable and _meets(plan, x0, rounded, target):
        real = rounded

    return {plan.names[a]: real[a]
            for a in sorted(real, key=lambda a: (plan.rank[a], a))}


def fix(train: Sequence[Sequence[Any]],
        row: Sequence[Any],
        only: Optional[Sequence[Any]] = None) -> Dict[str, float]:
    """The smallest change to this batch's chemistry that would lift it.

    Returns {column name: new value} for the few lab readings worth
    adjusting -- a work order, not a feature ranking.  The prediction
    behind it is step2's, the same model step4, step6 and step7 use, so
    applying the advice is exactly what would move this batch over
    step7's 'good' line.

    The aim is the next whole point of the panel's scale; if nothing
    within the cellar's own range of readings buys a whole grade, the
    advice falls back to half a grade and then to any real improvement.
    An empty dict means the honest answer is "nothing here would help":
    the batch is already at the top of what the model predicts, or every
    allowed reading is already where it should be.

    ONLY, when given, is the list of readings the cellar can actually
    adjust ('only sulphates and acidity'), matched loosely enough that
    'acidity' means both acidity columns.  Goal columns are never
    changed, whether or not they are named: 'Quality+' is the panel's
    verdict and 'Alcohol-' an outcome of the ferment, not a dial.
    """
    plan = _plan(train)
    if row is None or not plan.ready:
        return {}

    allowed = _allowed(plan, only)
    if not allowed:
        return {}

    fit = plan.fit
    x0 = fit.vector(row)
    base = _score(plan, x0)
    ceiling = float(fit.hi)
    if base >= ceiling - TINY:
        return {}  # already at the best score the model will ever predict

    # What to aim for, in order: a whole grade, half a grade, anything.
    step = plan.step
    grade = (np.floor(base / step) + 1.0) * step
    wanted: List[float] = []
    for target in (float(grade), base + 0.5 * step, base + 1e-6):
        target = min(target, ceiling)
        if target > base + TINY and not any(abs(target - t) <= TINY
                                            for t in wanted):
            wanted.append(target)
    if not wanted:
        return {}

    # One batched sweep of every candidate value serves every target.
    sweep = _sweep(plan, x0, allowed)

    for target in wanted:
        changes = _single(plan, x0, sweep, target)
        if changes is None:
            changes = _greedy(plan, x0, allowed, target, base)
        if changes:
            advice = _answer(plan, x0, changes, target)
            if advice:
                return advice

    return {}
