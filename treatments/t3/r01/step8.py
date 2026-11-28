"""step8.py -- the smallest fix for a poor batch, for the winemaker's assistant.

Data convention (same as :mod:`step1` .. :mod:`step7`)
------------------------------------------------------
``rows`` is a list of lists.  ``rows[0]`` is the header (strings); every later
row holds numbers.  A column name ending in ``+`` is a goal to be maximized,
one ending in ``-`` is a goal to be minimized, and anything else is a lab
reading.  The panel's ``Quality+`` column is the score being lifted.

One request is answered here, in two shapes:

* "This batch is heading for a poor score -- what is the smallest
   change to its chemistry that would lift it?"               -> fix(train, row)
* "If we can only adjust sulphates and acidity, how should we
   change them to move this batch up a grade?"                -> fix(train, row,
                                                                    only=[...])

What "lift it" means here
-------------------------
Up one grade.  The step 2 model predicts this batch at, say, 5.2; the fix aims
to get it to the next whole panel point (6.0 -- which is also the 6 that
:mod:`step4` and :mod:`step7` treat as premium), and never past the best score
the panel has ever awarded, because a recommendation to reach a 12 would be
fiction.  If no change we can find reaches the next grade, the best lift we did
find is returned rather than an empty answer, so the winemaker still hears the
most promising dial to turn.

What "smallest" means here
--------------------------
Two things, in order: the fewest dials turned, and the shortest distance moved.
Distance is measured in standard deviations of each reading, so moving
sulphates by 0.1 and total SO2 by 0.1 are not pretended to be the same effort,
and each extra dial carries a small fixed penalty on top -- a one-reading fix
the cellar floor can actually execute beats a three-reading fix that is
marginally cheaper on paper.

Every proposed value is a value the cellar has really seen: candidates are
drawn from the quantiles of that reading across all past batches, plus the
quantiles across the batches that scored 6 or better ("make it look like the
good ones"), and are never pushed outside the observed range of the reading.
Once a fix is found it is *shrunk* -- each changed reading is pulled back
toward where the batch already sits, and dropped entirely if the rest of the
fix carries the grade on its own -- and then rounded to the coarsest number
that still works, so staff hear "take sulphates to 0.7", not "to
0.6934721".

Only lab readings are ever changed.  ``Quality+`` is the thing being predicted
and ``Alcohol-`` is another goal the cellar steers, so neither is a dial, and
an ``only`` list naming nothing but goal columns honestly returns ``{}``.
Names in ``only`` are matched loosely (case and punctuation are ignored, and a
partial name matches): asking for "acidity" offers both ``Fixedacidity`` and
``Volatileacidity``.

Two honest caveats to repeat before anyone adjusts a tank
---------------------------------------------------------
* This is the *model's* arithmetic, not a chemist's promise.  It says past
  batches with this chemistry scored better; it does not guarantee that moving
  the dial on this tank moves the score, and a change big enough to leave the
  company of batches the model learned from is a guess.
* The model is cautious at the extremes, so a batch predicted at 5.9 may need
  only a nudge while one predicted at 4.2 may have no reachable fix at all.
  An empty answer means exactly that: nothing we tried lifted it.

Cost
----
One model fit per train set (shared with step 2, memoized), then per batch a
few batched prediction sweeps -- about 1500 candidate chemistries, scored in
one ``predict`` call each stage.  The 50 poor test batches land in a few
seconds, far inside the 90 second budget.
"""

from __future__ import annotations

import math

import step1
import step2
import step6

try:  # numpy lets every candidate chemistry be scored in one sweep
    import numpy as np

    _HAVE_NUMPY = True
except Exception:  # pragma: no cover - the one-at-a-time path below still works
    _HAVE_NUMPY = False

GOOD_CUTOFF = 6.0  # the 6 the cellar calls premium (cf. step4, step7)
MIN_LIFT = 0.05  # smaller than this is not a change, it is noise
GRID_STEPS = 13  # quantiles of a reading offered as candidate values
GOOD_QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)  # ... plus where good batches sit
MAX_GRID = 22  # cap on candidate values per reading, for speed
MAX_CHANGES = 3  # a fix nobody can execute is not a fix
PAIR_WIDTH = 5  # readings carried into the two-dial search
PAIR_VALUES = 6  # values per reading carried into that search
COLUMN_PENALTY = 0.25  # standardized units "charged" for each extra dial
_CACHE_SIZE = 4
_EPS = 1e-12


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _normalize(name):
    """A column name reduced to letters and digits, for loose matching."""
    return "".join(ch for ch in str(name).lower() if ch.isalnum())


def _quantile(sorted_values, q):
    """Linear-interpolated quantile of an already sorted list."""
    if not sorted_values:
        return 0.0
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = q * (len(sorted_values) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(sorted_values) - 1)
    weight = position - low
    return float(sorted_values[low] * (1.0 - weight) + sorted_values[high] * weight)


def _sd(values):
    n = len(values)
    if n < 2:
        return 0.0
    mean = sum(values) / n
    spread = sum((v - mean) ** 2 for v in values) / (n - 1)
    return math.sqrt(max(spread, 0.0))


# --------------------------------------------------------------------------
# everything needed to prescribe a fix, for one train set
# --------------------------------------------------------------------------
class _Fixer:
    """The cellar's chemistry, arranged so one batch can be talked upward."""

    def __init__(self, train):
        self.oracle = step2._oracle(train)
        self.ok = False
        self.adjustable = []
        self.names = {}
        self.position = {}
        self.grid = {}
        self.spread = {}
        self.bounds = {}

        if self.oracle is None:
            return

        oracle = self.oracle
        header = oracle.header
        y_index = oracle.y_index

        # the dials: lab readings the model actually reads, never a goal column
        self.position = {index: p for p, index in enumerate(oracle.x_index)}
        readings = step6._reading_indices(header, y_index)
        candidates = [i for i in readings if i in self.position]

        data = oracle.data
        scored, targets = [], []
        for row in data:
            score = step2._cell(row, y_index)
            if score is None:
                continue  # an unscored batch teaches nothing about lifting one
            scored.append(row)
            targets.append(score)
        self.targets = targets

        good = [row for row, score in zip(scored, targets) if score >= GOOD_CUTOFF]

        for index in candidates:
            values = [v for v in (step2._cell(row, index) for row in scored)
                      if v is not None]
            if len(values) < 4:
                continue
            lo, hi = min(values), max(values)
            if hi - lo <= _EPS:
                continue  # a reading that never varies is not a dial
            spread = _sd(values)
            if spread <= _EPS:
                spread = (hi - lo) / 4.0
            if spread <= _EPS:
                continue

            self.adjustable.append(index)
            self.names[index] = header[index]
            self.spread[index] = spread
            self.bounds[index] = (lo, hi)
            self.grid[index] = self._build_grid(values, good, index, lo, hi)

        self.importance = self._importance(scored)
        self.ok = bool(self.adjustable and oracle.model is not None)

    # -- candidate values ------------------------------------------------
    def _build_grid(self, values, good, index, lo, hi):
        """Values worth proposing for one reading.

        The quantiles of the whole cellar (so the proposal is a chemistry that
        exists) plus the quantiles of the batches that scored 6 or better (so
        the proposal is a chemistry that *works*).
        """
        ordered = sorted(values)
        points = [
            _quantile(ordered, i / float(GRID_STEPS - 1))
            for i in range(GRID_STEPS)
        ]

        good_values = sorted(
            v for v in (step2._cell(row, index) for row in good) if v is not None
        )
        if len(good_values) >= 4:
            points.extend(_quantile(good_values, q) for q in GOOD_QUANTILES)

        unique = sorted({round(v, 9) for v in points if lo - _EPS <= v <= hi + _EPS})
        if len(unique) > MAX_GRID:
            step = len(unique) / float(MAX_GRID)
            unique = [unique[min(len(unique) - 1, int(i * step))]
                      for i in range(MAX_GRID)]
            unique = sorted(set(unique))
        return [float(v) for v in unique]

    # -- which dials are worth reaching for first ------------------------
    def _importance(self, scored):
        """A rough weight per reading, used only to order the search.

        The fitted model's own importances where it has them, otherwise rank
        association with the score.  Nothing in the answer depends on this
        being right -- it just decides which readings get tried in pairs.
        """
        out = {index: 0.0 for index in self.adjustable}
        raw = None
        model = self.oracle.model
        try:
            inner = model
            if hasattr(inner, "steps"):
                inner = inner.steps[-1][1]
            raw = getattr(inner, "feature_importances_", None)
        except Exception:
            raw = None

        for index in self.adjustable:
            p = self.position[index]
            if raw is not None and p < len(raw):
                try:
                    out[index] = abs(float(raw[p]))
                    continue
                except Exception:
                    pass
            column = [self.oracle.vector(row)[p] for row in scored]
            out[index] = abs(step6._spearman(column, self.targets)) if column else 0.0
        return out

    # -- scoring candidate chemistries -----------------------------------
    def _vector_for(self, base_vec, changes):
        vector = list(base_vec)
        for index, value in changes.items():
            vector[self.position[index]] = value
        return vector

    def _predict(self, vectors):
        """Predicted panel score for a whole batch of candidate chemistries."""
        oracle = self.oracle
        if not vectors:
            return []
        if oracle.model is None:
            return [float(oracle.typical)] * len(vectors)
        if _HAVE_NUMPY:
            try:
                raw = oracle.model.predict(np.asarray(vectors, dtype=float))
                return [oracle._clamp(v) for v in raw]
            except Exception:
                pass
        out = []
        for vector in vectors:  # pragma: no cover - no numpy
            try:
                out.append(oracle._clamp(oracle.model.predict([vector])[0]))
            except Exception:
                out.append(float(oracle.typical))
        return out

    def _cost(self, base_vec, changes):
        """How big a change this is: standardized distance plus dials turned."""
        total, turned = 0.0, 0
        for index, value in changes.items():
            delta = abs(value - base_vec[self.position[index]])
            if delta <= _EPS:
                continue
            total += delta / self.spread[index]
            turned += 1
        return total + COLUMN_PENALTY * turned

    def _note(self, base_vec, changes, pred, base, target, state):
        """Remember a candidate if it is the cheapest fix, or the biggest lift."""
        if not changes:
            return
        lift = pred - base
        cost = self._cost(base_vec, changes)
        if pred >= target - 1e-9:
            key = (cost, -lift)
            if state["fix"] is None or key < state["fix"][0]:
                state["fix"] = (key, dict(changes), pred)
        if lift >= MIN_LIFT:
            key = (-lift, cost)
            if state["lift"] is None or key < state["lift"][0]:
                state["lift"] = (key, dict(changes), pred)

    # -- which dials may be turned ---------------------------------------
    def _allowed(self, only):
        """The dials this request permits, in header order."""
        if only is None:
            return list(self.adjustable)

        if isinstance(only, (str, bytes)):
            wanted = [only]
        else:
            try:
                wanted = list(only)
            except TypeError:
                wanted = [only]

        exact = {}
        for index in self.adjustable:
            exact.setdefault(_normalize(self.names[index]), index)

        picked = set()
        for item in wanted:
            key = _normalize(item)
            if not key:
                continue
            hit = exact.get(key)
            if hit is not None:
                picked.add(hit)
                continue
            # loose match: "acidity" offers both acidity columns
            for index in self.adjustable:
                name = _normalize(self.names[index])
                if key in name or name in key:
                    picked.add(index)
        return sorted(picked)

    # -- the search ------------------------------------------------------
    def _one_dial(self, base_vec, columns, base, target, state):
        """Try every single reading at every candidate value."""
        changes_list, meta = [], []
        for index in columns:
            start = base_vec[self.position[index]]
            for value in self.grid[index]:
                if abs(value - start) <= _EPS:
                    continue
                changes_list.append({index: value})
                meta.append(index)

        preds = self._predict([self._vector_for(base_vec, c) for c in changes_list])

        per_column = {}
        for index, changes, pred in zip(meta, changes_list, preds):
            self._note(base_vec, changes, pred, base, target, state)
            per_column.setdefault(index, []).append((pred - base, changes[index]))
        return per_column

    def _two_dials(self, base_vec, per_column, ranked, base, target, state):
        """Try the most promising readings in pairs, to catch interactions."""
        top = [index for index in ranked if per_column.get(index)][:PAIR_WIDTH]
        shortlist = {}
        for index in top:
            best = sorted(per_column[index], key=lambda pair: -pair[0])
            shortlist[index] = [value for _lift, value in best[:PAIR_VALUES]]

        changes_list = []
        for a_position, a in enumerate(top):
            for b in top[a_position + 1:]:
                for va in shortlist[a]:
                    for vb in shortlist[b]:
                        changes_list.append({a: va, b: vb})

        preds = self._predict([self._vector_for(base_vec, c) for c in changes_list])
        for changes, pred in zip(changes_list, preds):
            self._note(base_vec, changes, pred, base, target, state)

    def _descend(self, base_vec, columns, start_changes, base, target, state):
        """Coordinate descent: keep turning whichever dial helps most."""
        changes = dict(start_changes)
        if changes:
            pred = self._predict([self._vector_for(base_vec, changes)])[0]
        else:
            pred = base

        for _round in range(MAX_CHANGES):
            if pred >= target - 1e-9:
                return
            best = None
            for index in columns:
                if index not in changes and len(changes) >= MAX_CHANGES:
                    continue
                trials, built = [], []
                start = base_vec[self.position[index]]
                for value in self.grid[index]:
                    trial = dict(changes)
                    if abs(value - start) <= _EPS:
                        trial.pop(index, None)
                    else:
                        trial[index] = value
                    trials.append(trial)
                    built.append(self._vector_for(base_vec, trial))
                for trial, candidate in zip(trials, self._predict(built)):
                    self._note(base_vec, trial, candidate, base, target, state)
                    if best is None or candidate > best[0]:
                        best = (candidate, trial)
            if best is None or best[0] <= pred + 1e-6:
                return
            pred, changes = best[0], best[1]

    # -- making the fix as small as it can be ----------------------------
    def _shrink(self, base_vec, changes, keep):
        """Pull every dial back toward where the batch already sits.

        Each reading is walked from its original value outward and stopped at
        the first value that still holds the grade -- which also drops a dial
        entirely when the rest of the fix carries it.
        """
        changes = dict(changes)
        for _pass in range(2):
            moved = False
            order = sorted(
                changes,
                key=lambda i: -abs(changes[i] - base_vec[self.position[i]])
                / self.spread[i],
            )
            for index in order:
                start = base_vec[self.position[index]]
                current = changes.get(index)
                if current is None or abs(current - start) <= _EPS:
                    continue

                between = [
                    v for v in self.grid[index]
                    if (start < v < current) or (current < v < start)
                ]
                options = [start] + sorted(between, key=lambda v: abs(v - start))

                trials, built = [], []
                for value in options:
                    trial = dict(changes)
                    if abs(value - start) <= _EPS:
                        trial.pop(index, None)
                    else:
                        trial[index] = value
                    trials.append(trial)
                    built.append(self._vector_for(base_vec, trial))

                for trial, pred in zip(trials, self._predict(built)):
                    if pred >= keep - 1e-9:
                        if trial != changes:
                            changes = trial
                            moved = True
                        break
            if not moved:
                break
        return changes

    def _round(self, base_vec, changes, keep):
        """Replace each new value with the roundest number that still works."""
        changes = dict(changes)
        for index in sorted(changes):
            start = base_vec[self.position[index]]
            value = changes[index]
            lo, hi = self.bounds[index]
            for digits in (0, 1, 2, 3):
                factor = 10.0 ** digits
                candidate = math.floor(value * factor + 0.5) / factor
                if candidate < lo - _EPS or candidate > hi + _EPS:
                    continue
                if abs(candidate - start) <= _EPS:
                    continue  # rounding away the whole change is not a fix
                if abs(candidate - value) <= _EPS:
                    break
                trial = dict(changes)
                trial[index] = float(candidate)
                pred = self._predict([self._vector_for(base_vec, trial)])[0]
                if pred >= keep - 1e-9:
                    changes = trial
                    break
        return changes

    # -- the answer ------------------------------------------------------
    def fix(self, row, only=None):
        """``{reading name: new value}``: the smallest lift we can find."""
        if not self.ok or row is None:
            return {}

        columns = self._allowed(only)
        if not columns:
            return {}  # nothing we are allowed to turn is a lab reading

        base_vec = self.oracle.vector(row)
        base = self._predict([base_vec])[0]

        ceiling = float(self.oracle.y_hi)
        if base >= ceiling - 1e-9:
            return {}  # already at the best score the panel has ever given

        # one grade up: the next whole panel point, never beyond the ceiling
        target = min(ceiling, math.floor(base + 1e-9) + 1.0)
        if target <= base + _EPS:
            return {}

        state = {"fix": None, "lift": None}

        per_column = self._one_dial(base_vec, columns, base, target, state)

        if state["fix"] is None:
            ranked = sorted(
                columns,
                key=lambda i: (
                    -max((lift for lift, _v in per_column.get(i, [(0.0, 0.0)]))),
                    -self.importance.get(i, 0.0),
                    i,
                ),
            )
            if len(ranked) > 1:
                self._two_dials(base_vec, per_column, ranked, base, target, state)
            if state["fix"] is None:
                seed = state["lift"][1] if state["lift"] else {}
                self._descend(base_vec, ranked, seed, base, target, state)

        chosen = state["fix"] or state["lift"]
        if chosen is None:
            return {}  # nothing we tried moved the needle at all

        _key, changes, pred = chosen
        if pred >= target - 1e-9:
            keep = target
        else:
            # the grade is out of reach; hold on to most of the lift we found
            keep = max(base + MIN_LIFT, pred - 0.05)

        changes = self._shrink(base_vec, changes, keep)
        changes = self._round(base_vec, changes, keep)

        out = {}
        for index in sorted(changes):
            value = changes[index]
            if abs(value - base_vec[self.position[index]]) > 1e-9:
                out[self.names[index]] = float(value)
        return out


# --------------------------------------------------------------------------
# memoization: one fixer per train set, shared by all 50 batches
# --------------------------------------------------------------------------
_cache = {}
_cache_order = []


def _fixer(train):
    """The fixer for this train set (built once, then reused)."""
    if not train or len(train) < 2:
        return None

    key = step2._fingerprint(train)
    if key in _cache:
        return _cache[key]

    fixer = _Fixer(train)
    _cache[key] = fixer
    _cache_order.append(key)
    while len(_cache_order) > _CACHE_SIZE:
        _cache.pop(_cache_order.pop(0), None)
    return fixer


# --------------------------------------------------------------------------
# "what is the smallest change that would lift this batch?"
# --------------------------------------------------------------------------
def fix(train, row, only=None):
    """Return ``{lab reading: new value}`` -- the smallest lifting change.

    The model from `train` predicts `row`'s panel score; the fix is the
    cheapest set of lab-reading changes (fewest dials first, then shortest
    standardized distance) that the model expects to carry the batch up to the
    next whole panel point, without ever proposing a value outside the range
    the cellar has actually seen.

    `only` restricts which readings may change -- ``only=['Sulphates',
    'acidity']`` adjusts sulphates and both acidity columns and nothing else.
    Goal columns (``Quality+``, ``Alcohol-``) are never changed, whether or not
    they are named.

    An empty dict means one of three honest things: the batch is already at the
    best score the panel has ever awarded, the permitted readings include no
    adjustable lab reading, or nothing we tried lifted the prediction.  When
    the next grade is out of reach, the largest lift found is returned instead
    of nothing, so there is still something to try.
    """
    fixer = _fixer(train)
    if fixer is None:
        return {}
    try:
        return fixer.fix(row, only)
    except Exception:
        # a malformed batch must never cost the winemaker an answer elsewhere
        return {}
