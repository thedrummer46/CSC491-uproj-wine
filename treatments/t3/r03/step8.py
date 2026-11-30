"""step8.py -- recourse for the winemaker's assistant.

The last two requests from the winemaker are answered here:

  * "This batch is heading for a poor score.  What's the smallest change to
    its chemistry that would lift it?"      ->  fix(train, row)
  * "If we can only adjust sulphates and acidity, how should we change them
    to move this batch up a grade?"
                                -> fix(train, row, only=["Sulphates", "acidity"])

Column naming convention is the same as in the earlier steps:

    "Name+"   goal, higher is better   (e.g. Quality+)
    "Name-"   goal, lower is better    (e.g. Alcohol-)
    "Name"    ordinary lab reading

What may be changed
-------------------
Only plain lab readings -- the dials the cellar can actually turn.  The
panel score itself is the thing being lifted, and the other goal column
(``Alcohol-``) is a goal in its own right rather than a knob, so neither is
ever named in the answer; ``step1.reading_columns`` decides what is fair
game, and an ``only`` list is intersected with that, never added to it.

What "lift it" means
--------------------
The batch is scored by exactly the model :mod:`step2` uses, so the advice
here can never contradict the score quoted elsewhere.  The aim is the next
whole grade above the batch's present estimate: a batch predicted 5.4 is
aimed at 6, a batch predicted 4.2 at 5.  The aim is capped at the best
score the panel has ever awarded, because a model cannot promise more than
its own history has shown.

What "smallest" means
---------------------
Every reading is measured in its own robust spread (inter-quartile range
over the cellar's history), so a 0.1 move in volatile acidity and a 10-unit
move in total SO2 are weighed on the same footing.  The cost of a plan is
the sum of those scaled moves plus a flat charge per reading touched, which
is what makes the answer a *short* instruction ("raise the sulphates") and
not a rewrite of the whole lab sheet.  Candidate values are confined to the
1st-99th percentile of what the cellar has actually produced, so nothing
suggested is chemistry the winery has never made.

How the plan is found
---------------------
Greedy coordinate search over a fixed grid of per-reading candidate values
(cellar quantiles plus a ladder of steps either side of the batch's own
value), at most three readings deep: at each step every single-reading move
is scored in one batched prediction, a move that reaches the target grade is
taken at the lowest cost, and otherwise the move with the best score gain
per unit of cost is taken.  The plan is then polished -- any reading whose
change turns out to be redundant is dropped, and each surviving change is
shrunk back towards the batch's own value as far as the target allows --
so the advice is the mildest version of itself.  Finally the rounded,
human-sized numbers are re-checked through the model; if rounding would
cost the gain, the exact values are returned instead.

Cost
----
``fix`` is called about 50 times with the same train rows.  The model (and
the per-cellar grids and spreads) are built once and cached on the
fingerprint :mod:`step2` uses; each call is then a handful of batched
predictions over a few hundred candidate lab sheets -- a few tens of
milliseconds.  Comfortably inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

import step1
import step2

RANDOM_STATE = step2.RANDOM_STATE

# "Premium" in the winemaker's words, kept in step with step7.
GOOD_THRESHOLD = 6.0

# A plan touching more readings than this stops being advice and becomes a
# different wine.
MAX_CHANGES = 3

# Flat charge, in robust-spread units, for touching one more reading at all.
SPARSITY_COST = 0.25

# Floor under the denominator when ranking "gain per unit of change", so a
# vanishing move with a vanishing gain cannot win on a ratio.
MIN_COST = 0.2

# Candidate values per reading: quantiles of the cellar's own history ...
GRID_QUANTILES = (0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.99)

# ... plus this ladder of steps either side of the batch's present value.
GRID_STEPS = (0.25, 0.5, 1.0, 1.5, 2.0, 3.0)

# Advice stays inside the chemistry the winery has actually produced.
PLAUSIBLE_LOW, PLAUSIBLE_HIGH = 0.01, 0.99

# How finely a change is shrunk back towards the batch's own value.
SHRINK_STEPS = 12

EPS = 1e-9


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _round_sig(value, digits=4):
    """Round a reading to something a cellar hand would write on the sheet."""
    value = float(value)
    if not np.isfinite(value) or value == 0.0:
        return 0.0
    return float("%.*g" % (digits, value))


def _grade_step(y):
    """The size of one grade on the panel's scale.

    For the usual integer quality score this is 1.0; a cellar whose scores
    arrive in halves gets 0.5, so "up a grade" always means the next score
    the panel could actually have written down.
    """
    unique = np.unique(np.asarray(y, dtype=float))
    if unique.size < 2:
        return 1.0
    gaps = np.diff(unique)
    gaps = gaps[gaps > 0]
    if not gaps.size:
        return 1.0
    step = float(np.min(gaps))
    return step if np.isfinite(step) and step > 0.0 else 1.0


def _spread(values):
    """Robust scale of one reading: IQR, falling back to the deviation."""
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if values.size == 0:
        return 1.0
    q25, q75 = np.percentile(values, [25, 75])
    spread = (q75 - q25) / 1.349
    if not np.isfinite(spread) or spread <= 1e-9:
        spread = float(values.std())
    if not np.isfinite(spread) or spread <= 1e-9:
        spread = abs(float(np.median(values))) * 0.1
    return float(spread) if np.isfinite(spread) and spread > 1e-9 else 1.0


def _name_key(name):
    """Loose form of a column name, for matching what the winemaker typed."""
    key = str(name).strip().lower()
    for junk in (" ", "_", "-", "+", "."):
        key = key.replace(junk, "")
    return key.replace("s02", "so2")  # the header's zero-for-O typo


# --------------------------------------------------------------------------
# one adviser per training table
# --------------------------------------------------------------------------

class _Adviser:
    """Turns "this batch is poor" into "change these readings to these values"."""

    def __init__(self, train):
        self.model = step2._model(train)
        self.header = self.model.header
        self.target = self.model.target
        self.features = list(self.model.features)

        _header, data = step1._split_table(train)

        # Which feature positions are dials the cellar may turn: plain lab
        # readings only, so no goal column can ever be advised on.
        readings = set(step1.reading_columns(self.header))
        readings.discard(self.target)
        self.mutable = [k for k, j in enumerate(self.features) if j in readings]

        self.spread = {}
        self.bounds = {}
        self.quantiles = {}
        for k in self.mutable:
            column = step1._column_values(data, self.features[k])
            if not column:
                self.spread[k] = 1.0
                self.bounds[k] = (-np.inf, np.inf)
                self.quantiles[k] = []
                continue
            arr = np.asarray(column, dtype=float)
            self.spread[k] = _spread(arr)
            low, high = np.quantile(arr, [PLAUSIBLE_LOW, PLAUSIBLE_HIGH])
            if not np.isfinite(low) or not np.isfinite(high) or high <= low:
                low, high = float(arr.min()), float(arr.max())
            self.bounds[k] = (float(low), float(high))
            self.quantiles[k] = [
                float(np.quantile(arr, q)) for q in GRID_QUANTILES
            ]

        self.step = _grade_step(self.model.y) if self.model.y.size else 1.0
        self.high = self.model.high if self.model.y.size else 0.0

    # -- reading the batch being advised on ------------------------------

    def _aligned(self, row):
        """The batch's row, lined up with the training header and padded."""
        aligned = step2._align(list(row), self.header, self.target)
        if len(aligned) < len(self.header):
            aligned = aligned + [None] * (len(self.header) - len(aligned))
        return aligned

    def _base_vector(self, aligned):
        """The batch's lab sheet as the model sees it, blanks filled in."""
        return np.asarray(
            [
                step2._value(aligned, j, self.model.fallbacks.get(j, 0.0))
                for j in self.features
            ],
            dtype=float,
        )

    # -- which dials this request allows ---------------------------------

    def allowed(self, only):
        """Feature positions the winemaker is willing to change.

        ``None`` means every lab reading.  A list is matched against the
        header loosely (case, spacing and the goal marker are ignored), and
        a name that only partly matches -- "acidity" -- picks up every
        reading it could mean.  Goal columns are not in the table being
        matched against, so they can never be selected.
        """
        if only is None:
            return list(self.mutable)

        if isinstance(only, str):
            only = [only]
        try:
            wanted = list(only)
        except TypeError:
            return list(self.mutable)

        lookup = {}
        for k in self.mutable:
            lookup.setdefault(_name_key(self.header[self.features[k]]), k)

        chosen = []
        for name in wanted:
            key = _name_key(name)
            if not key:
                continue
            if key in lookup:
                hits = [lookup[key]]
            else:
                hits = [
                    k
                    for k in self.mutable
                    if key in _name_key(self.header[self.features[k]])
                    or _name_key(self.header[self.features[k]]) in key
                ]
            for k in hits:
                if k not in chosen:
                    chosen.append(k)
        return sorted(chosen)

    # -- the model's own voice -------------------------------------------

    def predict(self, X):
        X = np.asarray(X, dtype=float)
        if X.ndim == 1:
            X = X[None, :]
        return np.asarray(self.model.predict_matrix(X), dtype=float)

    def _cost(self, base, x, touched):
        """How big a change this is, in robust-spread units."""
        total = SPARSITY_COST * float(touched)
        return total

    # -- candidate values for one dial -----------------------------------

    def _grid(self, k, current):
        """Values worth trying for reading ``k``, given where it sits now."""
        low, high = self.bounds[k]
        spread = self.spread[k]
        values = list(self.quantiles[k])
        for multiple in GRID_STEPS:
            values.append(current + multiple * spread)
            values.append(current - multiple * spread)

        out = []
        for value in sorted(values):
            if not np.isfinite(value):
                continue
            value = min(max(float(value), low), high)
            if abs(value - current) <= 1e-12:
                continue
            if out and abs(value - out[-1]) <= 1e-12:
                continue
            out.append(value)
        return out

    # -- the greedy search -----------------------------------------------

    def plan(self, row, only=None, target=None):
        """Verdict, aim and the cheapest set of changes that reaches it."""
        aligned = self._aligned(row)
        base = self._base_vector(aligned)
        baseline = float(self.predict(base)[0])

        allowed = self.allowed(only)
        result = {
            "score": baseline,
            "target": baseline,
            "predicted": baseline,
            "changes": {},
            "reached": False,
        }
        if not allowed or base.size == 0 or self.model.y.size == 0:
            return result

        if target is None:
            grade = self.step
            aim = (math.floor(baseline / grade + 1e-9) + 1) * grade
        else:
            aim = float(target)
        aim = min(aim, self.high)
        result["target"] = aim
        if aim <= baseline + EPS:
            # The model cannot promise any more than this batch already has.
            return result

        x = base.copy()
        pred = baseline
        changed = {}
        cost_now = 0.0

        for _depth in range(min(MAX_CHANGES, len(allowed))):
            positions, values = [], []
            for k in allowed:
                if k in changed:
                    continue
                for value in self._grid(k, float(base[k])):
                    positions.append(k)
                    values.append(value)
            if not positions:
                break

            pos = np.asarray(positions, dtype=int)
            val = np.asarray(values, dtype=float)
            X = np.tile(x, (pos.size, 1))
            X[np.arange(pos.size), pos] = val
            preds = self.predict(X)

            scale = np.asarray([self.spread[k] for k in pos], dtype=float)
            extra = np.abs(val - base[pos]) / scale + SPARSITY_COST
            total_cost = cost_now + extra

            reached = preds >= aim - EPS
            if np.any(reached):
                idx = np.flatnonzero(reached)
                order = np.lexsort((idx, -preds[idx], total_cost[idx]))
                best = int(idx[order[0]])
                x[pos[best]] = val[best]
                changed[int(pos[best])] = float(val[best])
                pred = float(preds[best])
                result["reached"] = True
                break

            gain = preds - pred
            useful = np.flatnonzero(gain > EPS)
            if useful.size == 0:
                break
            ratio = gain[useful] / (extra[useful] - SPARSITY_COST + MIN_COST)
            order = np.lexsort((useful, total_cost[useful], -ratio))
            best = int(useful[order[0]])
            x[pos[best]] = val[best]
            changed[int(pos[best])] = float(val[best])
            cost_now = float(total_cost[best])
            pred = float(preds[best])

        if not changed:
            return result

        floor = aim - EPS if result["reached"] else pred - EPS
        changed, pred = self._polish(base, x, changed, floor)
        result["changes"] = changed
        result["predicted"] = pred
        return result

    # -- making the plan milder ------------------------------------------

    def _polish(self, base, x, changed, floor):
        """Drop redundant changes, then shrink the rest towards the batch."""
        x = x.copy()

        # Drop: the greedy order can leave an early change carrying nothing.
        for k in sorted(
            changed, key=lambda k: -abs(x[k] - base[k]) / self.spread[k]
        ):
            if len(changed) <= 1:
                break
            trial = x.copy()
            trial[k] = base[k]
            if float(self.predict(trial)[0]) >= floor:
                x = trial
                del changed[k]

        # Shrink: keep only as much of each change as the aim needs.
        for k in sorted(changed):
            current = float(x[k])
            origin = float(base[k])
            if abs(current - origin) <= 1e-12:
                continue
            ts = np.linspace(0.0, 1.0, SHRINK_STEPS + 1)[1:]
            trials = np.tile(x, (ts.size, 1))
            trials[:, k] = origin + ts * (current - origin)
            preds = self.predict(trials)
            ok = np.flatnonzero(preds >= floor)
            if ok.size:
                x[k] = trials[int(ok[0]), k]

        changed = {
            k: float(x[k]) for k in changed if abs(float(x[k]) - float(base[k])) > 1e-12
        }
        return changed, float(self.predict(x)[0])

    # -- the answer, in numbers a human would write down -----------------

    def fix(self, row, only=None, target=None):
        """``{column name: new value}``: the smallest lift for this batch."""
        found = self.plan(row, only=only, target=target)
        changed = found["changes"]
        if not changed:
            return {}

        aligned = self._aligned(row)
        base = self._base_vector(aligned)
        baseline = found["score"]

        exact = base.copy()
        for k, value in changed.items():
            exact[k] = value

        # Prefer numbers the cellar can read off a dial, but not at the cost
        # of the gain they were chosen for.
        rounded = base.copy()
        for k, value in changed.items():
            low, high = self.bounds[k]
            rounded[k] = min(max(_round_sig(value), low), high)

        for vector in (rounded, exact):
            score = float(self.predict(vector)[0])
            if score > baseline + EPS:
                return {
                    str(self.header[self.features[k]]): float(vector[k])
                    for k in sorted(changed)
                    if abs(float(vector[k]) - float(base[k])) > 1e-12
                }
        return {}


_CACHE = {}
_CACHE_LIMIT = 4


def _adviser(train):
    """The adviser for this training table, built once and cached."""
    key = step2._fingerprint(train)
    found = _CACHE.get(key)
    if found is None:
        found = _Adviser(train)
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        _CACHE[key] = found
    return found


# --------------------------------------------------------------------------
# "what's the smallest change that would lift it?"
# --------------------------------------------------------------------------

def fix(train, row, only=None, target=None):
    """The smallest change to this batch's chemistry that raises ``Quality+``.

    Returns ``{lab reading name: new value}`` holding only the readings that
    should move, named exactly as the header spells them.  Readings absent
    from the dict stay as they are, so an empty dict means "nothing I can
    suggest would help" -- either the batch is already as good as the panel
    has ever scored, or no allowed reading moves the estimate.

    ``only``, if given, is the list of readings the cellar is able to
    adjust; names are matched loosely, so ``["Sulphates", "acidity"]`` picks
    up ``Sulphates`` and both acidity columns.  Goal columns (``Quality+``,
    ``Alcohol-``) are never changed, whether or not they are asked for.

    ``target`` overrides the aim, which by default is the next whole grade
    above the batch's present estimate, capped at the best score the cellar
    has ever been awarded.  The plan touches at most three readings and each
    one is shrunk back as far as the aim allows, so what comes back is the
    mildest version of advice that still clears the grade.
    """
    if not train or len(train) < 2:
        return {}
    try:
        return _adviser(train).fix(row, only=only, target=target)
    except Exception:
        # Advice we cannot stand behind is worse than none; say nothing
        # rather than send the cellar after a number we failed to check.
        return {}


# --------------------------------------------------------------------------
# transparency: the numbers behind one piece of advice
# --------------------------------------------------------------------------

def forecast(train, row, only=None, target=None):
    """``(score now, score after the fix, aim, reached?)`` behind :func:`fix`.

    Lets the winemaker see what the advice is predicted to buy before the
    cellar acts on it: the batch's present estimate, the estimate once the
    changes are made, the grade being aimed at, and whether that grade is
    actually reached.
    """
    if not train or len(train) < 2:
        return (0.0, 0.0, 0.0, False)
    try:
        found = _adviser(train).plan(row, only=only, target=target)
    except Exception:
        return (0.0, 0.0, 0.0, False)
    return (
        float(found["score"]),
        float(found["predicted"]),
        float(found["target"]),
        bool(found["reached"]),
    )


def advice(train, row, only=None, target=None):
    """The same fix as one plain sentence for the cellar staff."""
    if not train or len(train) < 2:
        return "I have no past batches to compare this one against, so I cannot advise a change yet."

    changes = fix(train, row, only=only, target=target)
    now, after, aim, reached = forecast(train, row, only=only, target=target)
    if not changes:
        return (
            "I cannot see a change to the readings I am allowed to touch that "
            "would lift this batch; its estimate stays about %.1f." % now
        )

    parts = ", ".join(
        "take %s to %s" % (name, ("%.4g" % value))
        for name, value in sorted(changes.items())
    )
    if reached:
        tail = "that should bring it up to about %.1f, clearing the %.3g grade." % (
            after,
            aim,
        )
    else:
        tail = (
            "that should bring it from about %.1f to about %.1f -- short of the "
            "%.3g grade, but the best these readings can do." % (now, after, aim)
        )
    return "Smallest change I can defend: %s; %s" % (parts, tail)
