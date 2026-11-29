"""Step 8 of the winemaker's assistant.

Two requests, both about what to *do* with a batch rather than how to
score it:

* "this batch is heading for a poor score -- what is the smallest change
  to its chemistry that would lift it?"
* "if we can only adjust sulphates and acidity, how should we change
  them to move this batch up a grade?"

Both are answered by one function:

* ``fix(train, row, only=None)`` -> a dict of lab-reading column names
  to the new values the cellar should aim for, i.e. the smallest change
  predicted to raise this batch's ``Quality+``. ``only`` restricts the
  advice to the readings the winemaker can actually adjust.

Nothing is fitted from scratch. The judgement of what a change buys is
the assistant's own regressor -- the one built in :mod:`step2` and reused
by steps 3, 5, 6 and 7 -- read exactly as :mod:`step7` reads it
(predictions held inside the range of scores the panel has ever
awarded). So a recipe that reaches 6 here is a recipe that flips
``step7.verdict`` to ``'good'`` and ``step4.worth`` to ``True``; advice
and verdict cannot disagree.

What "smallest" means
---------------------

The goal is the *next whole grade*: if the batch is heading for 5.2 the
recipe has to carry it to 6, which on this cellar's bar (6, from
:mod:`step4`) is also the premium line. Among all recipes that get
there, the one returned is the cheapest, cost being

    sum over changed readings of |change| / spread of that reading
    + a small fixed charge per reading touched,

so a change is measured in deviations of the reading itself -- a tenth
of a gram of sulphates and a tenth of a pH point are not comparable
otherwise -- and a one-dial recipe wins over a two-dial recipe unless
the second dial really earns its place. If the grade cannot be reached
at all with the readings allowed, the best honest improvement found is
returned instead, and ``{}`` if nothing helps.

How the recipe is found
-----------------------

* every reading is swept on its own across the values the cellar has
  actually seen (quantiles of the log, so no recipe asks for a chemistry
  no batch has ever had);
* the most promising readings are then swept in pairs, which is where a
  trade-off like "more sulphates, less volatile acidity" shows up;
* the winner is then *trimmed*: shrunk back towards the batch's real
  chemistry, reading by reading, for as long as it still reaches the
  grade, and finally rounded to the shortest number that still does --
  because a cellar hand can hit 0.6 g/l and cannot hit 0.5983741.

Column naming convention, the table helpers, the choice of the panel's
score column and the definition of the lab sheet all come from
:mod:`step1` / :mod:`step2`; the premium bar from :mod:`step4`, the
per-reading spread from :mod:`step6` and the name matching from
:mod:`step7`. As in every earlier step only the plain lab readings are
candidates: a goal column (``Quality+``, ``Alcohol-``) is what the
winemaker is steering towards, never a dial to be turned -- so a goal
column is never proposed, and never accepted through ``only`` either.
"""

from __future__ import annotations

import itertools
import math

import numpy as np

import step1
import step2
import step4
import step6
import step7

# The bar a batch has to clear to count as premium.
GOOD_AT = step4.WORTH_THRESHOLD

# Values tried per reading: a fine sweep on its own, a coarser one in
# pairs (pairs grow as n^2), and a middling one when the winemaker has
# already narrowed the dials down to a couple.
GRID_SINGLE = 21
GRID_PAIR = 9
GRID_PAIR_FEW = 13

# Readings carried forward from the single sweep into the pair sweep.
PAIR_FEATURES = 4

# Recipes stay inside the chemistry the cellar has actually seen.
LOW_Q = 0.01
HIGH_Q = 0.99

# Fixed charge for touching one more reading, in deviations.
SPARSITY_COST = 0.25

# Trimming: one uniform shrink, then a few rounds of per-reading shrinks.
UNIFORM_STEPS = 20
TRIM_ROUNDS = 2
TRIM_FRACTIONS = (0.0, 0.2, 0.4, 0.6, 0.8)

# Rounding: the shortest number of decimals that still reaches the grade.
MAX_DECIMALS = 6

TINY = 1e-12
MIN_GAIN = 1e-6


# ---------------------------------------------------------------- helpers

def _quantile_grid(column, steps):
    """Values to try for one reading: quantiles of the cellar's own log."""
    column = np.asarray(column, dtype=float)
    column = column[np.isfinite(column)]
    if column.size == 0:
        return np.zeros(0, dtype=float)
    levels = np.linspace(LOW_Q, HIGH_Q, max(2, int(steps)))
    try:
        values = np.quantile(column, levels)
    except Exception:
        values = np.array([float(np.min(column)), float(np.max(column))])
    values = np.asarray(values, dtype=float)
    return np.unique(values[np.isfinite(values)])


def _rank(pred, cost, target):
    """Sort key for recipes: reaches the grade first, then cheapest."""
    if pred >= target - 1e-9:
        return (0, cost, cost)
    return (1, -pred, cost)


# ------------------------------------------------------------- the fixer

class _Fixer:
    """The step 2 predictor plus everything needed to prescribe a change."""

    def __init__(self, rows):
        self.model = step2._model_for(rows)
        model = self.model

        self.names = [model.header[i] for i in model.features] if model.header else []
        self.width = len(self.names)

        X = model.X if getattr(model.X, "ndim", 0) == 2 else np.zeros((0, 0))
        if X.shape[1] != self.width:
            X = np.zeros((0, self.width), dtype=float)
        self.X = np.asarray(X, dtype=float)

        self.low = float(np.min(model.y)) if model.y.size else None
        self.high = float(np.max(model.y)) if model.y.size else None

        self.median = np.zeros(self.width, dtype=float)
        self.scale = np.ones(self.width, dtype=float)
        self.cmin = np.zeros(self.width, dtype=float)
        self.cmax = np.zeros(self.width, dtype=float)
        self.g_single = []
        self.g_pair = []
        self.g_pair_few = []

        for c in range(self.width):
            column = self.X[:, c] if self.X.size else np.zeros(0, dtype=float)
            column = column[np.isfinite(column)]
            if column.size:
                middle = float(np.median(column))
                self.median[c] = middle if math.isfinite(middle) else 0.0
                self.scale[c] = step6._column_scale(column)
                self.cmin[c] = float(np.min(column))
                self.cmax[c] = float(np.max(column))
                self.g_single.append(_quantile_grid(column, GRID_SINGLE))
                self.g_pair.append(_quantile_grid(column, GRID_PAIR))
                self.g_pair_few.append(_quantile_grid(column, GRID_PAIR_FEW))
            else:
                self.scale[c] = 1.0
                self.g_single.append(np.zeros(0, dtype=float))
                self.g_pair.append(np.zeros(0, dtype=float))
                self.g_pair_few.append(np.zeros(0, dtype=float))

        # Every spelling of a reading the winemaker might use in ``only``.
        self.keys = []
        for name in self.names:
            spellings = {step7._key(name), step7._key(step7._pretty_name(name))}
            self.keys.append({k for k in spellings if k})

    # ------------------------------------------------------- the dials

    def allowed(self, only):
        """Indices of the readings this request is allowed to change.

        ``None`` means every plain lab reading. Names are matched the way
        a person writes them -- "sulphates", "volatile acidity",
        "chlorides" -- and a loose word like "acidity" is taken to mean
        every acidity reading on the sheet. Goal columns are not
        candidates, so naming one simply matches nothing.
        """
        live = [c for c in range(self.width) if self.g_single[c].size]
        if only is None:
            return live
        if isinstance(only, (str, bytes)):
            only = [only]
        try:
            wanted = list(only)
        except TypeError:
            return []

        picked = []
        for item in wanted:
            key = step7._key(item)
            if not key:
                continue
            hits = [c for c in live if key in self.keys[c]]
            if not hits and len(key) >= 3:
                hits = [
                    c
                    for c in live
                    if any(key in k or k in key for k in self.keys[c])
                ]
            for c in hits:
                if c not in picked:
                    picked.append(c)
        return picked

    # ---------------------------------------------------------- scoring

    def predict(self, X):
        """Predicted panel scores, read exactly as step 7 reads them."""
        X = np.asarray(X, dtype=float)
        if X.shape[0] == 0:
            return np.zeros(0, dtype=float)
        out = np.asarray(self.model.predict_matrix(X), dtype=float).ravel()
        out = np.where(np.isfinite(out), out, self.model.fallback)
        if self.low is not None and self.high is not None:
            out = np.clip(out, self.low, self.high)
        return out

    def _batch(self, base, assignments):
        """Score a list of candidate recipes in one go."""
        if not assignments:
            return np.zeros(0, dtype=float)
        X = np.repeat(base, len(assignments), axis=0)
        for r, assign in enumerate(assignments):
            for c, value in assign.items():
                X[r, c] = value
        return self.predict(X)

    def _cost(self, assign, orig):
        """How big a change this recipe asks of the cellar."""
        total = 0.0
        touched = 0
        for c, value in assign.items():
            spread = self.scale[c] if self.scale[c] > TINY else 1.0
            step = abs(value - orig[c]) / spread
            if step <= TINY:
                continue
            total += step
            touched += 1
        return total + SPARSITY_COST * touched

    def _clean(self, assign, orig):
        """Drop dials that are not actually being turned."""
        return {
            c: float(v) for c, v in assign.items() if abs(v - orig[c]) > TINY
        }

    # ----------------------------------------------------------- search

    def solve(self, row, only=None):
        model = self.model
        if self.width == 0 or row is None or model.y.size == 0:
            return {}
        if self.X.shape[0] == 0:
            return {}

        allowed = self.allowed(only)
        if not allowed:
            return {}

        base = step2._vector(row, model.features)
        base_pred = float(self.predict(base)[0])
        orig = np.where(np.isfinite(base[0]), base[0], self.median)

        # The goal is the next whole grade the panel could award.
        target = math.floor(base_pred + 0.5) + 1.0
        if self.high is not None:
            target = min(target, self.high)
        if target <= base_pred + MIN_GAIN:
            target = base_pred + MIN_GAIN

        few = len(allowed) <= 2
        best_assign, best_pred, best_cost = None, base_pred, math.inf
        best_key = (2, math.inf, math.inf)

        def consider(assign):
            nonlocal best_assign, best_pred, best_cost, best_key
            assign, pred = assign
            trimmed = self._clean(assign, orig)
            if not trimmed or pred <= base_pred + MIN_GAIN:
                return
            cost = self._cost(trimmed, orig)
            key = _rank(pred, cost, target)
            if key < best_key:
                best_assign, best_pred, best_cost, best_key = (
                    trimmed,
                    float(pred),
                    cost,
                    key,
                )

        # -- one reading at a time -------------------------------------
        singles = []
        for c in allowed:
            grid = self.g_pair_few[c] if few else self.g_single[c]
            for value in grid:
                if abs(value - orig[c]) <= TINY:
                    continue
                singles.append({c: float(value)})
        if singles:
            preds = self._batch(base, singles)
            reach = {}
            for assign, pred in zip(singles, preds):
                consider((assign, pred))
                c = next(iter(assign))
                if pred > reach.get(c, -math.inf):
                    reach[c] = float(pred)
        else:
            reach = {}

        # -- two readings together -------------------------------------
        if len(allowed) >= 2:
            if few:
                movers = list(allowed)
            else:
                movers = sorted(
                    allowed, key=lambda c: (-reach.get(c, -math.inf), c)
                )[:PAIR_FEATURES]
            grids = self.g_pair_few if len(movers) <= 2 else self.g_pair
            pairs = []
            for a, b in itertools.combinations(movers, 2):
                for va in grids[a]:
                    for vb in grids[b]:
                        if abs(va - orig[a]) <= TINY and abs(vb - orig[b]) <= TINY:
                            continue
                        pairs.append({a: float(va), b: float(vb)})
            if pairs:
                preds = self._batch(base, pairs)
                for assign, pred in zip(pairs, preds):
                    consider((assign, pred))

        if best_assign is None:
            return {}

        assign, pred = self._trim(base, orig, best_assign, best_pred, target)
        assign = self._round(base, orig, assign, pred, target)

        return {self.names[c]: float(v) for c, v in sorted(assign.items())}

    # ------------------------------------------------------- the trim

    def _trim(self, base, orig, assign, pred, target):
        """Shrink the recipe back towards the batch's real chemistry.

        Anything the grade does not need is given back: first the whole
        recipe is scaled down as far as it will go, then each reading in
        turn, so what is left is a change the cellar has to make rather
        than one the search happened to land on.
        """
        floor_pred = target if pred >= target - 1e-9 else pred - 1e-9
        assign = dict(assign)

        # Uniform shrink: the mildest version of the same recipe.
        fractions = np.linspace(1.0 / UNIFORM_STEPS, 1.0, UNIFORM_STEPS)
        trials = []
        for f in fractions:
            trials.append(
                {c: orig[c] + f * (v - orig[c]) for c, v in assign.items()}
            )
        if trials:
            preds = self._batch(base, trials)
            for trial, trial_pred in zip(trials, preds):
                if trial_pred >= floor_pred:
                    cleaned = self._clean(trial, orig)
                    if cleaned:
                        assign, pred = cleaned, float(trial_pred)
                    break

        # Per-reading shrink, including giving a reading back entirely.
        for _ in range(TRIM_ROUNDS):
            if len(assign) == 0:
                break
            cost = self._cost(assign, orig)
            trials, labels = [], []
            for c in list(assign):
                for f in TRIM_FRACTIONS:
                    trial = dict(assign)
                    trial[c] = orig[c] + f * (assign[c] - orig[c])
                    cleaned = self._clean(trial, orig)
                    if not cleaned:
                        continue
                    trials.append(cleaned)
                    labels.append(self._cost(cleaned, orig))
            if not trials:
                break
            preds = self._batch(base, trials)
            choice, choice_cost, choice_pred = None, cost, pred
            for trial, trial_cost, trial_pred in zip(trials, labels, preds):
                if trial_pred >= floor_pred and trial_cost < choice_cost - 1e-12:
                    choice, choice_cost, choice_pred = trial, trial_cost, float(
                        trial_pred
                    )
            if choice is None:
                break
            assign, pred = choice, choice_pred

        return assign, pred

    def _round(self, base, orig, assign, pred, target):
        """Write the recipe in the shortest numbers that still work."""
        if not assign:
            return assign
        floor_pred = target if pred >= target - 1e-9 else pred - 1e-9

        trials = []
        digits_used = []
        for digits in range(0, MAX_DECIMALS + 1):
            trial = {}
            for c, value in assign.items():
                rounded = round(float(value), digits)
                if not math.isfinite(rounded):
                    rounded = float(value)
                rounded = min(max(rounded, self.cmin[c]), self.cmax[c])
                trial[c] = rounded
            cleaned = self._clean(trial, orig)
            if not cleaned or len(cleaned) != len(assign):
                continue
            trials.append(cleaned)
            digits_used.append(digits)
        if not trials:
            return {c: round(float(v), MAX_DECIMALS) for c, v in assign.items()}

        preds = self._batch(base, trials)
        for trial, trial_pred in zip(trials, preds):
            if trial_pred >= floor_pred:
                return trial
        return {c: round(float(v), MAX_DECIMALS) for c, v in assign.items()}


# ---------------------------------------------------------------- cache

# ``fix`` arrives about 50 times with the same train rows, so the fitted
# fixer is kept between calls (identity first, then step 2's content
# fingerprint).
_cached_rows = None
_cached_print = None
_cached_fixer = None


def _fixer_for(rows):
    global _cached_rows, _cached_print, _cached_fixer

    if _cached_fixer is not None and rows is _cached_rows:
        return _cached_fixer

    stamp = step2._fingerprint(rows)
    if _cached_fixer is not None and stamp == _cached_print:
        _cached_rows = rows
        return _cached_fixer

    _cached_fixer = _Fixer(rows)
    _cached_rows = rows
    _cached_print = stamp
    return _cached_fixer


# ------------------------------------------------------------------- API

def fix(train, row, only=None):
    """The smallest change to this batch's chemistry that lifts its score.

    Returns ``{column name: new value}`` for the lab readings the cellar
    should change, and ``{}`` when the batch is already as high as the
    assistant can take it (or when nothing allowed helps). Readings not
    in the dict are to be left alone.

    The recipe aims at the next whole grade -- for a batch heading for a
    poor score that is the 6 the winemaker calls premium -- and among the
    recipes that get there it is the mildest one: the fewest readings
    touched, and each touched as little as possible, measured in
    deviations of that reading in the cellar log. Every value asked for
    is one the cellar has actually seen before, written to as few
    decimals as still do the job.

    ``only`` limits the advice to the dials that can be turned, e.g.
    ``fix(train, row, only=["Sulphates", "acidity"])``. Goal columns are
    never proposed, and if the grade cannot be reached with the readings
    allowed, the best honest improvement found is returned instead.
    """
    if not train:
        return {}
    try:
        return _fixer_for(train).solve(row, only)
    except Exception:
        return {}
