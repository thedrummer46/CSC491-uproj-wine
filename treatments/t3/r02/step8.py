"""Step 8: the smallest change to the chemistry that lifts a batch.

The winemaker's last two requests:

    "This batch is heading for a poor score. What is the smallest change
     to its chemistry that would lift it?"

    "If we can only adjust sulphates and acidity, how should we change
     them to move this batch up a grade?"

Both are answered by one function::

    fix(train, row, only=None) -> {column name: new value}

The dictionary holds only the readings that should move, with the value
to move each of them to; an empty dictionary means nothing on the sheet
that the cellar can touch is predicted to help.

Column conventions are the ones fixed in step 1 and reused from it: a
name ending in ``+`` is a goal to maximise, ``-`` a goal to minimise,
and everything else is a lab reading. The score being lifted is the step
2 model's prediction of ``Quality+``, so a fix quoted here always agrees
with the number ``step2.guess`` gives and with the verdict ``step7``
would pronounce on the corrected sheet.

Only lab readings are ever suggested
------------------------------------
Goal columns are outcomes, not dials: ``Quality+`` is the panel's own
verdict, and ``Alcohol-`` is what the fermentation did, not something
the cellar sets before it. Both are held fixed at the batch's own
values -- the model still reads them, it is just never told to change
them. If a caller passes one of them in ``only`` it is dropped rather
than obeyed.

What "move it up a grade" means
-------------------------------
The panel scores in whole points, so a lift worth the trouble is a lift
of at least one point: the target is the next whole score above what
this batch is predicted to get now (a batch heading for 5.2 is aimed at
6, which is also the premium line the cellar works to). A change is
accepted only when the model, re-reading the corrected sheet, predicts
at or above that target. When no reachable change gets there, the best
honest answer is given instead -- the change with the largest predicted
lift -- rather than a confident fiction.

What "smallest" means
---------------------
Two things, in order:

    1. The fewest readings changed. Re-dialling one thing is a cellar
       instruction; re-dialling six is a different wine.
    2. The shortest move, measured in each column's own robust spread
       (its interquartile range), so a tenth of a gram of sulphates and
       a tenth of a point of pH are not treated as the same size of ask.

Candidate values are the column's own quantiles, rounded to the number
of decimals the column deserves, so every suggestion is a value the
cellar has actually achieved before and a number a cellar hand can read
off a target sheet. The search is a greedy beam: all one-reading changes
are tried first and, if any reaches the target, the cheapest of them is
returned -- which is genuinely the fewest-readings answer. Only if none
works does it go on to pairs, then triples, keeping the most promising
few sheets at each step. That is a greedy walk, not a proof of
optimality, but it is exhaustive at the depth that matters most.

Cost
----
``fix`` is called for about 50 batches with the same train rows, so the
fitted model is shared with steps 2, 3, 6 and 7 through their cache and
only the first call pays for training. Per batch the work is three
batched forest lookups over a couple of thousand candidate sheets --
well under a second each, a few seconds for the whole split, inside the
90-second limit with room to spare.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import step1
import step2
import step3

EPS = 1e-9

# Candidate values per reading: quantiles of what the cellar has achieved.
GRID_QUANTILES = tuple(round(0.02 + 0.04 * i, 2) for i in range(25))

# A cellar instruction nobody can follow is not a fix.
MAX_CHANGES = 3
# Partial sheets carried forward when one reading was not enough.
BEAM = 4

# Lifts smaller than this are inside the model's own noise, so they are
# not reported as improvements.
MIN_GAIN = 0.05


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _norm(name: Any) -> str:
    """A column name reduced to something safe to match on.

    Goal markers, spaces, underscores and case all go; a digit zero is
    read as the letter O so that the header's ``TotalS02`` still answers
    to "total SO2", which is what anyone asking for it will write.
    """
    clean = step2._strip_goal(str(name)).lower().replace("0", "o")
    return "".join(ch for ch in clean if ch.isalnum())


def _decimals(scale: float) -> int:
    """How many decimals a reading deserves, given its typical spread.

    Quoting pH to four places or total SO2 to two is noise dressed as
    precision; this keeps every suggested value readable.
    """
    if not (math.isfinite(scale) and scale > 0):
        return 2
    return int(min(max(1 - math.floor(math.log10(scale)), 0), 4))


# --------------------------------------------------------------------------
# everything learned from one train set
# --------------------------------------------------------------------------
class _Fixer:
    """The step 2 model plus the dials it is allowed to turn."""

    def __init__(self, rows: Sequence[Sequence[Any]]) -> None:
        model = step2._model(rows)
        self.model = model
        self.header = list(model.header)
        self.width = model.width

        # Adjustable columns: the plain lab readings only. ``model.labs``
        # is already the lab sheet with the panel's verdict removed, and
        # the other goal columns were never in it.
        self.cols: List[int] = list(model.labs)

        self.grid: Dict[int, np.ndarray] = {}
        self.scale: Dict[int, float] = {}
        self.places: Dict[int, int] = {}

        if not model.data:
            self.cols = []
            return

        for i in self.cols:
            column = np.asarray([row[i] for row in model.data], dtype=float)
            good = column[np.isfinite(column)]
            if good.size == 0:
                self.grid[i] = np.zeros(0)
                self.scale[i] = 1.0
                self.places[i] = 2
                continue

            # Robust spread, so one mis-keyed cell cannot make every move
            # on this column look cheap.
            spread = float(np.subtract(*np.percentile(good, [75, 25]))) / 1.349
            if not (math.isfinite(spread) and spread > 0):
                spread = float(np.std(good))
            if not (math.isfinite(spread) and spread > 0):
                spread = max(abs(float(np.median(good))), 1.0)

            decimals = _decimals(spread)
            self.scale[i] = spread
            self.places[i] = decimals
            self.grid[i] = np.unique(
                np.round(np.quantile(good, GRID_QUANTILES), decimals)
            ).astype(float)

    # -- which dials this caller allows -----------------------------------
    def _resolve(self, only: Any) -> List[int]:
        """Turn ``only`` into column indexes, dropping anything untouchable.

        ``None`` means the whole lab sheet. Names are matched loosely --
        exactly first, then by containment -- so "sulphates" finds
        ``Sulphates`` and "acidity" finds both ``Fixedacidity`` and
        ``Volatileacidity``, which is what a winemaker naming two dials
        means by it. Goal columns can never be selected.
        """
        if only is None:
            return list(self.cols)
        if isinstance(only, str):
            wanted: List[Any] = [only]
        else:
            try:
                wanted = list(only)
            except TypeError:
                return list(self.cols)

        picked: List[int] = []
        for name in wanted:
            key = _norm(name)
            if not key:
                continue
            hits = [i for i in self.cols if _norm(self.header[i]) == key]
            if not hits:
                hits = [
                    i
                    for i in self.cols
                    if key in _norm(self.header[i]) or _norm(self.header[i]) in key
                ]
            for i in hits:
                if i not in picked:
                    picked.append(i)
        return picked

    # -- the batch as the model reads it ----------------------------------
    def _working(self, row: Sequence[Any]) -> List[float]:
        """Numeric view of one batch, with blank readings filled in.

        A blank adjustable cell is filled with the column median -- the
        same value the model would have used -- so that a suggested move
        is measured from somewhere real rather than from nothing.
        """
        vals = [step1._as_float(v) for v in list(row)[: self.width]]
        if len(vals) < self.width:
            vals.extend([float("nan")] * (self.width - len(vals)))
        for i in self.cols:
            if not math.isfinite(vals[i]):
                vals[i] = float(self.model.medians.get(i, 0.0))
        return vals

    def _predict(self, sheets: Sequence[Sequence[float]]) -> np.ndarray:
        """Predicted panel scores for many candidate sheets at once."""
        return np.asarray(step3._predict_rows(self.model, sheets), dtype=float)

    def _cost(self, origin: Sequence[float], changes) -> float:
        """How big an ask a set of changes is, in spreads of each column."""
        total = 0.0
        for i, v in changes:
            spread = self.scale.get(i, 1.0) or 1.0
            total += abs(v - origin[i]) / spread
        return total

    # -- the search --------------------------------------------------------
    def suggest(self, row: Sequence[Any], only: Any = None) -> Dict[str, float]:
        """The smallest change predicted to lift this batch's score."""
        if self.model.full_model is None or not self.cols:
            return {}

        cols = [i for i in self._resolve(only) if self.grid.get(i, np.zeros(0)).size]
        if not cols:
            return {}

        origin = self._working(row)
        base = float(self._predict([origin])[0])
        target = float(step3._round_half_up(base)) + 1.0

        best_hit: Optional[Tuple[Tuple[float, ...], tuple]] = None
        best_lift: Optional[Tuple[Tuple[float, ...], tuple]] = None

        beam: List[Tuple[tuple, List[float]]] = [((), origin)]
        seen: set = set()

        for _ in range(MAX_CHANGES):
            sheets: List[List[float]] = []
            meta: List[tuple] = []

            for changes, state in beam:
                used = {j for j, _ in changes}
                for i in cols:
                    if i in used:
                        continue
                    here = origin[i]
                    tol = 0.5 * 10.0 ** (-self.places[i])
                    for value in self.grid[i]:
                        value = float(value)
                        if abs(value - here) <= tol:
                            continue  # not actually a change
                        extended = changes + ((i, value),)
                        key = tuple(sorted(extended))
                        if key in seen:
                            continue
                        seen.add(key)
                        sheet = list(state)
                        sheet[i] = value
                        sheets.append(sheet)
                        meta.append((extended, sheet))

            if not sheets:
                break

            scores = self._predict(sheets)

            for (changes, sheet), score in zip(meta, scores):
                score = float(score)
                count = len(changes)
                cost = self._cost(origin, changes)

                if score >= target - EPS:
                    # Cheapest move at this depth; depth is the number of
                    # readings touched, so the first depth that works is
                    # already the fewest-readings answer.
                    rank = (cost, float(count))
                    if best_hit is None or rank < best_hit[0]:
                        best_hit = (rank, changes)

                gain = score - base
                if gain >= MIN_GAIN:
                    # Fallback ordering: biggest lift first (rounded, so a
                    # hair's difference does not buy an extra condition),
                    # then the fewest readings, then the shortest move.
                    rank = (-round(gain, 2), float(count), cost)
                    if best_lift is None or rank < best_lift[0]:
                        best_lift = (rank, changes)

            if best_hit is not None:
                break

            order = np.argsort(-scores, kind="stable")
            beam = [meta[int(k)] for k in order[:BEAM]]

        chosen = best_hit[1] if best_hit is not None else (
            best_lift[1] if best_lift is not None else ()
        )
        return {
            self.header[i]: round(float(v), self.places[i]) for i, v in chosen
        }


# --------------------------------------------------------------------------
# caching: fix() is called once per poor batch with the same train rows
# --------------------------------------------------------------------------
_CACHE: Dict[Any, _Fixer] = {}


def _fixer(rows: Sequence[Sequence[Any]]) -> _Fixer:
    key = step2._cache_key(rows)
    fixer = _CACHE.get(key)
    if fixer is None:
        if len(_CACHE) > 4:  # one train set per split; don't hoard
            _CACHE.clear()
        fixer = _Fixer(rows)
        _CACHE[key] = fixer
    return fixer


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def fix(
    train: Sequence[Sequence[Any]],
    row: Sequence[Any],
    only: Optional[Sequence[Any]] = None,
) -> Dict[str, float]:
    """The smallest change to this batch's chemistry that lifts its score.

    ``train`` is a full table (header first, then numbers); ``row`` is a
    single batch in the same column order. Returns ``{column name: new
    value}`` naming only the readings that should move, with column names
    exactly as they appear in the header and values rounded to the
    precision that reading deserves. Readings not mentioned stay where
    they are.

    ``only`` restricts which dials may be turned -- a list of column
    names (or a single name), matched loosely, so ``only=['sulphates',
    'acidity']`` turns exactly the sulphate and the two acidity dials.
    Goal columns are never suggested whether or not they are asked for:
    ``Quality+`` is the panel's verdict and ``Alcohol-`` is the outcome
    of the fermentation, so neither is something the cellar sets.

    The change is aimed at the next whole panel score above what this
    batch is predicted to get now, and the fewest readings that get
    there are preferred, then the shortest move in each column's own
    spread. If no reachable change clears the next grade, the change
    with the largest predicted lift comes back instead. An empty
    dictionary means no allowed change is predicted to help at all.
    """
    if not train or len(train) < 2 or row is None:
        return {}
    return _fixer(train).suggest(row, only)
