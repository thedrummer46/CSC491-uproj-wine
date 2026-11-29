"""Step 7: say good or poor, and give a reason the cellar can act on.

Two more requests from the winemaker:

    verdict(train, row) -> 'good' or 'poor'
        Whether this batch is expected to clear the 6-point line the
        cellar works to.

    why(train, row) -> [(column name, operator, number), ...]
        The reason, as conditions on the lab sheet. Every condition is
        true of *this* batch, and the past batches that meet all of them
        mostly ended up with the same verdict -- so the list can be read
        out as "batches like this one go that way".

    explain(train, row) -> str
        The same thing in one or two sentences, for staff who want the
        answer rather than the arithmetic, and for a buyer asking why a
        batch was called premium.

Column conventions are the ones fixed in step 1 and reused from it (``+``
maximise, ``-`` minimise, everything else a lab reading), and the score
behind the verdict is the step 2 model's, so a verdict quoted here and a
number quoted by ``step2.guess`` never disagree.

How the reason is found
-----------------------
The verdict comes from a forest, which cannot be read out loud. So the
reason is a *rule* fitted around the single batch in front of us -- the
same idea as an "anchor" explanation: find the shortest box in lab-sheet
space that contains this batch and whose past occupants nearly all share
its verdict.

The search is greedy. Each column contributes a handful of tidy
candidate cut-points (its deciles, rounded to the precision the column
deserves), and from them only the ones this batch actually satisfies.
Conditions are added one at a time, each time taking the one that lifts
the purity of the covered batches the most, and the search stops as soon
as the covered batches are ``TARGET_PURITY`` of one mind -- or after
``MAX_CONDITIONS``, because a reason with six clauses is not a reason a
cellar hand can use. A rule is never allowed to shrink below
``MIN_SUPPORT`` past batches: a condition satisfied by three old batches
explains nothing, it just memorises them.

Purity is measured against *both* readings of "verdict": the score the
panel actually gave the past batch, and the score the model gives it. A
covered batch only counts towards purity when the two agree with this
batch's verdict, so the quoted reason holds up whether the listener
checks it against the cellar records or against the model.

Why conditions and not a weight per column
------------------------------------------
"Volatile acidity is 0.63 or more and alcohol is 9.8 or less" is
something a cellar hand can check against a lab sheet and a buyer can be
told. A table of coefficients is neither. The cost is that the reason is
local -- it is why *this* batch landed where it did, not a theory of the
whole cellar; that is what step 6 is for.

Cost
----
One training pass (shared with steps 2, 3 and 6 through their cache),
then per batch one forest lookup and a few hundred boolean masks over
the train rows -- well under a millisecond each. ``verdict`` and ``why``
are called 320 times apiece and reuse the same fit and the same cached
scores, so a whole split finishes in a couple of seconds.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import step1
import step2
import step3

GOOD = "good"
POOR = "poor"

GE = ">="
LE = "<="

# The line the winemaker drew: 6 or better is worth selling as premium.
THRESHOLD = 6.0
EPS = 1e-9

# Reason-building budget.
MAX_CONDITIONS = 4          # a defensible reason is a short one
TARGET_PURITY = 0.90        # stop refining once the past batches agree this well
MIN_PURITY = 0.70           # below this we say the sheet does not single it out
MIN_SUPPORT_ROWS = 8        # never justify a verdict on fewer past batches
MIN_SUPPORT_FRACTION = 0.02

# Cut-points offered per column, as quantiles of the train values.
QUANTILES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)

# A condition met by nearly every past batch says nothing, so it is not
# offered as a candidate at all.
MAX_CANDIDATE_COVERAGE = 0.98

# Plain-English names for the winemaker's column headings. Anything not
# listed is spaced out automatically.
PRETTY = {
    "fixedacidity": "fixed acidity",
    "volatileacidity": "volatile acidity",
    "citricacid": "citric acid",
    "residualsugar": "residual sugar",
    "cl": "chloride level",
    "freeso2": "free SO2",
    "totalso2": "total SO2",
    "totals02": "total SO2",
    "freeso 2": "free SO2",
    "density": "density",
    "ph": "pH",
    "sulphates": "sulphates",
    "alcohol": "alcohol",
    "quality": "quality",
}


# --------------------------------------------------------------------------
# presentation helpers
# --------------------------------------------------------------------------
def _pretty(name: str) -> str:
    """A column heading as a cellar hand would say it out loud."""
    clean = step2._strip_goal(name)
    key = clean.replace(" ", "").replace("_", "").lower()
    if key in PRETTY:
        return PRETTY[key]

    # Fall back to splitting runs of capitals off the front of words:
    # 'TotalSugar' -> 'total sugar', 'PH' -> 'PH'.
    out: List[str] = []
    for i, ch in enumerate(clean):
        if i and ch.isupper() and clean[i - 1].islower():
            out.append(" ")
        out.append(ch)
    spaced = "".join(out).replace("_", " ").strip()
    return spaced if spaced.isupper() else spaced.lower()


def _decimals(scale: float) -> int:
    """How many decimals a column deserves, given its typical spread.

    Quoting pH to four places or total SO2 to two is noise dressed as
    precision; this keeps every number in a reason readable.
    """
    if not (math.isfinite(scale) and scale > 0):
        return 2
    return int(min(max(1 - math.floor(math.log10(scale)), 0), 4))


def _phrase(pretty: str, op: str, number: float, decimals: int) -> str:
    text = f"{number:.{decimals}f}"
    if op in (GE, ">"):
        return f"{pretty} is {text} or more"
    return f"{pretty} is {text} or less"


# --------------------------------------------------------------------------
# everything learned from one train set
# --------------------------------------------------------------------------
class _Reasoner:
    """The step 2 model plus the machinery for explaining one batch."""

    def __init__(self, rows: Sequence[Sequence[Any]]) -> None:
        model = step2._model(rows)
        self.model = model
        self.header = list(model.header)
        self.width = model.width

        # Columns usable in a reason: everything on the lab sheet except
        # the panel's own verdict. ``Alcohol-`` is a goal, but it is also
        # a number measured before the panel sits, and it is one of the
        # things staff would point at first -- so it is allowed here.
        self.cols: List[int] = list(model.full)
        self.names = [self.header[i] for i in self.cols]
        self.labels = [_pretty(self.header[i]) for i in self.cols]

        self.data = list(model.data)
        self.n = len(self.data)
        self._scores: Dict[Tuple[str, ...], float] = {}

        if self.n == 0 or not self.cols:
            self.X = np.zeros((self.n, len(self.cols)), dtype=float)
            self.good = np.zeros(self.n, dtype=bool)
            self.poor = np.zeros(self.n, dtype=bool)
            self.grid: List[np.ndarray] = [np.zeros(0) for _ in self.cols]
            self.places: List[int] = [2 for _ in self.cols]
            self.masks: Dict[Tuple[int, str], np.ndarray] = {}
            self.min_support = 1
            return

        # Blanks are filled with the column median, exactly as the model
        # fills them, so a reason describes the sheet the model saw.
        self.X = model._matrix(self.data, self.cols)

        self._label_rows()
        self._build_grid()

        self.min_support = max(
            MIN_SUPPORT_ROWS, int(round(self.n * MIN_SUPPORT_FRACTION))
        )
        self.min_support = min(self.min_support, max(1, self.n))

    # -- which past batches count as good, and which as poor ---------------
    def _label_rows(self) -> None:
        """Mark each train batch good/poor under *both* readings at once.

        ``good`` is true only where the panel's own score and the model's
        score for that batch both clear the line (and ``poor`` only where
        both fall short). A batch the two readings disagree about counts
        towards neither, which means a rule can never reach high purity by
        leaning on cases where the model and the records part company.
        """
        y = np.asarray(self.model.ys, dtype=float)

        try:
            predicted = np.asarray(
                step3._predict_rows(self.model, self.model.rows), dtype=float
            )
        except Exception:
            predicted = np.asarray(
                [self.model.predict(row) for row in self.model.rows], dtype=float
            )

        pred_good = predicted >= THRESHOLD - EPS
        known = np.isfinite(y)
        true_good = np.where(known, y >= THRESHOLD - EPS, pred_good)

        self.good = pred_good & true_good
        self.poor = (~pred_good) & (~true_good)

    # -- the cut-points on offer ------------------------------------------
    def _build_grid(self) -> None:
        """Tidy candidate cut-points and their masks, computed once.

        Thresholds are rounded *before* the masks are built, so the number
        quoted in a reason is the number the rule was actually tested
        with -- no rounding can turn a true condition into a false one.
        """
        self.grid = []
        self.places = []
        self.masks = {}

        for j in range(len(self.cols)):
            column = self.X[:, j]
            good = column[np.isfinite(column)]
            if good.size == 0:
                self.grid.append(np.zeros(0))
                self.places.append(2)
                continue

            spread = float(np.subtract(*np.percentile(good, [75, 25])))
            if not (math.isfinite(spread) and spread > 0):
                spread = float(np.std(good))
            if not (math.isfinite(spread) and spread > 0):
                spread = max(abs(float(np.median(good))), 1.0)
            decimals = _decimals(spread)

            cuts = np.unique(
                np.round(np.quantile(good, QUANTILES), decimals)
            ).astype(float)
            self.grid.append(cuts)
            self.places.append(decimals)

            if cuts.size:
                self.masks[(j, GE)] = column[None, :] >= cuts[:, None]
                self.masks[(j, LE)] = column[None, :] <= cuts[:, None]

    # -- scoring one batch -------------------------------------------------
    def score(self, row: Sequence[Any]) -> float:
        """Predicted panel score for one batch, remembered between calls."""
        key = tuple(str(v) for v in row)
        cached = self._scores.get(key)
        if cached is None:
            try:
                cached = float(step3._predict_rows(self.model, [row])[0])
            except Exception:
                cached = float(self.model.predict(row))
            self._scores[key] = cached
        return cached

    def verdict(self, row: Sequence[Any]) -> str:
        return GOOD if self.score(row) >= THRESHOLD - EPS else POOR

    # -- the reason --------------------------------------------------------
    def _values(self, row: Sequence[Any]) -> List[float]:
        vals = [step1._as_float(v) for v in list(row)[: self.width]]
        if len(vals) < self.width:
            vals.extend([float("nan")] * (self.width - len(vals)))
        return vals

    def _candidates(self, row: Sequence[Any]) -> List[Tuple[int, str, int, float]]:
        """Conditions that are true of this batch, as (column, op, cut, value).

        Only cut-points the batch itself satisfies are offered, so every
        rule the search can possibly build holds for the batch by
        construction. Conditions almost every past batch also satisfies
        are left out -- they would pad the reason without narrowing it.
        """
        out: List[Tuple[int, str, int, float]] = []
        if self.n == 0 or not self.cols:
            return out

        vals = self._values(row)
        ceiling = MAX_CANDIDATE_COVERAGE * self.n

        for j, index in enumerate(self.cols):
            v = vals[index] if index < len(vals) else float("nan")
            if not math.isfinite(v):
                continue  # a blank cell cannot be part of a reason
            cuts = self.grid[j]
            for k in range(cuts.size):
                cut = float(cuts[k])
                for op in (GE, LE):
                    if op == GE and v < cut - EPS:
                        continue
                    if op == LE and v > cut + EPS:
                        continue
                    mask = self.masks[(j, op)][k]
                    if int(mask.sum()) >= ceiling:
                        continue
                    out.append((j, op, k, cut))
        return out

    def rule(self, row: Sequence[Any]):
        """Greedily box this batch in. Returns (conditions, support, purity).

        ``conditions`` is a list of ``(column index, operator, number)``
        in the order they were chosen, i.e. strongest reason first.
        """
        label = self.verdict(row)
        if self.n == 0 or not self.cols:
            return [], 0, float("nan")

        match = self.good if label == GOOD else self.poor
        candidates = self._candidates(row)

        covered = np.ones(self.n, dtype=bool)
        support = self.n
        purity = float(np.count_nonzero(match)) / self.n if self.n else 0.0

        chosen: List[Tuple[int, str, float]] = []
        used: set = set()

        while len(chosen) < MAX_CONDITIONS and purity < TARGET_PURITY:
            best = None
            for j, op, k, cut in candidates:
                if (j, op) in used:
                    continue
                mask = covered & self.masks[(j, op)][k]
                size = int(mask.sum())
                if size < self.min_support:
                    continue
                hits = int(np.count_nonzero(mask & match))
                score = hits / size
                if score <= purity + EPS:
                    continue
                # Cleanest first; among equally clean cuts prefer the one
                # covering more past batches, then the earlier column, so
                # the reason is stable from run to run.
                key = (score, size, -j, 0 if op == GE else 1)
                if best is None or key > best[0]:
                    best = (key, j, op, cut, mask, size, score)

            if best is None:
                break

            _, j, op, cut, mask, size, score = best
            chosen.append((j, op, cut))
            used.add((j, op))
            covered, support, purity = mask, size, score

        # Drop any condition the others made redundant, so the reason is
        # as short as it can be without getting weaker.
        chosen, support, purity = self._prune(chosen, match, purity)
        return chosen, support, purity

    def _prune(self, chosen, match: np.ndarray, purity: float):
        """Remove conditions that do not hold the rule's purity up."""
        if len(chosen) < 2:
            if not chosen:
                return chosen, self.n, purity
            return chosen, *self._evaluate(chosen, match)[:2]

        kept = list(chosen)
        for condition in list(chosen):
            if len(kept) < 2:
                break
            trial = [c for c in kept if c is not condition]
            size, score = self._evaluate(trial, match)
            if size >= self.min_support and score >= purity - EPS:
                kept = trial
        size, score = self._evaluate(kept, match)
        return kept, size, score

    def _evaluate(self, conditions, match: np.ndarray):
        """Support and purity of a set of conditions."""
        covered = np.ones(self.n, dtype=bool)
        for j, op, cut in conditions:
            column = self.X[:, j]
            covered = covered & (column >= cut if op == GE else column <= cut)
        size = int(covered.sum())
        if size == 0:
            return 0, 0.0
        return size, float(np.count_nonzero(covered & match)) / size

    # -- putting it into words --------------------------------------------
    def sentences(self, row: Sequence[Any]) -> str:
        score = self.score(row)
        label = self.verdict(row)
        conditions, support, purity = self.rule(row)

        if label == GOOD:
            head = (
                f"This batch looks good: its expected panel score is about "
                f"{score:.1f}, at or above the 6-point line"
            )
        else:
            head = (
                f"This batch looks poor: its expected panel score is about "
                f"{score:.1f}, below the 6-point line"
            )

        if not conditions or not math.isfinite(purity) or purity < MIN_PURITY:
            return (
                head
                + ", and no single reading on the sheet singles it out -- the "
                "call rests on the whole lab sheet together."
            )

        phrases = [
            _phrase(self.labels[j], op, cut, self.places[j])
            for j, op, cut in conditions
        ]
        if len(phrases) == 1:
            reason = phrases[0]
        else:
            reason = ", ".join(phrases[:-1]) + " and " + phrases[-1]

        outcome = "scored 6 or better" if label == GOOD else "scored below 6"
        return (
            f"{head}. The reason: {reason}; of the {support} past batches that "
            f"match that description, {round(100.0 * purity)}% {outcome}."
        )


# --------------------------------------------------------------------------
# caching: verdict() and why() are called hundreds of times per train set
# --------------------------------------------------------------------------
_CACHE: Dict[Any, _Reasoner] = {}


def _reasoner(rows: Sequence[Sequence[Any]]) -> _Reasoner:
    key = step2._cache_key(rows)
    reasoner = _CACHE.get(key)
    if reasoner is None:
        if len(_CACHE) > 4:  # one train set per split; don't hoard
            _CACHE.clear()
        reasoner = _Reasoner(rows)
        _CACHE[key] = reasoner
    return reasoner


# --------------------------------------------------------------------------
# public API
# --------------------------------------------------------------------------
def verdict(train: Sequence[Sequence[Any]], row: Sequence[Any]) -> str:
    """``'good'`` if this batch should clear 6 points, else ``'poor'``.

    ``train`` is a full table (header first, then numbers); ``row`` is a
    single batch in the same column order. The batch's own quality value,
    if present, is ignored -- the verdict comes from the lab sheet, using
    the same model and the same number as ``step2.guess``.
    """
    if not train or len(train) < 2 or row is None:
        return POOR
    return _reasoner(train).verdict(row)


def why(
    train: Sequence[Sequence[Any]],
    row: Sequence[Any],
) -> List[Tuple[str, str, float]]:
    """Conditions on the lab sheet that account for this batch's verdict.

    Returns ``[(column name, operator, number), ...]`` with the operator
    one of ``'<'``, ``'<='``, ``'>'``, ``'>='``. Every condition is true
    of ``row``, and the train batches meeting all of them mostly share
    ``row``'s verdict. Column names come back exactly as they appear in
    the header, and the strongest reason is listed first.

    The list is short by design -- at most four conditions -- because a
    reason a cellar hand cannot hold in mind is not a reason. An empty
    list means nothing on the sheet singles this batch out: the verdict
    rests on the readings acting together, and ``explain`` says so in
    words.
    """
    if not train or len(train) < 2 or row is None:
        return []

    reasoner = _reasoner(train)
    conditions, _, purity = reasoner.rule(row)
    if not conditions or not math.isfinite(purity) or purity < MIN_PURITY:
        return []
    return [(reasoner.names[j], op, float(cut)) for j, op, cut in conditions]


def explain(train: Sequence[Sequence[Any]], row: Sequence[Any]) -> str:
    """The verdict and its reason, in one or two plain sentences.

    Written to be read out as it stands: what the batch is expected to
    score, which readings put it there, and how the past batches
    matching that description actually turned out -- which is the part a
    buyer asking "why premium?" can be shown.
    """
    if not train or len(train) < 2:
        return "There is nothing on record yet, so this batch cannot be judged."
    if row is None:
        return "No batch was given, so there is nothing to judge."
    return _reasoner(train).sentences(row)
