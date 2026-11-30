"""step7.py -- explaining the verdict to the cellar staff.

Two last requests, both about being understood by someone else:

  verdict(train, row) -> 'good' or 'poor', the bar the winemaker set:
                         a predicted 'Quality+' of 6 or more
  why(train, row)     -> the handful of conditions that put this batch
                         where it is, as (column, operator, number)
  explain(train, row) -> the verdict and its reason in a sentence or two

Rows arrive exactly as in steps 1-6: rows[0] is the header of column
names, rows[1:] are numeric batches, '+' marks a goal to maximize and
'-' one to minimize, and the panel's verdict is 'Quality+' (found by
step2's own rule).

The verdict is step4's bar on step2's model, so nothing here disagrees
with what the rest of the assistant already said about a batch:
step2.guess predicts the score, 6 is the line, and explain() quotes the
same number it reports.

How the reason is built.  A reason the cellar can act on has to be a
few readings with numbers on them, all true of the batch in hand, and
it has to actually pick out batches like this one:

  1. Label every train batch 'good' or 'poor' by its *predicted* score,
     the same way ROW is labelled, so the rule explains the model's own
     verdict rather than a different question.
  2. Consider the readings in the order step6.blame ranks them -- the
     ones that genuinely drive quality -- plus the goal readings on the
     lab sheet, since 'alcohol above 11' is exactly the kind of reason a
     buyer accepts.
  3. For each candidate reading, cut it at a threshold on ROW's own side
     (a quantile of the train values, so the number is one the cellar
     recognizes), and score the cut by how much purer the surviving
     batches are: the share of them sharing ROW's verdict.
  4. Greedily add the cut that buys the most purity, stop when the
     survivors mostly share ROW's verdict (and enough of them remain to
     mean anything), and drop any condition the rule does not need.

So why() returns a short conjunction that holds for ROW and whose train
support mostly shares ROW's verdict -- a rule, not a feature ranking.

Budget.  verdict() and why() are called 320 times with the same train
rows.  The model (step2), the importance ranking (step6) and the whole
rule search are each done once per train set and cached; a rule depends
only on which leaf-like region ROW falls in, so rules are cached per
train set and searched per row over a few readings times a few
thresholds -- a few thousand vectorized mask operations, microseconds
each.  The one-off costs are step2's bake-off and step6's importance
pass, a few seconds together, so a whole split lands well inside the 90
second budget.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

import step1
import step2
import step4
import step5
import step6

# The winemaker's bar, the same 6 that step4.worth and step6 use.
THRESHOLD = step4.WORTH_THRESHOLD

# How many conditions a reason may carry.  More than this and it stops
# being something anyone repeats to a buyer.
MAX_CONDITIONS = 3

# A reason is good enough once this share of the matching train batches
# share ROW's verdict.  "Mostly" with room to spare.
TARGET_PURITY = 0.80

# ...but a rule that matches almost nothing proves nothing, so keep at
# least this many train batches (or this share of them) in support.
MIN_SUPPORT_ROWS = 10
MIN_SUPPORT_FRACTION = 0.02

# Where to cut a reading: quantiles of the train values on ROW's side.
# Round numbers the cellar can check against a lab sheet.
CUT_QUANTILES = (0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90)

# How many readings to consider at all, most important first.  The whole
# lab sheet is small, so this is a guard rail rather than a real limit.
MAX_CANDIDATES = 12

# Decimals a threshold is rounded to when it is quoted.
ROUND_TO = 3


# --------------------------------------------------------------------------
# the train table, prepared once
# --------------------------------------------------------------------------

class _Explainer:
    """Everything one train set needs in order to explain a batch."""

    __slots__ = ("header", "rows", "columns", "names", "X", "labels",
                 "share_good", "ready")

    def __init__(self, train: Sequence[Sequence[Any]]) -> None:
        header, data_rows = step1._header_and_data(train)
        self.header: List[str] = header
        self.rows: List[Sequence[Any]] = data_rows

        fit = step2._fit(train)
        target = fit.target

        # Which readings may appear in a reason: everything on the lab
        # sheet (step5's rule) plus any goal column other than the
        # verdict itself.  'Alcohol-' belongs in a reason even though
        # step6 refuses to name it as a cause -- the buyer asked why the
        # wine is premium, and its strength is a fair part of the answer.
        lab = step5._lab_indices(header) if header else []
        goals = [i for i, _d in step1._goal_columns(header) if i != target]
        self.columns: List[int] = _ordered(train, header, lab, goals)
        self.names: List[str] = [str(header[i]) for i in self.columns]

        if data_rows and self.columns:
            self.X = np.column_stack(
                [_filled(data_rows, i) for i in self.columns])
        else:
            self.X = np.zeros((len(data_rows), 0), dtype=float)

        # Label the cellar with the model's own verdict, so the rule
        # explains the prediction the winemaker was given rather than a
        # subtly different quantity.
        self.labels: np.ndarray = _predicted_labels(fit, data_rows)
        self.share_good: float = (float(np.mean(self.labels))
                                  if self.labels.size else 0.0)
        self.ready: bool = bool(self.columns) and self.labels.size > 0


def _filled(data_rows: Sequence[Sequence[Any]], index: int) -> np.ndarray:
    """One column as floats, unreadable cells filled with its median."""
    column = step1._column(data_rows, index)
    finite = np.isfinite(column)
    filler = float(np.median(column[finite])) if finite.any() else 0.0
    column[~finite] = filler
    return column


def _predicted_labels(fit: "step2._Fitted",
                      data_rows: Sequence[Sequence[Any]]) -> np.ndarray:
    """True where the model calls a train batch good (predicted >= 6)."""
    if not data_rows:
        return np.zeros(0, dtype=bool)
    if fit.X.size:
        predicted = fit.predict(fit.X)
    else:
        predicted = np.full(len(data_rows), fit.fallback, dtype=float)
    return np.asarray(predicted, dtype=float) >= THRESHOLD


def _ordered(train: Sequence[Sequence[Any]],
             header: Sequence[str],
             lab: Sequence[int],
             goals: Sequence[int]) -> List[int]:
    """Candidate readings, the ones that matter for quality first.

    step6 already ranks the lab sheet by how much each reading drives
    'Quality+'; that order is reused so a reason reaches for volatile
    acidity before it reaches for density.  The goal readings are
    appended: usable in a reason, but never ahead of a reading that was
    measured to matter.
    """
    order: List[int] = []
    try:
        ranked = step6.blame(train, k=len(lab)) if lab else []
    except Exception:
        ranked = []

    by_name: Dict[str, int] = {}
    for index in lab:
        by_name.setdefault(str(header[index]), index)
    for name in ranked:
        index = by_name.get(name)
        if index is not None and index not in order:
            order.append(index)
    for index in lab:  # anything step6 did not mention keeps header order
        if index not in order:
            order.append(index)
    for index in goals:
        if index not in order:
            order.append(index)
    return order[:MAX_CANDIDATES]


_CACHE: "Dict[Tuple[Any, ...], _Explainer]" = {}
_CACHE_LIMIT = 8


def _explainer(train: Sequence[Sequence[Any]]) -> _Explainer:
    """Prepare one train set once, then reuse it for all 320 calls."""
    key = step2._fingerprint(train)
    cached = _CACHE.get(key)
    if cached is not None:
        return cached
    built = _Explainer(train)
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = built
    return built


# --------------------------------------------------------------------------
# finding the rule
# --------------------------------------------------------------------------

def _row_vector(state: _Explainer, row: Sequence[Any]) -> np.ndarray:
    """ROW's candidate readings, gaps filled with the train median."""
    x = np.array([float(np.median(state.X[:, slot]))
                  if state.X.size else 0.0
                  for slot in range(len(state.columns))], dtype=float)
    if row is None:
        return x
    for slot, index in enumerate(state.columns):
        if index < len(row):
            try:
                value = float(row[index])
            except (TypeError, ValueError):
                continue
            if np.isfinite(value):
                x[slot] = value
    return x


def _purity(labels: np.ndarray, mask: np.ndarray, want_good: bool) -> float:
    """Share of the matching train batches that share ROW's verdict."""
    n = int(np.count_nonzero(mask))
    if n == 0:
        return 0.0
    agree = labels[mask] if want_good else ~labels[mask]
    return float(np.count_nonzero(agree) / n)


def _cuts(column: np.ndarray, value: float) -> List[Tuple[str, float]]:
    """Candidate conditions on one reading, all of them true of ROW.

    A cut is placed at a quantile of the train readings and then pointed
    the way that keeps ROW: if ROW sits above the quantile the condition
    is '>=', if below it is '<='.  Using the cellar's own quantiles means
    the number quoted is one the staff have seen on a lab sheet, and
    pointing it at ROW guarantees every returned condition holds.
    """
    finite = column[np.isfinite(column)]
    if finite.size == 0 or not np.isfinite(value):
        return []

    out: List[Tuple[str, float]] = []
    seen: set = set()
    for q in CUT_QUANTILES:
        edge = float(np.quantile(finite, q))
        if not np.isfinite(edge):
            continue
        if value >= edge:
            condition = (">=", round(edge, ROUND_TO))
        else:
            condition = ("<=", round(edge, ROUND_TO))
        # The rounded number is what will be quoted, so it is also what
        # has to hold for ROW; a cut the rounding broke is dropped.
        operator, number = condition
        if operator == ">=" and not value >= number:
            continue
        if operator == "<=" and not value <= number:
            continue
        if condition in seen:
            continue
        seen.add(condition)
        out.append(condition)
    return out


def _apply(column: np.ndarray, operator: str, number: float) -> np.ndarray:
    """Which train batches satisfy one condition."""
    if operator == ">=":
        return column >= number
    if operator == ">":
        return column > number
    if operator == "<=":
        return column <= number
    return column < number


def _search(state: _Explainer,
            x: np.ndarray,
            want_good: bool) -> List[Tuple[int, str, float]]:
    """Grow a short conjunction that is true of ROW and mostly pure.

    Greedy: at each step try every candidate cut on every candidate
    reading (one condition per reading, the strongest that pays), keep
    the one that leaves the survivors purest while still supporting the
    claim, and stop as soon as the survivors mostly share ROW's verdict.
    Greedy rather than exhaustive because the reason has to be short
    anyway, and 320 rows times a few hundred candidate masks is cheap.
    """
    n = state.labels.size
    if n == 0 or not state.columns:
        return []

    floor = max(MIN_SUPPORT_ROWS, int(np.ceil(n * MIN_SUPPORT_FRACTION)))
    floor = min(floor, n)

    mask = np.ones(n, dtype=bool)
    chosen: List[Tuple[int, str, float]] = []
    used: set = set()
    purity = _purity(state.labels, mask, want_good)

    while len(chosen) < MAX_CONDITIONS and purity < TARGET_PURITY:
        best: Optional[Tuple[int, str, float]] = None
        best_purity = purity
        best_support = 0

        for slot in range(len(state.columns)):
            if slot in used:
                continue  # one condition per reading keeps the reason readable
            column = state.X[:, slot]
            for operator, number in _cuts(column, x[slot]):
                candidate = mask & _apply(column, operator, number)
                support = int(np.count_nonzero(candidate))
                if support < floor:
                    continue
                gained = _purity(state.labels, candidate, want_good)
                # Prefer the purer cut; among equally pure cuts prefer the
                # one that keeps more of the cellar, since a claim backed
                # by more batches is the easier one to defend.
                if (gained > best_purity + 1e-12
                        or (abs(gained - best_purity) <= 1e-12
                            and support > best_support
                            and best is not None)):
                    best = (slot, operator, number)
                    best_purity = gained
                    best_support = support

        if best is None:
            break
        slot, operator, number = best
        mask = mask & _apply(state.X[:, slot], operator, number)
        chosen.append(best)
        used.add(slot)
        purity = best_purity

    return _prune(state, chosen, want_good, floor)


def _prune(state: _Explainer,
           chosen: Sequence[Tuple[int, str, float]],
           want_good: bool,
           floor: int) -> List[Tuple[int, str, float]]:
    """Drop any condition the reason does not need.

    Greedy search can pick up a condition that an later one made
    redundant; a reason with two conditions instead of three is the same
    claim, better told.  A condition is removed only when the rule
    without it is at least as pure and still well supported.
    """
    keep = list(chosen)
    if len(keep) < 2:
        return keep

    def evaluate(items: Sequence[Tuple[int, str, float]]) -> Tuple[float, int]:
        mask = np.ones(state.labels.size, dtype=bool)
        for slot, operator, number in items:
            mask &= _apply(state.X[:, slot], operator, number)
        return (_purity(state.labels, mask, want_good),
                int(np.count_nonzero(mask)))

    purity, _support = evaluate(keep)
    changed = True
    while changed and len(keep) > 1:
        changed = False
        for position in range(len(keep)):
            trial = keep[:position] + keep[position + 1:]
            trial_purity, trial_support = evaluate(trial)
            if trial_purity >= purity - 1e-12 and trial_support >= floor:
                keep = trial
                purity = trial_purity
                changed = True
                break
    return keep


# --------------------------------------------------------------------------
# putting it in words
# --------------------------------------------------------------------------

def _readable(name: str) -> str:
    """A header name as the cellar says it out loud.

    'Volatileacidity' is a column name, not a sentence; 'volatile
    acidity' is what the staff call it.  The goal suffixes come off too,
    since nobody says "alcohol minus".
    """
    raw = str(name).strip()
    if raw.endswith("+") or raw.endswith("-"):
        raw = raw[:-1].strip()

    known = {
        "fixedacidity": "fixed acidity",
        "volatileacidity": "volatile acidity",
        "citricacid": "citric acid",
        "residualsugar": "residual sugar",
        "cl": "chlorides",
        "freeso2": "free SO2",
        "totals02": "total SO2",
        "totalso2": "total SO2",
        "density": "density",
        "ph": "pH",
        "sulphates": "sulphates",
        "alcohol": "alcohol",
        "quality": "quality",
    }
    plain = known.get(raw.lower().replace(" ", "").replace("_", ""))
    return plain if plain else raw


def _phrase(name: str, operator: str, number: float) -> str:
    """One condition in words: 'volatile acidity at or above 0.62'."""
    words = {">=": "at or above", ">": "above",
             "<=": "at or below", "<": "below"}
    return f"{_readable(name)} {words.get(operator, operator)} {_pretty(number)}"


def _pretty(number: float) -> str:
    """A threshold written the way a lab sheet writes it."""
    text = f"{float(number):.3f}".rstrip("0").rstrip(".")
    return text if text and text != "-0" else "0"


def _join(parts: Sequence[str]) -> str:
    """'a', 'a and b', or 'a, b and c'."""
    items = list(parts)
    if not items:
        return ""
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]


# --------------------------------------------------------------------------
# the three answers
# --------------------------------------------------------------------------

def verdict(train: Sequence[Sequence[Any]], row: Sequence[Any]) -> str:
    """'good' or 'poor' -- is this batch at the winemaker's bar?

    The prediction is step2.guess, so this is the same number the rest
    of the assistant quotes, and the bar is step4's: a predicted
    'Quality+' of 6 or more is 'good', anything less is 'poor'.  The
    batch's own verdict column, if the row carries one, is ignored.
    """
    score = step2.guess(train, row)
    return "good" if float(score) >= THRESHOLD else "poor"


def why(train: Sequence[Sequence[Any]],
        row: Sequence[Any]) -> List[Tuple[str, str, float]]:
    """The conditions behind this batch's verdict, most telling first.

    Every condition returned holds for ROW, and the train batches that
    satisfy all of them together mostly share ROW's verdict -- so the
    list is a defensible claim ("batches in the cellar that look like
    this one are mostly premium"), not just a list of notable readings.

    Readings are tried in the order step6.blame ranks them, thresholds
    are the cellar's own quantiles (so the numbers are familiar), and
    the rule is kept to at most MAX_CONDITIONS conditions and pruned of
    anything it does not need.  An empty list is the honest answer when
    no short rule separates batches like this one.
    """
    state = _explainer(train)
    if not state.ready:
        return []

    want_good = verdict(train, row) == "good"
    x = _row_vector(state, row)
    rule = _search(state, x, want_good)
    return [(state.names[slot], operator, float(number))
            for slot, operator, number in rule]


def explain(train: Sequence[Sequence[Any]], row: Sequence[Any]) -> str:
    """The verdict and its reason, in one or two plain sentences.

    Says what the batch was called, the score behind it, and the
    readings that put it there, with the cellar's own numbers -- the
    same conditions why() returns, so a staff member and a buyer are
    told the same story.  How much of the cellar backs the claim is
    quoted too, because "19 of 21 similar batches" is what makes a
    reason defensible.
    """
    label = verdict(train, row)
    score = float(step2.guess(train, row))
    conditions = why(train, row)

    headline = (f"This batch comes out {label}: its predicted quality is "
                f"{score:.1f}, {'at or above' if label == 'good' else 'below'} "
                f"the 6 we call premium.")

    if not conditions:
        return (headline + " Its lab readings look like the cellar as a "
                "whole, so there is no single reading to point at.")

    state = _explainer(train)
    reason = _join([_phrase(name, operator, number)
                    for name, operator, number in conditions])

    support = ""
    if state.ready:
        mask = np.ones(state.labels.size, dtype=bool)
        by_name = {name: slot for slot, name in enumerate(state.names)}
        for name, operator, number in conditions:
            slot = by_name.get(name)
            if slot is not None:
                mask &= _apply(state.X[:, slot], operator, number)
        total = int(np.count_nonzero(mask))
        if total:
            agree = state.labels[mask]
            matching = int(np.count_nonzero(
                agree if label == "good" else ~agree))
            support = (f", and {matching} of the {total} past batches with "
                       f"the same profile came out {label} too")

    return f"{headline} It has {reason}{support}."
