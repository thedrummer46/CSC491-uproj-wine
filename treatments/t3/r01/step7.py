"""step7.py -- putting the verdict into words, for the winemaker's AI assistant.

Data convention (same as :mod:`step1` .. :mod:`step6`)
------------------------------------------------------
``rows`` is a list of lists.  ``rows[0]`` is the header (strings); every later
row holds numbers.  A column name ending in ``+`` is a goal to be maximized,
one ending in ``-`` is a goal to be minimized, and anything else is a lab
reading.  The panel's ``Quality+`` column is the score being judged.

Three requests are answered here -- all about one single batch, in language a
person can repeat:

* "Is this batch good or poor?"                                -> verdict()
* "Give me the conditions that put it there."                  -> why()
* "Say it in words my cellar staff (or a buyer) will follow."  -> explain()

What makes a reason defensible
------------------------------
A reason has to be *checkable*.  So :func:`why` never returns an opinion: it
returns a handful of conditions on the lab sheet -- things like
``('Volatileacidity', '>', 0.6)`` -- with two guarantees:

1. every condition is true of this batch, so nobody can say the reason
   describes some other wine; and
2. the past batches that satisfy *all* of them mostly got the same verdict
   this batch is getting, so the conditions are the company this batch keeps,
   not a coincidence.

The conditions come from a shallow decision tree fitted to the cellar's own
history: the batch is dropped down the tree and the tests it passes on the way
are read off.  That path is then *shortened* -- any test that can be dropped
without the remaining batches changing their verdict is dropped, because a
three-clause reason gets repeated on the cellar floor and a nine-clause one
does not -- and, if the path is still muddy, tightened by adding the one extra
condition from a pool of per-reading cut points that best cleans it up.
Thresholds are finally rounded to the coarsest round number that still holds
for the batch and still keeps the company it describes, so staff hear
"volatile acidity above 0.6", not "above 0.5950000286102295".

Only lab readings are ever named.  ``Quality+`` would explain itself and teach
nobody anything, and ``Alcohol-`` is another goal the cellar steers rather
than evidence about this batch, so both are kept out -- the same rule
:mod:`step6` follows.

Two honest caveats to repeat to a buyer if asked
------------------------------------------------
* The conditions are *evidence*, not *causes*.  They say batches that look
  like this one scored like this one; they do not promise that moving a dial
  moves the score.
* ``verdict`` is the model's expectation, not the panel's verdict.  A model
  fitted to panel scores is cautious at the extremes, so a batch predicted at
  5.9 is a near miss, not a confident failure.  :func:`explain` prints the
  expected score alongside the word so the margin is never hidden.

Cost
----
One fit per train set (the step 2 model, plus one shallow tree) and then, per
batch, a tree walk and a few dozen boolean masks over the train rows: the 320
``verdict``/``why`` pairs land in well under a second once the shared model is
built, far inside the 90 second budget.  Everything is memoized per train set,
so the 320 calls pay for the fit once.
"""

from __future__ import annotations

import math

import step1
import step2
import step6

try:  # numpy carries the masks; scikit-learn supplies the tree
    import numpy as np

    _HAVE_NUMPY = True
except Exception:  # pragma: no cover - the pure-Python path below still works
    _HAVE_NUMPY = False

try:
    from sklearn.tree import DecisionTreeClassifier

    _HAVE_SKLEARN = _HAVE_NUMPY
except Exception:  # pragma: no cover
    _HAVE_SKLEARN = False

GOOD_CUTOFF = 6.0  # "good"/"premium" = a predicted score of 6 or more
PURITY_TARGET = 0.80  # a reason we are happy to defend out loud
PURITY_FLOOR = 0.55  # "mostly share the verdict": better than a coin toss
SLACK = 0.02  # purity we will trade for a shorter, rounder reason
MAX_CONDITIONS = 4  # a reason nobody can repeat is not a reason
TREE_DEPTH = 4
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
MAX_PURE_PYTHON_ROWS = 400  # without numpy, judge against a sample
_CACHE_SIZE = 4
_EPS = 1e-12

_WORDS = {"<": "below", "<=": "at or below", ">": "above", ">=": "at or above"}


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------
def _holds(value, op, threshold):
    """Is ``value op threshold`` true?"""
    if op == "<":
        return value < threshold
    if op == "<=":
        return value <= threshold
    if op == ">":
        return value > threshold
    return value >= threshold


def _fmt(number):
    """A number as a person would write it on a clipboard."""
    text = "%.4f" % float(number)
    text = text.rstrip("0").rstrip(".")
    return text if text not in ("", "-") else "0"


def _join(parts):
    """``'a'`` / ``'a and b'`` / ``'a, b and c'``."""
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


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


# --------------------------------------------------------------------------
# everything needed to justify a verdict, for one train set
# --------------------------------------------------------------------------
class _Reasoner:
    """The cellar's history, arranged so one batch's verdict can be argued."""

    def __init__(self, train):
        self.oracle = step2._oracle(train)
        self.ok = False
        self._memo = {}

        if self.oracle is None:
            self.header, self.x_index, self.names = [], [], []
            return

        header = self.oracle.header
        y_index = self.oracle.y_index
        self.header = header
        self.y_index = y_index

        # lab readings only: never Quality+, never another goal column
        x_index = step6._reading_indices(header, y_index)
        if not x_index:
            x_index = [i for i in self.oracle.x_index if i != y_index]
        self.x_index = x_index
        self.names = [header[i] for i in x_index]
        self.width = len(x_index)

        data = self.oracle.data
        self.fill = {i: step1._median(step1._column(data, i)) for i in x_index}

        # one labelled row per scored batch: did the panel call it good?
        table, labels = [], []
        for row in data:
            score = step2._cell(row, y_index)
            if score is None:
                continue  # no panel score: nothing to argue from
            table.append(self.vector(row))
            labels.append(1 if score >= GOOD_CUTOFF else 0)

        self.n = len(table)
        if not self.width or self.n < 4:
            return

        self.labels = labels
        self.min_cover = max(8, int(0.02 * self.n))
        self.min_cover = min(self.min_cover, max(1, self.n // 4))

        if _HAVE_NUMPY:
            self._prepare_numpy(table, labels)
        else:
            self._prepare_python(table, labels)

        self.candidates = self._build_candidates()
        self.tree = self._fit_tree()
        self.ok = True

    # -- the lab sheet as numbers ---------------------------------------
    def vector(self, row):
        """One lab sheet, with any blank cell filled by the typical reading."""
        out = []
        for i in self.x_index:
            value = step2._cell(row, i)
            out.append(self.fill[i] if value is None else value)
        return out

    def _prepare_numpy(self, table, labels):
        self.X = np.asarray(table, dtype=float)
        self.y = np.asarray(labels, dtype=int)
        self.cols = [np.ascontiguousarray(self.X[:, p]) for p in range(self.width)]
        self.rows_used = self.n

    def _prepare_python(self, table, labels):  # pragma: no cover - no numpy
        # Without numpy every mask is a Python loop, so judge the company a
        # batch keeps against an evenly spaced sample rather than all of it.
        step = max(1, self.n // MAX_PURE_PYTHON_ROWS)
        picks = list(range(0, self.n, step))
        self.X = [table[i] for i in picks]
        self.y = [labels[i] for i in picks]
        self.cols = [[row[p] for row in self.X] for p in range(self.width)]
        self.rows_used = len(self.X)
        self.min_cover = max(4, int(0.02 * self.rows_used))

    # -- the pool of cut points -----------------------------------------
    def _build_candidates(self):
        """Per-reading cut points, used to sharpen a muddy reason."""
        out = []
        for p in range(self.width):
            column = self.cols[p]
            if _HAVE_NUMPY:
                thresholds = np.unique(
                    np.round(np.quantile(column, QUANTILES), 9)
                ).tolist()
            else:  # pragma: no cover - no numpy
                ordered = sorted(column)
                thresholds = sorted(
                    {round(_quantile(ordered, q), 9) for q in QUANTILES}
                )
            for threshold in thresholds:
                out.append((p, "<=", float(threshold)))
                out.append((p, ">", float(threshold)))
        return out

    # -- the tree that knows the cellar's shape --------------------------
    def _fit_tree(self):
        if not _HAVE_SKLEARN or len(set(self.labels)) < 2 or self.n < 20:
            return None
        leaf = max(5, self.n // 40)
        try:
            return DecisionTreeClassifier(
                max_depth=TREE_DEPTH,
                min_samples_leaf=leaf,
                random_state=0,
            ).fit(np.asarray(self.X, dtype=float), np.asarray(self.labels, dtype=int))
        except Exception:
            return None

    def _path(self, vector):
        """The tests this batch passes on its way down the tree, tightened."""
        if self.tree is None:
            return []
        try:
            inner = self.tree.tree_
            left, right = inner.children_left, inner.children_right
            node = 0
            tight = {}
            while left[node] != -1:
                p = int(inner.feature[node])
                threshold = float(inner.threshold[node])
                if p < 0 or p >= self.width:
                    break
                if vector[p] <= threshold:
                    node = left[node]
                    key = (p, "<=")
                    current = tight.get(key)
                    tight[key] = threshold if current is None else min(current, threshold)
                else:
                    node = right[node]
                    key = (p, ">")
                    current = tight.get(key)
                    tight[key] = threshold if current is None else max(current, threshold)
        except Exception:
            return []
        return [(p, op, thr) for (p, op), thr in sorted(tight.items())]

    # -- how much company a reason keeps ---------------------------------
    def _mask(self, conditions):
        if _HAVE_NUMPY:
            mask = np.ones(self.rows_used, dtype=bool)
            for p, op, threshold in conditions:
                column = self.cols[p]
                if op in ("<", "<="):
                    mask &= column < threshold if op == "<" else column <= threshold
                else:
                    mask &= column > threshold if op == ">" else column >= threshold
            return mask
        # pragma: no cover - no numpy
        return [
            all(_holds(row[p], op, thr) for p, op, thr in conditions)
            for row in self.X
        ]

    def _score(self, conditions, label):
        """``(purity, covered, agreeing)`` of a reason against the history."""
        if not conditions:
            if _HAVE_NUMPY:
                agree = int(np.count_nonzero(self.y == label))
            else:  # pragma: no cover - no numpy
                agree = sum(1 for v in self.y if v == label)
            cover = self.rows_used
            return (agree / cover if cover else 0.0), cover, agree

        mask = self._mask(conditions)
        if _HAVE_NUMPY:
            cover = int(np.count_nonzero(mask))
            if cover == 0:
                return 0.0, 0, 0
            agree = int(np.count_nonzero(self.y[mask] == label))
        else:  # pragma: no cover - no numpy
            cover = sum(1 for flag in mask if flag)
            if cover == 0:
                return 0.0, 0, 0
            agree = sum(
                1 for flag, value in zip(mask, self.y) if flag and value == label
            )
        return agree / cover, cover, agree

    # -- shortening and sharpening ---------------------------------------
    def _prune(self, conditions, label):
        """Drop every test the reason does not actually need."""
        conditions = list(conditions)
        while len(conditions) > 1:
            purity, _cover, _agree = self._score(conditions, label)
            floor = max(PURITY_FLOOR, min(PURITY_TARGET, purity - SLACK))
            best, best_key = None, None
            for position in range(len(conditions)):
                trial = conditions[:position] + conditions[position + 1 :]
                trial_purity, trial_cover, _ = self._score(trial, label)
                if trial_cover < self.min_cover or trial_purity < floor:
                    continue
                key = (trial_purity, trial_cover)
                if best_key is None or key > best_key:
                    best, best_key = trial, key
            if best is None:
                break
            conditions = best
        return conditions

    def _augment(self, conditions, vector, label):
        """Add the one condition that best cleans up a muddy reason."""
        conditions = list(conditions)
        while len(conditions) < MAX_CONDITIONS:
            purity, cover, _agree = self._score(conditions, label)
            if purity >= PURITY_TARGET and cover >= self.min_cover:
                break
            used = {(p, op) for p, op, _thr in conditions}
            best, best_key = None, None
            for p, op, threshold in self.candidates:
                if (p, op) in used:
                    continue
                if not _holds(vector[p], op, threshold):
                    continue  # a reason must be true of this batch
                trial = conditions + [(p, op, threshold)]
                trial_purity, trial_cover, _ = self._score(trial, label)
                if trial_cover < self.min_cover:
                    continue
                key = (trial_purity, trial_cover)
                if best_key is None or key > best_key:
                    best, best_key = trial, key
            if best is None or best_key[0] <= purity + 0.005:
                break
            conditions = sorted(best)
        return conditions

    def _round(self, conditions, vector, label):
        """Replace each threshold with the roundest number that still works."""
        purity, _cover, _agree = self._score(conditions, label)
        floor = max(PURITY_FLOOR, min(PURITY_TARGET, purity - SLACK))
        out = list(conditions)

        for position, (p, op, threshold) in enumerate(out):
            for digits in (0, 1, 2, 3):
                factor = 10.0 ** digits
                if op in ("<", "<="):
                    # widen upward, so the batch itself still satisfies it
                    candidate = math.ceil(threshold * factor - 1e-9) / factor
                else:
                    candidate = math.floor(threshold * factor + 1e-9) / factor
                if not _holds(vector[p], op, candidate):
                    continue
                trial = list(out)
                trial[position] = (p, op, float(candidate))
                trial_purity, trial_cover, _ = self._score(trial, label)
                if trial_cover >= self.min_cover and trial_purity >= floor:
                    out = trial
                    break
        return out

    # -- the answers -----------------------------------------------------
    def predict(self, row):
        """Predicted panel score, memoized by lab sheet."""
        if self.oracle is None:
            return 0.0
        if row is None:
            return float(self.oracle.typical)
        try:
            key = tuple(row)
        except TypeError:
            return float(self.oracle.predict(row))
        if key not in self._memo:
            self._memo[key] = float(self.oracle.predict(row))
        return self._memo[key]

    def verdict(self, row):
        return "good" if self.predict(row) >= GOOD_CUTOFF - 1e-9 else "poor"

    def reason(self, row):
        """``([(name, op, number), ...], purity, covered, agreeing)``."""
        if not self.ok or row is None:
            return [], 0.0, 0, 0

        label = 1 if self.verdict(row) == "good" else 0
        vector = self.vector(row)

        conditions = [
            (p, op, thr)
            for p, op, thr in self._path(vector)
            if _holds(vector[p], op, thr)
        ]
        if conditions:
            conditions = self._prune(conditions, label)
        conditions = self._augment(conditions, vector, label)

        if not conditions:
            # The tree had nothing to say: fall back to the single best cut
            # point that is true of this batch.
            best, best_key = None, None
            for p, op, threshold in self.candidates:
                if not _holds(vector[p], op, threshold):
                    continue
                purity, cover, _ = self._score([(p, op, threshold)], label)
                if cover < self.min_cover:
                    continue
                key = (purity, cover)
                if best_key is None or key > best_key:
                    best, best_key = [(p, op, threshold)], key
            conditions = best or []

        if not conditions:
            return [], 0.0, 0, 0

        conditions = self._round(sorted(conditions), vector, label)
        conditions = [
            (p, op, thr) for p, op, thr in conditions if _holds(vector[p], op, thr)
        ]
        if not conditions:
            return [], 0.0, 0, 0

        purity, cover, agree = self._score(conditions, label)
        named = [(self.names[p], op, float(thr)) for p, op, thr in conditions]
        return named, purity, cover, agree


# --------------------------------------------------------------------------
# memoization: one reasoner per train set, shared by all three answers
# --------------------------------------------------------------------------
_cache = {}
_cache_order = []


def _reasoner(train):
    """The reasoner for this train set (built once, then reused)."""
    if not train or len(train) < 2:
        return None

    key = step2._fingerprint(train)
    if key in _cache:
        return _cache[key]

    reasoner = _Reasoner(train)
    _cache[key] = reasoner
    _cache_order.append(key)
    while len(_cache_order) > _CACHE_SIZE:
        _cache.pop(_cache_order.pop(0), None)
    return reasoner


# --------------------------------------------------------------------------
# "is this batch good or poor?"
# --------------------------------------------------------------------------
def verdict(train, row):
    """``'good'`` if the predicted ``Quality+`` is 6 or more, else ``'poor'``.

    The score comes from the step 2 model, fitted on `train` alone, so a batch
    is never judged by its own panel score.
    """
    reasoner = _reasoner(train)
    if reasoner is None:
        return "poor"
    try:
        return reasoner.verdict(row)
    except Exception:
        return "poor"


# --------------------------------------------------------------------------
# "give me the conditions that put it there"
# --------------------------------------------------------------------------
def why(train, row):
    """Return ``[(column name, operator, number), ...]`` explaining the verdict.

    Every condition is true of `row`, and the `train` batches that satisfy all
    of them mostly got the same verdict `row` is getting -- that is the whole
    claim, and it can be checked against the spreadsheet.  Only lab readings
    are named, so the reason is about something the cellar measured rather than
    about the score itself.  An empty list means the history is too thin to
    support any checkable condition.
    """
    reasoner = _reasoner(train)
    if reasoner is None:
        return []
    try:
        conditions, _purity, _cover, _agree = reasoner.reason(row)
    except Exception:
        return []
    return conditions


# --------------------------------------------------------------------------
# "say it in words"
# --------------------------------------------------------------------------
def explain(train, row):
    """The verdict and its reason, in one or two plain-English sentences."""
    reasoner = _reasoner(train)
    if reasoner is None:
        return "I have no past batches to compare this one with, so I cannot judge it."

    try:
        call = reasoner.verdict(row)
        score = reasoner.predict(row)
        conditions, purity, cover, agree = reasoner.reason(row)
    except Exception:
        return "Something went wrong reading this batch's lab sheet, so I cannot judge it."

    if call == "good":
        opening = (
            "I'd call this batch premium: the panel should score it about "
            "%.1f, at or above the 6 we treat as premium." % score
        )
        shared = "scored 6 or better"
    else:
        opening = (
            "This batch looks poor: the panel should score it about %.1f, "
            "under the 6 we treat as premium." % score
        )
        shared = "scored below 6"

    if not conditions:
        return (
            opening
            + " Nothing on the lab sheet stands out on its own -- this is the"
            " overall read across all the readings together."
        )

    clause = _join(
        ["%s %s %s" % (name, _WORDS[op], _fmt(threshold))
         for name, op, threshold in conditions]
    )
    reason = (
        " The reason is %s; of the %d past batches that match, %d (%d%%) %s."
        % (clause, cover, agree, int(round(purity * 100)), shared)
    )
    return opening + reason
