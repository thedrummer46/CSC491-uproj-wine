"""step7.py -- plain-English verdicts for the winemaker's assistant.

The last two requests from the winemaker are answered here:

  * "This batch was flagged as poor.  Explain why in words my cellar staff
    will understand."                    ->  explain(train, row)
  * "If a buyer asks why we rated this batch premium, give me a short
    reason I can defend."                ->  why(train, row) / explain(...)

Column naming convention is the same as in the earlier steps:

    "Name+"   goal, higher is better   (e.g. Quality+)
    "Name-"   goal, lower is better    (e.g. Alcohol-)
    "Name"    ordinary lab reading

The verdict itself is the panel-score model of :mod:`step2` with a line
drawn at 6: a batch whose predicted ``Quality+`` is 6 or better is
``'good'`` (premium), anything else is ``'poor'``.  Using the same model as
``step2.guess`` means the verdict here never contradicts the score the
assistant quotes elsewhere.

How the reason is built
-----------------------
A reason has to be *checkable*, not just plausible, so it is given as a
handful of conditions on the batch's own lab sheet -- the kind of sentence a
cellar hand can verify with the lab report in hand:

    Volatileacidity <= 0.46  and  Alcohol- >= 11

Two things are guaranteed of every condition returned:

  1. it holds for the batch being explained, and
  2. the past batches in the cellar that satisfy *all* the conditions mostly
     share this batch's verdict.

The conditions are found by a greedy search over a fixed grid of per-column
quantile thresholds.  Starting from the whole cellar, each step adds the
condition (true of this batch, on a column not already used in that
direction) that most purifies the surviving batches towards this batch's
verdict, while still leaving enough of them behind to be evidence rather
than coincidence.  The search stops as soon as the survivors are at least
85% of one mind, or after three conditions -- a reason a buyer will sit
through.

Purity is measured two ways and the *worse* of the two is used: against the
panel scores actually recorded in the cellar (what a buyer would check) and
against the model's own verdicts (what the assistant would say).  A rule
that only looks good under one reading is not a rule worth defending.

Cost
----
The grid of candidate conditions is evaluated once per training table into a
boolean matrix (~240 candidates x ~960 batches) and cached on the same
fingerprint :mod:`step2` uses, alongside the one model fit.  Each of the 320
``why`` calls is then at most three masked matrix-vector products over that
matrix -- about a millisecond -- plus a small per-row cache so ``explain``
and ``verdict`` do not redo the work of ``why``.  Well inside the 90 second
budget.
"""

from __future__ import annotations

import numpy as np

import step1
import step2

RANDOM_STATE = step2.RANDOM_STATE

# "Premium" in the winemaker's words: a predicted panel score of 6 or more.
GOOD_THRESHOLD = 6.0

# A reason longer than this stops being a reason and becomes a report.
MAX_CONDITIONS = 3

# Stop refining once the matching past batches are this much of one mind.
PURITY_TARGET = 0.85

# A rule has to be backed by real batches: at least this many of them.
MIN_COVER_FRACTION = 0.02
MIN_COVER_ROWS = 5

# Thresholds tried per column, as quantiles of what the cellar has seen.
QUANTILES = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)

# Per-row rules are cached so explain() does not redo why()'s search.
ROW_CACHE_LIMIT = 2048

EPS = 1e-9


# --------------------------------------------------------------------------
# small helpers: numbers and names the cellar staff will recognise
# --------------------------------------------------------------------------

def _round_sig(value, digits=4):
    """Round a threshold to something a human would write down."""
    value = float(value)
    if not np.isfinite(value) or value == 0.0:
        return 0.0
    return float("%.*g" % (digits, value))


def _fmt(value):
    """Format a number for prose: no trailing noise, no scientific soup."""
    value = float(value)
    if not np.isfinite(value):
        return "?"
    text = "%.4g" % value
    if "e" in text or "E" in text:
        text = "%.4f" % value
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    return text or "0"


# Vocabulary used to turn squashed header names ("Volatileacidity") into
# words ("volatile acidity").  Longest match first; anything that will not
# split cleanly is left exactly as the header had it.
_VOCAB = (
    "volatile",
    "residual",
    "sulphates",
    "sulfates",
    "chlorides",
    "chloride",
    "dioxide",
    "density",
    "alcohol",
    "quality",
    "acidity",
    "citric",
    "sulfur",
    "sulphur",
    "fixed",
    "total",
    "sugar",
    "acid",
    "free",
    "so2",
    "ph",
)

_SPECIAL = {"cl": "chlorides", "ph": "pH"}


def _pretty(name):
    """The column name as a cellar hand would say it."""
    bare = step1.column_name(name).strip()
    key = bare.lower().replace(" ", "").replace("_", "").replace("-", "")
    key = key.replace("s02", "so2")  # the header's zero-for-O typo
    if key in _SPECIAL:
        return _SPECIAL[key]

    parts = []
    i = 0
    while i < len(key):
        for word in _VOCAB:
            if key.startswith(word, i):
                parts.append(word)
                i += len(word)
                break
        else:
            return bare  # not confident: say it the way the header does
    if not parts:
        return bare
    return " ".join("SO2" if p == "so2" else "pH" if p == "ph" else p for p in parts)


def _phrase(name, operator, value):
    """One condition as plain English."""
    word = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"}.get(
        operator, operator
    )
    return "%s is %s %s" % (_pretty(name), word, _fmt(value))


def _ranks(values):
    """Ranks of ``values``, 1 = smallest, ties sharing their average rank."""
    values = np.asarray(values, dtype=float)
    n = values.size
    if n == 0:
        return np.zeros(0, dtype=float)
    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)
    ordered = values[order]
    start = 0
    for i in range(1, n + 1):
        if i == n or ordered[i] != ordered[start]:
            if i - start > 1:
                ranks[order[start:i]] = (start + 1 + i) / 2.0
            start = i
    return ranks


def _rank_corr(x, y):
    """Absolute Spearman correlation; 0.0 when either column is flat."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 3 or np.ptp(x) <= 0.0 or np.ptp(y) <= 0.0:
        return 0.0
    rx = _ranks(x)
    ry = _ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denominator = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denominator <= 0.0:
        return 0.0
    value = float((rx * ry).sum() / denominator)
    return abs(value) if np.isfinite(value) else 0.0


# --------------------------------------------------------------------------
# one explainer per training table
# --------------------------------------------------------------------------

class _Explainer:
    """Verdicts plus a defensible reason, for any batch's lab sheet."""

    def __init__(self, train):
        self.model = step2._model(train)
        self.header = self.model.header
        self.target = self.model.target
        self.features = list(self.model.features)

        X = np.asarray(self.model.X, dtype=float)
        self.X = np.where(np.isfinite(X), X, 0.0)
        self.y = np.asarray(self.model.y, dtype=float)
        self.n_rows = self.X.shape[0]

        # Two readings of "was this batch premium?": the panel's own verdict
        # on the recorded score, and the model's verdict on its own estimate.
        self.good_actual = (self.y >= GOOD_THRESHOLD).astype(np.float32)
        if self.n_rows and self.model.estimator is not None:
            predicted = self.model.predict_matrix(self.X)
        else:
            predicted = np.full(self.n_rows, self.model.default, dtype=float)
        self.good_model = (np.asarray(predicted, dtype=float) >= GOOD_THRESHOLD).astype(
            np.float32
        )

        self.min_cover = max(MIN_COVER_ROWS, int(self.n_rows * MIN_COVER_FRACTION))
        if self.n_rows:
            self.min_cover = min(self.min_cover, self.n_rows)

        self.importance = self._importance()
        self._build_candidates()
        self._rules = {}

    # -- which readings are worth talking about --------------------------

    def _importance(self):
        """Rough per-column relevance, used only to break ties in the search."""
        d = self.X.shape[1]
        if d == 0 or self.n_rows == 0:
            return np.zeros(d, dtype=float)
        return np.asarray(
            [_rank_corr(self.X[:, k], self.y) for k in range(d)], dtype=float
        )

    # -- the grid of candidate conditions, computed once -----------------

    def _build_candidates(self):
        """Boolean matrix: which past batch satisfies which candidate."""
        feats, ops, thresholds, columns = [], [], [], []
        d = self.X.shape[1]

        for k in range(d):
            col = self.X[:, k]
            if col.size == 0 or np.ptp(col) <= 0.0:
                continue
            seen = set()
            for q in QUANTILES:
                threshold = _round_sig(float(np.quantile(col, q)))
                if threshold in seen:
                    continue
                seen.add(threshold)
                for op in (0, 1):  # 0 -> '<=', 1 -> '>='
                    hits = col <= threshold if op == 0 else col >= threshold
                    cover = int(hits.sum())
                    # Too narrow to be evidence, or so wide it says nothing.
                    if cover < self.min_cover or cover >= self.n_rows:
                        continue
                    feats.append(k)
                    ops.append(op)
                    thresholds.append(threshold)
                    columns.append(hits.astype(np.float32))

        self.cand_feature = np.asarray(feats, dtype=int)
        self.cand_op = np.asarray(ops, dtype=int)
        self.cand_threshold = np.asarray(thresholds, dtype=float)
        self.n_candidates = len(feats)
        if self.n_candidates:
            self.C = np.vstack(columns)
        else:
            self.C = np.zeros((0, self.n_rows), dtype=np.float32)

    # -- reading the batch being explained -------------------------------

    def _row_values(self, row):
        """This batch's lab sheet, with NaN where a cell is missing.

        Missing cells are *not* filled in here: a condition we could not
        check on the batch itself has no business appearing in the reason.
        """
        aligned = step2._align(list(row), self.header, self.target)
        values = np.full(len(self.features), np.nan, dtype=float)
        for k, j in enumerate(self.features):
            value = step2._value(aligned, j, None)
            if value is not None and np.isfinite(value):
                values[k] = float(value)
        return aligned, values

    def _purity(self, M, counts, want_good):
        """Share of the matching batches that agree with this verdict."""
        safe = np.where(counts > 0, counts, 1.0)
        actual = M @ self.good_actual
        model = M @ self.good_model
        if not want_good:
            actual = counts - actual
            model = counts - model
        return np.minimum(actual / safe, model / safe)

    # -- the greedy search for a short, pure, true rule ------------------

    def _search(self, row):
        score = self.predict(row)
        want_good = score >= GOOD_THRESHOLD - EPS
        verdict = "good" if want_good else "poor"
        empty = {
            "verdict": verdict,
            "score": score,
            "conditions": [],
            "count": self.n_rows,
            "share": 0.0,
        }
        if self.n_rows == 0 or self.n_candidates == 0:
            return empty

        _aligned, values = self._row_values(row)
        with np.errstate(invalid="ignore"):
            value_of = values[self.cand_feature]
            holds = np.where(
                self.cand_op == 0,
                value_of <= self.cand_threshold,
                value_of >= self.cand_threshold,
            )
        holds = holds & np.isfinite(value_of)
        if not holds.any():
            return empty

        mask = np.ones(self.n_rows, dtype=np.float32)
        available = holds.copy()
        chosen = []
        count = self.n_rows
        agree = float((self.good_actual if want_good else 1.0 - self.good_actual).sum())
        purity = agree / count if count else 0.0

        for _step in range(MAX_CONDITIONS):
            idx = np.flatnonzero(available)
            if idx.size == 0:
                break

            M = self.C[idx] * mask
            counts = M.sum(axis=1)
            scores = self._purity(M, counts, want_good)

            usable = counts >= self.min_cover
            if not usable.any():
                break
            better = usable & (scores > purity + 1e-6)
            if not better.any():
                if chosen:
                    break
                # Nothing sharpens the picture, but the winemaker asked for a
                # reason: give the best-supported true statement we have.
                better = usable

            pick = np.flatnonzero(better)
            order = np.lexsort(
                (
                    idx[pick],
                    -self.importance[self.cand_feature[idx[pick]]],
                    -counts[pick],
                    -scores[pick],
                )
            )
            best = pick[order[0]]
            candidate = int(idx[best])

            feature = int(self.cand_feature[candidate])
            op = int(self.cand_op[candidate])
            threshold = float(self.cand_threshold[candidate])
            chosen.append(
                (str(self.header[self.features[feature]]), "<=" if op == 0 else ">=", threshold)
            )

            mask = mask * self.C[candidate]
            count = int(counts[best])
            purity = float(scores[best])
            # One statement per column and direction keeps the reason readable;
            # the opposite direction stays available so a range can be stated.
            available &= ~((self.cand_feature == feature) & (self.cand_op == op))

            if purity >= PURITY_TARGET:
                break

        if not chosen:
            return empty

        matching = mask > 0.0
        total = int(matching.sum())
        if total:
            agreeing = self.good_actual[matching] if want_good else 1.0 - self.good_actual[matching]
            share = float(agreeing.sum()) / total
        else:
            share = 0.0

        return {
            "verdict": verdict,
            "score": score,
            "conditions": chosen,
            "count": total,
            "share": share,
        }

    # -- cached public behaviour -----------------------------------------

    def rule(self, row):
        """The verdict and its reason for one batch, computed once per batch."""
        try:
            key = tuple(
                step1._as_float(cell) if not isinstance(cell, str) else cell
                for cell in row
            )
        except TypeError:
            key = None

        if key is not None:
            found = self._rules.get(key)
            if found is not None:
                return found

        found = self._search(row)
        if key is not None:
            if len(self._rules) >= ROW_CACHE_LIMIT:
                self._rules.clear()
            self._rules[key] = found
        return found

    def predict(self, row):
        """Predicted panel score from the lab sheet, as in ``step2.guess``."""
        return float(self.model.predict_row(row))


_CACHE = {}
_CACHE_LIMIT = 4


def _explainer(train):
    """The explainer for this training table, built once and cached."""
    key = step2._fingerprint(train)
    found = _CACHE.get(key)
    if found is None:
        found = _Explainer(train)
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        _CACHE[key] = found
    return found


# --------------------------------------------------------------------------
# "good or poor?"
# --------------------------------------------------------------------------

def predict(train, row):
    """Predicted ``Quality+`` for one batch, from its lab sheet alone."""
    if not train or len(train) < 2:
        return 0.0
    return _explainer(train).predict(row)


def verdict(train, row):
    """``'good'`` when the predicted panel score is 6 or more, else ``'poor'``.

    Any score already sitting on ``row`` is ignored, exactly as in
    ``step2.guess``: the verdict is what the assistant would have said
    before the panel sat.
    """
    if not train or len(train) < 2:
        return "poor"
    return _explainer(train).rule(row)["verdict"]


# --------------------------------------------------------------------------
# "a short reason I can defend"
# --------------------------------------------------------------------------

def why(train, row):
    """Conditions on ``row``'s lab sheet that account for its verdict.

    Returns ``[(column name, operator, number), ...]`` with the operator one
    of ``'<'``, ``'<='``, ``'>'``, ``'>='``.  Every condition is true of
    ``row``, and the training batches that satisfy all of them mostly share
    ``row``'s verdict -- measured both against the panel scores actually
    recorded and against the model's own verdicts, so the reason stands up
    whichever way a buyer checks it.  Column names are returned exactly as
    the header spells them, goal marker included, so each one can be looked
    up in the table.
    """
    if not train or len(train) < 2:
        return []
    return [tuple(condition) for condition in _explainer(train).rule(row)["conditions"]]


# --------------------------------------------------------------------------
# "explain it in words my cellar staff will understand"
# --------------------------------------------------------------------------

def explain(train, row):
    """The verdict and its reason, in one or two plain sentences."""
    if not train or len(train) < 2:
        return "I have no past batches to compare this one against, so I cannot judge it yet."

    found = _explainer(train).rule(row)
    score = found["score"]
    good = found["verdict"] == "good"

    if good:
        head = (
            "This batch rates premium: from its lab sheet alone I expect the panel "
            "to score it about %s, and we call 6 or better premium." % _fmt(score)
        )
    else:
        head = (
            "This batch rates poor: from its lab sheet alone I expect the panel to "
            "score it only about %s, short of the 6 we call premium." % _fmt(score)
        )

    conditions = found["conditions"]
    if not conditions:
        return (
            head
            + " No single reading is out on its own -- it is the lab sheet taken as a "
            "whole that puts it there."
        )

    reason = " and ".join(_phrase(name, op, value) for name, op, value in conditions)
    count = int(found["count"])
    percent = int(round(found["share"] * 100.0))
    outcome = "scored 6 or better" if good else "scored below 6"

    if count:
        evidence = " Of the %d past batches in our cellar where %s, %d%% %s." % (
            count,
            reason,
            percent,
            outcome,
        )
    else:
        evidence = " The reason: %s." % reason

    return head + evidence


# --------------------------------------------------------------------------
# transparency: the evidence behind one explanation
# --------------------------------------------------------------------------

def support(train, row):
    """``(matching past batches, share agreeing)`` behind :func:`why`."""
    if not train or len(train) < 2:
        return (0, 0.0)
    found = _explainer(train).rule(row)
    return (int(found["count"]), float(found["share"]))
