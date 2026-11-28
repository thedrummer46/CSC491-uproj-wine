"""step7.py -- saying the verdict out loud, with a reason that holds up.

Answers the winemaker's last two requests:

  "This batch was flagged as poor.  Explain why in words my cellar staff
   will understand."
        ->  explain(train, row) -> one or two plain sentences

  "If a buyer asks why we rated this batch premium, give me a short reason
   I can defend."
        ->  verdict(train, row) -> 'good' | 'poor'
            why(train, row)     -> [(column, operator, number), ...]

Data convention is step1's, the quality model is step2's, and the 6-point
line between a batch worth standing behind and a batch that is not is
step4's `WORTH_THRESHOLD` -- the same number the winemaker used when asking
what to send the panel.  Nothing from the earlier steps is re-derived.

What `why` returns, and why it is defensible
-------------------------------------------
A list of conditions -- ('Alcohol-', '>', 11.1) and the like -- with two
properties the request demands:

* every condition is true of ROW, so it is a description of this batch and
  not of batches in general; and

* the past batches that satisfy *all* of them mostly share ROW's verdict,
  so the sentence "batches that read like this one came out poor" is a
  claim about the cellar's own records, with a count behind it.

The rule is grown greedily, one condition at a time, over candidate cuts
taken from the deciles of every input column (the target column is skipped
by position, exactly as in step2, so the panel's own score never appears in
a reason and a fully labelled row can be handed in safely).  Candidates are
scored by a Wilson lower bound on the share of matching batches that share
the verdict, not by the raw share: a pocket of four batches that happen to
agree is not a reason anyone can defend to a buyer, and the lower bound
prices that in automatically instead of needing a hand-tuned trade-off
between purity and coverage.  Growth stops at three conditions, or as soon
as the matching batches are PURITY_TARGET of one mind, or when no further
condition improves the bound -- a reason cellar staff cannot hold in their
head is not an explanation.

The verdicts the rule is checked against are the model's, not the panel's.
That is deliberate: `verdict` is defined by the prediction, so a reason for
it has to be a reason for the prediction.  (On a random forest the two
nearly coincide on train rows anyway, since a forest reproduces the batches
it grew on.)

Why step6 is not used here
--------------------------
step6 answers which readings matter *across the cellar*, by permuting
columns on held-out folds.  This is the local question -- what is true of
*this* batch that put it where it is -- and a column can matter enormously
in general while sitting perfectly normally in the batch being explained.
Borrowing step6's importances as a tie-breaker would also cost several
seconds of forest fitting for something the Wilson bound already settles.

Cost
----
One step2 fit and one batched `predict_many` over the train rows per train
table, cached under its fingerprint; the candidate conditions are
pre-evaluated once into a (candidates x train rows) boolean table, about
200 x 960 bits.  Each `why` is then three rounds of boolean AND over that
table -- no python-level loop over rows -- plus one `predict_one`, and the
answer is memoized by feature vector so `verdict` and `why` on the same
batch share the work.  320 batches run in a couple of seconds, well inside
the 90s budget.
"""

from __future__ import annotations

import math
import threading

import numpy as np

import step1
import step2
import step4

# The line between a batch worth standing behind and one that is not, as
# the winemaker drew it in step4.
THRESHOLD = step4.WORTH_THRESHOLD

GOOD = "good"
POOR = "poor"

# A reason longer than this is not one cellar staff will carry around.
MAX_CONDITIONS = 3

# Stop growing once the matching past batches are this much of one mind.
PURITY_TARGET = 0.85

# A rule nobody can defend from this few past batches.
MIN_SUPPORT = 8
MIN_SUPPORT_FRACTION = 0.02

# Width of the Wilson lower bound used to score candidate conditions.  One
# standard error: enough to stop a four-batch pocket from winning, not so
# much that a genuinely sharp rule is talked out of.
CONFIDENCE_Z = 1.0

# Cut points per column, as quantiles of the train values.
QUANTILES = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)

_LE, _GT = 0, 1
_OPERATOR = {_LE: "<=", _GT: ">"}
_WORDS = {"<": "below", "<=": "at or below", ">": "above", ">=": "at or above"}

# Friendly readings for this cellar's header row.  Anything not listed is
# reported under the name the header gave it.
_PRETTY = {
    "fixedacidity": "fixed acidity",
    "volatileacidity": "volatile acidity",
    "citricacid": "citric acid",
    "residualsugar": "residual sugar",
    "cl": "chlorides",
    "chlorides": "chlorides",
    "freeso2": "free SO2",
    "frees02": "free SO2",
    "totalso2": "total SO2",
    "totals02": "total SO2",
    "density": "density",
    "ph": "pH",
    "sulphates": "sulphates",
    "sulfates": "sulphates",
    "alcohol": "alcohol",
    "quality": "quality",
}

_CACHE = {}
_CACHE_LIMIT = 4
_ROW_CACHE_LIMIT = 8192
_LOCK = threading.Lock()

_TINY = 1e-12


# ------------------------------------------------------------------ format

def _tidy(value):
    """Round a cut point to three significant figures.

    Rounding happens here, before the condition is ever tested against a
    row, so the number printed is the number checked and a tidy threshold
    can never turn into a condition that fails on the batch it describes.
    """
    try:
        value = float(value)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(value) or value == 0.0:
        return 0.0
    digits = 2 - int(math.floor(math.log10(abs(value))))
    return round(value, max(0, min(6, digits)))


def _fmt(value):
    """A number as a person would write it: no trailing zeros."""
    text = "{0:.6f}".format(float(value)).rstrip("0").rstrip(".")
    return text if text not in ("", "-") else "0"


def _pretty(name):
    """A column name a cellar hand will recognize."""
    text = str(name).strip()
    bare = text.rstrip("+-").strip()
    return _PRETTY.get(bare.lower(), bare if bare else text)


def _phrase(condition):
    """One condition as plain English: 'volatile acidity above 0.65'."""
    name, operator, value = condition
    return "{0} {1} {2}".format(_pretty(name), _WORDS.get(operator, operator),
                                _fmt(value))


def _join(phrases):
    """'a', 'a and b', 'a, b and c'."""
    if not phrases:
        return ""
    if len(phrases) == 1:
        return phrases[0]
    return ", ".join(phrases[:-1]) + " and " + phrases[-1]


# -------------------------------------------------------------- statistics

def _wilson_low(positives, totals, z=CONFIDENCE_Z):
    """Lower confidence bound on the share of matches sharing the verdict.

    Vectorized over candidate conditions.  Empty matches score 0.0 rather
    than dividing by nothing.
    """
    positives = np.asarray(positives, dtype=float)
    totals = np.asarray(totals, dtype=float)
    safe = np.maximum(totals, 1.0)

    p = positives / safe
    denom = 1.0 + z * z / safe
    centre = p + z * z / (2.0 * safe)
    inside = np.maximum(p * (1.0 - p) / safe + z * z / (4.0 * safe * safe), 0.0)
    out = (centre - z * np.sqrt(inside)) / denom
    return np.where(totals > 0, out, 0.0)


# ------------------------------------------------------------ rule growing

class _Reasoner:
    """A step2 model plus the pre-evaluated conditions a reason is built from."""

    def __init__(self, train):
        self.model = step2._model_for(train)
        self.header, self.data = step1._split(train)
        self.features = self.model.features
        self.medians = self.model.medians

        self.names = [str(self.header[i]) for i in self.features]
        self.n = len(self.data)

        self.labels = np.zeros(self.n, dtype=bool)
        self.X = np.zeros((self.n, len(self.features)), dtype=float)
        self.cand_col = np.zeros(0, dtype=int)
        self.cand_val = np.zeros(0, dtype=float)
        self.cand_op = np.zeros(0, dtype=int)
        self.masks = np.zeros((0, self.n), dtype=bool)
        self.min_support = max(MIN_SUPPORT,
                               int(MIN_SUPPORT_FRACTION * self.n))
        self._rows = {}

        if self.n == 0 or not self.features:
            return

        self.X = np.asarray(
            [step2._vector(row, self.features, self.medians)
             for row in self.data],
            dtype=float,
        )

        # The verdicts a reason has to account for are the model's own.
        predicted = np.asarray(self.model.predict_many(self.data), dtype=float)
        if len(predicted) == self.n:
            self.labels = predicted >= THRESHOLD - 1e-9

        self._build_candidates()

    # ------------------------------------------------------- candidates

    def _build_candidates(self):
        """Every cut worth considering, with the train rows it selects.

        Cuts outside a column's observed range are dropped: they split
        nothing and would only produce a condition that is true of every
        batch or none.
        """
        cols, vals, ops = [], [], []
        for c in range(self.X.shape[1]):
            column = self.X[:, c]
            lo = float(column.min())
            hi = float(column.max())
            if hi - lo <= _TINY:
                continue                # a flat reading explains nothing
            cuts = sorted({_tidy(v) for v in np.quantile(column, QUANTILES)})
            for cut in cuts:
                if cut <= lo or cut >= hi:
                    continue
                for op in (_LE, _GT):
                    cols.append(c)
                    vals.append(cut)
                    ops.append(op)

        if not cols:
            return

        self.cand_col = np.asarray(cols, dtype=int)
        self.cand_val = np.asarray(vals, dtype=float)
        self.cand_op = np.asarray(ops, dtype=int)

        values = self.X[:, self.cand_col]              # (rows, candidates)
        masks = np.where(self.cand_op[None, :] == _LE,
                         values <= self.cand_val[None, :],
                         values > self.cand_val[None, :])
        self.masks = np.ascontiguousarray(masks.T)     # (candidates, rows)

    # ------------------------------------------------------------ scoring

    def score(self, row):
        """The model's estimated Quality+ for one batch."""
        return float(self.model.predict_one(list(row)))

    def verdict_of(self, row):
        return GOOD if self.score(row) >= THRESHOLD - 1e-9 else POOR

    def reason(self, row):
        """{'verdict', 'score', 'conditions', 'matches', 'agree', 'purity'}.

        `conditions` all hold for `row`; `matches` is how many train batches
        satisfy all of them, `agree` how many of those share the verdict.
        """
        vector = step2._vector(list(row), self.features, self.medians)
        predicted = self.score(row)
        label = predicted >= THRESHOLD - 1e-9

        key = (tuple(vector), bool(label))
        with _LOCK:
            cached = self._rows.get(key)
        if cached is not None:
            out = dict(cached)
            out["score"] = predicted
            return out

        out = self._grow(np.asarray(vector, dtype=float), bool(label))
        out["score"] = predicted

        with _LOCK:
            if len(self._rows) >= _ROW_CACHE_LIMIT:
                self._rows.clear()
            self._rows[key] = {k: v for k, v in out.items() if k != "score"}
        return out

    def _grow(self, x, label):
        """Greedily grow the conditions that pin this batch's verdict down."""
        verdict_text = GOOD if label else POOR
        empty = {
            "verdict": verdict_text,
            "conditions": [],
            "matches": self.n,
            "agree": int(np.count_nonzero(self.labels == label)),
            "purity": 0.0,
        }
        if self.n == 0 or len(self.cand_col) == 0:
            if self.n:
                empty["purity"] = empty["agree"] / float(self.n)
            return empty

        agrees = (self.labels == label)

        # Only conditions that are true of this batch may enter a reason.
        values = x[self.cand_col]
        holds = np.where(self.cand_op == _LE,
                         values <= self.cand_val,
                         values > self.cand_val)
        pool = np.flatnonzero(holds)
        if pool.size == 0:
            empty["purity"] = empty["agree"] / float(self.n)
            return empty

        mask = np.ones(self.n, dtype=bool)
        chosen = []
        used = set()
        total = self.n
        agreeing = int(np.count_nonzero(agrees))
        best = float(_wilson_low(agreeing, total))

        while len(chosen) < MAX_CONDITIONS:
            if chosen and total and agreeing / float(total) >= PURITY_TARGET:
                break

            live = np.asarray([i for i in pool
                              if self.cand_col[i] not in used], dtype=int)
            if live.size == 0:
                break

            combined = self.masks[live] & mask[None, :]
            totals = combined.sum(axis=1)
            positives = (combined & agrees[None, :]).sum(axis=1)

            scores = _wilson_low(positives, totals)
            scores = np.where(totals >= self.min_support, scores, -1.0)
            if not (scores > -1.0).any():
                break

            pick = int(np.argmax(scores))
            gain = float(scores[pick])
            if chosen and gain <= best:
                break                   # nothing left that sharpens the reason

            index = int(live[pick])
            column = int(self.cand_col[index])
            chosen.append((self.names[column],
                           _OPERATOR[int(self.cand_op[index])],
                           float(self.cand_val[index])))
            used.add(column)

            mask = combined[pick]
            total = int(totals[pick])
            agreeing = int(positives[pick])
            best = gain

        return {
            "verdict": verdict_text,
            "conditions": chosen,
            "matches": total,
            "agree": agreeing,
            "purity": (agreeing / float(total)) if total else 0.0,
        }


def _reasoner_for(train):
    key = step2._fingerprint(train)
    with _LOCK:
        found = _CACHE.get(key)
        if found is not None:
            return found

    found = _Reasoner(train)

    with _LOCK:
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()              # only a handful of splits are live
        _CACHE[key] = found
    return found


# ------------------------------------------------------------------ public

def verdict(train, row):
    """'good' if the batch's predicted Quality+ is 6 or more, else 'poor'.

    `row` may be a bare lab sheet or a fully labelled row; its Quality+ cell
    is never read.  With nothing to learn from, the answer is 'poor': a
    batch cannot be called premium on no evidence.
    """
    if not train or row is None:
        return POOR
    return _reasoner_for(train).verdict_of(list(row))


def why(train, row):
    """The conditions behind this batch's verdict, most telling first.

    A list of (column name, operator, number) with operator one of '<',
    '<=', '>', '>='.  Every condition is true of `row`, and the past batches
    that satisfy all of them mostly share `row`'s verdict -- see
    `why_report` for the matching count and the share behind that claim.
    At most MAX_CONDITIONS of them; empty only when the train table offers
    nothing to build a defensible reason from.
    """
    if not train or row is None:
        return []
    return list(_reasoner_for(train).reason(list(row))["conditions"])


def explain(train, row):
    """The verdict and its reason, in one or two sentences anyone can follow.

    Names the readings that put this batch where it is and how the cellar's
    own past batches with the same readings turned out -- which is what
    makes the sentence something to repeat to staff or defend to a buyer.
    """
    if not train or row is None:
        return ("There are no past batches to compare this one against, so "
                "it cannot be judged yet.")

    report = _reasoner_for(train).reason(list(row))
    score = report["score"]
    good = report["verdict"] == GOOD

    if good:
        opening = ("Premium: we expect the panel to score this batch about "
                   "{0:.1f}, at or above the 6 a batch needs."
                   .format(score))
    else:
        opening = ("Flagged poor: we expect the panel to score this batch "
                   "about {0:.1f}, short of the 6 a batch needs."
                   .format(score))

    conditions = report["conditions"]
    matches = report["matches"]
    agree = report["agree"]
    if not conditions or not matches:
        return opening

    outcome = ("scored 6 or better" if good else "came out poor")
    reason = ("The reason is its chemistry -- {0} -- and {1} of the {2} past "
              "batches that read like that ({3:.0f}%) {4}."
              .format(_join([_phrase(c) for c in conditions]),
                      agree, matches, 100.0 * agree / float(matches),
                      outcome))
    return opening + " " + reason


# ------------------------------------------------------------------ extras

def why_report(train, row):
    """`why` with the evidence shown, for checking a reason before using it.

    {'verdict', 'score', 'conditions', 'matches', 'agree', 'purity'} -- the
    predicted Quality+, the conditions, how many past batches satisfy all of
    them, how many of those shared the verdict, and that share.
    """
    if not train or row is None:
        return {
            "verdict": POOR,
            "score": 0.0,
            "conditions": [],
            "matches": 0,
            "agree": 0,
            "purity": 0.0,
        }
    report = dict(_reasoner_for(train).reason(list(row)))
    report["conditions"] = list(report["conditions"])
    return report


def holds(row, conditions, header):
    """Check a reason against a batch -- true when every condition holds.

    `why` guarantees this for the row it was given; this is for pointing the
    same reason at a different batch, to see how many others it covers.
    """
    if not conditions:
        return True
    names = [str(name) for name in header]
    for name, operator, value in conditions:
        if str(name) not in names:
            return False
        cell = step1._number(row[names.index(str(name))]) \
            if names.index(str(name)) < len(row) else None
        if cell is None:
            return False
        if operator == "<" and not cell < value:
            return False
        if operator == "<=" and not cell <= value:
            return False
        if operator == ">" and not cell > value:
            return False
        if operator == ">=" and not cell >= value:
            return False
    return True
