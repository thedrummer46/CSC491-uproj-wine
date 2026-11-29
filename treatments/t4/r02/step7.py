"""Step 7 of the winemaker's assistant.

Two last requests, both about explaining a single batch in words a
cellar hand -- or a buyer -- will accept:

* ``verdict(train, row)``  -> ``'good'`` or ``'poor'``: is this batch
  predicted to reach the panel score of 6 that counts as premium?
* ``why(train, row)``      -> a handful of lab-reading conditions that
  are all true of this batch and that pick out past batches which
  mostly got the same verdict.
* ``explain(train, row)``  -> the verdict and its reason, in one or two
  plain sentences.

Nothing is fitted from scratch. The verdict is the prediction of the
assistant's own regressor -- the one built in :mod:`step2` and reused by
steps 3, 5 and 6 -- held against the bar that :mod:`step4` already uses
for "worth a tasting" (6). So the explanation can never contradict the
rest of the assistant.

How the reason is found
-----------------------

A reason has to be *checkable in the cellar*, so it takes the form of a
few readings with numbers attached: "volatile acidity at or above 0.62
and sulphates at or below 0.58". Such a rule is grown greedily. Starting
from the whole cellar log, the condition added at each step is the one
that leaves the purest bracket of past batches -- purest meaning the
largest share that share this batch's verdict -- subject to the bracket
still holding enough past batches to be worth quoting. Growing stops as
soon as the bracket is clean enough, or after four conditions, because a
reason nobody can hold in their head is no reason at all. Conditions
that turn out to carry nothing are then pruned away again.

Two details matter for defensibility:

* every threshold is placed strictly *between* two values actually seen
  in the log (and rounded to the shortest number that stays there), so
  the bracket quoted to a buyer is exactly the bracket counted here, and
  every condition is true of the batch in front of us by construction;
* a past batch only counts as "sharing the verdict" when the assistant's
  guess *and* the panel's real ``Quality+`` agree on it. The share
  quoted is therefore a share the tasting record can back up, not just
  the model agreeing with itself.

Column naming convention, the table helpers, the choice of the panel's
score column and the definition of the lab sheet all come from
:mod:`step1` / :mod:`step2`; the premium bar comes from :mod:`step4` and
the "which readings matter" fallback from :mod:`step6`. As in every
earlier step the conditions are built from the plain lab readings only:
a goal column (``Quality+``, ``Alcohol-``) is what the winemaker is
steering, never an explanation of itself.
"""

from __future__ import annotations

import math
import re

import numpy as np

import step1
import step2
import step4
import step6

# At or above this predicted panel score a batch is 'good' (premium).
GOOD_AT = step4.WORTH_THRESHOLD

# A reason nobody can remember is no reason: keep it short.
MAX_CONDITIONS = 4

# Clean enough to stop growing the rule.
TARGET_PURITY = 0.90

# A further condition must buy at least this much purity to be kept.
MIN_GAIN = 0.005

# The bracket must hold this many past batches to be worth quoting.
MIN_COVER_FRACTION = 0.02
MIN_COVER_ROWS = 10

# If the roomy bracket will not come clean, allow a tighter one.
RETRY_BELOW = 0.65
RETRY_COVER_ROWS = 5

# Smoothing, so a tiny spotless bracket does not beat a big clean one.
M_ESTIMATE = 5.0


# ---------------------------------------------------------------- wording

# Plain-English names for the readings on this cellar's lab sheet.
_GLOSSARY = {
    "fixedacidity": "fixed acidity",
    "volatileacidity": "volatile acidity",
    "citricacid": "citric acid",
    "residualsugar": "residual sugar",
    "cl": "chlorides",
    "chlorides": "chlorides",
    "freeso2": "free sulphur dioxide",
    "freesulfurdioxide": "free sulphur dioxide",
    "totalso2": "total sulphur dioxide",
    "totals02": "total sulphur dioxide",
    "totalsulfurdioxide": "total sulphur dioxide",
    "density": "density",
    "ph": "pH",
    "sulphates": "sulphates",
    "sulfates": "sulphates",
    "alcohol": "alcohol",
    "quality": "panel score",
}

_WORDS = {">=": "at or above", ">": "above", "<=": "at or below", "<": "below"}


def _key(name):
    return re.sub(r"[^0-9a-z]", "", str(name).strip().rstrip("+-").lower())


def _pretty_name(name):
    """A column name as the cellar staff would say it."""
    plain = str(name).strip().rstrip("+-").strip()
    known = _GLOSSARY.get(_key(plain))
    if known:
        return known
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", plain)
    spaced = re.sub(r"\s+", " ", spaced).strip()
    if not spaced:
        return plain
    parts = [p if p.isupper() else p.lower() for p in spaced.split(" ")]
    return " ".join(parts)


def _fmt(value):
    """A number as it would be written on a cellar board."""
    try:
        value = float(value)
    except (TypeError, ValueError):
        return str(value)
    if not math.isfinite(value):
        return str(value)
    if abs(value) < 1e15 and value == int(value):
        return str(int(value))
    return f"{value:.4g}"


def _join(parts):
    parts = list(parts)
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def _threshold(mid, low, high, value, upper):
    """Shortest number that keeps the bracket exactly as counted.

    ``low`` and ``high`` are neighbouring values seen in the log, ``mid``
    sits between them and ``value`` is this batch's reading. The returned
    threshold splits the log at the same place and the condition still
    holds for this batch.
    """
    for digits in range(0, 7):
        candidate = round(mid, digits)
        if not math.isfinite(candidate):
            continue
        if upper:
            if low <= candidate < high and value <= candidate:
                return float(candidate)
        else:
            if low < candidate <= high and value >= candidate:
                return float(candidate)
    return float(mid)


# ------------------------------------------------------------- the reasons

class _Reasoner:
    """The step 2 predictor plus everything needed to justify its calls."""

    def __init__(self, rows):
        self.rows = rows
        self.model = step2._model_for(rows)
        model = self.model

        self.names = [model.header[i] for i in model.features] if model.header else []
        self.low = float(np.min(model.y)) if model.y.size else None
        self.high = float(np.max(model.y)) if model.y.size else None

        self._guesses = {}
        self._rules = {}
        self._drivers = None

        n_rows = model.X.shape[0] if model.X.ndim == 2 else 0
        width = model.X.shape[1] if model.X.ndim == 2 else 0
        if n_rows == 0 or width == 0 or not self.names:
            self.X = np.zeros((0, 0), dtype=float)
            self.median = np.zeros(0, dtype=float)
            self.order, self.sorted_values, self.bounds = [], [], []
            self.good_true = np.zeros(0, dtype=bool)
            self.agree_good = np.zeros(0, dtype=bool)
            self.agree_poor = np.zeros(0, dtype=bool)
            self.min_cover = 1
            return

        # A copy of the log's lab sheets with blanks read as typical, so
        # a condition can be checked against every past batch.
        X = np.array(model.X, dtype=float)
        median = np.zeros(width, dtype=float)
        for c in range(width):
            column = X[:, c]
            usable = np.isfinite(column)
            value = float(np.median(column[usable])) if usable.any() else 0.0
            if not math.isfinite(value):
                value = 0.0
            X[~usable, c] = value
            median[c] = value
        self.X = X
        self.median = median

        self.order = [np.argsort(X[:, c], kind="mergesort") for c in range(width)]
        self.sorted_values = [X[self.order[c], c] for c in range(width)]
        self.bounds = []
        for c in range(width):
            xs = self.sorted_values[c]
            if xs.size < 2:
                self.bounds.append(np.zeros(0, dtype=int))
            else:
                self.bounds.append(np.flatnonzero(xs[:-1] < xs[1:]))

        # How the assistant scores the log, and how the panel really did.
        guess = model.predict_matrix(model.X)
        guess = np.asarray(guess, dtype=float).ravel()
        guess = np.where(np.isfinite(guess), guess, model.fallback)
        if self.low is not None and self.high is not None:
            guess = np.clip(guess, self.low, self.high)
        good_guess = guess >= GOOD_AT - 1e-9
        self.good_true = model.y >= GOOD_AT - 1e-9
        self.agree_good = good_guess & self.good_true
        self.agree_poor = (~good_guess) & (~self.good_true)

        self.min_cover = max(
            MIN_COVER_ROWS, int(math.floor(n_rows * MIN_COVER_FRACTION))
        )
        self.min_cover = max(1, min(self.min_cover, n_rows))

    # -------------------------------------------------------- the verdict

    def _row_key(self, row):
        model = self.model
        if row is None:
            return None
        return tuple(
            step1._number(row[i]) if i < len(row) else None for i in model.features
        )

    def guess(self, row):
        """Predicted panel score for one batch, remembered between calls."""
        model = self.model
        if row is None:
            return float(model.fallback)
        key = self._row_key(row)
        if key in self._guesses:
            return self._guesses[key]
        value = model.predict_row(row)
        if not math.isfinite(value):
            value = float(model.fallback)
        if self.low is not None and self.high is not None:
            value = min(max(value, self.low), self.high)
        value = float(value)
        self._guesses[key] = value
        return value

    def is_good(self, row):
        return self.guess(row) >= GOOD_AT - 1e-9

    # ---------------------------------------------------------- the rule

    def _values(self, row):
        """This batch's readings, feature by feature (None where blank)."""
        model = self.model
        if row is None:
            return [None] * len(self.names)
        out = []
        for idx in model.features:
            out.append(step1._number(row[idx]) if idx < len(row) else None)
        return out

    def _mask(self, conditions):
        mask = np.ones(self.X.shape[0], dtype=bool)
        for _, op, threshold, c in conditions:
            column = self.X[:, c]
            mask &= column <= threshold if op in ("<=", "<") else column >= threshold
        return mask

    def _purity(self, mask, hits):
        cover = int(np.count_nonzero(mask))
        if cover == 0:
            return 0.0, 0
        return float(np.count_nonzero(mask & hits)) / cover, cover

    def _grow(self, values, hits, min_cover, max_conditions):
        """Add conditions one at a time, purest bracket first."""
        n = self.X.shape[0]
        mask = np.ones(n, dtype=bool)
        prior = float(np.count_nonzero(hits)) / n if n else 0.0
        purity = prior
        conditions = []

        for _ in range(max_conditions):
            best = None
            for c, value in enumerate(values):
                if value is None:
                    continue
                bounds = self.bounds[c]
                if bounds.size == 0:
                    continue
                order = self.order[c]
                xs = self.sorted_values[c]
                live = mask[order]
                counts = np.cumsum(live)
                scores = np.cumsum(live & hits[order])
                total_count = float(counts[-1])
                total_score = float(scores[-1])
                if total_count < min_cover:
                    continue

                low = xs[bounds]
                high = xs[bounds + 1]
                mid = 0.5 * (low + high)
                upper = value <= mid  # which side of the split we are on
                cover = np.where(upper, counts[bounds], total_count - counts[bounds])
                share = np.where(upper, scores[bounds], total_score - scores[bounds])
                cover = cover.astype(float)
                share = share.astype(float)

                allowed = cover >= min_cover
                if not allowed.any():
                    continue
                merit = (share + M_ESTIMATE * prior) / (cover + M_ESTIMATE)
                merit = merit + 1e-9 * cover  # prefer the roomier bracket
                merit = np.where(allowed, merit, -np.inf)
                j = int(np.argmax(merit))
                if best is None or merit[j] > best[0]:
                    best = (
                        float(merit[j]),
                        c,
                        bool(upper[j]),
                        float(low[j]),
                        float(high[j]),
                        float(mid[j]),
                        float(value),
                    )

            if best is None:
                break
            _, c, upper, low, high, mid, value = best
            threshold = _threshold(mid, low, high, value, upper)
            op = "<=" if upper else ">="
            column = self.X[:, c]
            trial = mask & (column <= threshold if upper else column >= threshold)
            cover = int(np.count_nonzero(trial))
            if cover < min_cover:
                break
            fresh = float(np.count_nonzero(trial & hits)) / cover
            if conditions and fresh <= purity + MIN_GAIN:
                break

            mask, purity = trial, fresh
            conditions.append((self.names[c], op, threshold, c))
            if purity >= TARGET_PURITY:
                break

        return conditions, mask, purity

    def _prune(self, conditions, hits, min_cover):
        """Drop any condition the bracket does not actually need."""
        while len(conditions) > 1:
            base_purity, _ = self._purity(self._mask(conditions), hits)
            dropped = False
            for i in range(len(conditions)):
                trial = conditions[:i] + conditions[i + 1 :]
                purity, cover = self._purity(self._mask(trial), hits)
                if cover < min_cover:
                    continue
                if purity >= base_purity - 1e-9:
                    conditions = trial
                    dropped = True
                    break
            if not dropped:
                break
        return conditions

    def rule(self, row, good):
        """Conditions true of ``row`` whose bracket mostly agrees with it."""
        key = (self._row_key(row), bool(good))
        if key in self._rules:
            return self._rules[key]

        if self.X.shape[0] == 0 or not self.names:
            answer = ([], np.zeros(0, dtype=bool), 0.0)
            self._rules[key] = answer
            return answer

        hits = self.agree_good if good else self.agree_poor
        values = self._values(row)
        min_cover = self.min_cover

        conditions, mask, purity = self._grow(
            values, hits, min_cover, MAX_CONDITIONS
        )
        if purity < RETRY_BELOW:
            tight = max(1, min(RETRY_COVER_ROWS, min_cover))
            alt = self._grow(values, hits, tight, MAX_CONDITIONS + 1)
            if alt[2] > purity and alt[0]:
                conditions, mask, purity = alt
                min_cover = tight

        if conditions:
            conditions = self._prune(conditions, hits, min_cover)
            mask = self._mask(conditions)
            purity, _ = self._purity(mask, hits)

        answer = (conditions, mask, purity)
        self._rules[key] = answer
        return answer

    # ------------------------------------------------------- the fallback

    def drivers(self):
        """The readings the assistant leans on most, in plain English."""
        if self._drivers is None:
            try:
                names = step6.blame(self.rows, 3)
            except Exception:
                names = []
            self._drivers = [_pretty_name(n) for n in names]
        return self._drivers


# ---------------------------------------------------------------- cache

# ``verdict`` and ``why`` arrive 320 times each with the same train rows,
# so the fitted reasoner is kept between calls (identity first, then step
# 2's content fingerprint).
_cached_rows = None
_cached_print = None
_cached_reasoner = None


def _reasoner_for(rows):
    global _cached_rows, _cached_print, _cached_reasoner

    if _cached_reasoner is not None and rows is _cached_rows:
        return _cached_reasoner

    stamp = step2._fingerprint(rows)
    if _cached_reasoner is not None and stamp == _cached_print:
        _cached_rows = rows
        return _cached_reasoner

    _cached_reasoner = _Reasoner(rows)
    _cached_rows = rows
    _cached_print = stamp
    return _cached_reasoner


# ------------------------------------------------------------------- API

def verdict(train, row):
    """``'good'`` if this batch is predicted to reach a panel score of 6.

    The prediction is the step 2 model's, read from the lab sheet alone,
    so it is the same number every other part of the assistant uses.
    """
    if not train:
        return "poor"
    return "good" if _reasoner_for(train).is_good(row) else "poor"


def why(train, row):
    """Lab-reading conditions that account for this batch's verdict.

    Every condition is true of ``row``, and the past batches of the
    cellar log that meet all of them mostly carry the same verdict. The
    conditions come in the order they were found, i.e. most telling
    first, and only plain readings are used -- never a goal column.

    Returns ``(column name, operator, number)`` triples, the operator
    being one of ``'<'``, ``'<='``, ``'>'``, ``'>='``.
    """
    if not train:
        return []
    reasoner = _reasoner_for(train)
    conditions, _, _ = reasoner.rule(row, reasoner.is_good(row))
    return [(name, op, float(threshold)) for name, op, threshold, _ in conditions]


def explain(train, row):
    """The verdict and its reason, in one or two plain sentences.

    Good for both of the winemaker's requests: it says why a flagged
    batch came out poor in terms a cellar hand can check on the lab
    sheet, and it backs a premium rating with the share of past batches
    in the same bracket that the panel really did score 6 or better.
    """
    if not train:
        return (
            "There is no cellar history to compare this batch with yet, "
            "so the assistant cannot give it a verdict."
        )

    reasoner = _reasoner_for(train)
    score = reasoner.guess(row)
    good = score >= GOOD_AT - 1e-9

    if good:
        first = (
            "This batch rates premium: from its lab sheet alone the assistant "
            "expects a panel score of about {0}, at or above the 6 we call "
            "premium.".format(_fmt(round(score, 1)))
        )
    else:
        first = (
            "This batch comes out poor: from its lab sheet alone the assistant "
            "expects a panel score of about {0}, short of the 6 a batch needs."
            .format(_fmt(round(score, 1)))
        )

    conditions, mask, _ = reasoner.rule(row, good)
    values = reasoner._values(row)

    phrases = []
    for name, op, threshold, c in conditions:
        pretty = _pretty_name(name)
        words = _WORDS.get(op, op)
        value = values[c]
        reading = _fmt(value) if value is not None else None
        median = reasoner.median[c] if c < len(reasoner.median) else None
        side = None
        if value is not None and median is not None:
            if op in (">=", ">") and value > median:
                side = "high"
            elif op in ("<=", "<") and value < median:
                side = "low"
        if reading is None:
            phrases.append("{0} {1} {2}".format(pretty, words, _fmt(threshold)))
        elif side:
            phrases.append(
                "{0} {1} ({2}, {3} {4})".format(
                    side, pretty, reading, words, _fmt(threshold)
                )
            )
        else:
            phrases.append(
                "{0} of {1} ({2} {3})".format(
                    pretty, reading, words, _fmt(threshold)
                )
            )

    cover = int(np.count_nonzero(mask)) if getattr(mask, "size", 0) else 0
    if phrases and cover:
        share = float(np.count_nonzero(mask & reasoner.good_true)) / cover
        if not good:
            share = 1.0 - share
        outcome = "6 or better" if good else "below 6"
        second = (
            "What puts it there is {0}: of the {1} past batches in the cellar "
            "log that match on those readings, {2}% scored {3}.".format(
                _join(phrases), cover, int(round(100.0 * share)), outcome
            )
        )
    else:
        drivers = reasoner.drivers()
        if drivers:
            second = (
                "No single reading stands out on this lab sheet, so the verdict "
                "rests on the readings the assistant leans on most ({0}), on all "
                "of which this batch sits close to the cellar average.".format(
                    _join(drivers)
                )
            )
        else:
            second = (
                "No single reading stands out on this lab sheet, so the verdict "
                "simply follows the cellar's usual outcome for batches like it."
            )

    return first + " " + second
