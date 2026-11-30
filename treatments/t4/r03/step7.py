"""
step7.py -- Saying it out loud: why this batch is poor, why that one is premium.

The winemaker's two closing requests, both about a *single* batch rather
than about the cellar as a whole:

    "This batch was flagged as poor.  Explain why in words my cellar staff
     will understand."

    "If a buyer asks why we rated this batch premium, give me a short
     reason I can defend."

Answered by:

    verdict(train, row) -> 'good' | 'poor'
    why(train, row)     -> [(column name, operator, number), ...]
    explain(train, row) -> one or two plain-English sentences

Data convention is step1's: rows[0] is the header, rows[1:] are numbers,
"+" marks a goal to maximize, "-" one to minimize.  Everything that the
earlier steps already know how to do is imported, not rewritten: header
parsing and the "is this a number?" test from step1, the score column, the
feature list, the median blank-filling, the row-to-vector step and the
cached forest from step2, and the premium line itself (a predicted
Quality+ of 6) from step4 -- so a batch called 'good' here is exactly a
batch step4.worth would have sent to the panel.

Where step6 stops and this file starts
--------------------------------------
step6 answers the cellar-wide questions -- which readings decide a score,
what ails the poor batches in general -- and deliberately refuses to name
a goal column, because "lower the alcohol" is advice about the scoreboard
rather than about the wine.  This file is doing something different: it is
*describing one batch as it stands*, not prescribing a change.  "Its
alcohol is below 10.4" is a fact off the lab sheet that any cellar hand
can check and any buyer can audit, so the readings available to a reason
here are step2's: the whole sheet except the score the panel has yet to
award.  No condition can ever mention Quality+ itself, which is what would
actually make the reason circular.

What makes a reason a reason
----------------------------
`why` returns a short conjunction of threshold conditions -- an "anchor"
-- chosen so that:

  * every condition is literally true of ROW, so staff can check it
    against the batch in front of them;
  * the training batches satisfying all of them *mostly* landed on ROW's
    side of the premium line, so the reason is a claim about the cellar's
    history and not about this one batch;
  * at least a handful of training batches satisfy them, so "mostly" is
    measured on real evidence rather than on one lucky neighbour;
  * there are at most three of them, with round numbers, because a reason
    nobody can repeat from memory is not usable at a tasting table.

The conditions are grown greedily: start with the whole cellar, and each
round add the single threshold that most raises the share of covered
batches agreeing with ROW's verdict.  Growing stops as soon as the share
clears 90%, or at three conditions, or when nothing left improves it.  If
the best reason available still does not have a clear majority behind it,
`why` returns nothing and `explain` says so -- an honest "this batch is
unlike anything we have tasted" beats a confident-sounding rule.

Training batches are labelled by the panel's own numbers, not by the
model's opinion of them.  The forest has memorized the training rows, so
asking it to grade them would be asking it to agree with itself; and a
buyer who wants to check "nineteen of our twenty-one batches like this one
scored 6 or better" can be handed twenty-one panel sheets.

Speed
-----
`verdict` is one cached-forest prediction (step2 fits once per training
set).  `why` is pure numpy over a precomputed matrix: about 200 candidate
thresholds x three rounds of boolean masking over ~1,000 batches, a few
milliseconds.  320 of each, plus a handful of `explain` calls, finish in a
couple of seconds on top of step2's single fit -- comfortably inside the
90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

import step1
import step2
import step4


# --- the winemaker's line --------------------------------------------------

# Borrowed from step4 so there is exactly one definition of "premium" in
# the whole assistant: a predicted Quality+ of 6 or better.
PREMIUM = step4.WORTH_THRESHOLD

# --- what counts as a usable reason ---------------------------------------

MAX_CONDITIONS = 3          # a reason has to be repeatable from memory
TARGET_PRECISION = 0.90     # stop growing once the reason is this clean
ACCEPT_PRECISION = 0.60     # below a clear majority, say nothing instead
MIN_SUPPORT = 5             # fewest training batches "mostly" may rest on
MIN_SUPPORT_SHARE = 0.01    # ...or 1% of them, whichever is larger

# Candidate thresholds: the 5th, 10th, ... 95th percentile of each reading.
# Deciles alone are too coarse for the tails, where the poor batches live.
QUANTILES = tuple(round(0.05 * i, 2) for i in range(1, 20))

SIG_FIGS = 3                # round numbers, so staff can remember them
EPS = 1e-9

# One prepared cellar per training set; `verdict`/`why`/`explain` on 320
# test batches all share it.
_CACHE = {}
_CACHE_LIMIT = 2


# ---------------------------------------------------------------------------
# the cellar, prepared once
# ---------------------------------------------------------------------------

def _knowledge(train):
    """Everything the reason-finder needs, computed once per training set.

    Returns a dict holding the training feature matrix (step2's columns,
    step2's median fills), each batch's true side of the premium line, and
    the candidate thresholds per reading.  None when there is nothing to
    explain from.
    """
    bundle = step2._fit(train)
    if bundle is None:
        return None

    X = bundle.get("X")
    y = bundle.get("y")
    if X is None or y is None or len(y) < 2:
        return None

    signature = bundle["signature"]
    cached = _CACHE.get(signature)
    if cached is not None:
        return cached

    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float)

    columns = [np.ascontiguousarray(X[:, slot]) for slot in range(X.shape[1])]
    cuts = []
    for column in columns:
        if len(column) == 0:
            cuts.append(np.zeros(0, dtype=float))
            continue
        raw = np.quantile(column, QUANTILES)
        cuts.append(np.unique(np.asarray(raw, dtype=float)))

    know = {
        "signature": signature,
        "names": bundle["names"],
        "target": bundle["target"],
        "features": bundle["features"],
        "fills": bundle["fills"],
        "X": X,
        "y": y,
        "columns": columns,
        "cuts": cuts,
        # True = the panel actually put this batch at or above the line.
        "labels": y >= PREMIUM,
        "min_support": max(MIN_SUPPORT,
                           int(math.ceil(MIN_SUPPORT_SHARE * len(y)))),
    }

    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[signature] = know
    return know


# ---------------------------------------------------------------------------
# round numbers
# ---------------------------------------------------------------------------

def _round_toward(value, down):
    """Round to SIG_FIGS significant figures, always in the safe direction.

    A lower bound is rounded down and an upper bound up, so the prettier
    number still holds for the batch being explained -- a reason that has
    been rounded into being false is worse than an ugly one.
    """
    value = float(value)
    if value == 0.0 or not math.isfinite(value):
        return 0.0
    magnitude = math.floor(math.log10(abs(value)))
    scale = 10.0 ** (SIG_FIGS - 1 - magnitude)
    scaled = value * scale
    stepped = math.floor(scaled) if down else math.ceil(scaled)
    return round(stepped / scale, 10)


# ---------------------------------------------------------------------------
# verdict
# ---------------------------------------------------------------------------

def verdict(train, row):
    """'good' if this batch's predicted Quality+ is 6 or more, else 'poor'.

    The prediction is step2's -- the same forest, the same features, the
    same cached fit -- so the verdict agrees with step2.guess and with
    step4.worth by construction.  The batch's own Quality+ cell is never
    an input, so a test row that still carries its true score cannot grade
    itself.
    """
    return "good" if step2.guess(train, row) >= PREMIUM else "poor"


# ---------------------------------------------------------------------------
# the reason
# ---------------------------------------------------------------------------

def _available_slots(know, row):
    """Feature positions whose reading this batch actually has.

    A blank reading is filled with the training median for prediction, but
    it cannot be part of a reason: nobody can check "its chlorides are
    above 0.07" on a batch whose chlorides were never measured.
    """
    slots = []
    for slot, index in enumerate(know["features"]):
        if index < len(row) and step1._is_number(row[index]):
            slots.append(slot)
    return slots


def _rule(train, row):
    """Grow a short conjunction of conditions that all hold for `row`.

    Returns a dict with the conditions, the share of covered training
    batches agreeing with ROW's verdict, that count, and the cellar-wide
    base rate for comparison.  None when there is nothing to explain from.
    """
    know = _knowledge(train)
    if know is None:
        return None

    call = verdict(train, row)
    want = call == "good"

    labels = know["labels"]
    n = len(labels)
    covered = np.ones(n, dtype=bool)
    base_rate = float(np.mean(labels == want)) if n else 0.0

    slots = _available_slots(know, row)
    vector = step2._vector(row, know["features"], know["fills"])

    conditions = []
    precision = base_rate
    support = n
    hits = int(np.count_nonzero(labels == want))
    min_support = know["min_support"]

    while len(conditions) < MAX_CONDITIONS:
        if conditions and precision >= TARGET_PRECISION:
            break

        best = None
        for slot in slots:
            value = float(vector[slot])
            column = know["columns"][slot]
            for raw in know["cuts"][slot]:
                raw = float(raw)

                candidates = []
                if raw <= value:                       # a lower bound
                    threshold = _round_toward(raw, down=True)
                    if threshold < value:
                        candidates.append((">", threshold, column > threshold))
                    else:
                        candidates.append((">=", threshold, column >= threshold))
                if raw >= value:                       # an upper bound
                    threshold = _round_toward(raw, down=False)
                    if threshold > value:
                        candidates.append(("<", threshold, column < threshold))
                    else:
                        candidates.append(("<=", threshold, column <= threshold))

                for operator, threshold, holds in candidates:
                    mask = covered & holds
                    count = int(np.count_nonzero(mask))
                    if count < min_support:
                        continue
                    agree = int(np.count_nonzero(labels[mask] == want))
                    share = agree / count
                    if share <= precision + EPS:
                        continue                        # no real improvement
                    key = (share, count, -slot)
                    if best is None or key > best[0]:
                        best = (key, slot, operator, threshold,
                                mask, count, agree, share)

        if best is None:
            break

        _key, slot, operator, threshold, mask, count, agree, share = best
        conditions.append((know["names"][know["features"][slot]],
                           operator, float(threshold)))
        covered, support, hits, precision = mask, count, agree, share

    if not conditions or precision < ACCEPT_PRECISION:
        return {
            "verdict": call,
            "score": step2.guess(train, row),
            "conditions": [],
            "precision": precision if conditions else base_rate,
            "support": support if conditions else n,
            "hits": hits if conditions else int(np.count_nonzero(labels == want)),
            "base_rate": base_rate,
        }

    return {
        "verdict": call,
        "score": step2.guess(train, row),
        "conditions": conditions,
        "precision": precision,
        "support": support,
        "hits": hits,
        "base_rate": base_rate,
    }


def why(train, row):
    """The conditions behind this batch's verdict, strongest reason first.

    Each entry is (column name, operator, number) with the operator one of
    '<', '<=', '>', '>='.  Every condition is true of `row`, and the
    training batches satisfying all of them mostly landed on the same side
    of the premium line as `row`.

    An empty list means the honest thing: no short, well-supported reason
    separates this batch from the rest of the cellar.
    """
    rule = _rule(train, row)
    if rule is None:
        return []
    return [(name, operator, number) for name, operator, number
            in rule["conditions"]]


# ---------------------------------------------------------------------------
# plain English
# ---------------------------------------------------------------------------

# Cosmetic only: how the cellar says these column names out loud.  Matched
# on the suffix-stripped name, case-insensitively; anything unrecognized is
# simply tidied up rather than renamed.
_SPOKEN = {
    "ph": "pH",
    "cl": "chlorides",
    "freeso2": "free SO2",
    "totalso2": "total SO2",
    "totals02": "total SO2",
}

# Glued-together words to prise apart, longest first.
_WORDS = ("sulphates", "sulfates", "chlorides", "acidity", "alcohol",
          "density", "quality", "sugar", "acid")


def _spoken(name):
    """A column name as a cellar hand would say it."""
    text = str(name).strip()
    while text and text[-1] in "+-":
        text = text[:-1]
    text = text.strip()
    if not text:
        return "that reading"

    key = text.lower().replace(" ", "")
    if key in _SPOKEN:
        return _SPOKEN[key]

    # Split camel case: "FreeSO2" -> "Free SO2".
    pieces = []
    for i, char in enumerate(text):
        if i and char.isupper() and (text[i - 1].islower() or text[i - 1].isdigit()):
            pieces.append(" ")
        pieces.append(char)
    text = "".join(pieces)

    # Split a glued trailing word: "Volatileacidity" -> "Volatile acidity".
    for word in _WORDS:
        lowered = text.lower()
        if lowered.endswith(word) and len(text) > len(word):
            head = text[:-len(word)]
            if head and not head.endswith(" "):
                text = head + " " + text[-len(word):]
            break

    # Lowercase ordinary words, leave acronyms (SO2, CL, pH) alone.
    tokens = []
    for token in text.split():
        if len(token) > 1 and token[1:].islower():
            tokens.append(token.lower())
        else:
            tokens.append(token)
    return " ".join(tokens)


_PHRASING = {">": "above", ">=": "at least", "<": "below", "<=": "at most"}


def _condition_phrase(condition):
    """'its volatile acidity is above 0.64'."""
    name, operator, number = condition
    return "its {} is {} {:g}".format(_spoken(name),
                                      _PHRASING.get(operator, operator),
                                      float(number))


def _join(phrases):
    """Join phrases the way a person would: 'a', 'a and b', 'a, b and c'."""
    phrases = list(phrases)
    if not phrases:
        return ""
    if len(phrases) == 1:
        return phrases[0]
    return ", ".join(phrases[:-1]) + " and " + phrases[-1]


def explain(train, row):
    """The verdict and the reason for it, in one or two plain sentences.

    Written to be read aloud in the cellar and quoted to a buyer: the
    expected panel score, which side of the premium line it falls on, the
    handful of readings that put it there, and how the cellar's own past
    batches with those readings actually scored.
    """
    rule = _rule(train, row)

    if rule is None:
        return ("No scored batches to compare this one against, so there is "
                "nothing to explain yet.")

    call = rule["verdict"]
    score = float(rule["score"])
    conditions = rule["conditions"]

    headline = ("Premium: we expect the panel to score this batch about "
                "{:.1f}, at or above the {:g} we call premium."
                if call == "good" else
                "Poor: we expect the panel to score this batch about {:.1f}, "
                "under the {:g} we call premium.").format(score, PREMIUM)

    if not conditions:
        return (headline + " Nothing in the cellar's history looks enough "
                "like it to give a short reason -- this batch is unlike "
                "anything we have tasted, so judge it on the lab sheet "
                "itself.")

    reason = _join(_condition_phrase(condition) for condition in conditions)
    share = rule["precision"]
    hits = rule["hits"]
    support = rule["support"]

    if call == "good":
        return (headline + " We can stand behind that because {} -- {:.0%} "
                "of our past batches like that ({} of {}) scored {:g} or "
                "better.".format(reason, share, hits, support, PREMIUM))

    return (headline + " It is flagged poor because {} -- {:.0%} of our past "
            "batches like that ({} of {}) came in under {:g}."
            .format(reason, share, hits, support, PREMIUM))


# ---------------------------------------------------------------------------
# convenience: the evidence behind one explanation
# ---------------------------------------------------------------------------

def evidence(train, row):
    """Everything `explain` was read off, for a winemaker who asks why.

    A dict: the verdict, the predicted score, the conditions, the share of
    matching training batches that agreed with the verdict, how many
    matched, and the cellar-wide base rate that share has to beat.  Purely
    descriptive; `verdict` and `why` do not depend on it.
    """
    rule = _rule(train, row)
    if rule is None:
        return {"verdict": "poor", "conditions": [], "reason": "nothing learned yet"}
    return {
        "verdict": rule["verdict"],
        "score": float(rule["score"]),
        "conditions": list(rule["conditions"]),
        "agreement": float(rule["precision"]),
        "matching_batches": int(rule["support"]),
        "agreeing_batches": int(rule["hits"]),
        "cellar_base_rate": float(rule["base_rate"]),
        "sentence": explain(train, row),
    }


# ---------------------------------------------------------------------------
# demo / sanity check -- mirrors the stated workload
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.load_csv(sys.argv[1])
        names, _goals = step1._split_header(table[0])
        target = step2._target_index(names)

        body = table[1:]
        cut = int(len(body) * 0.8)
        train = [table[0]] + body[:cut]
        test = [table[0]] + body[cut:]

        started = time.time()

        print("Trained on {} batches, explaining {}.\n"
              .format(len(train) - 1, len(test) - 1))

        calls = 0
        agreed = 0
        reasoned = 0
        condition_total = 0
        precision_total = 0.0
        poor = []
        good = []

        for row in test[1:]:
            call = verdict(train, row)
            conditions = why(train, row)
            calls += 1

            if target is not None and step1._is_number(row[target]):
                actual = "good" if float(row[target]) >= PREMIUM else "poor"
                if actual == call:
                    agreed += 1

            if conditions:
                reasoned += 1
                condition_total += len(conditions)
                rule = _rule(train, row)
                precision_total += rule["precision"]

                # every condition must really hold for the batch
                for name, operator, number in conditions:
                    index = names.index(name)
                    value = float(row[index])
                    ok = {">": value > number, ">=": value >= number,
                          "<": value < number, "<=": value <= number}[operator]
                    assert ok, (name, operator, number, value)

            if call == "poor" and len(poor) < 2:
                poor.append(row)
            if call == "good" and len(good) < 2:
                good.append(row)

        print("verdict:")
        print("  batches judged            : {}".format(calls))
        print("  agrees with the panel     : {:.1%}".format(agreed / max(1, calls)))
        print("\nwhy:")
        print("  batches with a reason     : {} of {}".format(reasoned, calls))
        print("  conditions per reason     : {:.2f}"
              .format(condition_total / max(1, reasoned)))
        print("  past batches agreeing     : {:.1%}"
              .format(precision_total / max(1, reasoned)))

        print("\nexplain -- flagged poor:")
        for row in poor:
            print("  " + explain(train, row))
        print("\nexplain -- rated premium:")
        for row in good:
            print("  " + explain(train, row))

        print("\nwhole split took {:.1f} seconds".format(time.time() - started))
    else:
        print(__doc__)
