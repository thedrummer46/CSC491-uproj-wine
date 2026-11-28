"""Step 7 of the winemaker's assistant.

Answers the two requests that come up once a verdict has been reached and
somebody has to be told *why*:

  verdict(train, row)  -- "good or poor?"
  why(train, row)      -- the handful of lab-sheet conditions that make the
                          case: every one is true of this batch, and the past
                          batches that meet all of them mostly got the same
                          verdict
  explain(train, row)  -- the same thing in a sentence or two the cellar
                          staff, or a buyer, will understand

The verdict is step 2's model of the cellar -- the same nearest-past-batches
prediction used by steps 3 and 4 -- held against step 4's own cut-off, so
"good" here means exactly what "worth the panel's time" means there: a
predicted ``Quality+`` of 6 or better.  Nothing is re-fitted; ``step2.guess``
builds its model once per train table and caches it.

What may be quoted as a reason.  Anything the lab sheet already shows before
the panel sits -- that is step 2's ``_evidence_indices``, so the plain
readings plus other declared goals such as ``Alcohol-``, and never the
panel's own ``Quality+`` column.  Quoting the score back as the reason for
the score would explain nothing.  Columns are read with step 6's
``_aligned``, so a gap is filled with the column's typical value and every
reading stays lined up with the same list of batches.

How the reason is found.  A rule is grown one condition at a time, starting
from the whole cellar: at each step we take whichever condition -- a
quantile cut-point of one reading, in whichever direction is true of this
batch -- leaves the purest group of past batches that still agrees with this
batch's verdict, provided the group stays big enough to mean something.  We
stop as soon as the group is clearly of one mind, or after a few conditions,
so the staff get two or three things to look at rather than a decision tree.
Membership of each candidate group is kept as a bit per past batch, so
growing a rule is a handful of machine-word operations and 320 batches are
explained in well under a second.

Plain Python 3, standard library only.
"""

import re

import step2
import step4
from step1 import _classify, _number, _split
from step2 import _evidence_indices, _target_index
from step6 import _aligned

# A batch is "good" at this predicted score or better -- step 4's threshold,
# with step 4's slack, so a prediction of exactly 6 is never lost to float
# noise and the two steps can never disagree.
THRESHOLD = step4.WORTH_THRESHOLD
TOL = step4.WORTH_TOL

# Candidate thresholds per reading: the cut-points of this many quantiles.
CUTS = 10

# A rule is pure enough to stop at this share of agreeing past batches.
PURE_ENOUGH = 0.80

# Below this share the group is not even of one mind, so keep going.
MAJORITY = 0.50

# Conditions a normal explanation may carry, and the hard ceiling used when
# the group has not reached a majority yet.
MAX_CONDITIONS = 3
HARD_MAX = 5

# A group this small (or this small a share of the cellar) proves nothing.
MIN_ROWS = 10
MIN_SHARE = 0.01

_TINY = step2._TINY

if hasattr(int, "bit_count"):
    def _ones(mask):
        return mask.bit_count()
else:  # Python < 3.10
    def _ones(mask):
        return bin(mask).count("1")


# ------------------------------------------------------------ plain English

# Readings whose header name is an abbreviation rather than run-together words.
_SPELLED = {
    "cl": "chlorides",
    "ph": "pH",
    "so2": "sulphur dioxide",
    "freeso2": "free sulphur dioxide",
    "freeso02": "free sulphur dioxide",
    "frees02": "free sulphur dioxide",
    "totalso2": "total sulphur dioxide",
    "totalso02": "total sulphur dioxide",
    "totals02": "total sulphur dioxide",
}

# Words that get stuck onto the end of a header name without a separator.
_TAILS = ("acidity", "acid", "sugar", "dioxide", "alcohol", "sulphates")


def _readable(name):
    """A column name as the cellar staff would say it out loud."""
    text = str(name).strip().rstrip("+-").strip()
    if not text:
        return "this reading"
    key = text.lower().replace(" ", "").replace("_", "").replace("-", "")
    if key in _SPELLED:
        return _SPELLED[key]
    for tail in _TAILS:
        if key.endswith(tail) and len(key) > len(tail):
            return key[:-len(tail)] + " " + tail
    spaced = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", text)
    return spaced if spaced.isupper() else spaced.lower()


def _pretty(value):
    """A number written the way it would be read off a lab sheet."""
    if abs(value - round(value)) <= 1e-9:
        return str(int(round(value)))
    text = "%.4g" % value
    if "e" in text or "E" in text:
        text = "%.6f" % value
        text = text.rstrip("0").rstrip(".")
    return text


def _phrase(name, op, value):
    """One condition as a clause: "alcohol is at least 11.4"."""
    word = {"<": "below", "<=": "at most", ">": "above", ">=": "at least"}[op]
    return "%s is %s %s" % (_readable(name), word, _pretty(value))


def _clauses(conditions):
    """The conditions joined into one readable list."""
    parts = [_phrase(name, op, value) for name, op, value in conditions]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


# ------------------------------------------------------- reading the cellar

def _cut_points(values):
    """Quantile cut-points of one reading, low to high, duplicates dropped."""
    n = len(values)
    if n < 2:
        return []
    ordered = sorted(values)
    if ordered[-1] - ordered[0] <= _TINY:
        return []
    out = []
    for i in range(1, CUTS):
        t = ordered[(i * n) // CUTS]
        if not out or t > out[-1]:
            out.append(t)
    return out


def _build(train):
    """Everything the explanations need from the training table, read once."""
    header, rows = _split(train)
    goals, _ = _classify(header)
    target = _target_index(header, goals)

    # Only batches the panel has actually scored can back up a reason.
    data, scores = [], []
    for row in rows:
        y = _number(row[target]) if target < len(row) else None
        if y is None:
            continue
        data.append(row)
        scores.append(y)

    n = len(data)
    good = 0
    for i, y in enumerate(scores):
        if y >= THRESHOLD - TOL:
            good |= 1 << i

    columns = []
    for index in _evidence_indices(header, goals, target):
        values = _aligned(data, index) if data else []
        cuts = _cut_points(values)
        if not cuts:
            continue  # a reading that never varies can explain nothing
        geq, leq = [], []
        for t in cuts:
            above = 0
            below = 0
            for i, v in enumerate(values):
                if v >= t:
                    above |= 1 << i
                if v <= t:
                    below |= 1 << i
            geq.append(above)
            leq.append(below)
        columns.append({
            "index": index,
            "name": header[index],
            "cuts": cuts,
            "geq": geq,
            "leq": leq,
        })

    floor = max(MIN_ROWS, int(n * MIN_SHARE))
    return {
        "n": n,
        "all": (1 << n) - 1,
        "good": good,
        "columns": columns,
        "min_support": max(1, min(n, floor)) if n else 0,
        "reasons": {},
    }


# verdict() and why() are each called once per test batch with the same train
# table, so the table is read once and every answer is kept.
_CACHE = {}


def _context(train):
    key = (id(train), len(train))
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is train:
        return hit[1]
    if len(_CACHE) > 4:
        _CACHE.clear()
    ctx = _build(train)
    _CACHE[key] = (train, ctx)
    return ctx


# --------------------------------------------------------- growing the rule

def _rule(ctx, row, want_good):
    """(conditions, group size, share agreeing) for one batch.

    The conditions are grown greedily and every one of them is true of
    ``row`` by construction: a cut-point is only ever used in the direction
    this batch actually sits on.
    """
    n = ctx["n"]
    if not n or not ctx["columns"]:
        return [], n, 0.0

    agree = ctx["good"] if want_good else ctx["all"] ^ ctx["good"]
    current = ctx["all"]
    support = n
    purity = _ones(current & agree) / float(support)

    conditions = []
    used = set()
    floor = ctx["min_support"]

    while purity < PURE_ENOUGH:
        limit = MAX_CONDITIONS if purity > MAJORITY else HARD_MAX
        if len(conditions) >= limit:
            break

        best = None
        for column in ctx["columns"]:
            index = column["index"]
            v = _number(row[index]) if index < len(row) else None
            if v is None:
                continue  # cannot promise a condition on a blank cell
            for j, t in enumerate(column["cuts"]):
                for op, mask in ((">=", column["geq"][j]) if v >= t else (),):
                    pass  # placeholder removed below
                options = []
                if v >= t:
                    options.append((">=", column["geq"][j]))
                if v <= t:
                    options.append(("<=", column["leq"][j]))
                for op, mask in options:
                    if (index, op) in used:
                        continue
                    group = current & mask
                    size = _ones(group)
                    if size < floor or size >= support:
                        continue  # too small to mean anything, or no narrowing
                    share = _ones(group & agree) / float(size)
                    if conditions and share <= purity + _TINY:
                        continue  # buys nothing the rule did not already say
                    score = (share, size)
                    if best is None or score > best[0]:
                        best = (score, index, column["name"], op, t,
                                group, size, share)

        if best is None:
            break
        _score, index, name, op, t, group, size, share = best
        conditions.append((name, op, t))
        used.add((index, op))
        current, support, purity = group, size, share

    return conditions, support, purity


def _reason(train, row):
    """The verdict and the case for it, computed once per batch."""
    ctx = _context(train)
    try:
        key = tuple(row)
    except TypeError:
        key = None
    if key is not None:
        hit = ctx["reasons"].get(key)
        if hit is not None:
            return hit

    score = float(step2.guess(train, row))
    good = score >= THRESHOLD - TOL
    conditions, support, purity = _rule(ctx, row, good)
    answer = {
        "verdict": "good" if good else "poor",
        "score": score,
        "conditions": conditions,
        "support": support,
        "purity": purity,
    }
    if key is not None:
        ctx["reasons"][key] = answer
    return answer


# ------------------------------------------------------------- the three asks

def verdict(train, row):
    """``'good'`` when we expect the panel to score this batch 6 or better.

    The expected score is step 2's nearest-past-batches prediction and the
    cut-off is step 4's, so this never disagrees with the rest of the
    assistant about whether a batch is worth the panel's time.
    """
    return _reason(train, row)["verdict"]


def why(train, row):
    """The lab-sheet conditions that make the case for this batch's verdict.

    Each entry is ``(column name, operator, number)`` with the operator one
    of ``'<'``, ``'<='``, ``'>'``, ``'>='``, and the column name exactly as
    it appears in the header.  Every condition is true of ``row``, and the
    past batches that satisfy all of them mostly got the same verdict.  An
    empty list is the honest answer when no reading on the sheet sets this
    batch apart.
    """
    return [tuple(c) for c in _reason(train, row)["conditions"]]


def explain(train, row):
    """The verdict and its reason, in a sentence or two of plain English."""
    answer = _reason(train, row)
    good = answer["verdict"] == "good"
    score = answer["score"]
    conditions = answer["conditions"]

    if good:
        head = ("We rate this batch premium: the score we expect from the "
                "panel is about %s, which is 6 or better."
                % _pretty(round(score, 1)))
    else:
        head = ("This batch reads poor: the score we expect from the panel "
                "is about %s, short of 6." % _pretty(round(score, 1)))

    if not conditions:
        tail = (" Nothing on the lab sheet singles it out -- it simply reads "
                "like the batches that usually score this way.")
        return head + tail

    lead = "The case for it" if good else "What is pulling it down"
    tail = " %s: %s." % (lead, _clauses(conditions))

    support = answer["support"]
    purity = answer["purity"]
    if support:
        tail += (" Of the %d past batches on the books that match that, %d%% "
                 "scored %s." % (support, int(round(purity * 100)),
                                 "6 or better" if good else "below 6"))
    return head + tail
