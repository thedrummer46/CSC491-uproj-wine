"""Step 7 of the winemaker's assistant.

The last two requests, and both of them are about words rather than
numbers:

  "This batch was flagged as poor.  Explain why in words my cellar staff
   will understand."                                 -> explain(train, row)

  "If a buyer asks why we rated this batch premium, give me a short
   reason I can defend."                             -> explain(train, row)

and the two parts that sentence is built out of:

  verdict(train, row)  -- 'good' if the batch is expected to score 6 or
                          more from the panel, 'poor' if not
  why(train, row)      -- the handful of lab-sheet conditions that put it
                          in that camp, as (column, operator, number)

Input convention (same as steps 1-6)
------------------------------------
`train` is a list of lists.  train[0] is the header (strings); every
later row holds numbers.  A column name ending in '+' is a goal to
maximize, one ending in '-' is a goal to minimize, anything else is a
lab reading.  `row` is one batch in the same column order; only its
readings are looked at, never its goal cells, since Quality+ is the
thing being judged.

What the explanation is, and what it is not
-------------------------------------------
why() returns a conjunction -- a short list of conditions, every one of
which is true of this batch -- chosen so that the past batches meeting
all of them mostly landed on the same side of 6 as this batch is
predicted to.  It is a rule the cellar can read off a lab sheet and a
buyer can check against the records:

    [('Volatileacidity', '>=', 0.6), ('Alcohol-', '<=', 10.4)]

    "volatile acidity 0.6 or more and alcohol 10.4 or under -- of the
     past batches like that, 84% came in below 6"

That is a defensible claim about the cellar's own record, not a claim
about cause.  It does not say raising the alcohol would rescue the
batch; it says batches that read like this one have a track record, and
here it is, with the count behind it.

The conditions are picked greedily: the one condition that leaves the
purest pocket of past batches around this one, then the condition that
purifies that pocket most on top of it, and so on, stopping at three
conditions or as soon as the pocket is clean enough.  Every pocket is
held to a minimum number of past batches, because a rule backed by four
barrels is not a reason anyone should defend.  Thresholds are snapped to
round numbers off the column's own scale, so the staff get "volatile
acidity 0.6 or more", not "0.5950000000000001 or more".

The past batches are labelled by the score the panel actually gave them,
which is both the honest thing to quote to a buyer and -- because a
training batch is its own nearest neighbour -- all but identical to the
verdict this module would give them.

Cost
----
Everything derived from one train list is built once and cached on it:
the labels and, for each reading, a bitmask of the batches on each side
of each candidate threshold.  A rule is then grown with a few hundred
big-integer AND/popcount operations, so the 320 why() calls cost far
less than the 320 verdict() calls they sit beside (each of those is one
scan of the training rows, as in step 2).  A full split runs in a couple
of seconds.  Only the Python standard library is used.
"""

import math
import sys
import time

import step1
import step2

# The bar the panel's score has to clear for a batch to be 'good'.
GOOD_AT = 6.0

# A reason longer than this stops being a reason anyone can hold in mind.
MAX_CONDITIONS = 3

# Once the pocket of past batches around this one agrees this strongly,
# further conditions only make the sentence longer.
TARGET_PURITY = 0.80

# No rule may rest on fewer past batches than this: a pocket of five
# barrels is a coincidence, not a track record.
MIN_SUPPORT = 10
MIN_SUPPORT_FRACTION = 0.02

# Candidate thresholds per reading, taken at even quantiles of its own
# values and then snapped to round numbers.
CUTS = 9

# Below this many scored batches there is no record to appeal to.
MIN_ROWS = 10

_EPS = 1e-9

_OPWORDS = {">=": "at least", ">": "above", "<=": "at most", "<": "below"}

# Lab-sheet names as the cellar says them out loud.
_PRETTY = {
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
    "alcohol": "alcohol",
    "quality": "quality",
}


if hasattr(int, "bit_count"):
    def _popcount(x):
        return x.bit_count()
else:                                      # Python 3.9 and earlier
    def _popcount(x):
        return bin(x).count("1")


# ------------------------------------------------------------- round numbers --

def _step_size(span):
    """A round step to snap thresholds to, about a fortieth of the spread.

    One, two or five times a power of ten, so the numbers that reach the
    cellar floor are the kind a person reads off a sheet.
    """
    if span <= 0.0:
        return 0.0
    raw = span / 40.0
    exp = math.floor(math.log10(raw))
    base = 10.0 ** exp
    for mult in (1.0, 2.0, 5.0):
        if raw <= mult * base:
            return mult * base
    return 10.0 * base


def _decimals(step):
    """How many decimals a number on this step needs."""
    if step <= 0.0:
        return 3
    d = -int(math.floor(math.log10(step)))
    if d < 0:
        d = 0
    return min(d + 1, 6)


def _snap(value, step):
    """`value` moved to the nearest round number on `step`."""
    if step <= 0.0:
        return round(value, 6)
    return round(round(value / step) * step, _decimals(step))


def _fmt(x):
    """A number as the cellar would write it."""
    if abs(x - round(x)) < 1e-9:
        return "%d" % int(round(x))
    s = "%.6f" % x
    s = s.rstrip("0").rstrip(".")
    return s


def _pretty(name):
    """A column name in plain words."""
    bare = str(name).strip().rstrip("+-").strip()
    key = bare.lower().replace(" ", "").replace("_", "")
    if key in _PRETTY:
        return _PRETTY[key]
    # unknown header: split runs of capitals off and lower-case the rest
    out = []
    for pos, ch in enumerate(bare):
        if ch.isupper() and pos and not bare[pos - 1].isupper():
            out.append(" ")
        out.append(ch)
    text = "".join(out).strip()
    return text if text.isupper() else text.lower()


def _join(parts):
    """'a', 'a and b', or 'a, b and c'."""
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


# -------------------------------------------------------------------- frame --

class _Frame(object):
    """Everything derived from one set of training rows."""

    __slots__ = ("ok", "header", "target", "rows", "n", "all", "good", "poor",
                 "cands", "support")


def _build(train):
    """Labels and candidate conditions, as bitmasks over the training rows."""
    frame = _Frame()
    frame.ok = False
    frame.header = []
    frame.target = None
    frame.rows = []
    frame.n = 0
    frame.all = 0
    frame.good = 0
    frame.poor = 0
    frame.cands = []
    frame.support = MIN_SUPPORT

    if not train or len(train) < 2:
        return frame

    header = [str(s).strip() for s in train[0]]
    goals, readings = step1._split_columns(header)
    target = step2._target_index(header, goals)
    frame.header = header
    frame.target = target
    if target is None or not readings:
        return frame

    rows = []
    labels = []
    for row in train[1:]:
        y = step1._value(row, target)
        if y is None:
            continue                       # an unscored batch is no precedent
        rows.append(row)
        labels.append(1 if y >= GOOD_AT - _EPS else 0)

    n = len(rows)
    if n < MIN_ROWS:
        return frame

    good = 0
    for i, lab in enumerate(labels):
        if lab:
            good |= 1 << i

    frame.rows = rows
    frame.n = n
    frame.all = (1 << n) - 1
    frame.good = good
    frame.poor = frame.all & ~good
    frame.support = max(MIN_SUPPORT, int(n * MIN_SUPPORT_FRACTION))

    for col in readings:
        vals = [step1._value(r, col) for r in rows]
        seen = sorted(v for v in vals if v is not None)
        if len(seen) < 2:
            continue                       # nothing to cut
        lo = seen[0]
        hi = seen[-1]
        if hi <= lo:
            continue                       # a constant reading splits nothing
        step = _step_size(hi - lo)

        thresholds = []
        for t in range(1, CUTS + 1):
            pos = int(round(t * (len(seen) - 1) / float(CUTS + 1)))
            thr = _snap(seen[pos], step)
            if thr <= lo or thr > hi:
                continue                   # a cut that keeps everyone
            if thr not in thresholds:
                thresholds.append(thr)
        thresholds.sort()

        for thr in thresholds:
            ge = 0
            le = 0
            for i, v in enumerate(vals):
                if v is None:
                    continue               # a blank reading joins neither side
                bit = 1 << i
                if v >= thr:
                    ge |= bit
                if v <= thr:
                    le |= bit
            frame.cands.append((col, header[col], ">=", thr, ge))
            frame.cands.append((col, header[col], "<=", thr, le))

    frame.ok = bool(frame.cands)
    return frame


# A small cache, so 320 calls with the same train list build the masks once.
_FRAMES = {}


def _frame(train):
    key = id(train)
    hit = _FRAMES.get(key)
    if hit is not None and hit[0] is train and hit[1] == len(train):
        return hit[2]
    if len(_FRAMES) > 4:
        _FRAMES.clear()
    built = _build(train)
    _FRAMES[key] = (train, len(train), built)
    return built


# ------------------------------------------------------------------ the rule --

def _holds(row, col, op, thr):
    """True if this condition is true of this batch (and measurable on it)."""
    v = step1._value(row, col)
    if v is None:
        return False                       # cannot assert what was not measured
    if op == ">=":
        return v >= thr
    if op == "<=":
        return v <= thr
    if op == ">":
        return v > thr
    return v < thr


def _rule(frame, row, want):
    """Grow the conjunction that puts `row` in the `want` camp.

    Returns a dict with the conditions in the order they were chosen, the
    number of past batches meeting all of them, how many of those shared
    the verdict, and that share.
    """
    target = frame.good if want == "good" else frame.poor
    cur = frame.all
    total = frame.n
    agree = _popcount(cur & target)
    purity = (float(agree) / total) if total else 0.0

    out = {"conds": [], "support": total, "agree": agree, "purity": purity}
    if not frame.ok:
        return out

    usable = [c for c in frame.cands if _holds(row, c[0], c[2], c[3])]
    if not usable:
        return out

    used = set()
    while len(out["conds"]) < MAX_CONDITIONS:
        forced = not out["conds"]          # always give at least one reason
        if not forced and purity >= TARGET_PURITY:
            break

        best = None
        for col, name, op, thr, mask in usable:
            if (col, op) in used:
                continue                   # one condition per column and side
            m = cur & mask
            tot = _popcount(m)
            if tot < frame.support:
                continue                   # too few batches to stand on
            pos = _popcount(m & target)
            share = float(pos) / tot
            if share < purity - _EPS:
                continue                   # a condition that muddies the pocket
            if not forced and share <= purity + _EPS:
                continue                   # ... or that adds nothing
            key = (share, tot)
            if best is None or key > best[0]:
                best = (key, col, name, op, thr, m, tot, pos, share)

        if best is None:
            break

        _key, col, name, op, thr, m, tot, pos, share = best
        used.add((col, op))
        cur = m
        total = tot
        agree = pos
        purity = share
        out["conds"].append((name, op, float(thr)))
        out["support"] = tot
        out["agree"] = pos
        out["purity"] = share

    return out


# One-entry memo, so explain() does not redo the why() it just did.
_LAST = {}


def _rule_for(train, row, want):
    key = (id(train), id(row), want)
    hit = _LAST.get(key)
    if hit is not None and hit[0] is train and hit[1] is row:
        return hit[2]
    built = _rule(_frame(train), row, want)
    if len(_LAST) > 8:
        _LAST.clear()
    _LAST[key] = (train, row, built)
    return built


# ----------------------------------------------------------------- verdict --

def _score(train, row):
    """The Quality+ this batch looks likely to get (step 2's estimate)."""
    return step2.guess(train, row)


def verdict(train, row):
    """'good' if this batch should score 6 or more from the panel, else 'poor'.

    The estimate is step 2's: a distance-weighted average of the most
    similar past batches on the z-scored, correlation-weighted lab
    readings.  Only readings are used; the goal cells of `row` are
    ignored even when they are filled in.
    """
    return "good" if _score(train, row) >= GOOD_AT - _EPS else "poor"


# --------------------------------------------------------------------- why --

def why(train, row):
    """The lab-sheet conditions that put this batch where verdict() put it.

    A list of (column name, operator, number) with the operator one of
    '<', '<=', '>', '>='.  Every condition is true of `row`, and the past
    batches meeting all of them mostly scored on the same side of 6 as
    this batch is predicted to.  At most three conditions, all of them on
    lab readings -- never on Quality+ or Alcohol-.  The list is empty
    only when there is no record to appeal to (no scored training rows,
    or no reading that varies), or when nothing on the sheet singles this
    batch out at all.
    """
    return list(_rule_for(train, row, verdict(train, row))["conds"])


# ----------------------------------------------------------------- explain --

def _reason(conds):
    """The conditions as a plain-English clause."""
    parts = []
    for name, op, thr in conds:
        parts.append("%s is %s %s" % (_pretty(name), _OPWORDS[op], _fmt(thr)))
    return _join(parts)


def explain(train, row):
    """The verdict and the reason for it, in one or two plain sentences.

    For a poor batch this is what to tell the cellar staff; for a good
    one it is the line to give a buyer, with the cellar's own record
    behind it.
    """
    call = verdict(train, row)
    rule = _rule_for(train, row, call)
    conds = rule["conds"]
    guessed = _score(train, row)

    if call == "good":
        head = ("Premium: this batch should score %s or better from the "
                "panel (we estimate %.1f)." % (_fmt(GOOD_AT), guessed))
        side = "rated %s or better" % _fmt(GOOD_AT)
    else:
        head = ("Poor: this batch is likely to score below %s (we estimate "
                "%.1f)." % (_fmt(GOOD_AT), guessed))
        side = "came in below %s" % _fmt(GOOD_AT)

    if not conds:
        return (head + " Nothing on the lab sheet singles it out; the"
                " estimate comes from the past batches it most resembles"
                " overall.")

    return (head + " We say so because %s, and of the %d past batches that"
            " matched on that, %d (%.0f%%) %s."
            % (_reason(conds), rule["support"], rule["agree"],
               100.0 * rule["purity"], side))


# --------------------------------------------------------------------- CLI --

def main(argv):
    if len(argv) != 2:
        print("usage: python step7.py data.csv")
        return 1

    rows = step1.load_csv(argv[1])
    header = rows[0]
    train, test = step2._split(rows)
    goals, _readings = step1._split_columns(header)
    target = step2._target_index(header, goals)
    if target is None:
        print("no Quality+ column in %s" % argv[1])
        return 1

    scored = [r for r in test[1:] if step1._value(r, target) is not None]
    print("train %d batches, test %d scored batches"
          % (len(train) - 1, len(scored)))

    began = time.time()
    right = 0
    called = {"good": 0, "poor": 0}
    purity = 0.0
    support = 0.0
    length = 0
    empty = 0

    for row in scored:
        call = verdict(train, row)
        conds = why(train, row)
        rule = _rule_for(train, row, call)

        called[call] += 1
        truth = "good" if step1._value(row, target) >= GOOD_AT else "poor"
        if call == truth:
            right += 1

        # every condition must be true of the batch it explains
        for name, op, thr in conds:
            col = header.index(name)
            if not _holds(row, col, op, thr):
                print("  BUG: %s %s %s does not hold" % (name, op, thr))

        purity += rule["purity"]
        support += rule["support"]
        length += len(conds)
        if not conds:
            empty += 1

    spent = time.time() - began
    n = len(scored) or 1

    print("\nverdicts on batches never seen before:")
    print("  called good %d, called poor %d" % (called["good"], called["poor"]))
    print("  agrees with the panel's side of %s   %.1f%%"
          % (_fmt(GOOD_AT), 100.0 * right / n))

    print("\nthe reasons behind them:")
    print("  conditions per reason      %.2f" % (float(length) / n))
    print("  past batches per reason    %.0f" % (support / n))
    print("  of those, share agreeing   %.1f%%" % (100.0 * purity / n))
    if empty:
        print("  reasons with no condition  %d" % empty)

    print("\nwhat the cellar gets told:")
    shown = {"good": 0, "poor": 0}
    for row in scored:
        call = verdict(train, row)
        if shown[call] >= 3:
            continue
        shown[call] += 1
        print("\n  %s" % explain(train, row))
        print("  why() -> %s" % (why(train, row) or "[]"))
        if shown["good"] >= 3 and shown["poor"] >= 3:
            break

    print("\n%d verdicts and %d reasons in %.2f seconds" % (n, n, spent))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
