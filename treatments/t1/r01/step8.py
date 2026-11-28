"""Step 8 of the winemaker's assistant.

Two requests, and this time the winemaker does not want a verdict, he
wants a recipe:

  "This batch is heading for a poor score.  What's the smallest change to
   its chemistry that would lift it?"               -> fix(train, row)

  "If we can only adjust sulphates and acidity, how should we change
   them to move this batch up a grade?"
                            -> fix(train, row, only=['Sulphates', 'acidity'])

Input convention (same as steps 1-7)
------------------------------------
`train` is a list of lists.  train[0] is the header (strings); every
later row holds numbers.  A column name ending in '+' is a goal to
maximize, one ending in '-' is a goal to minimize, anything else is a
lab reading.  `row` is one batch in the same column order.

What comes back
---------------
A dict of lab-reading name -> the value to move that reading to:

    {'Volatileacidity': 0.4, 'Sulphates': 0.8}

Only readings ever appear.  A goal column is never in the answer, even
when `only` names one: 'Quality+' is the thing being lifted and
'Alcohol-' is judged alongside it, so neither is a dial to turn.  An
empty dict is a real answer -- it means nothing inside the range this
cellar has actually produced is predicted to lift this batch.

What "smallest" means here
--------------------------
Smallest is counted the way a cellar counts work: first by how many
readings have to be touched (one is better than two, two than three),
then by how far they have to move, measured in standard deviations of
the cellar's own spread so that a shift in pH and a shift in total SO2
are comparable.  The search therefore tries every single-reading change
before it will consider a pair, and within a reading it tries the
smallest moves first and stops at the first one that works.

The target is the next whole point of Quality+ above the current
estimate -- a grade, the smallest difference the panel actually
expresses (step 3's reasoning).  For a batch estimated at 5.3 that
means crossing the 6 that step 7 calls 'good'.  When no allowed change
reaches the next grade, the answer is the change that lifts the
estimate most, so the winemaker at least hears how far the lab sheet
can take this batch; when nothing lifts it at all, the answer is empty.

Two models, each doing what it is good at
-----------------------------------------
Proposing and judging are kept apart on purpose.

  * Judging is done by step 2's predictor -- the same distance-weighted
    average of similar past batches that step 7 used to call this batch
    poor.  A fix is only reported if that same predictor, the one whose
    mind we are trying to change, comes back with a higher number.  A
    recipe verified against a different model than the one that
    condemned the batch would be no recipe at all.

  * Proposing is done by step 4's ridge fit, which gives each reading a
    slope: how much the score moves per unit of that reading.  The
    slopes say which readings are worth trying and roughly how far to
    move them, so the search spends its tastings-worth of effort on
    five promising readings rather than grid-searching eleven.  The
    slopes are never trusted on their own; they only order the
    candidates that the neighbour model then accepts or rejects.

Every proposed value is kept inside the 5th-to-95th percentile of what
this cellar has actually measured for that reading, and capped at two
standard deviations of movement, so the advice is a dial the cellar can
really turn and not an extrapolation off the end of the record.  Values
are snapped to round numbers off the column's own scale, so the answer
reads 'sulphates to 0.8', not 'sulphates to 0.7849999999'.

An honest warning to pass on: this is an association, not a promise.
It says batches that read like the amended sheet have scored better in
this cellar's own record.  Whether adding sulphates to *this* barrel
actually moves it along that path is a question for the cellar, not for
the lab sheet.

Cost
----
Everything derived from one train list -- the ridge slopes, each
reading's spread, plausible range and round step -- is built once and
cached on that list (one pass over the training rows, ~70 multiply-adds
per row).  Each fix() then costs at most three rounds of five readings
by four candidate values, so about 60 calls to step 2's predictor:
roughly a fifth of a second per batch on 1000 training rows.  The
stated workload (about 50 poor batches on one split) lands in a handful
of seconds, well inside the 90 allowed.  Only the Python standard
library is used.
"""

import math
import sys
import time

import step1
import step2
import step4
import step7

# The bar below which a batch is 'poor', kept the same as step 7's so the
# two modules tell the cellar the same story.
GOOD_AT = step7.GOOD_AT

# At most this many readings in one recipe: a change to four dials at
# once is not a change anyone can carry out or check.
MAX_MOVES = 3

# Readings examined per round, in the order the ridge slopes recommend.
BRANCH = 5

# No reading is pushed further than this many standard deviations.
MAX_SD = 2.0

# A proposed value stays inside this span of the cellar's own record.
PLAUSIBLE_LO = 0.05
PLAUSIBLE_HI = 0.95

# Multiples of the move the slopes say is needed, tried smallest first.
SCALES = (0.5, 1.0, 1.5)

# For a reading the ridge fit sees no slope in: blind steps, both ways.
BLIND_SCALES = (0.25, 0.5, 1.0, 1.5)

# When the next grade is out of reach, a change is still worth reporting
# if it lifts the estimate by at least this share of a grade.
RISE_FLOOR = 0.25

_EPS = 1e-9
_SLOPE_EPS = 1e-9


# ------------------------------------------------------------------ pieces --

def _grade_step(ys):
    """The smallest score difference the panel actually expresses."""
    distinct = sorted(set(ys))
    if len(distinct) < 2:
        return 1.0
    gap = min(b - a for a, b in zip(distinct, distinct[1:]))
    return gap if gap > 0.0 else 1.0


def _percentile(ordered, q):
    """Linear-interpolated percentile of an already sorted list."""
    n = len(ordered)
    if n == 1:
        return ordered[0]
    pos = q * (n - 1)
    low = int(math.floor(pos))
    high = int(math.ceil(pos))
    if low == high:
        return ordered[low]
    share = pos - low
    return ordered[low] * (1.0 - share) + ordered[high] * share


def _normal(name):
    """A column name reduced to something a request can be matched against."""
    bare = str(name).strip().rstrip("+-").strip()
    return bare.lower().replace(" ", "").replace("_", "").replace("-", "")


# ------------------------------------------------------------------ frame --

class _Frame(object):
    """Everything derived from one set of training rows."""

    __slots__ = ("ok", "header", "target", "grade",
                 "cols", "name", "mean", "sd", "lo", "hi", "step", "coef")


def _build(train):
    """Reading statistics, plausible ranges and the ridge slopes."""
    frame = _Frame()
    frame.ok = False
    frame.header = []
    frame.target = None
    frame.grade = 1.0
    frame.cols = []
    frame.name = []
    frame.mean = []
    frame.sd = []
    frame.lo = []
    frame.hi = []
    frame.step = []
    frame.coef = []

    if not train or len(train) < 2:
        return frame

    header = [str(s).strip() for s in train[0]]
    goals, readings = step1._split_columns(header)
    target = step2._target_index(header, goals)
    frame.header = header
    frame.target = target
    if target is None or not readings:
        return frame

    data = [r for r in train[1:] if step1._value(r, target) is not None]
    if len(data) < 2:
        return frame
    frame.grade = _grade_step(step1._column(data, target))

    # The ridge fit, for its slopes only.  Built from the scored rows in
    # one pass; step 4's sufficient-statistic form makes this cheap.
    fit = step4.start(header)
    for row in data:
        step4.learn(fit, row)
    step4._refit(fit)

    slope = {}                            # score per raw unit of a reading
    for k, pos in enumerate(fit.cols):
        if fit.sd[k] > 0.0:
            slope[fit.xcols[pos]] = fit.coef[k] / fit.sd[k]

    for col in readings:
        values = step1._column(data, col)
        if len(values) < 2:
            continue
        mean = sum(values) / len(values)
        var = sum((v - mean) ** 2 for v in values) / len(values)
        if var <= 1e-12:
            continue                      # a reading that never varies
        sd = math.sqrt(var)
        ordered = sorted(values)
        lo = _percentile(ordered, PLAUSIBLE_LO)
        hi = _percentile(ordered, PLAUSIBLE_HI)
        if hi - lo <= 1e-12:
            continue                      # no room to move inside the record

        frame.cols.append(col)
        frame.name.append(header[col])
        frame.mean.append(mean)
        frame.sd.append(sd)
        frame.lo.append(lo)
        frame.hi.append(hi)
        frame.step.append(step7._step_size(ordered[-1] - ordered[0]))
        frame.coef.append(slope.get(col, 0.0) * sd)   # score per sd

    frame.ok = bool(frame.cols)
    return frame


# A small cache, so 50 calls with the same train list build the frame once.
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


# ------------------------------------------------------------- which dials --

def _allowed(frame, only):
    """Positions of the readings this call may change.

    With `only` left out, every reading that varies is fair game.  With
    `only` given, a name is matched exactly first, then case- and
    punctuation-insensitively, then as a fragment -- so 'acidity' asks
    for both acidity columns, which is how the question tends to be
    asked.  A name that matches no reading contributes nothing, and a
    goal column can never match, because goals are not in the frame.
    """
    every = list(range(len(frame.cols)))
    if only is None:
        return every

    if isinstance(only, str):
        only = [only]
    wanted = []
    for raw in only:
        key = _normal(raw)
        if not key:
            continue
        hits = [p for p in every if _normal(frame.name[p]) == key]
        if not hits:
            hits = [p for p in every if key in _normal(frame.name[p])]
        for p in hits:
            if p not in wanted:
                wanted.append(p)
    return wanted


# ------------------------------------------------------------- candidates --

def _candidates(frame, pos, base, gap):
    """New values to try for one reading, smallest change first.

    The ridge slope turns the gap in score into a distance to move; half
    that, all of it and half again are tried, plus the furthest push the
    cellar's own record allows.  A reading the fit sees no slope in gets
    blind steps in both directions instead, because `only` may well name
    exactly such a reading and the neighbour model may yet disagree with
    the fit about it.
    """
    sd = frame.sd[pos]
    lo = frame.lo[pos]
    hi = frame.hi[pos]
    step = frame.step[pos]
    coef = frame.coef[pos]
    cap = MAX_SD * sd
    places = step7._decimals(step)

    moves = []
    if abs(coef) > _SLOPE_EPS:
        need = gap * sd / coef            # raw units: gap in score / slope
        for share in SCALES:
            moves.append(need * share)
        moves.append((hi - base) if coef > 0.0 else (lo - base))
    else:
        for share in BLIND_SCALES:
            moves.append(sd * share)
            moves.append(-sd * share)

    out = []
    seen = set()
    for d in moves:
        if abs(d) < 1e-12:
            continue
        if abs(d) > cap:
            d = math.copysign(cap, d)
        v = base + d
        if v < lo:
            v = lo
        elif v > hi:
            v = hi
        v = step7._snap(v, step)          # a number off the cellar's own scale
        if v < lo:
            v = round(lo, places)
        elif v > hi:
            v = round(hi, places)
        if abs(v - base) < 0.5 * step:
            continue                      # below the step anyone could act on
        if v in seen:
            continue
        seen.add(v)
        out.append(v)

    out.sort(key=lambda v: abs(v - base))
    return out


# ---------------------------------------------------------------- search --

def _apply(frame, row, changes):
    """`row` with the proposed readings swapped in."""
    out = list(row)
    for pos, v in changes.items():
        out[frame.cols[pos]] = v
    return out


def _cost(frame, changes, base):
    """Total movement asked for, in standard deviations of the cellar."""
    total = 0.0
    for pos, v in changes.items():
        total += abs(v - base[pos]) / frame.sd[pos]
    return total


def _lin_cost(frame, pos, gap):
    """What the slopes say this reading would have to move, in sds."""
    coef = frame.coef[pos]
    if abs(coef) <= _SLOPE_EPS:
        return float("inf")               # the fit sees nothing here
    return abs(gap / coef)


def _search(train, frame, row, allow, base, cur, aim):
    """The cheapest recipe found, as {position: new value}.

    Round one tries one reading at a time; only if none of them reaches
    the next grade does round two add a second reading on top of the
    most promising first move, and so on to three.  So a one-reading
    answer is always preferred to a two-reading one, whatever the sizes
    of the moves involved.
    """
    reach = None                          # (readings changed, cost, changes)
    rise = None                           # ((-lift, changed, cost), changes)
    floor = RISE_FLOOR * frame.grade

    state = {}
    state_pred = cur
    for _round in range(MAX_MOVES):
        gap = aim - state_pred
        if gap <= _EPS:
            break

        order = [p for p in allow if p not in state]
        order.sort(key=lambda p: (_lin_cost(frame, p, gap), p))
        order = order[:BRANCH]

        step_on = None                    # (prediction, changes) to build from
        for p in order:
            for v in _candidates(frame, p, base[p], gap):
                trial = dict(state)
                trial[p] = v
                pred = step2.guess(train, _apply(frame, row, trial))
                count = len(trial)
                cost = _cost(frame, trial, base)

                lift = pred - cur
                if lift >= floor:
                    key = (-lift, count, cost)
                    if rise is None or key < rise[0]:
                        rise = (key, trial)

                if pred >= aim - _EPS:
                    if reach is None or (count, cost) < (reach[0], reach[1]):
                        reach = (count, cost, trial)
                    break                 # smaller moves came first: done here

                if step_on is None or pred > step_on[0] + _EPS:
                    step_on = (pred, trial)

        if reach is not None:
            break                         # any deeper answer touches more dials
        if step_on is None or step_on[0] <= state_pred + _EPS:
            break                         # nothing here moves the estimate up
        state_pred, state = step_on

    if reach is not None:
        return reach[2]
    if rise is not None:
        return rise[1]
    return {}


# ------------------------------------------------------------------- fix --

def _aim(frame, cur):
    """The next whole grade above the current estimate."""
    g = frame.grade
    nxt = (math.floor(cur / g) + 1.0) * g
    if nxt <= cur + _EPS:
        nxt = cur + g
    return nxt


def fix(train, row, only=None):
    """The smallest change to this batch's chemistry predicted to lift it.

    Returns {lab reading name: new value} -- only the readings that need
    to move, each with the value to move it to.  The aim is the next
    whole point of Quality+ above this batch's current estimate; if that
    cannot be reached inside the range this cellar has actually produced,
    the answer is the change that lifts the estimate furthest, and if
    nothing lifts it the answer is empty.

    `only` restricts the change to the named readings ('Sulphates',
    'acidity', ...).  Goal columns are never changed, named or not.
    """
    frame = _frame(train)
    if not frame.ok or row is None:
        return {}

    allow = _allowed(frame, only)
    if not allow:
        return {}

    base = {}
    for pos in allow:
        v = step1._value(row, frame.cols[pos])
        # a blank reading is taken as the cellar's normal for that column,
        # so the advice is still a value and not a change from nothing
        base[pos] = frame.mean[pos] if v is None else v

    cur = step2.guess(train, row)
    changes = _search(train, frame, row, allow, base, cur, _aim(frame, cur))
    return dict((frame.name[pos], float(v)) for pos, v in changes.items())


def applied(train, row, changes):
    """`row` with a fix() dict swapped in -- handy for checking a recipe.

    Readings named in `changes` that are not in the header, or that are
    goal columns, are ignored.
    """
    frame = _frame(train)
    index = {}
    for pos, col in enumerate(frame.cols):
        index[frame.name[pos]] = col
        index[_normal(frame.name[pos])] = col

    out = list(row)
    for name, v in (changes or {}).items():
        key = str(name).strip()
        col = index.get(key)
        if col is None:
            col = index.get(_normal(key))
        if col is not None:
            out[col] = v
    return out


# ---------------------------------------------------------------- words --

def _sentence(train, row, changes):
    """One line of advice, as the cellar would hear it."""
    if not changes:
        return "no change inside our own range is predicted to lift it"
    frame = _frame(train)
    where = dict((frame.name[p], p) for p in range(len(frame.cols)))

    parts = []
    for name, v in changes.items():
        pos = where.get(name)
        was = step1._value(row, frame.cols[pos]) if pos is not None else None
        word = "set"
        if was is not None:
            word = "raise" if v > was else "lower"
        parts.append("%s %s from %s to %s"
                     % (word, step7._pretty(name),
                        step7._fmt(was) if was is not None else "?",
                        step7._fmt(v)))
    return step7._join(parts)


# ----------------------------------------------------------------- CLI --

def main(argv):
    if len(argv) != 2:
        print("usage: python step8.py data.csv")
        return 1

    rows = step1.load_csv(argv[1])
    header = rows[0]
    train, test = step2._split(rows)
    goals, _readings = step1._split_columns(header)
    target = step2._target_index(header, goals)
    if target is None:
        print("no Quality+ column in %s" % argv[1])
        return 1

    frame = _frame(train)
    if not frame.ok:
        print("no usable lab readings in %s" % argv[1])
        return 1

    poor = []
    for row in test[1:]:
        if step1._value(row, target) is None:
            continue
        if step2.guess(train, row) < GOOD_AT - _EPS:
            poor.append(row)
        if len(poor) >= 50:
            break

    print("train %d batches; %d test batches heading for a poor score"
          % (len(train) - 1, len(poor)))
    print("a grade is %s point of Quality+" % step7._fmt(frame.grade))

    def run(name, only):
        began = time.time()
        found = 0
        reached = 0
        dials = 0
        cost = 0.0
        lift = 0.0
        shown = 0
        for row in poor:
            changes = fix(train, row, only=only)
            cur = step2.guess(train, row)
            if not changes:
                continue
            for got in changes:
                if got.endswith("+") or got.endswith("-"):
                    print("  BUG: %s is a goal column" % got)
            after = step2.guess(train, applied(train, row, changes))
            found += 1
            dials += len(changes)
            lift += after - cur
            if after >= _aim(frame, cur) - _EPS:
                reached += 1
            where = dict((frame.name[p], p) for p in range(len(frame.cols)))
            for got, v in changes.items():
                p = where[got]
                was = step1._value(row, frame.cols[p])
                if was is None:
                    was = frame.mean[p]
                cost += abs(v - was) / frame.sd[p]
            if shown < 3:
                shown += 1
                print("\n  %s" % _sentence(train, row, changes))
                print("    estimate %.1f -> %.1f   (panel gave %s)"
                      % (cur, after, step7._fmt(step1._value(row, target))))
                print("    fix() -> %s" % changes)

        spent = time.time() - began
        n = len(poor) or 1
        print("\n%s on %d poor batches:" % (name, len(poor)))
        print("  a change was found for      %d" % found)
        if found:
            print("  of those, reached a grade   %d (%.0f%%)"
                  % (reached, 100.0 * reached / found))
            print("  readings touched            %.2f on average"
                  % (float(dials) / found))
            print("  movement asked for          %.2f sd on average"
                  % (cost / found))
            print("  lift in the estimate        %+.2f on average"
                  % (lift / found))
        print("  %d fixes in %.2f seconds" % (n, spent))

    print("\n--- anything on the lab sheet may change ---")
    run("fix(train, row)", None)

    print("\n--- only sulphates and acidity may change ---")
    run("fix(train, row, only=['Sulphates', 'acidity'])",
        ["Sulphates", "acidity"])
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
