"""Step 9 of the winemaker's assistant.

Answers the two requests the winemaker makes before trusting anything else
the assistant says:

  odd(train, row)   -- "flag any lab sheet that looks wrong: a typo, a broken
                       sensor, a reading that doesn't fit"
  novel(train, row) -- "warn me when a batch is unlike anything we've made
                       before, so I don't trust a prediction for it"

Both read the header row with step 1, so the ``+``/``-`` markers still mean
what they have meant all along, and both judge a batch on exactly what the
lab sheet shows -- step 2's ``_evidence_indices`` by way of
``step2._model``, i.e. the plain readings plus other declared goals such as
``Alcohol-``, never the panel's own ``Quality+`` column.  A batch is turned
into a 0..1 picture with step 2's ``_vector``, on step 2's column ranges, so
"this one looks like the autumn lot" means here exactly what it means to the
predictor.  Columns are read in original units with step 6's ``_aligned``,
and robust spreads come from step 3's ``_spread``, so there is still one
definition of each of those things.

The two questions are different questions, deliberately.

``odd`` asks whether the *sheet* is believable, and looks for three kinds of
trouble:

  * an impossible cell -- a blank or unreadable lab reading (a sensor that
    stopped writing), a negative where the cellar has never recorded one (a
    dropped minus sign), a value sitting a long way outside the range the
    cellar has ever seen (a decimal point in the wrong place);
  * a reading far out on its own column, measured as a distance from the
    column median in robust spreads, which is the classic single-cell typo;
  * a reading that does not fit the *rest* of the sheet: for each column in
    turn we find the past batches whose other readings look most like this
    one -- the column being judged is left out of that comparison, so a typo
    cannot hide itself -- and ask how far this value sits from what those
    batches read.  That is what catches a chloride level which is perfectly
    ordinary on its own but impossible alongside this sheet's acidity.

How far is "far" is not guessed: the same three numbers are computed for a
sample of the training batches themselves, each judged against the others,
and the alarm goes off only past the top of what normal batches do (with a
floor, so a clean cellar does not make the assistant jumpy).

``novel`` asks whether we have any *experience* to go on, which is a
question about distance rather than plausibility: how far the batch sits
from the handful of most similar past batches, against the same distance
measured within the cellar itself, plus a direct check for a reading outside
the range the cellar has ever recorded.  A wholly ordinary-looking sheet can
still be novel, and a novel batch is not necessarily wrong -- it is simply
one whose prediction deserves no confidence.

Workload: ``odd`` and ``novel`` are each called once per test batch with the
same train rows, so everything derived from the training table -- including
the alarm levels -- is built once and cached, and the per-batch measurement
is shared between the two answers.  Moving one column at a time is free:
the squared distance to every past batch is computed once per batch and the
one column's contribution subtracted back out, so the leave-one-column-out
search costs one pass over the cellar per column rather than a full redraw.

Plain Python 3, standard library only.
"""

from heapq import nsmallest
from math import sqrt

import step2
from step1 import _classify, _column, _median, _number, _split
from step2 import _model, _vector
from step3 import _spread
from step6 import _aligned

# How many past batches the comparisons keep on hand.  A whole cellar is
# normally well inside this; the cap only keeps a very large table from
# slowing the 320 answers down.
CELLAR_LIMIT = 1200

# How many past batches are re-judged against the others to find out what
# "normal" looks like.  Enough to pin the alarm levels down, few enough to
# stay fast -- step 3's probe idea.
PROBE_LIMIT = 150

# Past batches consulted when asking what a column ought to read.
LOCAL_NEIGHBOURS = 15

# Past batches consulted when asking whether we have seen anything like this.
NOVEL_NEIGHBOURS = 3

# Share of normal batches we are willing to flag: the alarm sits above the
# top 1% of what the training batches themselves do.
ODD_SHARE = 0.01
NOVEL_SHARE = 0.01

# ...and a little beyond even that, so a borderline normal batch is quiet.
ODD_SLACK = 1.25
NOVEL_SLACK = 1.25

# Floors on the alarms, in robust spreads.  A cellar whose readings happen to
# be very tidy should still only flag sheets that really look wrong.
GLOBAL_FLOOR_Z = 5.0
LOCAL_FLOOR_Z = 4.0

# A batch must sit at least this many times the usual distance from its
# nearest past batches before we call it unlike anything we have made.
NOVEL_MULTIPLE = 3.0

# The neighbours' own disagreement is never allowed to count for less than
# this share of the column's overall spread; otherwise a freakishly tight
# neighbourhood would make every sheet look wrong.
LOCAL_SPREAD_FLOOR = 0.5

# A spread this small relative to a column's range is not a spread at all.
MIN_SIGMA_SHARE = 0.01

# A reading this far past the ends of the recorded range (as a share of the
# range) is outside our experience...
OUT_OF_RANGE_SHARE = 0.10

# ...and this far past them is not a reading, it is a typo.
IMPOSSIBLE_SHARE = 0.50

_TINY = step2._TINY


# ------------------------------------------------------------------ sampling

def _sample(count, limit):
    """Positions of up to ``limit`` rows, spread evenly through ``count``."""
    if count <= limit:
        return list(range(count))
    stride = max(1, count // limit)
    return list(range(0, count, stride))[:limit]


def _quantile(values, q):
    """The value at share ``q`` through a list of numbers."""
    if not values:
        return 0.0
    ordered = sorted(values)
    n = len(ordered)
    if q <= 0.0:
        return ordered[0]
    if q >= 1.0:
        return ordered[-1]
    position = q * (n - 1)
    low = int(position)
    if low + 1 >= n:
        return ordered[-1]
    return ordered[low] + (position - low) * (ordered[low + 1] - ordered[low])


# ------------------------------------------------------------ reading the table

def _build(train):
    """Everything both answers need from the training table, read once."""
    model = _model(train)
    header, data = _split(train)
    goals, readings = _classify(header)
    reading_set = set(readings)
    indices = model["indices"]

    # Per-column facts in the units the lab sheet is written in.
    stats = []
    full = []
    for index in indices:
        column = _column(data, index)
        centre = _median(column)
        sigma = _spread(column)
        low = min(column) if column else 0.0
        high = max(column) if column else 0.0
        width = high - low
        floor = MIN_SIGMA_SHARE * width
        if sigma < floor:
            sigma = floor
        stats.append({
            "index": index,
            "name": header[index] if index < len(header) else index,
            "centre": 0.0 if centre is None else centre,
            "sigma": sigma,
            "lo": low,
            "hi": high,
            "span": width,
            "flat": width <= _TINY,
            "reading": index in reading_set,
        })
        full.append(_aligned(data, index) if data else [])

    # The cellar the comparisons consult, drawn as step 2 would draw it.
    keep = _sample(len(data), CELLAR_LIMIT)
    points = [_vector(data[i], indices, model["fallbacks"],
                      model["lo"], model["span"]) for i in keep]
    width = len(indices)
    coords = [[p[j] for p in points] for j in range(width)]
    raw = [[column[i] for i in keep] if column else [] for column in full]

    ctx = {
        "model": model,
        "indices": indices,
        "stats": stats,
        "points": points,
        "coords": coords,
        "raw": raw,
        "seen": {},
        "global_limit": GLOBAL_FLOOR_Z,
        "local_limit": LOCAL_FLOOR_Z,
        "novel_limit": 0.0,
    }

    _calibrate(ctx)
    return ctx


def _calibrate(ctx):
    """Learn what normal looks like by judging past batches against each other.

    Every probe batch is measured against the *other* past batches, exactly
    as an unseen batch will be, so the alarm levels reflect normal wine and
    not the fact that a batch always matches itself.
    """
    points = ctx["points"]
    raw = ctx["raw"]
    width = len(ctx["stats"])
    if not points or not width:
        return

    globals_, locals_, fars = [], [], []
    for i in _sample(len(points), PROBE_LIMIT):
        values = [raw[j][i] for j in range(width)]
        g, l, far = _measure(ctx, points[i], values, exclude=i)
        globals_.append(g)
        locals_.append(l)
        fars.append(far)

    ctx["global_limit"] = max(
        GLOBAL_FLOOR_Z, ODD_SLACK * _quantile(globals_, 1.0 - ODD_SHARE))
    ctx["local_limit"] = max(
        LOCAL_FLOOR_Z, ODD_SLACK * _quantile(locals_, 1.0 - ODD_SHARE))

    typical = _median(fars)
    if typical is None:
        typical = 0.0
    ctx["novel_limit"] = max(
        NOVEL_MULTIPLE * typical,
        NOVEL_SLACK * _quantile(fars, 1.0 - NOVEL_SHARE))


# odd() and novel() are each called once per test batch with the same train
# table, so the table is read -- and the alarms calibrated -- only once.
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


# --------------------------------------------------------- measuring one sheet

def _measure(ctx, vec, values, exclude=None):
    """(worst column-wise surprise, worst doesn't-fit surprise, distance).

    The first two are in robust spreads; the third is the mean distance to
    the nearest few past batches, in the 0..1 picture space.  ``exclude`` is
    the position of a past batch to ignore, used when a training batch is
    being judged against the others.
    """
    points = ctx["points"]
    stats = ctx["stats"]
    coords = ctx["coords"]
    raw = ctx["raw"]
    n = len(points)
    width = len(stats)
    if not n or not width:
        return 0.0, 0.0, 0.0

    # Squared distance from this sheet to every past batch, kept column by
    # column so one column can be subtracted back out below.
    terms = []
    total = [0.0] * n
    for j in range(width):
        u = vec[j]
        here = [(x - u) * (x - u) for x in coords[j]]
        terms.append(here)
        total = [a + b for a, b in zip(total, here)]

    available = n - (1 if exclude is not None else 0)

    far = 0.0
    k_novel = min(NOVEL_NEIGHBOURS, available)
    if k_novel > 0:
        nearest = nsmallest(k_novel,
                            (d for i, d in enumerate(total) if i != exclude))
        far = sum(sqrt(d if d > 0.0 else 0.0) for d in nearest) / len(nearest)

    global_max = 0.0
    local_max = 0.0
    k_local = min(LOCAL_NEIGHBOURS, available)
    for j, info in enumerate(stats):
        v = values[j]
        if v is None:
            continue

        sigma = info["sigma"]
        if sigma > _TINY:
            z = abs(v - info["centre"]) / sigma
            if z > global_max:
                global_max = z

        if k_local < 2:
            continue
        # The past batches whose *other* readings look most like this sheet:
        # this column is left out, so a typo in it cannot pick its own jury.
        mine = terms[j]
        order = nsmallest(k_local, ((d - mine[i], i)
                                    for i, d in enumerate(total)
                                    if i != exclude))
        column = raw[j]
        if not column:
            continue
        nearby = [column[i] for _d, i in order]
        centre = _median(nearby)
        if centre is None:
            continue
        spread = _spread(nearby)
        floor = LOCAL_SPREAD_FLOOR * sigma
        if spread < floor:
            spread = floor
        if spread <= _TINY:
            continue
        z = abs(v - centre) / spread
        if z > local_max:
            local_max = z

    return global_max, local_max, far


def _diagnose(ctx, row):
    """Everything we can say about one lab sheet, computed once per sheet."""
    try:
        key = tuple(row)
    except TypeError:
        key = None
    if key is not None:
        hit = ctx["seen"].get(key)
        if hit is not None:
            return hit

    indices = ctx["indices"]
    model = ctx["model"]
    values = [_number(row[index]) if index < len(row) else None
              for index in indices]
    vec = _vector(row, indices, model["fallbacks"], model["lo"],
                  model["span"]) if indices else []
    global_max, local_max, far = _measure(ctx, vec, values)

    answer = {
        "values": values,
        "global": global_max,
        "local": local_max,
        "far": far,
    }
    if key is not None:
        if len(ctx["seen"]) > 4096:
            ctx["seen"].clear()
        ctx["seen"][key] = answer
    return answer


# --------------------------------------------------------------- the two asks

def odd(train, row):
    """``True`` when this lab sheet looks wrong rather than merely unusual.

    A sheet is flagged when a cell is impossible (blank reading, a negative
    where the cellar has never recorded one, a value well outside every range
    ever recorded), when one reading sits far out on its own column, or when
    one reading contradicts the rest of the sheet -- judged against what the
    training batches themselves do, so a tidy cellar is not flagged wholesale
    and a ragged one is not given a free pass.
    """
    ctx = _context(train)
    stats = ctx["stats"]
    if not stats or not ctx["points"]:
        # No cellar to judge against: we cannot honestly call a sheet wrong.
        return False

    answer = _diagnose(ctx, row)
    values = answer["values"]

    for j, info in enumerate(stats):
        v = values[j]
        if v is None:
            # A lab reading that never arrived: a sensor stopped writing.
            # A goal column is allowed to be blank -- it is simply not
            # tasted yet, which is step 5's normal state of affairs.
            if info["reading"]:
                return True
            continue
        if info["flat"]:
            # The column has never varied, so anything else is a slip.
            if abs(v - info["centre"]) > _TINY:
                return True
            continue
        if info["lo"] >= 0.0 and v < 0.0:
            return True  # a dropped minus sign
        margin = IMPOSSIBLE_SHARE * info["span"]
        if v < info["lo"] - margin or v > info["hi"] + margin:
            return True  # a decimal point in the wrong place

    if answer["global"] > ctx["global_limit"]:
        return True
    return answer["local"] > ctx["local_limit"]


def novel(train, row):
    """``True`` when we have made nothing like this batch before.

    Two ways a batch can be new: a reading outside the range the cellar has
    ever recorded, or a lab-sheet picture sitting much further from its
    nearest past batches than past batches sit from each other.  Either way
    the honest message is that there is no experience behind a prediction for
    this batch -- which is a different complaint from :func:`odd`, since a
    perfectly believable sheet can still be the first of its kind.
    """
    ctx = _context(train)
    stats = ctx["stats"]
    points = ctx["points"]
    if not points:
        # Nothing has ever been made, so everything is unlike it.
        return True
    if not stats:
        # No lab readings to compare on: we have nothing to go on either way.
        return False

    answer = _diagnose(ctx, row)
    values = answer["values"]

    for j, info in enumerate(stats):
        v = values[j]
        if v is None:
            continue
        if info["flat"]:
            if abs(v - info["centre"]) > _TINY:
                return True
            continue
        margin = OUT_OF_RANGE_SHARE * info["span"]
        if v < info["lo"] - margin or v > info["hi"] + margin:
            return True

    return answer["far"] > ctx["novel_limit"] + _TINY
