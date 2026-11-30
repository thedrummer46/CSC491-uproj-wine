"""Step 8: the smallest change to a batch's chemistry that lifts its score.

Two requests are answered here:

    fix(train, row) -> {column name: new value}
        "This batch is heading for a poor score.  What's the smallest change
        to its chemistry that would lift it?"

    fix(train, row, only=['Sulphates', 'Fixedacidity', ...])
        "If we can only adjust sulphates and acidity, how should we change
        them to move this batch up a grade?"

Both are the same search with a different set of knobs, so the restricted
answer is the unrestricted answer's smaller sibling rather than a separate
method, and the two agree about what counts as an improvement.

What "lift it" means.  A batch is poor when its predicted Quality+ is under
the 6 the cellar calls good (step 7's line), so the target is a sheet whose
prediction reaches 6 -- a grade up, not a decimal up.  The prediction being
aimed at is step 2's nearest-neighbour model, the same one step 7's verdict
and step 3's certification report, so a sheet this step calls fixed is a
sheet the rest of the assistant calls good.  If no reachable sheet gets all
the way to 6, the best improvement found is returned anyway with the gain it
buys; a half-point lift on a 5.2 batch is still worth a cellar's morning,
and returning nothing would hide it.

What "smallest change" means.  A change is only small if it is small *for
the cellar*: moving chlorides by 0.05 is a different proposition from moving
total SO2 by 0.05, so distance is measured in each reading's own standard
deviation across the training batches.  The cost of a proposal is

    sum over changed readings of |delta| / sd      (how far)
  + CHANGE_PENALTY * (number of readings changed)  (how many)

The second term is what makes the answer actionable.  Without it the search
happily nudges all eleven readings by a tenth of a sd each -- arithmetically
tiny, and useless to a cellar that has to actually dose eleven things.  With
it, a proposal that touches two readings must beat every one-reading
proposal by a real margin before it is preferred.

Why a search rather than an inversion.  The model being inverted is a
distance-weighted average over neighbours: it has no gradient worth
following and no closed form to solve.  But it is cheap to evaluate, and the
sheets worth considering are not arbitrary -- they are the sheets of past
batches that actually scored well.  So the search is coordinate descent over
a per-reading grid of candidate values, and the grid is built from where the
*good* past batches sit on each reading (their quantiles), plus a few
fractional steps toward each reading's good-batch typical value.  That keeps
every proposal inside the chemistry the cellar has really produced: a
proposal is a move toward batches that exist, not an extrapolation into a
corner of the sheet no wine has ever occupied.

Feasibility is enforced twice over.  Each reading is clipped to the range
the training batches span, and the whole proposal is required to have real
neighbours -- if the nearest past batch to the proposed sheet is further
away than the cellar's own batches typically are from each other, the
proposal is refused, because the model's opinion about such a sheet is
extrapolation wearing a prediction's clothes.

Only lab readings are ever changed.  Quality+ is the outcome being raised,
and Alcohol- is a declared objective the winemaker tracks, not a dial to
turn: answering "make it 2% less alcoholic" would be restating a goal as
advice.  A column named in ``only`` that is a goal column is dropped with
the rest of them.

Cost: one prepared model (shared with steps 2, 3 and 7 via their cache),
then per batch a handful of coordinate-descent sweeps over 11 readings x ~12
candidate values.  Each evaluation is one pass over the 1279 training sheets
in 11 dimensions, so a sweep is a few thousand distance computations and a
batch costs on the order of a hundred thousand -- the 50 batches of a split
land comfortably inside a few seconds, far under the 90-second limit.
"""

import math

import step1
import step2

# The grade the fix is aiming for: step 7's line between poor and good.
TARGET = 6.0

# Price, in standard deviations, of touching one more reading at all.  A
# two-reading proposal must be this much better in total distance than the
# best one-reading proposal before it is preferred.  Set so that a cellar is
# not handed a recipe it cannot dose.
CHANGE_PENALTY = 0.35

# Candidate values per reading, as quantiles of that reading among the past
# batches that scored well.  Only readings good batches actually show are
# offered, so a proposal is always a move toward wine that exists.
GOOD_QUANTILES = (0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9)

# Partial steps from the batch's own reading toward the good batches'
# typical value, for when a full move is more than is needed.
PARTIAL_STEPS = (0.25, 0.5, 0.75)

# Coordinate-descent sweeps.  Three is enough for the order of readings to
# stop mattering; the loop exits early once a sweep changes nothing.
MAX_SWEEPS = 3

# A proposed sheet is only trusted if its nearest past batch is within this
# multiple of the cellar's own typical nearest-neighbour distance.  Beyond
# it, the model is guessing about chemistry no one has made.
TRUST_MULTIPLE = 2.5

# Sample size used to measure that typical nearest-neighbour distance.
TRUST_SAMPLE = 200

# Readings are reported to this many decimals; a dosing instruction with
# fifteen significant figures is noise pretending to be precision.
DECIMALS = 4

# Changes below this many standard deviations are dropped from the answer:
# the cellar cannot dose them and they do not move the prediction.
MIN_MOVE_SD = 0.02

EPS = 1e-12


# -- the sheet -------------------------------------------------------------


def _reading_indices(header):
    """Lab-reading columns: everything not declared a goal.

    Goals are never dialled.  Quality+ is the outcome being raised and
    Alcohol- is an objective in its own right, so neither is advice.
    """
    return [
        i
        for i, name in enumerate(header)
        if not (str(name).endswith("+") or str(name).endswith("-"))
    ]


def _is_good(value, direction):
    if direction < 0:
        return value <= TARGET
    return value >= TARGET


def _better(value, other, direction):
    """True if ``value`` is a better predicted score than ``other``."""
    if direction < 0:
        return value < other - EPS
    return value > other + EPS


def _normalise_only(only, header, cols):
    """Turn ``only`` into the positions of the readings it allows.

    Names are matched exactly first, then case- and punctuation-insensitively
    so 'sulphates' finds 'Sulphates'.  Goal columns named in ``only`` are
    dropped: the winemaker cannot adjust an outcome.  ``None`` means every
    reading is available.
    """
    if only is None:
        return list(range(len(cols)))

    if isinstance(only, str):
        only = [only]
    try:
        wanted = list(only)
    except TypeError:
        return list(range(len(cols)))

    def flat(name):
        text = str(name).rstrip("+-")
        return "".join(ch for ch in text.lower() if ch.isalnum())

    by_exact = {}
    by_flat = {}
    for pos, index in enumerate(cols):
        name = str(header[index])
        by_exact.setdefault(name, pos)
        by_flat.setdefault(flat(name), pos)

    allowed = []
    for name in wanted:
        pos = by_exact.get(str(name))
        if pos is None:
            pos = by_flat.get(flat(name))
        if pos is not None and pos not in allowed:
            allowed.append(pos)
    return allowed


class _Dials(object):
    """The adjustable sheet: scales, feasible ranges and candidate values.

    Built once per training set.  ``grid[pos]`` is the list of raw values the
    search may set reading ``pos`` to, drawn from where good past batches
    sit, and ``lo``/``hi`` are the range the whole cellar spans.
    """

    def __init__(self, train, model):
        self.ok = False
        self.cols = []
        self.names = []
        self.spread = []
        self.lo = []
        self.hi = []
        self.good_centre = []
        self.grid = []
        self.trust = float("inf")

        if not model.ok:
            return

        header = model.header
        self.cols = _reading_indices(header)
        if not self.cols:
            return
        self.names = [str(header[i]) for i in self.cols]

        # Positions of these readings inside the model's own feature vector,
        # so a proposal can be encoded without re-reading the header.
        where = {}
        for pos, index in enumerate(model.cols):
            where[index] = pos
        self.slot = [where.get(index) for index in self.cols]
        if any(slot is None for slot in self.slot):
            # The model predicts from a different set of columns than the
            # readings; only dial the ones it can actually see.
            keep = [a for a, slot in enumerate(self.slot) if slot is not None]
            if not keep:
                return
            self.cols = [self.cols[a] for a in keep]
            self.names = [self.names[a] for a in keep]
            self.slot = [self.slot[a] for a in keep]

        data = step1._data(train)
        direction = model.direction if model.direction else 1.0

        columns = [[] for _ in self.cols]
        good_columns = [[] for _ in self.cols]
        for row in data:
            score = (
                step2._to_float(row[model.goal_index])
                if model.goal_index is not None and len(row) > model.goal_index
                else None
            )
            good = score is not None and _is_good(score, direction)
            for pos, index in enumerate(self.cols):
                value = step2._to_float(row[index]) if len(row) > index else None
                if value is None:
                    continue
                columns[pos].append(value)
                if good:
                    good_columns[pos].append(value)

        for pos in range(len(self.cols)):
            values = columns[pos]
            if not values:
                self.spread.append(1.0)
                self.lo.append(0.0)
                self.hi.append(0.0)
                self.good_centre.append(0.0)
                self.grid.append([])
                continue

            mean = sum(values) / len(values)
            if len(values) > 1:
                var = sum((v - mean) ** 2 for v in values) / (len(values) - 1)
                sd = math.sqrt(var)
            else:
                sd = 0.0
            self.spread.append(sd if sd > EPS else 1.0)
            self.lo.append(min(values))
            self.hi.append(max(values))

            # Candidate values come from the good batches where there are
            # enough of them; otherwise from the cellar at large, which is
            # still real chemistry even if it is not proven good chemistry.
            source = good_columns[pos] if len(good_columns[pos]) >= 10 else values
            ordered = sorted(source)
            self.good_centre.append(step1._quantile(ordered, 0.5))
            self.grid.append(
                sorted(set(step1._quantile(ordered, q) for q in GOOD_QUANTILES))
            )

        self.trust = self._trust_radius(model)
        self.ok = True

    def _trust_radius(self, model):
        """How far a proposed sheet may sit from the nearest real batch.

        Measured against how far the cellar's own batches sit from their
        nearest neighbour: a proposal no further out than a typical real
        batch is one the model has grounds for an opinion about.
        """
        points = model.features
        n = len(points)
        if n < 2:
            return float("inf")

        stride = 1 if n <= TRUST_SAMPLE else n // TRUST_SAMPLE
        nearest = []
        for i in range(0, n, stride):
            here = points[i]
            best = None
            for j in range(n):
                if j == i:
                    continue
                total = 0.0
                for a, x in enumerate(here):
                    d = x - points[j][a]
                    total += d * d
                    if best is not None and total >= best:
                        break
                if best is None or total < best:
                    best = total
            if best is not None:
                nearest.append(math.sqrt(best))
            if len(nearest) >= TRUST_SAMPLE:
                break

        if not nearest:
            return float("inf")
        typical = step1._quantile(sorted(nearest), 0.9)
        if typical <= EPS:
            return float("inf")
        return TRUST_MULTIPLE * typical

    def candidates(self, pos, current):
        """Values reading ``pos`` may be moved to, nearest move first.

        The batch's own value is offered first so "leave it alone" is always
        on the table, then the good-batch grid and a few partial steps toward
        the good-batch typical value, all clipped to the cellar's range.
        """
        out = [current]
        seen = set()

        centre = self.good_centre[pos]
        raw = list(self.grid[pos])
        for frac in PARTIAL_STEPS:
            raw.append(current + frac * (centre - current))

        lo = self.lo[pos]
        hi = self.hi[pos]
        sd = self.spread[pos]
        for value in raw:
            if value < lo:
                value = lo
            elif value > hi:
                value = hi
            # Bucket by a hundredth of a standard deviation: two candidates
            # the cellar could not dose apart are the same candidate.
            key = int(round(value / (sd * 0.01))) if sd > EPS else 0
            if key in seen:
                continue
            seen.add(key)
            out.append(value)

        # Nearest moves first: with ties broken by cost, the search prefers
        # the gentler of two equally effective doses.
        out[1:] = sorted(out[1:], key=lambda v: abs(v - current))
        return out


_CACHE = {}
_CACHE_LIMIT = 4


def _dials_for(train, model):
    """Build the dials once per training set and reuse them.

    fix is called about 50 times with the same train rows, so the scales,
    ranges, candidate grids and trust radius are measured on the first call
    only.
    """
    key = id(train)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] is train and cached[1] == len(train):
        return cached[2]

    dials = _Dials(train, model)
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = (train, len(train), dials)
    return dials


# -- evaluating a proposal -------------------------------------------------


def _encode(model, dials, base_vector, values):
    """The model's standardised vector for a proposed sheet."""
    vector = list(base_vector)
    for pos, slot in enumerate(dials.slot):
        vector[slot] = (values[pos] - model.centre[slot]) / model.spread[slot]
    return vector


def _nearest(model, vector):
    """Distance to the closest past batch, for the trust check."""
    best = None
    for point in model.features:
        total = 0.0
        for j, x in enumerate(vector):
            d = x - point[j]
            total += d * d
            if best is not None and total >= best:
                break
        if best is None or total < best:
            best = total
    return math.sqrt(best) if best is not None else float("inf")


def _cost(dials, start, values, allowed):
    """How big a change this proposal is, in standard deviations plus count."""
    total = 0.0
    touched = 0
    for pos in allowed:
        delta = abs(values[pos] - start[pos])
        if delta <= EPS:
            continue
        move = delta / dials.spread[pos]
        if move < MIN_MOVE_SD:
            continue
        total += move
        touched += 1
    return total + CHANGE_PENALTY * touched, touched


def _evaluate(model, dials, base_vector, values):
    """(predicted score, in-trust) for one proposed sheet."""
    vector = _encode(model, dials, base_vector, values)
    prediction = model.predict(vector)
    if dials.trust == float("inf"):
        return prediction, True
    return prediction, _nearest(model, vector) <= dials.trust


def _rank(prediction, cost, direction):
    """Sort key: reaching the grade first, then the smallest change.

    Proposals that clear the target are ordered purely by how small they
    are, so among all the ways to make the batch good the cheapest wins.
    Proposals that fall short are ordered by how close they get, since a
    batch that cannot be lifted to 6 should still be told how to improve.
    """
    reached = _is_good(prediction, direction)
    if reached:
        return (1, -cost)
    gain = prediction if direction >= 0 else -prediction
    return (0, gain - 0.05 * cost)


# -- the answer ------------------------------------------------------------


def fix(train, row, only=None):
    """The smallest chemistry change predicted to lift this batch's grade.

    Returns {column name: new value} for the readings worth changing, and an
    empty dict when nothing available helps -- which is the honest answer
    for a batch whose sheet is already as good as the cellar's record can
    make it, or when the only readings on offer (``only``) have no purchase
    on its score.

    ``only`` restricts the search to the named readings; goal columns in that
    list are ignored, since Quality+ is the outcome and Alcohol- is an
    objective the winemaker already tracks rather than a dial to turn.

    The target is a predicted Quality+ of 6, the line the cellar calls good,
    using the same nearest-neighbour model as the rest of the assistant.  If
    no reachable sheet gets there, the best improvement found is returned
    rather than nothing: a partial lift is still worth acting on, and the
    winemaker can see from the numbers how far it goes.
    """
    if not train or len(train) < 2 or row is None:
        return {}

    model = step2._model_for(train)
    if not model.ok:
        return {}

    dials = _dials_for(train, model)
    if not dials.ok:
        return {}

    allowed = _normalise_only(only, model.header, dials.cols)
    if not allowed:
        # Either nothing was named that exists, or everything named was a
        # goal column.  There is no dial to turn, so no advice to give.
        return {}

    base_vector = model.encode(row)

    # The batch's own readings, with a gap filled by the cellar's typical
    # value so a proposal never quotes a number the sheet does not have.
    start = []
    for pos, index in enumerate(dials.cols):
        value = step2._to_float(row[index]) if len(row) > index else None
        if value is None:
            value = dials.good_centre[pos]
        start.append(value)

    direction = model.direction if model.direction else 1.0

    current = list(start)
    current_pred, current_ok = _evaluate(model, dials, base_vector, current)
    if not current_ok:
        # The batch's own sheet sits outside the trust radius; judge
        # proposals on their merits anyway rather than refusing everything.
        current_ok = True
    current_cost, _touched = _cost(dials, start, current, allowed)
    current_key = _rank(current_pred, current_cost, direction)

    best_values = list(current)
    best_key = current_key
    best_pred = current_pred

    # Coordinate descent: one reading at a time, keeping any change that
    # improves the ranking, until a whole sweep changes nothing.
    for _sweep in range(MAX_SWEEPS):
        moved = False
        for pos in allowed:
            here = current[pos]
            local_best = here
            local_key = current_key
            local_pred = current_pred

            for value in dials.candidates(pos, here):
                if abs(value - here) <= EPS:
                    continue
                move = abs(value - here) / dials.spread[pos]
                if move < MIN_MOVE_SD:
                    continue

                current[pos] = value
                cost, _n = _cost(dials, start, current, allowed)
                prediction, in_trust = _evaluate(
                    model, dials, base_vector, current
                )
                current[pos] = here

                if not in_trust:
                    # Chemistry the cellar has never made: the model's
                    # opinion about it is extrapolation, not a prediction.
                    continue

                key = _rank(prediction, cost, direction)
                if key > local_key:
                    local_key = key
                    local_best = value
                    local_pred = prediction

            if abs(local_best - here) > EPS:
                current[pos] = local_best
                current_key = local_key
                current_pred = local_pred
                moved = True

                if local_key > best_key:
                    best_key = local_key
                    best_values = list(current)
                    best_pred = local_pred

        if not moved:
            break

    # Nothing beat leaving the batch alone, or the best found is no real
    # improvement on its own sheet: say so by saying nothing.
    if not _better(best_pred, start_prediction(model, dials, base_vector, start), direction):
        return {}

    out = {}
    for pos in allowed:
        delta = best_values[pos] - start[pos]
        if abs(delta) / dials.spread[pos] < MIN_MOVE_SD:
            # Below what the cellar could dose: not worth printing as advice.
            continue
        out[dials.names[pos]] = round(float(best_values[pos]), DECIMALS)
    return out


def start_prediction(model, dials, base_vector, start):
    """The batch's predicted score before any change.

    Kept as its own function so ``fix`` compares its proposal against the
    same quantity it would have reported for the untouched sheet.
    """
    prediction, _in_trust = _evaluate(model, dials, base_vector, start)
    return prediction
