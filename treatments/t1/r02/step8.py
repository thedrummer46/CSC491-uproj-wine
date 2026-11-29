"""step8.py -- advice on what to change, for the winemaker's AI assistant.

Two requests about *acting* on a verdict are answered here:

  * "This batch is heading for a poor score.  What's the smallest change to
    its chemistry that would lift it?"                   -> fix(train, row)
  * "If we can only adjust sulphates and acidity, how should we change them
    to move this batch up a grade?"
                            -> fix(train, row, ["Sulphates", "acidity"])

Rows always arrive as a list of lists whose first element is the header row
of strings; the remaining rows hold numbers.  A column name ending in "+" is
a goal to maximize, one ending in "-" is a goal to minimize, and every other
column is an ordinary lab reading.  The column being lifted is the panel
score ("Quality+").

What may be changed
-------------------
Only the plain lab readings -- the columns with no goal marker.  A goal
column is never touched: "Quality+" is the thing we are trying to move, and
"Alcohol-" is another goal the cellar is already steering, so writing a new
alcohol figure would be rewriting the scoreboard rather than turning a knob
on the cellar floor.  Nor is any reading moved outside the range the cellar
has actually produced: advice the winery cannot act on is not advice.

What "smallest" means
---------------------
Readings live on wildly different scales (total SO2 in the hundreds,
volatile acidity in tenths), so the size of a change is measured in standard
deviations of that reading, summed over the readings changed.  The search
therefore prefers, in order: a change that reaches the next whole grade at
the least total cost; failing that, the change that buys the most score per
standard deviation moved.  An extra reading is only brought in if it adds
real score on top of what is already on the table, so the answer is usually
one or two readings rather than a rewritten lab sheet.

How the search works
--------------------
The verdict comes from the step 2 predictor, unchanged and unrefitted, so
the advice is consistent with what verdict() and explain() say about the same
batch.  Each reading is first probed half a standard deviation either way to
see which way it wants to go; the most promising handful then get a proper
line search, the best move is taken, and the search repeats on the updated
batch.  Once the grade is reached every accepted move is shrunk back towards
"no change" by bisection, so the figures handed over are as close to the
original lab sheet as still does the job.

During the search the neighbour distances are updated one column at a time
(changing one reading shifts every distance by a closed-form amount) instead
of being recomputed from scratch, which is what makes a hundred model calls
per batch cheap.  The change that is finally returned is then re-checked the
slow, exact way -- rounded to the precision the cellar actually records --
and is only reported if it still raises the predicted score.

Cost
----
One fit of the step 2 model for the whole split, then about a hundred model
calls per batch, each a pass over the history: roughly a quarter of a second
per batch, so 50 poor batches land well inside the 90 second budget.

Plain Python 3 / standard library only.
"""

import heapq
import math

import step2

MAXIMIZE = "+"
MINIMIZE = "-"

# One grade up: the next whole panel score above what we expect today.
GRADE = 1.0

# Candidate moves, in standard deviations of the reading itself.
STEPS = (0.15, 0.3, 0.5, 0.75, 1.0, 1.5)
PROBE = 0.5

# How many readings get a full line search, and how many may end up changed.
SHORTLIST = 4
MAX_MOVES = 3

# A second or third reading is only worth touching if it buys this much more
# predicted score than the batch already has.
MIN_GAIN = 0.05

# Bisection steps used to shrink an accepted move back towards no change.
TIGHTEN = 3

# Hard ceiling on model calls per batch, so advice cannot run away with the
# clock on a cellar far larger than one season.
MAX_CALLS = 200

_TINY = 1e-9

_as_number = step2._as_number


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

def _reading_columns(header, target):
    """The plain lab readings: never the score, never another goal."""
    readings = []
    for index, name in enumerate(header):
        if index == target:
            continue
        if name.endswith(MAXIMIZE) or name.endswith(MINIMIZE):
            continue
        readings.append(index)
    return readings


def _squash(name):
    """A column name reduced to something two spellings can agree on."""
    core = str(name).strip()
    while core and core[-1] in (MAXIMIZE, MINIMIZE):
        core = core[:-1]
    core = core.strip().lower()
    for junk in (" ", "_", "-", "."):
        core = core.replace(junk, "")
    # "TotalS02" is "total SO2" with a typed zero; treat them as one name.
    return core.replace("0", "o")


# Words the winemaker might use for a column, mapped to squashed names.
_ALIASES = {
    "chloride": ("cl",),
    "chlorides": ("cl",),
    "salt": ("cl",),
    "sugar": ("residualsugar",),
    "sulfates": ("sulphates",),
    "sulfites": ("sulphates",),
    "sulphites": ("sulphates",),
    "soo2": ("freesoo2", "totalsoo2"),
    "sulfurdioxide": ("freesoo2", "totalsoo2"),
    "sulphurdioxide": ("freesoo2", "totalsoo2"),
    "freesulfurdioxide": ("freesoo2",),
    "totalsulfurdioxide": ("totalsoo2",),
    "acid": ("acidity", "citricacid"),
}


def _decimals(values):
    """How many decimal places this column is actually recorded to."""
    best = 0
    for value in values:
        places = 0
        while places < 4 and abs(value - round(value, places)) \
                > 1e-9 * max(1.0, abs(value)):
            places += 1
        if places > best:
            best = places
        if best >= 4:
            break
    return best


def _grade_up(base, low, high, direction):
    """The score one whole grade better than `base`, or None if there is none."""
    if direction > 0:
        want = math.floor(base + _TINY) + GRADE
        if high is not None and want > high:
            want = high
        return want if want > base + _TINY else None
    want = math.ceil(base - _TINY) - GRADE
    if low is not None and want < low:
        want = low
    return want if want < base - _TINY else None


# --------------------------------------------------------------------------
# the step 2 predictor, asked the same question a hundred times over
# --------------------------------------------------------------------------

class _Fast(object):
    """The step 2 prediction, re-evaluated cheaply when one reading moves.

    The arithmetic is exactly step 2's -- distance-weighted neighbours mixed
    with the ridge trend, clamped to the scores the panel has awarded -- but
    the neighbour distances are carried along and patched one column at a
    time, since

        (new - c)^2 - (old - c)^2 = (new - old) * (new + old - 2c),

    which turns a pass over eleven readings into a pass over one.
    """

    def __init__(self, model):
        self.model = model
        self.scores = list(getattr(model, "scores", []) or [])
        points = getattr(model, "points", []) or []
        self.columns = [list(column) for column in zip(*points)] if points else []
        self.weights = list(getattr(model, "weights", []) or [])
        self.mix = float(getattr(model, "mix", 0.5))
        room = int(getattr(model, "neighbours", 1) or 1)
        self.room = min(room, len(self.scores))

    def distances(self, point):
        """Squared distance from `point` to every past batch."""
        total = [0.0] * len(self.scores)
        for position, column in enumerate(self.columns):
            value = point[position]
            total = [d + (value - c) * (value - c)
                     for d, c in zip(total, column)]
        return total

    def bumped(self, distances, position, old, new):
        """The same distances after one reading moves from `old` to `new`."""
        shift = new - old
        both = new + old
        column = self.columns[position]
        return [d + shift * (both - 2.0 * c)
                for d, c in zip(distances, column)]

    def weight(self, position):
        return self.weights[position] if position < len(self.weights) else 0.0

    def line(self, point):
        """The broad "more of this, less of that" trend at one point."""
        model = self.model
        return step2._linear_predict(point, self.weights, model.centres,
                                     model.linear_average)

    def estimate(self, distances, line):
        """Predicted panel score from a distance array and a trend value."""
        model = self.model
        near = None
        if self.room:
            near = step2._neighbour_average(
                heapq.nsmallest(self.room, zip(distances, self.scores))
            )
        if near is None:
            near = model.average
        value = self.mix * near + (1.0 - self.mix) * line
        if value < model.low:
            return model.low
        if value > model.high:
            return model.high
        return value


# --------------------------------------------------------------------------
# the adviser
# --------------------------------------------------------------------------

class _Fixer(object):
    """Everything needed to say what to change about one batch."""

    def __init__(self, train):
        # Hold our own reference to the fitted model, so that step 2's cache
        # being recycled for another table cannot cost us a refit.
        self.model = step2._model_for(train)
        self.header = self.model.header
        self.target = self.model.target

        # Lifting normally means a higher score, but if the column being
        # predicted is itself a minimized goal, lifting means lower.
        self.direction = 1
        if (self.target is not None and self.target < len(self.header)
                and self.header[self.target].endswith(MINIMIZE)):
            self.direction = -1

        where = dict((column, position)
                     for position, column in enumerate(self.model.features))
        self.slot = {}
        self.low = {}
        self.high = {}
        self.decimals = {}
        self.name = {}
        self.adjustable = []
        for column in _reading_columns(self.header, self.target):
            position = where.get(column)
            if position is None:
                continue
            values = []
            for row in self.model.data:
                if column < len(row):
                    number = _as_number(row[column])
                    if number is not None:
                        values.append(number)
            if len(values) < 2 or min(values) >= max(values):
                continue  # a reading the cellar has never varied
            self.slot[column] = position
            self.low[column] = min(values)
            self.high[column] = max(values)
            self.decimals[column] = _decimals(values)
            self.name[column] = _squash(self.header[column])
            self.adjustable.append(column)

        self.fast = _Fast(self.model)

    # -- which readings we are allowed to move -----------------------------

    def _pick(self, only):
        """The readings this request permits, in the order asked for."""
        if only is None:
            return list(self.adjustable)
        if isinstance(only, str):
            only = [only]
        try:
            asked = list(only)
        except TypeError:
            return []
        wanted = []
        for name in asked:
            for column in self._match(name):
                if column not in wanted:
                    wanted.append(column)
        return wanted

    def _match(self, name):
        """Adjustable readings a requested name refers to, if any.

        Exact names win; failing that a partial name is allowed to stand for
        the readings that contain it, so "acidity" names both acidity
        columns and a goal column named in `only` simply matches nothing.
        """
        key = _squash(name)
        if not key:
            return []
        for candidate in (key,) + _ALIASES.get(key, ()):
            found = [column for column in self.adjustable
                     if self.name[column] == candidate]
            if not found:
                found = [column for column in self.adjustable
                         if candidate in self.name[column]
                         or self.name[column] in candidate]
            if found:
                return found
        return []

    # -- moving one reading ------------------------------------------------

    def _inside(self, column, raw):
        """A proposed value held inside the range the cellar has produced."""
        if raw < self.low[column]:
            return self.low[column]
        if raw > self.high[column]:
            return self.high[column]
        return raw

    def _tidy(self, column, raw):
        """A proposed value at the precision the cellar records."""
        return float(self._inside(column, round(raw, self.decimals[column])))

    def _shift(self, current, column, amount):
        """`column` moved `amount` standard deviations, or None if it cannot."""
        position = self.slot[column]
        mean = self.model.means[position]
        scale = self.model.scales[position]
        raw = self._inside(column, mean + (current[position] + amount) * scale)
        moved = (raw - mean) / scale
        if abs(moved - current[position]) <= _TINY:
            return None
        return moved

    # -- the search --------------------------------------------------------

    def plan(self, row, only=None):
        """The smallest change to this batch's chemistry that lifts its score."""
        model = self.model
        if not model.scores or not getattr(model, "ready", False):
            return {}
        columns = self._pick(only)
        if not columns:
            return {}

        fast = self.fast
        point = list(model.vector(row))
        current = list(point)
        distances = fast.distances(current)
        line = fast.line(current)
        base = fast.estimate(distances, line)
        target = _grade_up(base, model.low, model.high, self.direction)

        calls = [0]

        def look(column, value):
            """What the model would say with one reading set to `value`."""
            calls[0] += 1
            position = self.slot[column]
            fresh = fast.bumped(distances, position, current[position], value)
            trend = line + fast.weight(position) * (value - current[position])
            return fast.estimate(fresh, trend), fresh, trend

        # Which way does each reading want to go?  Half a standard deviation
        # either side is enough to rank them.
        ranked = []
        for column in columns:
            best = None
            for sign in (1.0, -1.0):
                moved = self._shift(current, column, sign * PROBE)
                if moved is None:
                    continue
                gain = self.direction * (look(column, moved)[0] - base)
                if best is None or gain > best[0]:
                    best = (gain, sign)
            if best is not None:
                ranked.append((best[0], best[1], column))
        ranked.sort(key=lambda item: (-item[0], item[2]))

        # With only one or two readings on the table we can afford to try
        # both directions properly; otherwise we trust the probe.
        generous = len(columns) <= 2
        candidates = []
        for _, sign, column in ranked[:SHORTLIST]:
            if generous:
                candidates.append((column, 1.0))
                candidates.append((column, -1.0))
            else:
                candidates.append((column, sign))

        moved = []
        value_now = base
        while len(moved) < MAX_MOVES and calls[0] < MAX_CALLS:
            if target is not None and \
                    self.direction * (value_now - target) >= -_TINY:
                break

            best = None
            for column, sign in candidates:
                if column in moved:
                    continue
                position = self.slot[column]
                seen = set()
                for multiple in STEPS:
                    if calls[0] >= MAX_CALLS:
                        break
                    proposal = self._shift(current, column, sign * multiple)
                    if proposal is None:
                        continue
                    mark = round(proposal, 9)
                    if mark in seen:
                        continue  # clamped to the same edge as a smaller step
                    seen.add(mark)
                    cost = abs(proposal - point[position])
                    if cost <= _TINY:
                        continue
                    got, fresh, trend = look(column, proposal)
                    gain = self.direction * (got - value_now)
                    if gain <= (MIN_GAIN if moved else _TINY):
                        continue
                    reaches = (target is not None and
                               self.direction * (got - target) >= -_TINY)
                    # Reaching the grade beats not reaching it; among moves
                    # that reach it the cheapest wins, among the rest the
                    # most score per standard deviation moved.
                    rank = (1, -cost) if reaches else (0, gain / cost)
                    if best is None or rank > best[0]:
                        best = (rank, column, proposal, got, fresh, trend)

            if best is None:
                break
            _, column, proposal, got, fresh, trend = best
            current[self.slot[column]] = proposal
            distances = fresh
            line = trend
            value_now = got
            moved.append(column)

        # Having cleared the grade, give back as much of each change as the
        # grade allows: the winemaker has to live with these numbers.
        if moved and target is not None and \
                self.direction * (value_now - target) >= -_TINY:
            for column in moved:
                position = self.slot[column]
                near, far = point[position], current[position]
                for _ in range(TIGHTEN):
                    if calls[0] >= MAX_CALLS:
                        break
                    middle = (near + far) / 2.0
                    if abs(middle - far) <= _TINY:
                        break
                    got, fresh, trend = look(column, middle)
                    if self.direction * (got - target) >= -_TINY:
                        current[position] = middle
                        distances = fresh
                        line = trend
                        value_now = got
                        far = middle
                    else:
                        near = middle

        if not moved:
            return {}
        return self._dress(row, point, current, moved)

    # -- writing the advice down -------------------------------------------

    def _dress(self, row, point, current, moved):
        """Turn the search's answer into new values, and check it again.

        The figures are rounded to the precision the cellar records, which is
        a change to the plan, so the rounded sheet is re-scored the slow,
        exact way through step 2 itself.  If rounding has eaten the gain the
        unrounded figures are offered instead, and if neither lifts the
        batch nothing is claimed.
        """
        model = self.model
        exact_base = float(model.predict(row))

        rough = {}
        original = {}
        for column in moved:
            position = self.slot[column]
            raw = model.means[position] + current[position] * model.scales[position]
            rough[column] = self._inside(column, raw)
            number = _as_number(row[column]) if column < len(row) else None
            original[column] = model.means[position] if number is None else number

        tidy = {}
        for column, raw in rough.items():
            value = self._tidy(column, raw)
            if value != self._tidy(column, original[column]):
                tidy[column] = value  # anything else is no change at all

        for candidate in (tidy, rough):
            if not candidate:
                continue
            fresh = self._apply(row, candidate)
            if self.direction * (float(model.predict(fresh)) - exact_base) > _TINY:
                return dict((self.header[column], float(value))
                            for column, value in candidate.items())
        return {}

    def _apply(self, row, candidate):
        """A copy of the batch with the advised readings written in."""
        fresh = list(row)
        need = max(len(self.header), max(candidate) + 1)
        while len(fresh) < need:
            fresh.append(None)
        for column, value in candidate.items():
            fresh[column] = value
        return fresh


_CACHE = {}


def _fixer_for(train):
    """Fit once per train list; every later batch is near-free.

    The train list is kept in the cache entry, so its id() cannot be reused
    by another object while the entry is alive.
    """
    key = (id(train), len(train) if train else 0)
    entry = _CACHE.get(key)
    if entry is not None and entry[0] is train:
        return entry[1]
    fixer = _Fixer(train)
    _CACHE.clear()
    _CACHE[key] = (train, fixer)
    return fixer


# --------------------------------------------------------------------------
# "what's the smallest change that would lift this batch?"
# --------------------------------------------------------------------------

def fix(train, row, only=None):
    """New values for a few lab readings, predicted to lift this batch.

    Returns {column name: new value}, holding only the readings worth
    changing -- usually one or two.  The batch is judged from its lab sheet
    alone (its own score cell, if it has one, is never read), the aim is the
    next whole grade, and among the changes that get there the smallest is
    chosen, measured in standard deviations of the readings involved.  Every
    proposed value stays inside the range the cellar has actually produced
    and is quoted at the precision the cellar records.

    `only` restricts the advice to the readings named -- names may be partial
    or informal, so ["Sulphates", "acidity"] reaches the sulphates column and
    both acidity columns.  Goal columns ("Quality+", "Alcohol-") are never
    changed, whether or not they are named.

    An empty dict means no change on offer would raise the predicted score:
    either the readings allowed have nothing to give, or the batch is already
    as high as the cellar's history goes.
    """
    if row is None or not row:
        return {}
    if not train:
        return {}
    return _fixer_for(train).plan(row, only)
