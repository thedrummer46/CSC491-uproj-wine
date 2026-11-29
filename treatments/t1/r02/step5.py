"""step5.py -- choosing what to taste for the winemaker's AI assistant.

Two requests are answered here:

  * "The panel can only taste 20 batches this month.  Which 20 should they
    taste to find our best wine?"                 -> taste(rows, label, 20)
  * "Find me a batch that scores high but stays low in alcohol, while
    tasting as few batches as possible."          -> choose(rows, label, 20)

Rows arrive as a list of lists whose first element is the header row of
strings.  A column name ending in "+" is a goal to maximize, one ending in
"-" is a goal to minimize, and every other column is an ordinary lab
reading.  In this step the goal cells of every data row ("Alcohol-",
"Quality+") read "?" until the batch is tasted: label(row) hands back the
same batch with its goals filled in, and every call costs one tasting from
the month's budget.

So the lab sheet is free and the panel is expensive.  That shapes the whole
file: the lab readings of all 1279 batches are known from the start and are
used to decide which handful is worth the panel's time.

How the tastings are spent
--------------------------
Two phases, inside one budget:

  * Spread.  The first ~40% of the budget goes to batches that are as
    unlike each other as possible (farthest-point sampling in the scaled
    lab-reading space).  With nothing tasted yet there is no model to
    trust, and a spread-out start means no corner of the cellar is missed.

  * Hunt.  After that, each remaining tasting is aimed.  A small model is
    fitted per goal from the batches tasted so far -- ridge regression for
    the broad trend, distance-weighted neighbours for "batches whose lab
    sheet looked like this tasted about so", mixed and penalised by
    leave-one-out error, which is the only honest error estimate available
    on a dozen rows.  Every untasted batch is then scored by how close its
    predicted goals sit to "heaven" (top quality, lowest alcohol), plus a
    bonus for sitting far from anything tasted.  That bonus is wound down
    to nothing by the last tasting, so the month ends on exploitation.

Each goal is scaled by the range actually seen on the tasted batches, so
quality (a 0-10 panel score) and alcohol (percent) carry equal weight, and
"best" means best compromise -- the smallest distance to heaven -- rather
than best on quality alone.

Cost
----
One run is ~12 aimed tastings, each fitting two tiny models and scoring the
~1270 untasted batches: well under a second of arithmetic on 1279 rows, so
the 90 second budget for a train/test split is never in danger.

Plain Python 3 / standard library only.
"""

import heapq
import math

MAXIMIZE = "+"
MINIMIZE = "-"

# The panel's monthly capacity.
BUDGET = 20

# Share of the budget spent spreading out before the model is trusted.
SPREAD_SHARE = 0.4

# Neighbours used by the "similar lab sheet" half of each goal model.
NEIGHBOURS = 3

# Ridge penalties and mixing weights the leave-one-out check chooses between.
PENALTY_CHOICES = (0.1, 1.0, 10.0, 100.0)
MIX_STEPS = 5

# How strong the "nothing tasted nearby" bonus is at the start of the hunt.
EXPLORE = 0.5

_TINY = 1e-12


# --------------------------------------------------------------------------
# small helpers (kept local so this file stands on its own)
# --------------------------------------------------------------------------

def _header_and_data(rows):
    """Split the incoming table into a header (strings) and the data rows."""
    if not rows:
        return [], []
    header = [str(name).strip() for name in rows[0]]
    data = [row for row in rows[1:] if row]
    return header, data


def _as_number(value):
    """Return value as a float, or None when it is not a usable number.

    This is what turns an untasted "?" goal cell into a plain "unknown".
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None  # drop NaN / infinities
    return number


def _mean(values):
    return sum(values) / float(len(values))


def _goal_columns(header):
    """[(column index, +1 for maximize / -1 for minimize), ...]."""
    goals = []
    for index, name in enumerate(header):
        if name.endswith(MAXIMIZE):
            goals.append((index, 1))
        elif name.endswith(MINIMIZE):
            goals.append((index, -1))
    return goals


def _dist2(left, right):
    return sum((a - b) * (a - b) for a, b in zip(left, right))


def _weighted(found, scores):
    """Distance-weighted mean of some neighbours, or None when there are none.

    `found` holds (squared distance, position) pairs and `scores` maps a
    position to its tasted goal value; positions with no value are skipped.
    """
    total = 0.0
    weight_sum = 0.0
    for distance2, position in found:
        value = scores.get(position)
        if value is None:
            continue
        weight = 1.0 / (math.sqrt(distance2) + 1e-6)
        total += weight * value
        weight_sum += weight
    if weight_sum <= 0.0:
        return None
    return total / weight_sum


# --------------------------------------------------------------------------
# linear algebra: ridge regression on a handful of tasted batches
# --------------------------------------------------------------------------

def _solve(matrix, vector):
    """Gaussian elimination with partial pivoting; tiny systems only."""
    size = len(vector)
    rows = [list(matrix[i]) + [vector[i]] for i in range(size)]
    for col in range(size):
        pivot = max(range(col, size), key=lambda r: abs(rows[r][col]))
        if abs(rows[pivot][col]) < _TINY:
            continue  # column carries no information; its weight stays 0
        rows[col], rows[pivot] = rows[pivot], rows[col]
        pivot_row = rows[col]
        inverse = 1.0 / pivot_row[col]
        for other in range(size):
            if other == col:
                continue
            factor = rows[other][col] * inverse
            if factor:
                target_row = rows[other]
                for c in range(col, size + 1):
                    target_row[c] -= factor * pivot_row[c]
    weights = []
    for i in range(size):
        diagonal = rows[i][i]
        weights.append(rows[i][size] / diagonal if abs(diagonal) > _TINY else 0.0)
    return weights


def _gram(points, targets):
    """Centred cross-products of a design matrix: reused for every penalty."""
    count = len(targets)
    width = len(points[0]) if points else 0
    if not count or not width:
        return [], [], [], (_mean(targets) if count else 0.0)

    centres = [
        sum(point[j] for point in points) / float(count)
        for j in range(width)
    ]
    average = _mean(targets)

    matrix = [[0.0] * width for _ in range(width)]
    vector = [0.0] * width
    for point, target in zip(points, targets):
        centred = [point[j] - centres[j] for j in range(width)]
        offset = target - average
        for i in range(width):
            value = centred[i]
            if value:
                row = matrix[i]
                for j in range(i, width):
                    row[j] += value * centred[j]
                vector[i] += value * offset
    for i in range(width):
        for j in range(i):
            matrix[i][j] = matrix[j][i]
    return matrix, vector, centres, average


def _ridge(matrix, vector, penalty):
    """Solve (X'X + penalty*I) w = X'y for one penalty."""
    width = len(vector)
    if not width:
        return []
    penalised = [list(row) for row in matrix]
    for i in range(width):
        penalised[i][i] += penalty
    return _solve(penalised, vector)


class _Fitted(object):
    """One goal's model: a ridge line plus a mixing weight for neighbours."""

    def __init__(self, weights, centres, average, mix):
        self.weights = weights
        self.centres = centres
        self.average = average
        self.mix = mix

    def line(self, point):
        total = self.average
        for value, weight, centre in zip(point, self.weights, self.centres):
            if weight:
                total += weight * (value - centre)
        return total

    def blend(self, line, near):
        if near is None:
            return line
        return self.mix * near + (1.0 - self.mix) * line


def _fit(points, targets):
    """Fit one goal, choosing the penalty and the mix by leave-one-out error.

    On eight to twenty tasted batches nothing else is defensible: a holdout
    would waste tastings and an untuned model would either over-fit twelve
    rows or ignore them.
    """
    count = len(targets)
    width = len(points[0]) if points else 0
    if not count:
        return _Fitted([0.0] * width, [0.0] * width, 0.0, 0.0)

    average = _mean(targets)
    if count < 3 or not width:
        # Too little to fit a trend; lean on the nearest tasted batches and
        # fall back to the average when there are none.
        return _Fitted([0.0] * width, [0.0] * width, average, 1.0)

    room = min(NEIGHBOURS, count - 1)
    lines = dict((penalty, []) for penalty in PENALTY_CHOICES)
    nears = []
    for leave in range(count):
        fit_points = [points[i] for i in range(count) if i != leave]
        fit_targets = [targets[i] for i in range(count) if i != leave]
        matrix, vector, centres, avg = _gram(fit_points, fit_targets)
        held = points[leave]
        for penalty in PENALTY_CHOICES:
            weights = _ridge(matrix, vector, penalty)
            model = _Fitted(weights, centres, avg, 0.0)
            lines[penalty].append(model.line(held))
        found = heapq.nsmallest(
            room,
            ((_dist2(point, held), j) for j, point in enumerate(fit_points)),
        )
        near = _weighted(found, dict(enumerate(fit_targets)))
        nears.append(avg if near is None else near)

    best = None
    for penalty in PENALTY_CHOICES:
        guessed = lines[penalty]
        for step in range(MIX_STEPS):
            mix = step / float(MIX_STEPS - 1)
            error = 0.0
            for i in range(count):
                estimate = mix * nears[i] + (1.0 - mix) * guessed[i]
                gap = estimate - targets[i]
                error += gap * gap
            if best is None or error < best[0]:
                best = (error, penalty, mix)

    _, penalty, mix = best
    matrix, vector, centres, avg = _gram(points, targets)
    return _Fitted(_ridge(matrix, vector, penalty), centres, avg, mix)


# --------------------------------------------------------------------------
# the hunt: how one month's tastings get spent
# --------------------------------------------------------------------------

class _Hunt(object):
    """A budget of tastings, spent on one cellar of untasted batches."""

    def __init__(self, rows, label, budget=BUDGET):
        self.header, self.data = _header_and_data(rows)
        self.label = label
        try:
            self.budget = max(0, int(budget))
        except (TypeError, ValueError):
            self.budget = BUDGET

        self.goals = _goal_columns(self.header)
        blocked = set(index for index, _ in self.goals)
        self.features = [
            index for index in range(len(self.header)) if index not in blocked
        ]

        self.means, self.scales = self._column_stats()
        self.points = [self._vector(row) for row in self.data]

        self.order = []       # tasted batches, in the order tasted
        self.tasted = []      # their positions in self.data
        self.values = []      # their goal values (None where still unknown)
        self.untasted = set(range(len(self.data)))
        self.calls = 0

    # -- reading the lab sheet --------------------------------------------

    def _column_stats(self):
        """Mean and spread of every lab reading, over all batches.

        The lab sheet of every batch is known before any tasting, so this
        costs nothing from the budget -- and it puts total SO2 (hundreds) on
        the same footing as volatile acidity (tenths).
        """
        means = []
        scales = []
        for index in self.features:
            values = []
            for row in self.data:
                if index < len(row):
                    number = _as_number(row[index])
                    if number is not None:
                        values.append(number)
            if values:
                average = _mean(values)
                variance = sum((v - average) ** 2 for v in values) / float(len(values))
                spread = math.sqrt(variance)
            else:
                average, spread = 0.0, 0.0
            means.append(average)
            scales.append(spread if spread > _TINY else 1.0)
        return means, scales

    def _vector(self, row):
        """One batch's lab sheet, scaled; an unreadable cell becomes typical."""
        point = []
        for position, index in enumerate(self.features):
            number = _as_number(row[index]) if index < len(row) else None
            if number is None:
                point.append(0.0)  # i.e. this column's own average
            else:
                point.append((number - self.means[position]) / self.scales[position])
        return tuple(point)

    def _goal_values(self, row):
        """The goal cells of a tasted batch; None for any still unreadable."""
        values = []
        for index, _ in self.goals:
            number = _as_number(row[index]) if index < len(row) else None
            values.append(number)
        return values

    # -- spending one tasting ---------------------------------------------

    def _taste(self, index):
        """Send one batch to the panel and record what came back."""
        if index not in self.untasted or self.calls >= self.budget:
            return None
        self.untasted.discard(index)
        self.calls += 1

        row = self.data[index]
        given = self.label(row)
        if given is None:
            given = row  # label() filled the row in place, or told us nothing
        self.data[index] = given

        self.order.append(given)
        self.tasted.append(index)
        self.values.append(self._goal_values(given))
        return given

    # -- scoring a batch against "heaven" ---------------------------------

    def _ranges(self):
        """Low and high of every goal, as seen on the tasted batches."""
        ranges = []
        for position in range(len(self.goals)):
            seen = [values[position] for values in self.values
                    if values[position] is not None]
            ranges.append((min(seen), max(seen)) if seen else None)
        return ranges

    def _oriented(self, value, position, ranges):
        """One goal value as 0..1 where 1 is best, using the tasted range."""
        if value is None:
            return 0.0  # unknown: assume the worst rather than hope
        bounds = ranges[position]
        if bounds is None:
            return 0.5
        low, high = bounds
        span = high - low
        if span <= _TINY:
            return 0.5  # every tasting agreed, so this goal separates nothing
        scaled = (value - low) / span
        if self.goals[position][1] < 0:
            scaled = 1.0 - scaled
        return scaled

    def _distance_to_heaven(self, values, ranges):
        """How far a batch sits from top quality at lowest alcohol.

        Smaller is better.  Both goals are weighted equally, so a batch has
        to be good on quality *and* restrained on alcohol to win -- which is
        what the winemaker asked for.
        """
        if not self.goals:
            return 0.0
        total = 0.0
        for position, value in enumerate(values):
            gap = 1.0 - self._oriented(value, position, ranges)
            total += gap * gap
        return math.sqrt(total / len(self.goals))

    # -- phase one: spread out --------------------------------------------

    def _spread(self, count):
        """Batches as unlike one another as possible, by their lab sheets."""
        picks = []
        remaining = sorted(self.untasted)
        if not remaining or count <= 0:
            return picks

        # Start from the most ordinary batch in the cellar, then keep adding
        # whichever batch is furthest from everything picked so far.
        first = min(remaining, key=lambda i: sum(v * v for v in self.points[i]))
        picks.append(first)
        gaps = dict(
            (i, _dist2(self.points[i], self.points[first]))
            for i in remaining if i != first
        )
        while len(picks) < count and gaps:
            nxt = max(gaps, key=lambda i: gaps[i])
            del gaps[nxt]
            picks.append(nxt)
            point = self.points[nxt]
            for i in gaps:
                distance = _dist2(self.points[i], point)
                if distance < gaps[i]:
                    gaps[i] = distance
        return picks

    # -- phase two: aim ----------------------------------------------------

    def _next(self):
        """The untasted batch most worth the panel's next slot."""
        if not self.untasted:
            return None
        if not self.goals or not self.tasted:
            return min(self.untasted)

        candidates = sorted(self.untasted)
        tasted_points = [self.points[i] for i in self.tasted]
        room = min(NEIGHBOURS, len(tasted_points))

        # Neighbour tables are built once and shared by every goal: the same
        # "which tasted batches look like this one" answer serves both the
        # predictions and the "nothing tasted nearby" bonus.
        found_for = []
        nearest = []
        for index in candidates:
            query = self.points[index]
            found = heapq.nsmallest(
                room,
                ((_dist2(point, query), j)
                 for j, point in enumerate(tasted_points)),
            )
            found_for.append(found)
            nearest.append(math.sqrt(found[0][0]) if found else 0.0)

        ranges = self._ranges()
        predicted = [[None] * len(self.goals) for _ in candidates]
        for position in range(len(self.goals)):
            fit_points = []
            fit_values = []
            lookup = {}
            for j, values in enumerate(self.values):
                value = values[position]
                if value is None:
                    continue
                fit_points.append(tasted_points[j])
                fit_values.append(value)
                lookup[j] = value
            if not fit_values:
                continue  # this goal has never come back readable
            model = _fit(fit_points, fit_values)
            for slot, index in enumerate(candidates):
                line = model.line(self.points[index])
                near = _weighted(found_for[slot], lookup)
                predicted[slot][position] = model.blend(line, near)

        # The bonus for unexplored corners is wound down to nothing, so the
        # final tasting of the month is pure exploitation.
        left = self.budget - self.calls - 1
        span = max(1.0, float(self.budget - 1))
        bonus = EXPLORE * (left / span) if left > 0 else 0.0
        width = math.sqrt(len(self.features)) if self.features else 1.0

        best_index = candidates[0]
        best_score = None
        for slot, index in enumerate(candidates):
            promise = 1.0 - self._distance_to_heaven(predicted[slot], ranges)
            score = promise + bonus * (nearest[slot] / width)
            if best_score is None or score > best_score:
                best_score, best_index = score, index
        return best_index

    # -- the whole month ---------------------------------------------------

    def run(self):
        """Spend the budget: spread first, then hunt."""
        if not self.data or self.budget <= 0:
            return self

        spread = int(round(self.budget * SPREAD_SHARE))
        if spread < 2:
            spread = 2
        spread = min(spread, self.budget, len(self.data))
        for index in self._spread(spread):
            self._taste(index)

        while self.calls < self.budget and self.untasted:
            pick = self._next()
            if pick is None:
                break
            if self._taste(pick) is None:
                break  # refused for some reason; stop rather than spin
        return self

    def best(self):
        """The best batch tasted: smallest distance to heaven, ties to the
        one tasted first."""
        if not self.order:
            # Nothing was tasted, so there is nothing to compare; offer the
            # most ordinary batch rather than nothing at all.
            if not self.data:
                return None
            return min(
                range(len(self.data)),
                key=lambda i: sum(v * v for v in self.points[i]),
            ) and self.data[
                min(range(len(self.data)),
                    key=lambda i: sum(v * v for v in self.points[i]))
            ] or self.data[0]

        ranges = self._ranges()
        best_row = self.order[0]
        best_gap = None
        for row, values in zip(self.order, self.values):
            gap = self._distance_to_heaven(values, ranges)
            if best_gap is None or gap < best_gap:
                best_gap, best_row = gap, row
        return best_row


# --------------------------------------------------------------------------
# "which 20 should the panel taste?"
# --------------------------------------------------------------------------

def taste(rows, label, budget=BUDGET):
    """The batches to send to the panel, in the order they should be tasted.

    `label` is called at most `budget` times, once per returned batch, and
    each call hands back that batch with its goal cells filled in.  The
    earlier tastings deliberately spread across the cellar; the later ones
    chase whatever those first results suggested was promising, so the list
    is a plan for the month rather than a ranking.
    """
    return list(_Hunt(rows, label, budget).run().order)


# --------------------------------------------------------------------------
# "find one batch that scores high but stays low in alcohol"
# --------------------------------------------------------------------------

def choose(rows, label, budget=BUDGET):
    """The best batch found while tasting at most `budget` of them.

    "Best" is the smallest distance to heaven -- highest panel score and
    lowest alcohol, each scaled by the range the tastings actually revealed,
    so neither goal can be bought by sacrificing the other.
    """
    return _Hunt(rows, label, budget).run().best()
