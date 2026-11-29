"""step9.py -- sanity checks for the winemaker's AI assistant.

Two warnings the winemaker asked for are issued here:

  * "Flag any lab sheet that looks wrong: a typo, a broken sensor, a reading
    that doesn't fit."                                   -> odd(train, row)
  * "Warn me when a batch is unlike anything we've made before, so I don't
    trust a prediction for it."                          -> novel(train, row)

Rows always arrive as a list of lists whose first element is the header row
of strings; the remaining rows hold numbers.  A column name ending in "+" is
a goal to maximize, one ending in "-" is a goal to minimize, and every other
column is an ordinary lab reading.

Which columns are inspected
---------------------------
Everything on the lab sheet: every column except the panel score ("Quality+")
itself, which is not a sensor reading and is not printed before the panel
sits.  "Alcohol-" is a goal the cellar would like held down but it is still a
number the lab measures, so a wrong figure there is just as much a wrong lab
sheet as a wrong pH.  Batches with no recorded score are kept as history
here, since nothing in this file needs a score to be useful.

The two questions are genuinely different
-----------------------------------------
A sheet can be *wrong* -- somebody typed 34 for a pH of 3.4, or an SO2 probe
has died and is writing zeros -- which means the numbers should not be
believed at all.  A batch can instead be *new*: every reading is plausible on
its own and the sheet is internally consistent, but no batch anywhere near it
has ever been made, so a prediction for it is an extrapolation.  The first is
a data problem, the second a coverage problem, and a batch can be either,
both or neither.

How "looks wrong" is decided
----------------------------
Three kinds of check, and a sheet only has to fail one:

  * Impossible cells.  A reading that will not parse as a number in a column
    the cellar always fills in; a zero or a negative in a column that has
    never read at or below zero (the classic signature of a failed probe); a
    value in a column the cellar has never varied.  None of these can be
    true of a healthy sheet, so none of them cost a false alarm.

  * Tails.  How far past the cellar's own 1st/99th percentile the reading
    sits, measured in the distance from the median out to that percentile.
    Quoting the gap that way is skew-aware: residual sugar has a long right
    tail and density has almost none, and both are judged by their own shape
    rather than against one shared notion of "a few sigmas".

  * Readings that do not fit each other.  Each reading is predicted from all
    the *other* readings by ridge regression (density from acidity, sugar and
    alcohol, and so on) and the leftover is scored against how large that
    reading's leftovers usually are.  This is the check that catches a probe
    drifting quietly inside the normal range: the figure looks ordinary until
    it is read next to the rest of the sheet.

Both scored checks are turned into a yes/no by a line measured from this
cellar's own batches -- a Tukey fence on the scores of the training sheets,
never below the 99th percentile of them -- so at most about one training
sheet in a hundred would be called wrong, whatever the cellar's habits are.
The regression leftovers used to set that line are out-of-fold, so a sheet is
never judged against a model that had already seen it.

How "unlike anything we've made" is decided
-------------------------------------------
In the same scaled reading space the predictor works in, so the warning is
about the ground the predictor actually stands on.  A batch is new when its
distance to its 5th-nearest past batch is further than past batches sit from
their own 5th-nearest neighbour -- the same fenced, self-calibrated line as
above, with a little slack, since crying wolf over an ordinary batch is worse
than staying quiet.  A reading sitting outside the whole range the cellar has
ever produced also counts: whatever else is true, no batch like that has been
made before.

Cost
----
One calibration per train list: a handful of passes over the history for the
cross-products, plus leave-one-out neighbour distances on a bounded sample of
rows.  After that each call is one pass over the history (novel) or a dozen
tiny dot products (odd).  320 of each on 1279 training rows is a few seconds.

Plain Python 3 / standard library only.
"""

import heapq
import math
import random

MAXIMIZE = "+"
MINIMIZE = "-"

# --- "unlike anything we've made before" ----------------------------------
# Which neighbour the novelty distance is measured to.  The 5th rather than
# the 1st, so one freak twin in the history cannot vouch for a batch.
NEIGHBOURS = 5

# Past batches used to calibrate the novelty line.  Bounded so that a cellar
# far larger than one season cannot turn calibration into an O(n^2) crawl.
CALIBRATION_ROWS = 400

# A reading this far beyond the whole observed range (as a share of that
# range) is by itself enough to call the batch new.
RANGE_SLACK = 0.25

# --- "this sheet looks wrong" ---------------------------------------------
# Folds used for the out-of-fold leftovers that set the "doesn't fit" line.
FOLDS = 3

# A column must be filled in this often in the history before a blank in it
# is treated as a fault rather than as normal for this cellar.
MIN_READABLE = 0.95

# How the flagging lines are drawn from the cellar's own scores.
CUTOFF_QUANTILE = 0.99
FENCE = 1.5
ODD_SLACK = 1.1
NOVEL_SLACK = 1.25

# Floors for the two lines, so a cellar with unusually tidy history does not
# end up flagging its own ordinary variation.  A tail score of 1.0 means
# "exactly on the 99th percentile"; a fit score of 1.0 means "a typical
# leftover for this reading".
TAIL_FLOOR = 2.0
FIT_FLOOR = 4.0

_TINY = 1e-12
_SEED = 20240926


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

    A cell that will not parse, or that parses to NaN or an infinity, is
    exactly the sort of thing a broken sensor writes, so the callers below
    treat a None here as a fault rather than quietly working around it.
    """
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _mean(values):
    return sum(values) / float(len(values))


def _median(values):
    """Median of a non-empty list of numbers."""
    ordered = sorted(values)
    size = len(ordered)
    middle = size // 2
    if size % 2:
        return ordered[middle]
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _quantile(ordered, fraction):
    """Linear-interpolated quantile of a sorted, non-empty list."""
    size = len(ordered)
    if size == 1:
        return ordered[0]
    spot = fraction * (size - 1)
    low = int(math.floor(spot))
    high = low + 1 if low + 1 < size else size - 1
    weight = spot - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _spread(values, centre):
    """A robust spread: the median absolute deviation, put on sigma's scale.

    Falls back on the plain standard deviation when more than half the column
    sits on one value, which would otherwise give a spread of zero.
    """
    if not values:
        return 0.0
    deviation = _median([abs(value - centre) for value in values])
    if deviation > _TINY:
        return 1.4826 * deviation
    average = _mean(values)
    variance = sum((value - average) ** 2 for value in values) / float(len(values))
    return math.sqrt(variance) if variance > 0.0 else 0.0


def _target_index(header):
    """Which column holds the panel score, i.e. the one column that is not
    a lab reading at all.

    A column literally called "quality" and marked as a goal wins; failing
    that the first maximized goal; failing that the last column, so that a
    table with no goal markers at all still behaves sensibly.
    """
    goals = [
        index for index, name in enumerate(header)
        if name.endswith(MAXIMIZE) or name.endswith(MINIMIZE)
    ]
    for index in goals:
        if header[index][:-1].strip().lower().startswith("quality"):
            return index
    for index, name in enumerate(header):
        if name.endswith(MAXIMIZE):
            return index
    if goals:
        return goals[0]
    return len(header) - 1 if header else None


def _cutoff(scores, floor, slack):
    """The line past which a score counts as a warning.

    A Tukey fence on the training sheets' own scores, never below their 99th
    percentile and never below `floor`.  Measuring it this way means the
    answer adapts to how ragged a particular cellar's records are, instead of
    imposing one threshold on every winery.
    """
    if not scores:
        return floor
    ordered = sorted(scores)
    low = _quantile(ordered, 0.25)
    high = _quantile(ordered, 0.75)
    fence = high + FENCE * (high - low)
    tail = _quantile(ordered, CUTOFF_QUANTILE)
    measured = fence if fence > tail else tail
    measured *= slack
    return measured if measured > floor else floor


# --------------------------------------------------------------------------
# linear algebra: one reading predicted from all the others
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


def _cross(points, rows, width):
    """Column means and centred cross-products over a subset of batches.

    One pass gives everything every per-column regression needs: the system
    for predicting reading j from the others is just this matrix with row and
    column j struck out, so eleven models cost one pass rather than eleven.
    """
    count = len(rows)
    if not count or not width:
        return [0.0] * width, [[0.0] * width for _ in range(width)]

    totals = [0.0] * width
    for i in rows:
        point = points[i]
        for j in range(width):
            totals[j] += point[j]
    means = [total / float(count) for total in totals]

    matrix = [[0.0] * width for _ in range(width)]
    for i in rows:
        point = points[i]
        centred = [point[j] - means[j] for j in range(width)]
        for a in range(width):
            value = centred[a]
            if value:
                row = matrix[a]
                for b in range(a, width):
                    row[b] += value * centred[b]
    for a in range(width):
        for b in range(a):
            matrix[a][b] = matrix[b][a]
    return means, matrix


def _leave_one_out_model(means, matrix, j, width, penalty):
    """Ridge weights for predicting reading j from every other reading."""
    others = [c for c in range(width) if c != j]
    if not others:
        return others, []
    system = [[matrix[a][b] for b in others] for a in others]
    for i in range(len(others)):
        system[i][i] += penalty
    vector = [matrix[j][b] for b in others]
    return others, _solve(system, vector)


def _fitted(point, means, j, others, weights):
    """What the rest of the sheet says reading j should have been."""
    total = means[j]
    for column, weight in zip(others, weights):
        if weight:
            total += weight * (point[column] - means[column])
    return total


# --------------------------------------------------------------------------
# the inspector: the cellar's own habits, measured once
# --------------------------------------------------------------------------

class _Inspector(object):
    """Everything needed to call a sheet wrong or a batch new."""

    def __init__(self, train):
        header, data = _header_and_data(train)
        self.header = header
        self.data = data
        self.target = _target_index(header)

        # Every column except the panel score is part of the lab sheet.
        self.columns = [
            index for index in range(len(header)) if index != self.target
        ]
        self.width = len(self.columns)
        self.ready = bool(data) and bool(self.width)
        self._points = {}
        if not self.ready:
            return

        self._column_stats()
        self.scaled = [self.vector(row) for row in data]
        self.lanes = list(zip(*self.scaled)) if self.scaled else []

        self._fit_models()
        self._calibrate_sheet()
        self._calibrate_novelty()

    # -- what a normal sheet looks like ------------------------------------

    def _column_stats(self):
        """Per-reading habits of the cellar: centre, spread, tails, limits."""
        data = self.data
        total = float(len(data))

        self.median = []
        self.sigma = []
        self.mean = []
        self.scale = []
        self.low = []
        self.high = []
        self.low_tail = []
        self.high_tail = []
        self.reliable = []
        self.constant = []
        self.never_negative = []
        self.never_zero = []

        for index in self.columns:
            values = []
            for row in data:
                if index < len(row):
                    number = _as_number(row[index])
                    if number is not None:
                        values.append(number)

            if not values:
                # A column the cellar has never managed to record: it can
                # tell us nothing, so every check below sits this one out.
                self.median.append(0.0)
                self.sigma.append(0.0)
                self.mean.append(0.0)
                self.scale.append(1.0)
                self.low.append(0.0)
                self.high.append(0.0)
                self.low_tail.append(0.0)
                self.high_tail.append(0.0)
                self.reliable.append(False)
                self.constant.append(False)
                self.never_negative.append(False)
                self.never_zero.append(False)
                continue

            ordered = sorted(values)
            centre = _median(values)
            average = _mean(values)
            variance = sum((v - average) ** 2 for v in values) / float(len(values))
            deviation = math.sqrt(variance) if variance > 0.0 else 0.0

            self.median.append(centre)
            self.sigma.append(_spread(values, centre))
            self.mean.append(average)
            self.scale.append(deviation if deviation > _TINY else 1.0)
            self.low.append(ordered[0])
            self.high.append(ordered[-1])
            self.low_tail.append(_quantile(ordered, 1.0 - CUTOFF_QUANTILE))
            self.high_tail.append(_quantile(ordered, CUTOFF_QUANTILE))
            self.reliable.append(len(values) >= MIN_READABLE * total)
            self.constant.append(ordered[0] >= ordered[-1])
            self.never_negative.append(ordered[0] >= 0.0)
            self.never_zero.append(ordered[0] > 0.0)

    def readings(self, row):
        """One sheet as plain numbers, with None left in place for a fault."""
        found = []
        length = len(row)
        for index in self.columns:
            found.append(_as_number(row[index]) if index < length else None)
        return found

    def vector(self, row):
        """One sheet on a comparable footing; a blank becomes typical.

        Scaling by each reading's own spread is what lets total SO2 (in the
        hundreds) and volatile acidity (in tenths) be compared at all, and a
        blank is filled with the column average so that one missing cell
        cannot make a batch look new all by itself.
        """
        point = []
        for position, value in enumerate(self.readings(row)):
            if value is None:
                point.append(0.0)  # i.e. this column's own average
            else:
                point.append((value - self.mean[position]) / self.scale[position])
        return tuple(point)

    def point_of(self, row):
        """The scaled sheet, cached per row object.

        odd() and novel() are both asked about the same batch, so preparing
        it once halves the per-batch work.
        """
        key = id(row)
        hit = self._points.get(key)
        if hit is not None and hit[0] is row:
            return hit[1]
        point = self.vector(row)
        self._points[key] = (row, point)
        return point

    # -- "a reading that doesn't fit the rest of the sheet" ----------------

    def _fit_models(self):
        """Predict every reading from the others, and learn what the leftovers
        normally look like.

        The models used on new sheets see the whole history; the leftovers
        that set the flagging line are collected out-of-fold, so a training
        sheet is never measured against a model that already knew it.
        """
        width = self.width
        points = self.scaled
        total = len(points)
        # The diagonal of a standardized cross-product matrix is about `n`,
        # so a penalty that grows with the history keeps the shrinkage gentle
        # but always present, even where two readings move together exactly.
        penalty = 1.0 + 0.01 * total

        means, matrix = _cross(points, range(total), width)
        self.fit_means = means
        self.fit_models = [
            _leave_one_out_model(means, matrix, j, width, penalty)
            for j in range(width)
        ]

        leftovers = [[] for _ in range(width)]
        if total >= 2 * FOLDS and width >= 2:
            for fold in range(FOLDS):
                kept = [i for i in range(total) if i % FOLDS != fold]
                held = [i for i in range(total) if i % FOLDS == fold]
                if not kept or not held:
                    continue
                fold_means, fold_matrix = _cross(points, kept, width)
                models = [
                    _leave_one_out_model(fold_means, fold_matrix, j, width, penalty)
                    for j in range(width)
                ]
                for i in held:
                    point = points[i]
                    for j in range(width):
                        others, weights = models[j]
                        guess = _fitted(point, fold_means, j, others, weights)
                        leftovers[j].append(point[j] - guess)
        else:
            # Too little history to replay honestly; the in-sample leftovers
            # of a heavily penalised fit are the best available stand-in.
            for i in range(total):
                point = points[i]
                for j in range(width):
                    others, weights = self.fit_models[j]
                    guess = _fitted(point, means, j, others, weights)
                    leftovers[j].append(point[j] - guess)

        self.fit_scale = []
        for j in range(width):
            values = leftovers[j]
            if len(values) < 2:
                self.fit_scale.append(None)
                continue
            spread = _spread(values, _median(values))
            self.fit_scale.append(spread if spread > _TINY else None)

    def fit_score(self, point, available):
        """Worst "this reading disagrees with the others" score on a sheet."""
        worst = 0.0
        for j in range(self.width):
            scale = self.fit_scale[j]
            if scale is None or not available[j]:
                continue
            others, weights = self.fit_models[j]
            guess = _fitted(point, self.fit_means, j, others, weights)
            score = abs(point[j] - guess) / scale
            if score > worst:
                worst = score
        return worst

    # -- "a reading in the far tail of what we have seen" ------------------

    def tail_score(self, position, value):
        """How far past the cellar's 1st/99th percentile one reading sits.

        1.0 means standing exactly on that percentile.  The gap is divided by
        the distance from the median out to the percentile on the *same* side,
        so a reading with a long tail is not punished for having one.
        """
        centre = self.median[position]
        if value > centre:
            reach = self.high_tail[position] - centre
        elif value < centre:
            reach = centre - self.low_tail[position]
        else:
            return 0.0
        if reach <= _TINY:
            reach = self.sigma[position]
        if reach <= _TINY:
            return 0.0  # a column with no spread; the hard checks own it
        return abs(value - centre) / reach

    def sheet_tail(self, values):
        """Worst tail score across one sheet."""
        worst = 0.0
        for position, value in enumerate(values):
            if value is None:
                continue
            score = self.tail_score(position, value)
            if score > worst:
                worst = score
        return worst

    def _calibrate_sheet(self):
        """Draw both "looks wrong" lines from the training sheets."""
        tails = []
        fits = []
        for row, point in zip(self.data, self.scaled):
            values = self.readings(row)
            available = [value is not None for value in values]
            tails.append(self.sheet_tail(values))
            fits.append(self.fit_score(point, available))
        self.tail_cutoff = _cutoff(tails, TAIL_FLOOR, ODD_SLACK)
        self.fit_cutoff = _cutoff(fits, FIT_FLOOR, ODD_SLACK)

    # -- "unlike anything we have made before" -----------------------------

    def distances(self, query):
        """Squared distance from one sheet to every past batch.

        Accumulated a column at a time: eleven passes over an array of
        numbers is markedly cheaper in plain Python than one pass over
        eleven-element rows, and this is the hot loop of the whole file.
        """
        total = [0.0] * len(self.scaled)
        for position, lane in enumerate(self.lanes):
            value = query[position]
            total = [d + (value - c) * (value - c) for d, c in zip(total, lane)]
        return total

    def neighbour_gap(self, query, skip=None):
        """Distance out to the k-th nearest past batch.

        `skip` drops one batch from the history, which is how a training
        batch is measured without being allowed to be its own neighbour.
        """
        total = self.distances(query)
        if skip is not None and skip < len(total):
            total[skip] = float("inf")
        room = self.neighbours
        if room <= 0:
            return 0.0
        found = heapq.nsmallest(room, total)
        if not found:
            return 0.0
        gap = found[-1]
        if gap == float("inf"):
            return float("inf")
        return math.sqrt(gap)

    def _calibrate_novelty(self):
        """How far past batches sit from their own k-th nearest neighbour."""
        total = len(self.scaled)
        self.neighbours = min(NEIGHBOURS, max(1, total - 1))
        if total < 2:
            # One batch is not a history; anything but that batch is new.
            self.novel_cutoff = _TINY
            return

        if total <= CALIBRATION_ROWS:
            sample = range(total)
        else:
            rng = random.Random(_SEED)
            sample = rng.sample(range(total), CALIBRATION_ROWS)

        gaps = []
        for i in sample:
            gap = self.neighbour_gap(self.scaled[i], skip=i)
            if gap != float("inf"):
                gaps.append(gap)
        cutoff = _cutoff(gaps, 0.0, NOVEL_SLACK)
        self.novel_cutoff = cutoff if cutoff > _TINY else _TINY

    def out_of_range(self, values):
        """True when a reading sits outside everything the cellar has made."""
        for position, value in enumerate(values):
            if value is None:
                continue
            low = self.low[position]
            high = self.high[position]
            span = high - low
            if span <= _TINY:
                span = self.sigma[position]
            if span <= _TINY:
                if abs(value - low) > _TINY:
                    return True
                continue
            margin = RANGE_SLACK * span
            if value < low - margin or value > high + margin:
                return True
        return False

    # -- the two verdicts --------------------------------------------------

    def wrong(self, row):
        """True when this lab sheet should not be believed."""
        values = self.readings(row)

        for position, value in enumerate(values):
            if value is None:
                # A blank only counts as a fault in a column this cellar
                # normally fills in; otherwise blanks are just its habits.
                if self.reliable[position]:
                    return True
                continue
            if self.constant[position]:
                # A reading the cellar has never varied suddenly varying is
                # a fault in the record, not a discovery.
                if abs(value - self.median[position]) > _TINY:
                    return True
                continue
            if self.never_negative[position] and value < 0.0:
                return True
            if self.never_zero[position] and value == 0.0:
                return True  # the classic dead-probe reading

        if self.sheet_tail(values) > self.tail_cutoff:
            return True

        available = [value is not None for value in values]
        if self.fit_score(self.point_of(row), available) > self.fit_cutoff:
            return True
        return False

    def unseen(self, row):
        """True when no past batch is anything like this one."""
        if self.out_of_range(self.readings(row)):
            return True
        gap = self.neighbour_gap(self.point_of(row))
        return gap > self.novel_cutoff


_CACHE = {}


def _inspector_for(train):
    """Measure the cellar's habits once per train list; later calls are cheap.

    The train list is kept in the cache entry, so its id() cannot be reused
    by another object while the entry is alive.
    """
    key = (id(train), len(train) if train else 0)
    entry = _CACHE.get(key)
    if entry is not None and entry[0] is train:
        return entry[1]
    inspector = _Inspector(train)
    _CACHE.clear()
    _CACHE[key] = (train, inspector)
    return inspector


# --------------------------------------------------------------------------
# "flag any lab sheet that looks wrong"
# --------------------------------------------------------------------------

def odd(train, row):
    """True when this batch's lab sheet looks wrong rather than unusual.

    Three ways a sheet earns the flag: a cell that cannot be a reading at all
    (unparseable, or a zero or negative in a column that has never read that
    low -- a failed probe); a reading out in the far tail of what this cellar
    has ever recorded, which is what a misplaced decimal point looks like;
    or a reading that contradicts the rest of its own sheet, which is what a
    drifting sensor looks like while its figures still seem plausible.

    The flagging lines are measured from the training sheets themselves, so
    roughly one sheet in a hundred of a cellar's own normal records would be
    called wrong.  With no history to compare against, nothing is flagged --
    there is no basis for calling a sheet wrong.
    """
    if row is None or not row:
        return False
    inspector = _inspector_for(train)
    if not inspector.ready:
        return False
    return bool(inspector.wrong(row))


# --------------------------------------------------------------------------
# "warn me when a batch is unlike anything we've made before"
# --------------------------------------------------------------------------

def novel(train, row):
    """True when no batch in `train` resembles this one.

    The warning means a prediction for this batch is an extrapolation: it is
    raised when the batch's distance to its 5th-nearest past batch is further
    than past batches sit from their own 5th-nearest neighbour, or when any
    reading falls outside the whole range the cellar has produced.  Distances
    are taken in the scaled reading space the predictor itself works in, so
    the warning is about the ground that prediction stands on.

    The sheet itself may be perfectly sound -- that is a separate question,
    answered by odd().  With no history at all every batch is unlike anything
    made before, so the warning is raised.
    """
    if row is None or not row:
        return False
    inspector = _inspector_for(train)
    if not inspector.ready:
        return True
    return bool(inspector.unseen(row))
