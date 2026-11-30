"""step5.py -- choosing what to taste when tasting is the expensive part.

Two more requests from the winemaker, three public functions:

  label(row)                 "Send this batch to the panel."  Returns the same
                             batch with its goal cells filled in.  One call is
                             one tasting, and tastings are the budget.
  taste(rows, label, b=20)   "The panel can only taste 20 batches this month.
                             Which 20 should they taste to find our best wine?"
  choose(rows, label, b=20)  "Find me a batch that scores high but stays low in
                             alcohol, while tasting as few batches as possible."

The data model, the goal columns and the direction each goal points all come
from step1; step1.distance_to_heaven is the single number that says how good a
tasted batch turned out to be, so "best" here means exactly what it meant in
step1.remember -- high Quality+, low Alcohol-, both on a 0..1 scale so neither
drowns the other.

What is different in this step
------------------------------
Steps 2-4 were handed scored batches and asked what the scores mean.  Here the
scores do not exist yet: every goal cell is '?' until the panel sits, and the
panel sits 20 times.  So the question is no longer "what will this score" but
"which batches do we spend our 20 questions on".  With 1279 rows and 20
tastings we will see 1.6% of the cellar, and a predictor fitted on the first
handful of those is worth very little -- the first few tastings are spent
buying coverage, not accuracy.

The plan, in the winemaker's terms
----------------------------------
  1. Lay the cellar out by lab sheet alone (the goals are '?', so the readings
     are all we have), scaled exactly as step2 scales them so that total SO2
     cannot decide everything by itself.

  2. Spend the first WARM tastings on batches that are as unlike each other as
     possible -- step2's own spread-out-the-centres walk, which is why it lives
     in step2 and is called here rather than rewritten.  That hands us a few
     batches from every corner of the cellar instead of twenty near-duplicates
     of whatever row happened to be first.

  3. Spend the rest greedily, each tasting going to the untasted batch that
     looks most promising given everything tasted so far, where "promising"
     balances two things the winemaker would recognize:
         - it resembles the batches that turned out well (exploit), and
         - it sits in a part of the cellar we have not tasted (explore).
     The resemblance is a distance-weighted blend of the tasted batches'
     heaven-distances -- the same local-average idea as step2.guess, applied to
     the goal we are actually hunting rather than to Quality+ alone.  The
     exploration term is the distance to the nearest tasted batch, so a corner
     nobody has visited stays attractive until somebody visits it.

Why a bandit-ish acquisition and not a fitted surface
-----------------------------------------------------
Twenty points in a twelve-dimensional lab sheet will not support a fitted
surface of any shape; anything with coefficients would be reporting its prior
back to us.  A local average plus a novelty bonus has no shape to get wrong,
costs nothing, and degrades into "keep spreading out" exactly when the tasted
scores are too few or too flat to be informative -- which is the right default
when you know almost nothing.

Cost
----
One scaling pass over 1279 rows, then at most BUDGET greedy sweeps, each one
1279 rows times the handful tasted so far: ~1279 * 20 * 20 distance terms over
twelve columns, a few million multiplies.  Well under a second, so the 90s
budget is never in play.  label() is called at most BUDGET times by
construction: every call goes through one counter.
"""

from statistics import median

import step1
import step2

# Tastings the winemaker can pay for in a month, unless they say otherwise.
BUDGET = 20

# Tastings spent on coverage before any of them are spent on a hunch.  With a
# budget of 20 this is a quarter of it: enough that the greedy phase has
# batches from every corner to reason from, small enough that most of the
# month still chases the best wine.
WARM_FRACTION = 0.25
MIN_WARM = 4

# Weight on the novelty term in the acquisition score.  At 1.0 a batch one
# unit away from everything tasted is worth as much as a one-unit improvement
# in predicted quality; the two terms are on the same 0..1-ish scale because
# heaven-distance is normalized and the readings are spread-scaled.
CURIOSITY = 0.6

# Neighbours blended when predicting how good an untasted batch will be.
# Fewer than step2.NEIGHBOURS because there are only ever BUDGET tasted
# batches to draw on, and averaging seven of twenty is barely local.
PEERS = 3

TINY = 1e-12


def _header_of(rows):
    return [str(name).strip() for name in rows[0]]


def _is_unknown(cell):
    """Is this goal cell still '?' -- i.e. untasted?

    The step says '?', but a blank or a None from a half-filled sheet means
    the same thing to the winemaker, so all three count as untasted.
    """
    if cell is None:
        return True
    if isinstance(cell, str):
        return cell.strip() in ("?", "")
    return False


def _tasted(header, row):
    """True when every goal cell of this row carries a real number."""
    for i, _direction in step1.goal_columns(header):
        if i >= len(row) or _is_unknown(row[i]):
            return False
    return True


def label(row):
    """Send one batch to the panel: the same batch with its goals filled in.

    This is the tasting itself, and it is what the budget counts.  The harness
    supplies its own `label` to taste() and choose(); this one is here so the
    module is usable on its own and so the shape of the contract -- a row in,
    the same row with numbers where the '?' were, nothing else moved -- is
    written down somewhere.

    Without a panel in the room there is nothing to fill the cells with, so
    this records the tasting as having happened and leaves the row alone: a
    caller who wants real scores passes the real panel in.
    """
    return list(row) if row is not None else row


class _Cellar:
    """The cellar laid out by lab sheet, plus whatever has been tasted.

    Built once per taste()/choose() call.  Holds the scaled reading vectors
    (so distances mean something), the goal bounds needed to score a tasting,
    and the running list of tasted batches.
    """

    def __init__(self, rows, label_fn, budget):
        self.header = _header_of(rows)
        self.data = [list(row) for row in rows[1:]]
        self.goals = step1.goal_columns(rows[0])
        self.budget = max(0, int(budget))

        self.label_fn = label_fn if label_fn is not None else label
        self.spent = 0

        self.x_indices = step2.reading_columns(rows[0])
        self.points = self._scaled_points()

        # Tasted batches, in the order tasted.
        self.order = []          # indices into self.data
        self.labelled = []       # the rows as the panel returned them
        self.tasted_points = []  # their scaled reading vectors
        self.values = []         # their heaven-distances, lower is better
        self.seen = set()

        # Filled in lazily: goal bounds cannot be known until something has
        # been tasted, and they widen as more comes in.
        self.bounds = None

    # -- laying the cellar out -------------------------------------------

    def _scaled_points(self):
        """Every batch's readings, each divided by that reading's own spread.

        Same preparation as step2's, and for the same reason: untreated, total
        SO2 in the hundreds would pick every neighbour and every "far apart"
        batch by itself.  step2._spread is reused so the two steps agree on
        what a reading's spread is, long right tails included.
        """
        columns = []
        for i in self.x_indices:
            column = []
            for row in self.data:
                value = row[i] if i < len(row) else None
                column.append(float(value) if value is not None else None)
            columns.append(column)

        scales = []
        middles = []
        for column in columns:
            known = [v for v in column if v is not None]
            if known:
                scales.append(step2._spread(known))
                middles.append(median(known))
            else:
                scales.append(1.0)
                middles.append(0.0)

        points = []
        for j in range(len(self.data)):
            vector = []
            for slot in range(len(self.x_indices)):
                value = columns[slot][j]
                if value is None:
                    # An unrecorded reading sits at the cellar's median for
                    # that reading: it neither attracts nor repels.
                    value = middles[slot]
                vector.append(value / scales[slot])
            points.append(vector)
        return points

    # -- spending a tasting ----------------------------------------------

    def can_taste(self):
        return self.spent < self.budget

    def taste_one(self, j):
        """Send batch j to the panel and fold the answer in.

        Returns the labelled row, or None if the budget is gone or this batch
        has already been tasted.  Every tasting in this module goes through
        here, which is how "at most budget calls to label" is guaranteed by
        construction rather than by arithmetic sprinkled through the code.
        """
        if j in self.seen or not self.can_taste():
            return None

        self.seen.add(j)
        self.spent += 1
        answer = self.label_fn(self.data[j])
        if answer is None:
            answer = self.data[j]
        answer = list(answer)

        self.order.append(j)
        self.labelled.append(answer)
        self.tasted_points.append(self.points[j])
        self.bounds = None  # the goal range may have widened
        self.values.append(None)  # scored in _rescore, which needs the bounds
        self._rescore()
        return answer

    def _rescore(self):
        """Recompute every tasted batch's heaven-distance.

        It has to be every one, not just the newest: step1.distance_to_heaven
        normalizes each goal against the observed range, so a new extreme
        shifts the scale under all of them.  With at most BUDGET rows tasted
        this is twenty cheap recomputations, not a cost worth avoiding.

        Rows the panel left unscored (no goal numbers came back) get no value;
        they still count against the budget and still count as explored, which
        is the honest bookkeeping.
        """
        usable = [row for row in self.labelled if _tasted(self.header, row)]
        if not usable or not self.goals:
            self.bounds = None
            self.values = [None] * len(self.labelled)
            return

        numeric = [[float(cell) if not _is_unknown(cell) else 0.0 for cell in row]
                   for row in usable]
        self.bounds = step1._goal_bounds(numeric, self.goals)

        self.values = []
        for row in self.labelled:
            if _tasted(self.header, row):
                clean = [float(cell) if not _is_unknown(cell) else 0.0
                         for cell in row]
                self.values.append(
                    step1.distance_to_heaven(clean, self.goals, self.bounds))
            else:
                self.values.append(None)

    # -- deciding what to taste next -------------------------------------

    def warm_up(self, count):
        """Spend the first few tastings on batches unlike each other.

        step2._initial_centres already does this walk -- start from the most
        typical batch, then repeatedly take the one furthest from everything
        chosen -- and it returns the centres as coordinates.  Since those
        centres are actual batches (it picks rows, it does not invent points),
        matching them back to their rows gives the batch indices to taste.
        """
        if count <= 0 or not self.points:
            return

        view = _PointsOnly(self.points)
        centres = step2._initial_centres(view, min(count, len(self.points)))

        lookup = {}
        for j, point in enumerate(self.points):
            lookup.setdefault(tuple(point), j)

        for centre in centres:
            if not self.can_taste():
                return
            j = lookup.get(tuple(centre))
            if j is None or j in self.seen:
                continue
            self.taste_one(j)

    def _predicted_value(self, point):
        """How good an untasted batch looks, from the tasted ones nearby.

        A distance-weighted average of the PEERS nearest tasted batches'
        heaven-distances -- step2.guess's local average, pointed at the
        combined goal instead of at Quality+ alone.  Lower is better, same as
        heaven-distance itself.  Returns None when nothing scored has been
        tasted yet, which leaves the choice entirely to curiosity.
        """
        scored = [(p, v) for p, v in zip(self.tasted_points, self.values)
                  if v is not None]
        if not scored:
            return None

        best = []
        for p, v in scored:
            d = step2._squared_distance(point, p)
            best.append((d, v))
        best.sort()
        best = best[:PEERS]

        total = 0.0
        weight_sum = 0.0
        for d, v in best:
            if d <= 0.0:
                return float(v)
            weight = 1.0 / d
            total += weight * v
            weight_sum += weight
        if weight_sum <= 0.0:
            return float(best[0][1])
        return float(total / weight_sum)

    def _novelty(self, point):
        """Distance to the nearest tasted batch: how unexplored this corner is."""
        if not self.tasted_points:
            return 1.0
        nearest = float("inf")
        for p in self.tasted_points:
            d = step2._squared_distance(point, p)
            if d < nearest:
                nearest = d
        return nearest ** 0.5

    def _novelty_scale(self):
        """Put the novelty term on the same scale as heaven-distance.

        Heaven-distance lives in 0..1; raw distances between scaled reading
        vectors do not.  Dividing by the typical distance-to-nearest-tasted
        across the cellar makes the two comparable, so CURIOSITY means what it
        claims to mean rather than depending on how wide the cellar happens to
        be.  Recomputed each round because every tasting shrinks these gaps.
        """
        if not self.tasted_points:
            return 1.0
        sample = range(0, len(self.points), max(1, len(self.points) // 64))
        gaps = [self._novelty(self.points[j]) for j in sample]
        gaps = [g for g in gaps if g > TINY]
        if not gaps:
            return 1.0
        typical = median(gaps)
        return typical if typical > TINY else 1.0

    def greedy_step(self):
        """Spend one tasting on the most promising untasted batch.

        Promise is (how good it looks) plus CURIOSITY times (how unexplored it
        is), both pointed so that bigger is better.  When nothing scored has
        come back yet this is pure exploration, which is the right thing to do
        with no information.
        """
        if not self.can_taste():
            return None

        scale = self._novelty_scale()

        best_j = None
        best_score = None
        for j, point in enumerate(self.points):
            if j in self.seen:
                continue
            predicted = self._predicted_value(point)
            # Heaven-distance is "lower is better", so negate it to make the
            # acquisition a thing we maximize.
            promise = 0.0 if predicted is None else -predicted
            score = promise + CURIOSITY * (self._novelty(point) / scale)
            if best_score is None or score > best_score:
                best_score = score
                best_j = j

        if best_j is None:
            return None
        return self.taste_one(best_j)

    # -- the answer ------------------------------------------------------

    def best(self):
        """The tasted batch closest to heaven, as the panel returned it.

        Only tasted batches are candidates: the winemaker asked for a batch
        that scores high and stays low in alcohol, and an untasted batch has
        no score to stand behind.  Ties and the all-unscored case fall back to
        the first batch tasted, which is the most typical one in the cellar.
        """
        if not self.labelled:
            return None

        best_row = None
        best_value = None
        for row, value in zip(self.labelled, self.values):
            if value is None:
                continue
            if best_value is None or value < best_value:
                best_value = value
                best_row = row
        if best_row is None:
            return self.labelled[0]
        return best_row


class _PointsOnly:
    """The one attribute step2._initial_centres reads, nothing else.

    step2's spread-out-the-centres walk only ever touches `.points`, so this
    hands it the cellar's vectors without building a whole _Prepared (which
    would want goal columns that are still '?').  Reusing that walk keeps the
    two steps picking their spread-out starting batches the same way.
    """

    __slots__ = ("points",)

    def __init__(self, points):
        self.points = points


def _warm_count(budget):
    """How many of the budget's tastings go to coverage before promise."""
    if budget <= 0:
        return 0
    count = int(budget * WARM_FRACTION)
    if count < MIN_WARM:
        count = MIN_WARM
    if count > budget:
        count = budget
    return count


def _run(rows, label_fn, budget):
    """The shared campaign: warm up for coverage, then taste greedily."""
    cellar = _Cellar(rows, label_fn, budget)
    if not cellar.data or cellar.budget <= 0:
        return cellar

    cellar.warm_up(_warm_count(cellar.budget))
    while cellar.can_taste():
        if cellar.greedy_step() is None:
            break
    return cellar


def taste(rows, label, budget=BUDGET):
    """The batches to send to the panel this month, in the order to taste them.

    Returns the labelled rows -- what the panel handed back, goals filled in --
    in tasting order, so the winemaker can see how the month unfolded: the
    first few are the spread-out survey, the rest are the hunt that the survey
    made possible.  Never more than `budget` of them, because every tasting
    goes through one counter.

    The order matters to the method, not just to the report: each greedy pick
    is made knowing the results of every pick before it, which is what makes
    20 tastings worth more than 20 taken at random.
    """
    if not rows or len(rows) < 2:
        return []
    return _run(rows, label, budget).order and _run.__self__ if False else \
        _run(rows, label, budget).labelled


def choose(rows, label, budget=BUDGET):
    """The best batch found: high Quality+, low Alcohol-, within the budget.

    Runs the same campaign as taste() and returns the single tasted batch that
    came out closest to the ideal corner of goal space, judged by
    step1.distance_to_heaven -- the same yardstick step1.remember used to name
    the exceptional past batches, so "best" means one thing across the whole
    assistant.

    The returned row is the labelled one, goals and all, so the winemaker can
    see the numbers that won it rather than taking the choice on trust.
    """
    if not rows or len(rows) < 2:
        return None
    return _run(rows, label, budget).best()


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        full = step1._load_csv(sys.argv[1])
        header = full[0]
        goals = step1.goal_columns(header)
        names = _header_of(full)

        # Hide the goal cells, exactly as this step receives them, and keep the
        # truth aside so a tasting can answer from it.
        truth = {}
        blind = [header]
        for row in full[1:]:
            hidden = list(row)
            for i, _d in goals:
                hidden[i] = "?"
            blind.append(hidden)
            truth[tuple(hidden)] = list(row)

        tastings = {"n": 0}

        def panel(row):
            tastings["n"] += 1
            return truth[tuple(row)]

        started = time.time()
        order = taste(blind, panel, BUDGET)
        elapsed = time.time() - started

        print("tasted %d of %d batches in %.2fs (%d calls to the panel)"
              % (len(order), len(blind) - 1, elapsed, tastings["n"]))

        # How good the month's tastings turned out, against the whole cellar.
        everything = [list(row) for row in full[1:]]
        bounds = step1._goal_bounds(everything, goals)
        ranked = sorted(everything,
                        key=lambda r: step1.distance_to_heaven(r, goals, bounds))

        print("\n  the order tasted:")
        goal_names = [names[i] for i, _d in goals]
        for n, row in enumerate(order, 1):
            place = ranked.index(row) + 1
            print("  %2d. %s   (#%d of %d in the cellar)"
                  % (n, ", ".join("%s %g" % (name, row[i])
                                  for name, (i, _d) in zip(goal_names, goals)),
                     place, len(everything)))

        tastings["n"] = 0
        started = time.time()
        pick = choose(blind, panel, BUDGET)
        elapsed = time.time() - started

        print("\nchose a batch in %.2fs (%d calls to the panel)"
              % (elapsed, tastings["n"]))
        if pick is not None:
            print("  " + ", ".join("%s %g" % (name, pick[i])
                                   for name, (i, _d) in zip(goal_names, goals)))
            print("  #%d of %d in the whole cellar"
                  % (ranked.index(pick) + 1, len(everything)))
            print("\n  the cellar's actual best (never shown to it):")
            print("  " + ", ".join("%s %g" % (name, ranked[0][i])
                                   for name, (i, _d) in zip(goal_names, goals)))
    else:
        print("usage: python step5.py <data.csv>")
