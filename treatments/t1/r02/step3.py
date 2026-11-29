"""step3.py -- confidence and self-assessment for the winemaker's AI assistant.

The last two questions from the winemaker are answered here:

  * "When you say batch A will beat batch B, tell me whether that's a real
    difference or just tasting noise."            -> certify(train, a, b)
  * "How often are your score estimates right on batches you've never seen
    before?"                                     -> accuracy(train, test)

Rows always arrive as a list of lists whose first element is the header row
of strings; the remaining rows hold numbers.  A column name ending in "+" is
a goal to maximize, one ending in "-" is a goal to minimize, and every other
column is an ordinary lab reading.

Both answers lean on the predictor already fitted in step 2, so nothing is
learned twice: the model is fitted once per train list and every batch's
estimate is cached, which is what keeps 500 certify() calls plus one
accuracy() run over a few hundred batches down to seconds.

Honesty note
------------
A test row usually still carries its own panel score in the "Quality+"
column.  Neither function here reads it when forming an estimate -- the
estimate always comes from the lab readings alone, exactly as it would for a
batch the panel has not tasted yet.  accuracy() reads the true score only
afterwards, to mark its own homework.

How "real difference or just tasting noise" is decided
------------------------------------------------------
The step 2 model is re-run out-of-fold over the training rows, giving an
estimate for every past batch that was made without having seen that batch.
Pairs of those batches are then drawn and compared: for each possible
"difference I will not argue about" threshold, we count how often the verdict
would have been right -- naming the better batch when the panel really did
separate them, and saying "same" when the panel gave both the same score.
The threshold that wins that count is the one certify() uses.  So the noise
band is measured from this cellar's own data instead of being guessed.

Plain Python 3 / standard library only.
"""

import math
import random

import step2

# Helpers shared with step 2 (same table conventions, same number handling).
_header_and_data = step2._header_and_data
_as_number = step2._as_number
_mean = step2._mean

MAXIMIZE = "+"
MINIMIZE = "-"

FOLDS = 5                 # folds used for the out-of-fold replay
_PAIR_SAMPLES = 20000     # training pairs drawn to calibrate the noise band
_SEED = 20240613

# Fallback noise band when there is too little history to measure one: half a
# point, i.e. anything smaller than the panel's own smallest step is noise.
_DEFAULT_BAND = 0.5


def _round_half_up(value):
    """Round to the nearest whole panel score, .5 going upwards."""
    return int(math.floor(value + 0.5))


# --------------------------------------------------------------------------
# the judge: a fitted predictor plus a measured noise band
# --------------------------------------------------------------------------

class _Judge(object):
    """Everything needed to rank two batches and to score our own guesses."""

    def __init__(self, train):
        # Hold our own reference to the fitted model, so that step 2's cache
        # being recycled for some other table cannot cost us a refit.
        self.model = step2._model_for(train)
        self.target = self.model.target

        # "Better" normally means a higher score, but if the column we are
        # predicting happens to be a minimized goal, better means lower.
        self.direction = 1
        header = self.model.header
        if self.target is not None and self.target < len(header):
            if header[self.target].endswith(MINIMIZE):
                self.direction = -1

        self.estimates, self.truth = self._out_of_fold()
        self.band = self._calibrate()
        self._guesses = {}

    # -- replaying the model on batches it had not seen ---------------------

    def _out_of_fold(self):
        """One honest estimate per training batch, plus its true score.

        The step 2 hyper-parameters (neighbour count, ridge penalty, mixing
        weight) are kept as they were chosen; only the fit itself is redone
        per fold, which is cheap compared with re-tuning.
        """
        model = self.model
        if not getattr(model, "ready", False):
            return [], []
        if not hasattr(model, "neighbours"):
            return [], []

        points = model.points
        scores = model.scores
        total = len(scores)
        if total < 2 * FOLDS:
            return [], []

        count = model.neighbours
        penalty = model.penalty
        mix = model.mix

        estimates = [0.0] * total
        for fold in range(FOLDS):
            fit_points = []
            fit_scores = []
            for i in range(total):
                if i % FOLDS != fold:
                    fit_points.append(points[i])
                    fit_scores.append(scores[i])
            if not fit_points:
                continue

            matrix, vector, centres, average = step2._gram(fit_points, fit_scores)
            weights = step2._ridge_weights(matrix, vector, penalty)
            room = min(count, len(fit_points))
            low, high = min(fit_scores), max(fit_scores)

            for i in range(fold, total, FOLDS):
                query = points[i]
                found = step2._nearest(fit_points, fit_scores, query, room)
                near = step2._neighbour_average(found)
                if near is None:
                    near = average
                line = step2._linear_predict(query, weights, centres, average)
                estimate = mix * near + (1.0 - mix) * line
                if estimate < low:
                    estimate = low
                elif estimate > high:
                    estimate = high
                estimates[i] = estimate

        return estimates, list(scores)

    # -- how big a gap is worth arguing about ------------------------------

    def _calibrate(self):
        """The gap below which two estimates count as the same batch.

        Every candidate gap is judged on the only thing the winemaker cares
        about: how often the three-way verdict ("A", "B", "same") would have
        matched what the panel actually did on past batches.
        """
        estimates, truth = self.estimates, self.truth
        total = len(truth)
        if total < 2:
            return _DEFAULT_BAND

        records = self._pair_records(estimates, truth)
        if not records:
            return _DEFAULT_BAND
        records.sort()
        size = len(records)

        # right_if_same[k]  : pairs 0..k-1 called "same" and really equal
        # right_if_split[k] : pairs k..end called apart and called correctly
        right_if_same = [0] * (size + 1)
        for i, record in enumerate(records):
            right_if_same[i + 1] = right_if_same[i] + (1 if record[1] else 0)
        right_if_split = [0] * (size + 1)
        for i in range(size - 1, -1, -1):
            _, same, correct = records[i]
            gain = 0 if same else (1 if correct else 0)
            right_if_split[i] = right_if_split[i + 1] + gain

        best_cut = 0
        best_score = right_if_same[0] + right_if_split[0]
        for cut in range(1, size + 1):
            # A threshold can only fall between two different gap sizes.
            if cut < size and records[cut][0] <= records[cut - 1][0]:
                continue
            score = right_if_same[cut] + right_if_split[cut]
            if score > best_score:
                best_score, best_cut = score, cut

        if best_cut <= 0:
            return 0.0                      # never worth saying "same"
        if best_cut >= size:
            return records[size - 1][0] + 1.0   # every gap seen is noise
        return records[best_cut][0]

    def _pair_records(self, estimates, truth):
        """(gap, panel called them equal, we got the direction right) triples."""
        total = len(truth)
        records = []
        pairs = total * (total - 1) // 2

        if pairs <= _PAIR_SAMPLES:
            draws = ((i, j) for i in range(total) for j in range(i + 1, total))
        else:
            rng = random.Random(_SEED)
            def sampled():
                for _ in range(_PAIR_SAMPLES):
                    i = rng.randrange(total)
                    j = rng.randrange(total)
                    if i != j:
                        yield i, j
            draws = sampled()

        for i, j in draws:
            gap = estimates[i] - estimates[j]
            real = truth[i] - truth[j]
            same = (real == 0)
            correct = (gap > 0.0 and real > 0) or (gap < 0.0 and real < 0)
            records.append((abs(gap), same, correct))
        return records

    # -- using it ----------------------------------------------------------

    def guess(self, row):
        """Estimated panel score for one batch, cached per row object.

        The same test batches come back again and again across 500 pairs, so
        caching turns the work into one estimate per distinct batch.
        """
        key = id(row)
        hit = self._guesses.get(key)
        if hit is not None and hit[0] is row:
            return hit[1]
        value = float(self.model.predict(row))
        self._guesses[key] = (row, value)
        return value


_CACHE = {}


def _judge_for(train):
    """Fit and calibrate once per train list; later calls are near-free.

    The train list is kept in the cache entry, so its id() cannot be reused
    by another object while the entry is alive.
    """
    key = (id(train), len(train) if train else 0)
    entry = _CACHE.get(key)
    if entry is not None and entry[0] is train:
        return entry[1]
    judge = _Judge(train)
    _CACHE.clear()
    _CACHE[key] = (train, judge)
    return judge


# --------------------------------------------------------------------------
# "is that a real difference or just tasting noise?"
# --------------------------------------------------------------------------

def certify(train, a, b):
    """Which of two batches will score better: 'A', 'B', or 'same'.

    Both batches are judged from their lab readings alone.  'same' is
    returned when the two estimates sit closer together than the noise band
    measured on the training batches -- that is, when the cellar's own
    history says a gap that small is not something the panel reliably sees.
    """
    judge = _judge_for(train)
    if a is None or b is None:
        return "same"

    gap = judge.direction * (judge.guess(a) - judge.guess(b))
    if abs(gap) < judge.band:
        return "same"
    return "A" if gap > 0.0 else "B"


# --------------------------------------------------------------------------
# "how often are your estimates right on batches you've never seen?"
# --------------------------------------------------------------------------

def accuracy(train, test):
    """Share of test batches whose estimate rounds to the true panel score.

    Learning comes from `train` only; each test batch is estimated from its
    lab readings, then the estimate is rounded to the nearest whole score and
    compared with the score the panel actually gave.  Test rows with no
    recorded score are left out of both counts; with nothing to mark, the
    answer is 0.0.
    """
    judge = _judge_for(train)
    header, data = _header_and_data(test)
    if not data:
        return 0.0

    target = step2._target_index(header) if header else None
    if target is None:
        target = judge.target
    if target is None:
        return 0.0

    hits = 0
    counted = 0
    for row in data:
        truth = _as_number(row[target]) if target < len(row) else None
        if truth is None:
            continue
        counted += 1
        if _round_half_up(judge.guess(row)) == _round_half_up(truth):
            hits += 1

    if not counted:
        return 0.0
    return hits / float(counted)
