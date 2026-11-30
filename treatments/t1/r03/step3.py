"""Step 3: say how much to trust the assistant's verdicts.

Data layout (the same as steps 1 and 2):

    rows[0]  -> header, a list of column-name strings
    rows[1:] -> one list of numbers per batch

A column name ending in ``+`` is a goal to maximise, one ending in ``-`` a
goal to minimise; every other column is a plain lab reading.

Two requests are answered:

* ``certify(train, a, b)`` -- which of two batches will score better, or
  ``'same'`` when the gap between them is smaller than the assistant's own
  error bar, i.e. just tasting noise.
* ``accuracy(train, test)`` -- the share of unseen batches whose estimated
  score rounds to the panel's actual ``Quality+``.

Where the error bar comes from
------------------------------
The scores themselves come from step 2, so the two modules can never
disagree about what a prediction is.  What step 3 adds is a sense of scale:
the training batches are put through a 5-fold cross-validation, every batch
is scored by a model that never saw it, and those honest out-of-fold
estimates are compared with the panel's real verdicts.  That gives both

* a *decision threshold* -- the gap below which "A beats B" is not worth
  saying, chosen as the gap that best reproduces the known pairwise verdicts
  of the training cellar, and
* an optional *calibration* of the estimates themselves, since a regression
  pulled towards the middle of the range can round to the wrong whole number
  even when it is close.

No test batch is ever consulted for either: both are fixed from ``train``
alone, cached against it, and reused for all 500 pairs and all 320 test
batches.

Cost
----
One cache fill costs five step-2 model builds (the folds) plus the one real
model, each well under a second for a 320-row cellar, and one sweep over the
~51k training pairs.  After that every ``certify`` is two cached lookups.
A whole train/test split lands in a few seconds.
"""

import math
import random

import step2

#: Folds used to score the training batches with models that never saw them.
FOLDS = 5

#: Panel gap (in score points) still counted as "the same batch" when the
#: decision threshold is being tuned.  Panel scores are whole numbers here,
#: so 0.0 means "only an exact tie is a tie"; raise it to 1.0 to treat
#: one-point differences as noise too.
TIE_DELTA = 0.0

#: Threshold used when there are too few batches to tune one: half a point,
#: the finest distinction the panel itself can record.
DEFAULT_THRESHOLD = 0.5

#: Training pairs examined while tuning the threshold (all of them, for any
#: cellar up to ~490 batches).
MAX_PAIRS = 120000

#: Calibration search: stretch about the mean, then shift.  Only adopted if
#: it beats the uncalibrated estimates by a clear margin, so a lucky grid
#: point cannot talk us into it.
GAINS = (0.8, 0.9, 1.0, 1.1, 1.2, 1.3)
OFFSETS = (-0.2, -0.1, 0.0, 0.1, 0.2)
CALIBRATION_MARGIN = 0.02
MIN_CALIBRATION_ROWS = 50

SEED = 20250
_TINY = 1e-12


# ---------------------------------------------------------------- helpers


def _split(rows):
    """Return ``(header, data)`` with the header as plain strings."""
    if not rows:
        return [], []
    header = [str(name) for name in rows[0]]
    data = [row for row in rows[1:] if row is not None]
    return header, data


def _mean(values):
    return sum(values) / float(len(values)) if values else 0.0


def _round_half_up(value):
    """Round to the nearest whole number, halves going away from zero.

    The panel records whole scores, so "is the estimate right?" means "does
    it round to the same whole number?" -- and 6.5 should read as 7, not as
    Python's bankers' 6.
    """
    if value >= 0:
        return float(math.floor(value + 0.5))
    return -float(math.floor(-value + 0.5))


def _sample_pairs(n, count, rng):
    """``count`` distinct index pairs from ``range(n)``, for big cellars."""
    seen = set()
    while len(seen) < count:
        i = rng.randrange(n)
        j = rng.randrange(n)
        if i == j:
            continue
        if i > j:
            i, j = j, i
        seen.add((i, j))
    return sorted(seen)


# ------------------------------------------------------------ the error bar


class _Judge(object):
    """Everything step 3 learns from one ``train`` list, built once.

    Reuses step 2's notion of which column the panel score is (and its
    reading of a cell) on purpose: if the two modules disagreed about the
    target, the error bar would be measuring the wrong thing.
    """

    def __init__(self, train):
        self.train = train  # keeps the list alive, so id() stays meaningful
        header, data = _split(train)
        self.header = header
        self.target = step2._target_index(header)
        self.gain = 1.0
        self.offset = 0.0
        self.threshold = DEFAULT_THRESHOLD
        self.centre = 0.0
        self.low = None
        self.high = None
        self.ready = False
        self._seen = {}

        if self.target is None:
            return  # no panel score on the sheet: nothing to be sure about

        usable = [r for r in data if step2._value(r, self.target) is not None]
        if not usable:
            return
        y = [step2._value(r, self.target) for r in usable]
        self.centre = _mean(y)
        self.low = min(y)
        self.high = max(y)
        self.ready = True

        if len(usable) < 2 * FOLDS:
            # Too few batches to hold any out honestly: keep the defaults.
            return

        out_of_fold = self._out_of_fold(header, usable)
        keep = [i for i, p in enumerate(out_of_fold) if p is not None]
        if len(keep) < 2 * FOLDS:
            return
        preds = [out_of_fold[i] for i in keep]
        truth = [y[i] for i in keep]

        if len(keep) >= MIN_CALIBRATION_ROWS:
            self.gain, self.offset = self._calibrate(preds, truth)
        tuned = [self._adjust(p) for p in preds]
        self.threshold = self._tune_threshold(tuned, truth)

    # ------------------------------------------------------- honest scoring

    def _out_of_fold(self, header, usable):
        """Score every training batch with a model that never saw it.

        The folds interleave (batch *i* goes to fold ``i % FOLDS``), so a
        cellar that happens to arrive sorted by quality still gives every
        fold a mix.  One sub-cellar list is built per fold and held for the
        whole fold, so step 2 builds five models in total rather than one
        per batch.
        """
        n = len(usable)
        folds = [i % FOLDS for i in range(n)]
        preds = [None] * n
        for fold in range(FOLDS):
            inside = [usable[i] for i in range(n) if folds[i] != fold]
            if not inside:
                continue
            sub = [header] + inside
            for i in range(n):
                if folds[i] == fold:
                    preds[i] = step2.guess(sub, usable[i])
        return preds

    # --------------------------------------------------------- calibration

    def _adjust(self, value):
        """Apply the calibration, then clip to the range the panel has used."""
        out = self.centre + self.gain * (value - self.centre) + self.offset
        if self.low is not None and out < self.low:
            out = self.low
        if self.high is not None and out > self.high:
            out = self.high
        return out

    def _calibrate(self, preds, truth):
        """Pick a stretch-and-shift that rounds to the right whole number more often.

        A least-squares fit is pulled towards the middle of the range, which
        can park an estimate just the wrong side of a rounding boundary.
        Stretching it back out is judged purely on the out-of-fold batches,
        and only adopted if it wins by ``CALIBRATION_MARGIN``; otherwise the
        estimates are left exactly as step 2 made them.
        """
        n = float(len(preds))

        def rate(gain, offset):
            hits = 0
            for p, t in zip(preds, truth):
                v = self.centre + gain * (p - self.centre) + offset
                if v < self.low:
                    v = self.low
                elif v > self.high:
                    v = self.high
                if abs(_round_half_up(v) - t) <= 1e-9:
                    hits += 1
            return hits / n

        base = rate(1.0, 0.0)
        scored = []
        for gain in GAINS:
            for offset in OFFSETS:
                # Best rate first, then the mildest change, for stable ties.
                scored.append(
                    (-rate(gain, offset), abs(gain - 1.0) + abs(offset), gain, offset)
                )
        scored.sort()
        best = scored[0]
        if -best[0] >= base + CALIBRATION_MARGIN:
            return best[2], best[3]
        return 1.0, 0.0

    # ----------------------------------------------------- the threshold

    def _tune_threshold(self, preds, truth):
        """The smallest gap worth calling a difference.

        Every pair of training batches is a question the panel has already
        answered: A better, B better, or a tie.  Asking the out-of-fold
        estimates the same questions at a given threshold gives a hit rate
        for the real differences and a hit rate for the real ties, and the
        threshold kept is the one with the best average of the two.  The
        average (rather than the plain total) matters because ties are a
        large share of pairs on a whole-number scale: scoring them together
        would otherwise be won by calling everything ``'same'`` -- or, in a
        cellar with few ties, by never saying it.

        Pairs are swept in order of estimated gap, so all candidate
        thresholds are evaluated in one pass.
        """
        n = len(preds)
        total_pairs = n * (n - 1) // 2
        if total_pairs <= MAX_PAIRS:
            index_pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]
        else:
            index_pairs = _sample_pairs(n, MAX_PAIRS, random.Random(SEED))

        events = []  # (estimated gap, 0 = real tie, 1 = right call, 2 = wrong call)
        ties = 0
        directional = 0
        for i, j in index_pairs:
            panel = truth[i] - truth[j]
            gap = preds[i] - preds[j]
            size = abs(gap)
            if abs(panel) <= TIE_DELTA + _TINY:
                ties += 1
                events.append((size, 0))
            else:
                directional += 1
                if size > 0.0 and (gap > 0) == (panel > 0):
                    events.append((size, 1))
                else:
                    events.append((size, 2))

        if not events or (not ties and not directional):
            return DEFAULT_THRESHOLD
        events.sort()

        tie_hits = 0            # real ties called 'same' (gap <= threshold)
        right_above = sum(1 for _, kind in events if kind == 1)

        def score():
            parts = []
            if ties:
                parts.append(tie_hits / float(ties))
            if directional:
                parts.append(right_above / float(directional))
            return sum(parts) / len(parts) if parts else 0.0

        position = 0
        count = len(events)
        while position < count and events[position][0] <= 0.0:
            kind = events[position][1]
            if kind == 0:
                tie_hits += 1
            elif kind == 1:
                right_above -= 1
            position += 1
        best_score = score()
        best_threshold = 0.0

        while position < count:
            level = events[position][0]
            while position < count and events[position][0] <= level:
                kind = events[position][1]
                if kind == 0:
                    tie_hits += 1
                elif kind == 1:
                    right_above -= 1
                position += 1
            current = score()
            # '>=' keeps the largest threshold that ties for best: when two
            # cut-offs do equally well, the cautious one is the right answer.
            if current >= best_score:
                best_score = current
                best_threshold = level
        return best_threshold

    # ------------------------------------------------------------ scoring

    def predict(self, row):
        """Calibrated estimate for one batch, memoised by its readings.

        ``certify`` asks about the same test batches again and again across
        500 pairs, so each distinct lab sheet is scored once.
        """
        if not self.ready:
            return 0.0
        try:
            key = tuple(row)
        except TypeError:
            key = None
        if key is not None:
            cached = self._seen.get(key)
            if cached is not None:
                return cached
        value = self._adjust(step2.guess(self.train, row))
        if key is not None:
            self._seen[key] = value
        return value


# ------------------------------------------------------- one-slot cache


_CACHED = None


def _judge(train):
    """Build (or reuse) the error bar for ``train``.

    Cached against the list's identity, exactly as step 2 caches its model;
    holding a reference keeps that identity from being recycled.
    """
    global _CACHED
    if _CACHED is not None and _CACHED.train is train and len(_CACHED.train) == len(train):
        return _CACHED
    _CACHED = _Judge(train)
    return _CACHED


# ---------------------------------------------------------------- answers


def certify(train, a, b):
    """Which batch the panel will prefer: ``'A'``, ``'B'`` or ``'same'``.

    ``'same'`` is not a refusal to answer -- it is the honest answer when the
    two estimates sit closer together than the assistant's own out-of-fold
    error, so that calling a winner would be reading the noise rather than
    the wine.  Neither batch's own panel score is consulted, only its lab
    readings and the past batches in ``train``.
    """
    if a is None or b is None:
        return "same"
    judge = _judge(train)
    if not judge.ready:
        return "same"
    gap = judge.predict(a) - judge.predict(b)
    if abs(gap) <= judge.threshold:
        return "same"
    return "A" if gap > 0 else "B"


def accuracy(train, test):
    """Share of unseen batches whose estimated score rounds to the real one.

    Learned from ``train`` only and checked against ``test``, so this is the
    hit rate on batches the assistant has never seen.  Test batches with no
    readable ``Quality+`` cannot be marked right or wrong and are left out of
    both halves of the fraction.
    """
    judge = _judge(train)
    header, data = _split(test)
    if not data:
        return 0.0

    target = step2._target_index(header) if header else None
    if target is None:
        target = judge.target
    if target is None:
        return 0.0

    hits = 0
    total = 0
    for row in data:
        truth = step2._value(row, target)
        if truth is None:
            continue
        total += 1
        if abs(_round_half_up(judge.predict(row)) - truth) <= 1e-9:
            hits += 1
    return hits / float(total) if total else 0.0
