"""step4.py -- the assistant that learns while the season is still running.

Two more requests from the winemaker, four public functions:

  start(names)        "Begin the season knowing nothing but the lab sheet's
                       column headings."
  learn(model, row)   "Here is one more batch, scored.  Sharpen your sense of
                       a good batch -- without starting over."
  predict(model, row) "What will the panel give this one?"
  worth(model, row)   "As each new batch comes off the line: is it worth
                       sending to the panel at all?"

The data model, which columns are goals, and which way each goal points all
come from step1; which column the panel scores (Quality+) and which columns
are mere lab readings come from step2, so this step reads the same header the
same way as the earlier ones.

Why not step2's nearest-neighbours again
----------------------------------------
step2 answers "what will this score?" by looking up similar past batches.
That is already incremental in a sense -- a new batch is just one more row --
but every prediction then re-sweeps the whole cellar, and here predictions are
asked for continuously as the season fills up.  So this step keeps a running
*summary* of what has been learned instead of the batches themselves:

  * a linear sense of the lab sheet, updated exactly, one batch at a time, by
    recursive least squares.  Each new batch nudges the coefficients and the
    running covariance; nothing is refitted.  After n batches the coefficients
    are exactly what a from-scratch least-squares fit on those n batches would
    give -- the saving is in the work, not in the answer.

  * a handful of batch kinds (step2.MAX_KINDS of them), each tracking how far
    the panel's scores for that kind sit above or below the linear sense.
    This is where the "fine until it isn't" curvature of volatile acidity and
    the rest gets picked up: the kinds are the local correction the straight
    line cannot make.  A kind's correction is trusted in proportion to how
    many batches it has seen, so a kind with three batches barely moves a
    prediction and one with eighty moves it fully.

Feature scaling without ever refitting
--------------------------------------
Distances and covariances both suffer from raw units (total SO2 in the
hundreds, density at 0.99).  step2 could scale by the spread of a finished
train set; here there is no finished train set, and a scaler that kept
changing would quietly invalidate every update already folded in.  So the
divisors are fixed once, from the magnitudes of the first scored batch, and
never touched again.  That is enough to condition the arithmetic, and because
it is a fixed invertible rescaling, the least-squares answer is unchanged by
it: exactness survives.

Cost
----
Per learn: one pass over the running covariance, (readings + 1)^2 ~ 150
multiplies, plus one sweep over at most five kinds.  Per predict: one dot
product and five distances.  The stated workload -- 1279 learns and ~4,000
predicts -- is a few million floating-point operations end to end, which is
well under a second; the 90s budget is never in play.
"""

import step1
import step2
import step3

# "worth sending to the panel" -- the winemaker's own line in the sand.
WORTH_THRESHOLD = 6.0

# Ridge prior on the coefficients: the running covariance starts at I/RIDGE,
# which is a very loose prior.  It keeps the first few updates from swinging
# wildly while the data has barely pinned the coefficients down, and washes
# out completely once a few dozen batches are in.
RIDGE = 1e-3

# Below this many scored batches, the lab sheet has not said anything
# trustworthy yet, so predictions are the running average score.  Roughly one
# batch per reading plus a little slack.
WARMUP = 15

# Batches a kind needs before its correction is trusted at full strength.
# At n batches the correction counts for n / (n + this).
KIND_SMOOTHING = 10.0

# How many kinds of batch to track -- the same "few kinds" as step2.
MAX_KINDS = step2.MAX_KINDS

# Slowest rate at which a kind's correction follows new evidence.  A plain
# running mean would average in residuals measured against coefficients that
# have since improved; a floor on the rate keeps each kind tracking the
# predictor as it is now.
MIN_KIND_RATE = 0.05

TINY = 1e-12


class _Model:
    """Everything the assistant knows, in a form one batch can update.

    Deliberately all running totals and no stored batches: the point of this
    step is that the season's history lives in the summary, not in a list that
    has to be swept again for every answer.
    """

    __slots__ = ("header", "y_index", "x_indices", "width", "weights",
                 "covariance", "scales", "feature_sums", "count", "score_sum",
                 "score_lo", "score_hi", "kinds")

    def __init__(self, names):
        self.header = [str(name).strip() for name in names]

        # The panel's column and the lab readings, read exactly as step2 does:
        # the goals (Quality+, and the Alcohol- the winemaker is steering) are
        # never inputs, because the whole request is a verdict from the lab
        # sheet alone, before the panel sits.
        self.y_index = step2.quality_column(names)
        self.x_indices = step2.reading_columns(names)

        self.width = len(self.x_indices) + 1  # readings plus an intercept

        self.weights = [0.0] * self.width
        # Inverse of the running "how much have we seen" matrix.  Starting at
        # I/RIDGE is the loose prior described above.
        self.covariance = [[(1.0 / RIDGE if i == j else 0.0)
                            for j in range(self.width)]
                           for i in range(self.width)]

        # Fixed at the first scored batch and never changed afterwards.
        self.scales = None

        self.feature_sums = [0.0] * len(self.x_indices)
        self.count = 0
        self.score_sum = 0.0
        self.score_lo = None
        self.score_hi = None

        # [[centre, batches seen, correction], ...], at most MAX_KINDS of them.
        self.kinds = []

    # -- feature handling ------------------------------------------------

    def _set_scales(self, row):
        """Freeze one divisor per reading, from the first batch's magnitudes.

        A reading that happens to be 0 on the first batch (citric acid often
        is) gets a divisor of 1.0: no scaling, which is harmless, rather than
        a division by zero.
        """
        scales = []
        for i in self.x_indices:
            value = row[i] if i < len(row) else None
            if value is None:
                scales.append(1.0)
            else:
                magnitude = abs(float(value))
                scales.append(magnitude if magnitude > TINY else 1.0)
        self.scales = scales

    def _features(self, row):
        """One batch's lab sheet as [1.0, scaled readings...].

        A reading that was not recorded is filled in with the running average
        of that reading so far, which is the least opinionated thing to say
        about it: it pulls the prediction neither up nor down.
        """
        out = [1.0]
        for slot, i in enumerate(self.x_indices):
            value = row[i] if i < len(row) else None
            if value is None:
                if self.count > 0:
                    out.append(self.feature_sums[slot] / self.count)
                else:
                    out.append(0.0)
            else:
                out.append(float(value) / self.scales[slot])
        return out

    # -- the linear sense of the lab sheet -------------------------------

    def _update_line(self, x, y):
        """Fold one scored batch into the coefficients, exactly.

        Recursive least squares: the running inverse covariance tells us how
        much this batch's direction is already covered by what we have seen,
        and the coefficients move by its surprise times that leftover.
        Returns the residual *before* the update -- this batch as the model
        saw it a moment ago, which is the honest number for the kinds to
        learn their correction from.
        """
        width = self.width
        cov = self.covariance

        # cov . x  (cov is symmetric, so this is also x . cov)
        cx = [0.0] * width
        for i in range(width):
            row_i = cov[i]
            total = 0.0
            for j in range(width):
                total += row_i[j] * x[j]
            cx[i] = total

        denominator = 1.0
        for i in range(width):
            denominator += x[i] * cx[i]
        if denominator < TINY:
            denominator = TINY  # cannot happen for a positive-definite cov

        predicted = 0.0
        for i in range(width):
            predicted += self.weights[i] * x[i]
        residual = y - predicted

        step = residual / denominator
        for i in range(width):
            self.weights[i] += cx[i] * step

        # cov <- cov - (cov.x)(x.cov) / denominator, written symmetrically so
        # rounding cannot let the two halves drift apart over 1279 updates.
        for i in range(width):
            gain = cx[i] / denominator
            row_i = cov[i]
            for j in range(i, width):
                value = row_i[j] - gain * cx[j]
                row_i[j] = value
                cov[j][i] = value

        return residual

    def _line(self, x):
        total = 0.0
        for i in range(self.width):
            total += self.weights[i] * x[i]
        return total

    # -- the kinds of batch ----------------------------------------------

    def _nearest_kind(self, x):
        """The kind whose centre this batch's readings sit closest to."""
        best = None
        best_distance = float("inf")
        for kind in self.kinds:
            centre = kind[0]
            distance = 0.0
            for i in range(1, self.width):
                gap = x[i] - centre[i]
                distance += gap * gap
                if distance >= best_distance:
                    break
            if distance < best_distance:
                best_distance = distance
                best = kind
        return best

    def _update_kinds(self, x, residual):
        """Move the nearest kind towards this batch and update its correction.

        The first MAX_KINDS distinct batches each open a kind of their own;
        after that every batch joins the nearest one, dragging its centre a
        little way over (online k-means: the pull is 1/n, so the centre is the
        running mean of its members, same as step2's recentring step but paid
        for one batch at a time).
        """
        if len(self.kinds) < MAX_KINDS:
            nearest = self._nearest_kind(x)
            if nearest is None or any(abs(x[i] - nearest[0][i]) > TINY
                                      for i in range(1, self.width)):
                self.kinds.append([list(x), 1, 0.0])
                return

        kind = self._nearest_kind(x)
        if kind is None:
            return

        centre, seen, correction = kind
        seen += 1
        for i in range(1, self.width):
            centre[i] += (x[i] - centre[i]) / seen

        # Track the residual at a rate that never drops below MIN_KIND_RATE,
        # so a kind keeps up with the coefficients as they improve.
        rate = 1.0 / seen
        if rate < MIN_KIND_RATE:
            rate = MIN_KIND_RATE
        kind[1] = seen
        kind[2] = correction + (residual - correction) * rate

    def _correction(self, x):
        """This batch's kind's correction, trusted in proportion to its size."""
        kind = self._nearest_kind(x)
        if kind is None:
            return 0.0
        _centre, seen, correction = kind
        return correction * (seen / (seen + KIND_SMOOTHING))

    # -- keeping the answer inside the panel's range ---------------------

    def _plausible(self, value):
        """Clip to the band of scores the panel has actually awarded.

        A linear sense of the lab sheet will happily extrapolate to 11 or to
        2 for a batch unlike anything seen so far.  The panel has never given
        either, so such a number is not a prediction, it is an artefact; the
        nearest score the panel does award is the honest answer.
        """
        if self.score_lo is None:
            return value
        if value < self.score_lo:
            return self.score_lo
        if value > self.score_hi:
            return self.score_hi
        return value


def start(names):
    """An empty model that knows only the header row.

    Nothing has been seen yet, so predict() has nothing to say until the first
    scored batch arrives; what the header does settle immediately is which
    column the panel scores and which columns may be used to guess it.
    """
    return _Model(list(names) if names is not None else [])


def learn(model, row):
    """The model after one more scored batch, updated in place.

    No refitting: one pass over the running covariance moves the coefficients
    to exactly where a fresh fit on every batch so far would have put them,
    and one sweep over the kinds updates the local correction.  Returns the
    model so calls can be chained.

    A row with no recorded score teaches nothing about the panel, so it is
    accepted and ignored rather than treated as an error.
    """
    if model is None:
        return model
    if row is None:
        return model

    y = row[model.y_index] if model.y_index < len(row) else None
    if y is None:
        return model
    y = float(y)

    if model.scales is None:
        model._set_scales(row)

    x = model._features(row)
    residual = model._update_line(x, y)
    model._update_kinds(x, residual)

    # Running totals last, so this batch's own readings do not stand in for
    # themselves when a value is missing.
    for slot in range(len(model.x_indices)):
        model.feature_sums[slot] += x[slot + 1]
    model.count += 1
    model.score_sum += y
    if model.score_lo is None or y < model.score_lo:
        model.score_lo = y
    if model.score_hi is None or y > model.score_hi:
        model.score_hi = y

    return model


def predict(model, row):
    """Predicted Quality+ for one batch, from what has been seen so far.

    The straight line through the lab sheet, plus the correction belonging to
    this batch's kind, clipped to the range of scores the panel awards.  With
    nothing learned yet there is nothing honest to say, so 0.0; in the first
    handful of batches the running average score is the best single number,
    because the readings have not had a chance to show their effect.
    """
    if model is None or model.count == 0 or model.scales is None:
        return 0.0

    average = model.score_sum / model.count
    if model.count < WARMUP or model.width <= 1 or row is None:
        return float(model._plausible(average))

    x = model._features(row)
    value = model._line(x) + model._correction(x)
    return float(model._plausible(value))


def worth(model, row):
    """Is this batch worth sending to the panel?

    True when the predicted score reaches the winemaker's bar of 6.  Answered
    from the running summary, so it costs one dot product -- fast enough to
    call on every batch as it comes off the line.
    """
    return predict(model, row) >= WORTH_THRESHOLD


if __name__ == "__main__":
    import sys
    import time
    from statistics import mean, median

    if len(sys.argv) > 1:
        rows = step1._load_csv(sys.argv[1])
        train, test = step2._split(rows)
        y_index = step2.quality_column(rows[0])
        name = str(rows[0][y_index]).strip()

        started = time.time()
        model = start(rows[0])
        checkpoints = []
        for n, row in enumerate(train[1:], 1):
            learn(model, row)
            if n % 100 == 0:
                # The workload: score every held-out batch after every 100.
                hits = 0
                errors = []
                for probe in test:
                    guessed = predict(model, probe)
                    truth = float(probe[y_index])
                    errors.append(abs(guessed - truth))
                    if step3._nearest_point(guessed) == step3._nearest_point(truth):
                        hits += 1
                checkpoints.append((n, hits / len(test), mean(errors)))
        elapsed = time.time() - started

        print("streamed %d scored batches, scoring %d held out every 100"
              % (len(train) - 1, len(test)))
        print("  %.2fs for the whole split\n" % elapsed)

        print("  after    right to the point   mean error")
        for n, share, error in checkpoints:
            print("  %5d    %15.1f%%   %10.3f" % (n, 100.0 * share, error))

        flat = float(median([float(r[y_index]) for r in train[1:]]))
        same = sum(1 for r in test
                   if step3._nearest_point(flat) == step3._nearest_point(r[y_index]))
        print("\n  always-guess-%.0f  %.1f%% right to the point"
              % (flat, 100.0 * same / len(test)))

        # The verdict the winemaker actually acts on.
        sent = [r for r in test if worth(model, r)]
        good = [r for r in test if float(r[y_index]) >= WORTH_THRESHOLD]
        sent_good = sum(1 for r in sent if float(r[y_index]) >= WORTH_THRESHOLD)
        print("\nworth sending to the panel (predicted %s >= %.0f)"
              % (name, WORTH_THRESHOLD))
        print("  would send %d of %d held-out batches" % (len(sent), len(test)))
        if sent:
            print("  of those, %d really scored %.0f+  (%.1f%%)"
                  % (sent_good, WORTH_THRESHOLD, 100.0 * sent_good / len(sent)))
        if good:
            print("  caught %d of the %d batches that deserved it  (%.1f%%)"
                  % (sent_good, len(good), 100.0 * sent_good / len(good)))

        print("\nkinds of batch the season taught it:")
        for k, (_centre, seen, correction) in enumerate(model.kinds, 1):
            print("  kind %d: %4d batches, runs %+.2f points against the line"
                  % (k, seen, correction))
    else:
        print("usage: python step4.py <data.csv>")
