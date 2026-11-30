"""Step 3: certification and honest accuracy for the winemaker's assistant.

Two requests are answered here:

    certify(train, a, b) -> 'A' | 'B' | 'same'
        "When you say batch A will beat batch B, tell me whether that's a
        real difference or just tasting noise."

    accuracy(train, test) -> float
        "How often are your score estimates right on batches you've never
        seen before?"

Both rest on step2's nearest-neighbour model, so a certification agrees with
the prediction the assistant would otherwise report.

The idea behind certify is that a prediction is an average over a handful of
similar past batches, and those batches disagree among themselves.  That
disagreement is the panel's own spread -- two batches with near-identical lab
sheets did not get identical scores.  So each batch gets not just a predicted
score but a standard error for it, taken from the weighted scatter of its own
neighbourhood.  A and B are called apart only when the gap between their
predictions is larger than the combined noise in the two estimates *and*
larger than the panel's own resolution: the panel reports whole numbers, so a
gap the rounding cannot see is not a difference the winemaker can act on.

accuracy is deliberately strict and deliberately leak-free: the model is
built from train only, every test batch is scored from its lab sheet alone,
and a batch counts as right only when the rounded guess equals the rounded
true Quality+.
"""

import math

import step2

# A gap must clear this many combined standard errors to be called real.
# 1.96 is the usual two-sided 95% mark: at this setting the assistant is
# wrong about the *direction* of a certified call rarely, which is what the
# winemaker is really asking for when they ask whether to trust it.
Z = 1.96

# The panel scores in whole points, so differences below half a point are
# below the instrument's resolution no matter how confident the arithmetic
# looks.  This floor is what stops certify from certifying rounding dust.
MIN_REAL_GAP = 0.5

# Neighbourhood used to measure local panel spread.  Wider than step2's
# prediction neighbourhood: a spread estimated from 12 points is itself very
# noisy, and under-stating the noise is the failure that matters here.
SPREAD_NEIGHBOURS = 25

EPS = 1e-12


def _effective_n(weights):
    """Kish effective sample size of a weighted average.

    A neighbourhood dominated by one very close batch carries less
    information than its raw count suggests, and this is the standard way to
    say how much less.
    """
    total = sum(weights)
    if total <= EPS:
        return 0.0
    squares = sum(w * w for w in weights)
    if squares <= EPS:
        return 0.0
    return (total * total) / squares


def _predict_with_error(model, vector):
    """Return (prediction, standard_error) for one standardised sheet.

    The prediction matches step2.guess.  The error is the weighted standard
    deviation of panel scores in the batch's own neighbourhood, divided by
    the effective number of batches behind the average.
    """
    n = len(model.features)
    if n == 0:
        return float(model.fallback), float("inf")

    distances = []
    for idx in range(n):
        point = model.features[idx]
        total = 0.0
        for j, x in enumerate(vector):
            d = x - point[j]
            total += d * d
        distances.append((total, idx))
    distances.sort(key=lambda pair: pair[0])

    k_pred = step2.NEIGHBOURS if step2.NEIGHBOURS < n else n
    prediction = _weighted_mean(model, distances[:k_pred])

    # Spread is read off a wider neighbourhood than the prediction, since a
    # scatter estimate needs more points than a location estimate.
    k_spread = SPREAD_NEIGHBOURS if SPREAD_NEIGHBOURS < n else n
    near = distances[:k_spread]

    weights = []
    values = []
    for dist, idx in near:
        weights.append(1.0 / (math.sqrt(dist) + 1e-6))
        values.append(model.targets[idx])

    total_w = sum(weights)
    if total_w <= EPS or len(values) < 2:
        return float(prediction), float("inf")

    centre = sum(w * v for w, v in zip(weights, values)) / total_w
    variance = sum(w * (v - centre) ** 2 for w, v in zip(weights, values)) / total_w

    eff = _effective_n(weights)
    if eff <= 1.0:
        # One batch effectively carries the whole average: nothing to form an
        # opinion about the noise with, so claim none.
        return float(prediction), float("inf")

    # Small-sample correction, then the usual standard error of a mean.
    variance *= eff / (eff - 1.0)
    return float(prediction), math.sqrt(variance / eff)


def _weighted_mean(model, near):
    """step2's distance-weighted prediction over an already sorted slice."""
    if not near:
        return model.fallback
    if near[0][0] <= step2.EPS:
        exact = [model.targets[idx] for dist, idx in near if dist <= step2.EPS]
        return sum(exact) / len(exact)

    weight_total = 0.0
    value_total = 0.0
    for dist, idx in near:
        w = 1.0 / (math.sqrt(dist) + step2.EPS)
        weight_total += w
        value_total += w * model.targets[idx]
    if weight_total <= 0.0:
        return model.fallback
    return value_total / weight_total


def _own_score(model, row):
    """The batch's recorded Quality+, if the sheet carries one."""
    if not row or model.goal_index is None:
        return None
    if len(row) <= model.goal_index:
        return None
    return step2._to_float(row[model.goal_index])


def certify(train, a, b):
    """Say which of two batches will score better, or 'same' if it's noise.

    Returns 'A', 'B' or 'same'.  'same' is the honest answer whenever the
    predicted gap is inside the panel's own resolution or inside the
    uncertainty of the two predictions -- the winemaker asked to be told when
    a call is not worth acting on, and a confident-sounding coin flip is the
    one answer that would cost them a tank.
    """
    model = step2._model_for(train)

    if not model.ok:
        # Nothing to learn from.  If both sheets carry their own scores the
        # comparison is still answerable, but only beyond the panel's
        # resolution.
        own_a = _own_score(model, a)
        own_b = _own_score(model, b)
        if own_a is None or own_b is None:
            return "same"
        gap = own_a - own_b
        if abs(gap) < MIN_REAL_GAP:
            return "same"
        better_a = gap > 0 if model.direction >= 0 else gap < 0
        return "A" if better_a else "B"

    pred_a, err_a = _predict_with_error(model, model.encode(a))
    pred_b, err_b = _predict_with_error(model, model.encode(b))

    gap = pred_a - pred_b

    # Resolution floor first: below this, no amount of certainty in the
    # arithmetic makes the difference visible on a score sheet.
    if abs(gap) < MIN_REAL_GAP:
        return "same"

    if math.isinf(err_a) or math.isinf(err_b):
        return "same"

    threshold = Z * math.sqrt(err_a * err_a + err_b * err_b)
    if abs(gap) <= threshold:
        return "same"

    # Direction depends on the goal: a minimize goal reverses "better".
    better_a = gap > 0 if model.direction >= 0 else gap < 0
    return "A" if better_a else "B"


def accuracy(train, test):
    """Share of unseen batches whose guessed score rounds to the true one.

    The model sees train only; each test batch is predicted from its lab
    readings alone and counted right when round(guess) == round(truth).
    Batches with no recorded Quality+ are not scoreable and are skipped, so
    the figure is a rate over the batches that could actually be checked.
    """
    if not test or len(test) < 2:
        return 0.0

    model = step2._model_for(train)
    test_rows = step2.step1._data(test)
    if not test_rows:
        return 0.0

    # The test sheet may order its columns differently from the training
    # sheet; read the goal column by name where possible.
    goal_index = model.goal_index
    test_header = step2.step1._header(test)
    if goal_index is None or goal_index >= len(test_header):
        goal_index, _ = step2._goal_index(test_header)
    elif model.header and goal_index < len(model.header):
        if test_header[goal_index] != model.header[goal_index]:
            found, _ = step2._goal_index(test_header)
            if found is not None:
                goal_index = found
    if goal_index is None:
        return 0.0

    hits = 0
    checked = 0
    for row in test_rows:
        truth = step2._to_float(row[goal_index]) if len(row) > goal_index else None
        if truth is None:
            continue
        checked += 1
        if model.ok:
            predicted = model.predict(model.encode(row))
        elif model.targets:
            predicted = model.fallback
        else:
            continue
        # The panel reports whole points, so agreement is agreement after
        # rounding both sides to the panel's own grain.
        if round(predicted) == round(truth):
            hits += 1

    if not checked:
        return 0.0
    return hits / float(checked)
