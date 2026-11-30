"""Step 5: deciding what to taste when tasting is the scarce thing.

Two requests are answered here:

    taste(rows, label, budget=20) -> [labelled rows, in the order tasted]
        "The panel can only taste 20 batches this month.  Which 20 should
        they taste to find our best wine?"

    choose(rows, label, budget=20) -> row
        "Find me a batch that scores high but stays low in alcohol, while
        tasting as few batches as possible."

In this step the goal cells of every data row -- Alcohol- and Quality+ --
read '?' until the batch is actually tasted.  ``label(row)`` fills them in
and counts as one tasting.  The lab readings, by contrast, are on the sheet
for all 1279 batches from the start, free of charge.

That asymmetry is the whole problem.  There is no training set to fit on and
no honest way to guess a score before the first tasting, so the twenty
tastings have to do two jobs at once: learn what the lab sheet says about
the panel, and land on a good batch.  Both functions therefore run the same
sequential search, and it is the one search both requests describe -- the
twenty batches ``taste`` returns are exactly the twenty it would spend to
find a winner, so the panel's month and the winemaker's pick agree about
what "best" means.

How the search spends a budget of 20:

    1.  About the first 40% of the budget is a spread, chosen before any
        tasting from the lab readings alone by farthest-point sampling:
        start at the most ordinary batch in the cellar and repeatedly add
        the batch least like anything picked so far.  This is deliberate
        rather than random -- a random eight can easily be eight ordinary
        reds, and with a budget this small there is no recovering from that.

    2.  Every remaining tasting is chosen by the batches already tasted.  A
        heavily ridge-penalised linear fit of each goal on the standardised
        lab readings is refitted from scratch after each tasting (twenty
        points, eleven readings -- a fit this cheap is not worth updating
        cleverly), and the next batch is the one maximising

            predicted standing  +  explore x unlikeness

        where "unlikeness" is the distance to the nearest batch already
        tasted.  The explore term starts at 1.0 and decays to 0.1 over the
        run: early tastings should map the cellar, the last ones have to
        cash in.

Why a penalised line and not step 2's nearest neighbours: with eight to
twenty tasted batches there is no neighbourhood to average over.  The ridge
penalty (``RIDGE_FLOOR + width/n``) is strong on purpose; because the
predictions are turned into z-scores across the candidates before they are
used, shrinking them all does not make the search timid, it only keeps the
*direction* it believes in from being invented out of ten-odd points.

How "high Quality+ but low Alcohol-" is scored: each goal is measured in
units of how much it varies across the batches tasted, then combined as
``1.0 x quality - 0.6 x alcohol``.  Quality is the headline the winemaker
asked for and alcohol is the qualifier, so it carries the smaller weight.
Because both weights are positive, the batch ``choose`` returns can never be
beaten on both goals at once by another batch it tasted.

Cost: at most 20 tastings, 20 solves of an 11x11 system, and 20 passes over
1279 standardised sheets -- hundredths of a second, so the 90-second limit
is never in play.
"""

import math

import step1
import step2
import step4

# The panel's monthly capacity, and so the default budget for both requests.
BUDGET = 20

# Share of the budget spent mapping the cellar before any tasting informs a
# choice, and the floor on that share for tiny budgets.
INIT_FRACTION = 0.4
MIN_INIT = 3

# How the two goals trade off.  Quality+ is what was asked for; Alcohol- is
# the qualifier, and rides along at a smaller weight.
MAXIMIZE_WEIGHT = 1.0
MINIMIZE_WEIGHT = 0.6

# Ridge penalty in standardised coordinates.  The width/n term is what
# carries the opening tastings, when there are more readings than batches.
RIDGE_FLOOR = 0.05

# Weight on unlikeness, decayed across the adaptive tastings.
EXPLORE_START = 1.0
EXPLORE_END = 0.1

EPS = 1e-12


# -- sheets ----------------------------------------------------------------


def _reading_indices(header):
    """Lab-reading columns: everything not declared a goal.

    The goal cells read '?' until tasted, so they are not inputs -- using
    them would mean asking the panel for the answer before predicting it.
    """
    return [
        i
        for i, name in enumerate(header)
        if not (name.endswith("+") or name.endswith("-"))
    ]


def _standardise(data, cols):
    """Standardise the lab readings of every batch, tasted or not.

    The readings are free for all 1279 batches, so the scales are measured
    over the whole cellar; nothing here comes from a tasting.  A missing
    reading sits at the column's mean, which pulls the batch toward no
    extreme.
    """
    centre = []
    spread = []
    for i in cols:
        values = []
        for row in data:
            v = step2._to_float(row[i]) if len(row) > i else None
            if v is not None:
                values.append(v)
        if values:
            m = sum(values) / len(values)
        else:
            m = 0.0
        if len(values) > 1:
            var = sum((v - m) ** 2 for v in values) / (len(values) - 1)
            s = math.sqrt(var)
        else:
            s = 0.0
        centre.append(m)
        spread.append(s if s > EPS else 1.0)

    points = []
    for row in data:
        point = []
        for pos, i in enumerate(cols):
            v = step2._to_float(row[i]) if len(row) > i else None
            if v is None:
                point.append(0.0)
            else:
                point.append((v - centre[pos]) / spread[pos])
        points.append(point)
    return points


def _squared(a, b):
    total = 0.0
    for j, x in enumerate(a):
        d = x - b[j]
        total += d * d
    return total


def _zscores(values):
    """Rescale a list to mean 0, spread 1; all zeros if it does not vary."""
    n = len(values)
    if n == 0:
        return []
    m = sum(values) / n
    var = sum((v - m) ** 2 for v in values) / n
    if var <= EPS:
        return [0.0] * n
    s = math.sqrt(var)
    return [(v - m) / s for v in values]


# -- opening spread --------------------------------------------------------


def _initial(points, count):
    """Pick a spread of batches from the lab readings alone.

    Farthest-point sampling: the first batch is the most ordinary one in the
    cellar (closest to its centre), and each next batch is whichever is
    least like everything picked so far.  Returns the chosen indices and,
    for each batch, the squared distance to its nearest chosen batch -- the
    search reuses that as its measure of unlikeness.
    """
    n = len(points)
    width = len(points[0])

    centroid = [sum(p[j] for p in points) / n for j in range(width)]
    first = 0
    best = _squared(points[0], centroid)
    for i in range(1, n):
        d = _squared(points[i], centroid)
        if d < best:
            best = d
            first = i

    chosen = [first]
    dmin = [_squared(points[i], points[first]) for i in range(n)]
    used = set(chosen)

    while len(chosen) < count and len(used) < n:
        pick = None
        pick_d = None
        for i in range(n):
            if i in used:
                continue
            if pick is None or dmin[i] > pick_d:
                pick = i
                pick_d = dmin[i]
        if pick is None:
            break
        chosen.append(pick)
        used.add(pick)
        here = points[pick]
        for i in range(n):
            d = _squared(points[i], here)
            if d < dmin[i]:
                dmin[i] = d

    return chosen, dmin


# -- the fit ---------------------------------------------------------------


def _fit(points, idxs, values):
    """Ridge fit of one goal on the standardised readings of tasted batches.

    The goal is z-scored first, so the returned prediction is in units of
    how much that goal varies across what has been tasted.  Returns
    (base, coefficients), with coefficients None when there is nothing to
    fit -- too few tastings, a goal that has not varied, or statistics too
    degenerate to solve -- in which case the goal simply says nothing about
    where to taste next.
    """
    m = len(idxs)
    if m < 2:
        return 0.0, None

    mean_v = sum(values) / m
    var = sum((v - mean_v) ** 2 for v in values) / (m - 1)
    if var <= EPS:
        return 0.0, None
    sd = math.sqrt(var)
    targets = [(v - mean_v) / sd for v in values]

    width = len(points[0])
    if width == 0:
        return 0.0, None

    sheets = [points[i] for i in idxs]
    col_mean = [sum(x[j] for x in sheets) / m for j in range(width)]
    tgt_mean = sum(targets) / m

    matrix = [[0.0] * width for _ in range(width)]
    rhs = [0.0] * width
    for x, t in zip(sheets, targets):
        dx = [x[j] - col_mean[j] for j in range(width)]
        dt = t - tgt_mean
        for a in range(width):
            xa = dx[a]
            rhs[a] += xa * dt
            row_a = matrix[a]
            for b in range(a + 1):
                row_a[b] += xa * dx[b]

    scale = 1.0 / m
    for a in range(width):
        rhs[a] *= scale
        for b in range(a + 1):
            value = matrix[a][b] * scale
            matrix[a][b] = value
            matrix[b][a] = value

    # Strong by design: eleven readings against at most twenty tastings.
    penalty = RIDGE_FLOOR + float(width) / m
    for a in range(width):
        matrix[a][a] += penalty

    coef = step4._cholesky_solve(matrix, rhs)
    if coef is None:
        return 0.0, None

    base = tgt_mean
    for a in range(width):
        base -= coef[a] * col_mean[a]
    return base, coef


def _predict(base, coef, point):
    total = base
    for j, w in enumerate(coef):
        if w:
            total += w * point[j]
    return total


# -- tasting ---------------------------------------------------------------


def _taste_one(label, row):
    """Spend one tasting and return the filled-in sheet.

    ``label`` is allowed either to hand back a new row or to fill the one it
    was given in place; both are accepted.
    """
    out = label(row)
    if out is None:
        out = row
    return list(out)


def _goal_value(row, index):
    if len(row) <= index:
        return None
    return step2._to_float(row[index])


def _best_of(tasted, goals):
    """The best tasted batch: high on maximize goals, low on minimize ones.

    Each goal is measured in units of its spread across what was tasted,
    then combined with the stated weights.  Both weights being positive, the
    winner cannot be beaten on every goal at once by another tasted batch.
    """
    if not tasted:
        return None
    if not goals:
        return tasted[0]

    scores = [0.0] * len(tasted)
    counted = False
    for index, direction in goals:
        values = [_goal_value(row, index) for row in tasted]
        known = [v for v in values if v is not None]
        if len(known) < 2:
            continue
        m = sum(known) / len(known)
        var = sum((v - m) ** 2 for v in known) / (len(known) - 1)
        if var <= EPS:
            continue
        sd = math.sqrt(var)
        weight = MAXIMIZE_WEIGHT if direction > 0 else MINIMIZE_WEIGHT
        for a, v in enumerate(values):
            if v is None:
                # Untasted on this goal: credited nothing either way rather
                # than being flattered by a guess.
                continue
            scores[a] += weight * direction * (v - m) / sd
        counted = True

    if not counted:
        return tasted[0]

    best = 0
    for a in range(1, len(tasted)):
        if scores[a] > scores[best]:
            best = a
    return tasted[best]


def _search(rows, label, budget):
    """Run the shared search once; return (tasted rows in order, best row)."""
    if not rows or len(rows) < 2 or not callable(label):
        return [], None
    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = BUDGET
    if budget < 1:
        return [], None

    header = step1._header(rows)
    data = step1._data(rows)
    n = len(data)
    if n == 0:
        return [], None
    if budget > n:
        budget = n

    goals = step1._objectives(header)
    cols = _reading_indices(header)

    tasted = []

    if not cols or not goals:
        # Either there is nothing on the sheet to reason from, or nothing is
        # declared a goal.  Taste an even walk through the cellar and report
        # honestly what came back, rather than pretending to search.
        stride = n // budget if budget else 1
        if stride < 1:
            stride = 1
        i = 0
        while i < n and len(tasted) < budget:
            tasted.append(_taste_one(label, data[i]))
            i += stride
        return tasted, _best_of(tasted, goals)

    points = _standardise(data, cols)

    n_init = int(round(budget * INIT_FRACTION))
    if n_init < MIN_INIT:
        n_init = MIN_INIT
    if n_init > budget:
        n_init = budget

    chosen, dmin = _initial(points, n_init)
    used = set()
    # Observations per goal, as (tasted-batch indices into points, values).
    seen = dict((k, ([], [])) for k in range(len(goals)))

    def record(index, row):
        used.add(index)
        tasted.append(row)
        for k, (gi, _direction) in enumerate(goals):
            v = _goal_value(row, gi)
            if v is not None:
                seen[k][0].append(index)
                seen[k][1].append(v)

    for index in chosen:
        record(index, _taste_one(label, data[index]))

    steps = budget - len(tasted)
    for step_no in range(steps):
        candidates = [i for i in range(n) if i not in used]
        if not candidates:
            break

        # What each goal expects of every untasted batch, each goal put on
        # its own footing before the two are combined.
        scalar = [0.0] * len(candidates)
        for k, (_gi, direction) in enumerate(goals):
            idxs, values = seen[k]
            base, coef = _fit(points, idxs, values)
            if coef is None:
                continue
            raw = [_predict(base, coef, points[i]) for i in candidates]
            weight = MAXIMIZE_WEIGHT if direction > 0 else MINIMIZE_WEIGHT
            mult = weight * direction
            for a, z in enumerate(_zscores(raw)):
                scalar[a] += mult * z

        promise = _zscores(scalar)
        unlikeness = _zscores([dmin[i] for i in candidates])

        if steps > 1:
            left = float(steps - step_no - 1) / (steps - 1)
        else:
            left = 0.0
        explore = EXPLORE_END + (EXPLORE_START - EXPLORE_END) * left

        pick = 0
        pick_score = promise[0] + explore * unlikeness[0]
        for a in range(1, len(candidates)):
            score = promise[a] + explore * unlikeness[a]
            if score > pick_score:
                pick_score = score
                pick = a
        index = candidates[pick]

        record(index, _taste_one(label, data[index]))

        here = points[index]
        for i in range(n):
            d = _squared(points[i], here)
            if d < dmin[i]:
                dmin[i] = d

    return tasted, _best_of(tasted, goals)


def taste(rows, label, budget=BUDGET):
    """The batches to send to the panel this month, in the order tasted.

    At most ``budget`` tastings are spent.  The list opens with a spread
    across the cellar, chosen from the lab readings before anything is
    tasted, and closes with batches picked because what came back from the
    earlier ones pointed at them -- so the month is spent both learning the
    cellar and chasing its best wine.
    """
    chosen, _best = _search(rows, label, budget)
    return chosen


def choose(rows, label, budget=BUDGET):
    """The best batch found: high Quality+ while staying low in Alcohol-.

    Runs the same search as ``taste`` and returns the tasted sheet that best
    balances the two goals, each measured against its spread over the
    batches tasted.  The returned row carries its real panel figures, not a
    prediction: it is a batch the winemaker can actually go and pull.
    """
    _chosen, best = _search(rows, label, budget)
    return best
