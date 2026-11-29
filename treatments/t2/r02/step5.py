"""step5.py -- deciding what to taste, for the winemaker's AI assistant.

Two requests are answered here.

    "The panel can only taste 20 batches this month.  Which 20 should they
     taste to find our best wine?"
        -> taste(rows, label, budget=20) -> the chosen batches, in order

    "Find me a batch that scores high but stays low in alcohol, while tasting
     as few batches as possible."
        -> choose(rows, label, budget=20) -> the best batch found

Data layout is step1's, with one change that drives everything in this file:
the goal cells ("Alcohol-", "Quality+") of every data row are '?' until the
batch is tasted.  `label(row)` returns that batch with its goals filled in and
*each call is one tasting*, so the budget is the real constraint -- the lab
readings of all 1279 batches are free, the scores are not.

Header parsing, goal/lab column lookup, the Pareto test and the linear solver
all come from step1/step2; what is new here is the sequential choice of which
batch to spend a tasting on.

How the choosing works
----------------------
A small active-learning loop, the standard cheap recipe for "few evaluations,
many candidates":

  1.  *Spread out first.*  The first few tastings (30% of the budget) are
      chosen for coverage, not for optimism: the most typical batch, then
      farthest-point sampling in standardized lab-reading space.  With nothing
      tasted there is no model to be optimistic with, and a model fitted to a
      huddle of similar batches would be worthless.

  2.  *Then follow a surrogate.*  Each goal gets its own ridge regression on
      the lab readings -- the only columns known for an untasted batch.  The
      ridge penalty is picked by held-out error on the batches tasted so far
      (leave-one-out, done by rank-one downdates of the stored normal
      equations rather than by refitting), because with a dozen readings and a
      dozen tastings the penalty matters more than anything else.

  3.  *Score candidates by upper confidence bound.*  Predicted goal values are
      folded into one number with step1's min-max convention (higher is
      better, `Quality+` carrying twice the weight of `Alcohol-`: the panel is
      hunting the best wine, with low alcohol the second condition), and a
      candidate's distance to the nearest already-tasted batch is added as an
      exploration bonus.  The bonus's weight falls as the budget runs down, so
      early tastings buy information and late ones cash it in.

`taste` returns the batches it chose; `choose` runs the same search and then
reports the best batch *actually tasted* -- preferring the Pareto front (no
other tasted batch beats it on both goals at once) and breaking ties on the
weighted score, exactly as step1's `remember` ranks exceptional batches.

Any rows that arrive already labelled are used as free training data: they
cost no tasting, so the budget is spent only on genuinely unknown batches.

Cost
----
Per tasting: one rank-one update of the normal equations, a few dozen 12x12
solves to pick the penalty, and one pass over the untasted batches to score
them.  On 1279 rows with a budget of 20 that is well under a second, so the
two calls of a split are nowhere near the 90 second limit.
"""

import math

import step1
import step2

BUDGET = 20                 # tastings the panel can afford this month

INIT_FRACTION = 0.3         # share of the budget spent on spreading out first
MIN_INIT = 3                # ...but never fewer than this many
RIDGE_PENALTIES = (0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
LOO_MAX = 12                # hold-out points used to pick the penalty
KAPPA_START = 1.0           # exploration weight at the start of the budget
KAPPA_END = 0.15            # ...and at the end
QUALITY_EMPHASIS = 2.0      # weight of `Quality+` relative to the other goals
SEED_SAMPLE = 128           # free observations used to seed the distance map
PARETO_MAX = 200            # cap on the final Pareto comparison


# ------------------------------------------------------------------ small bits

def _number(value):
    """`value` as a float, or None when it is '?', blank or not a number."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number or number in (float("inf"), float("-inf")):
        return None
    return number


def _goal_values(row, goals):
    """The row's goal values as floats, or None if any of them is untasted."""
    if not goals:
        return None
    values = []
    for index, _name, _weight in goals:
        if index >= len(row):
            return None
        value = _number(row[index])
        if value is None:
            return None
        values.append(value)
    return values


def _goal_weights(goals):
    """How much each goal counts: `Quality+` is the request, the rest condition it."""
    weights = []
    for _index, name, _direction in goals:
        bare = name[:-1].strip().lower() if name[-1:] in "+-" else name.strip().lower()
        weights.append(QUALITY_EMPHASIS if bare == "quality" else 1.0)
    return weights


def _ranges(observations, goals):
    """{goal column -> (low, high)} over everything tasted so far."""
    out = {}
    for position, (index, _name, _weight) in enumerate(goals):
        values = [obs["values"][position] for obs in observations]
        out[index] = (min(values), max(values)) if values else (0.0, 0.0)
    return out


def _score(values, goals, ranges, weights):
    """One number from several goals: step1's 0..1 min-max scaling, weighted.

    Each goal is scaled against the spread actually tasted and flipped when it
    is a minimize goal, so `Quality+` and `Alcohol-` are compared on the same
    footing instead of in their own units.  A predicted value better than
    anything tasted scores above 1.0 on purpose -- that is exactly the batch
    worth spending a tasting on.
    """
    total = 0.0
    weight_sum = 0.0
    for position, (index, _name, direction) in enumerate(goals):
        low, high = ranges[index]
        span = high - low
        if span <= 0.0:
            scaled = 0.5          # no spread yet: this goal says nothing
        else:
            scaled = (values[position] - low) / span
            if direction < 0:
                scaled = 1.0 - scaled
        weight = weights[position]
        total += weight * scaled
        weight_sum += weight
    return total / weight_sum if weight_sum else 0.0


# ----------------------------------------------------------- column plumbing

def _layout(rows):
    """Header roles plus the standardized lab-reading matrix of every batch.

    The readings are known for all 1279 batches whether or not they have been
    tasted, so standardizing over all of them leaks nothing about the scores --
    only the goal columns are secret here.
    """
    names = step1.column_names(rows)
    goals = step1.goal_columns(names)
    lab = [index for index, _name in step1.lab_columns(names)]
    raw = list(rows[1:]) if rows else []

    size = len(lab)
    columns = [[] for _ in range(size)]
    parsed = []
    for row in raw:
        values = []
        for position, index in enumerate(lab):
            value = _number(row[index]) if index < len(row) else None
            values.append(value)
            if value is not None:
                columns[position].append(value)
        parsed.append(values)

    means = []
    scales = []
    for column in columns:
        if column:
            mu = sum(column) / len(column)
            var = sum((v - mu) ** 2 for v in column) / len(column)
            sd = math.sqrt(var)
        else:
            mu = 0.0
            sd = 0.0
        means.append(mu)
        scales.append(sd if sd > 1e-12 else 1.0)

    xs = []
    for values in parsed:
        xs.append([
            ((values[p] if values[p] is not None else means[p]) - means[p])
            / scales[p]
            for p in range(size)
        ])

    return {
        "names": names,
        "goals": goals,
        "lab": lab,
        "raw": raw,
        "xs": xs,
        "size": size,
        "means": means,
        "scales": scales,
    }


# ------------------------------------------------------ surrogate: ridge pieces

def _blank_gram(dim):
    return [[0.0] * dim for _ in range(dim)], None


def _add_to_gram(a, bs, design, values, dim):
    """Fold one tasted batch into X'X (upper triangle) and one X'y per goal."""
    for r in range(dim):
        dr = design[r]
        if dr == 0.0:
            continue
        row = a[r]
        for c in range(r, dim):
            row[c] += dr * design[c]
        for position, b in enumerate(bs):
            b[r] += dr * values[position]


def _without(a, b, design, y, dim):
    """Copies of X'X and X'y with one batch taken back out (rank-one downdate).

    Leave-one-out validation this way costs a matrix copy instead of a refit,
    which is what keeps the penalty search cheap at every tasting.
    """
    a2 = [row[:] for row in a]
    b2 = b[:]
    for r in range(dim):
        dr = design[r]
        if dr == 0.0:
            continue
        row = a2[r]
        for c in range(r, dim):
            row[c] -= dr * design[c]
        b2[r] -= dr * y
    return a2, b2


def _solve_system(a, b, penalty, dim):
    """Ridge coefficients [intercept, slopes...]; the mean if it is degenerate.

    The penalty lands on the slopes only, as in step2's `_fit_ridge`; the solve
    itself is step2's Gaussian elimination.
    """
    matrix = [[0.0] * dim for _ in range(dim)]
    for r in range(dim):
        row = matrix[r]
        for c in range(dim):
            row[c] = a[r][c] if c >= r else a[c][r]
        if r:
            row[r] += penalty
    coef = step2._solve(matrix, list(b))
    if coef is None:
        count = a[0][0]
        return [b[0] / count if count else 0.0] + [0.0] * (dim - 1)
    return coef


def _pick_penalty(a, b, fitted, position, dim, size):
    """Penalty with the smallest held-out error on the batches tasted so far.

    With fewer tastings than readings there is nothing honest to validate, so
    the strongest penalty is used -- which shrinks the fit towards the typical
    score, the right answer when almost nothing is known.
    """
    n = len(fitted)
    if n < size + 3:
        return max(RIDGE_PENALTIES)

    stride = max(1, (n + LOO_MAX - 1) // LOO_MAX)
    holdouts = list(range(0, n, stride))

    best = None
    for penalty in RIDGE_PENALTIES:
        total = 0.0
        for h in holdouts:
            design, values = fitted[h]
            y = values[position]
            a2, b2 = _without(a, b, design, y, dim)
            coef = _solve_system(a2, b2, penalty, dim)
            total += abs(step2._ridge_predict(coef, design[1:]) - y)
        if best is None or total < best[0]:
            best = (total, penalty)
    return best[1]


def _fit_goals(a, bs, fitted, goals, dim, size):
    """One ridge model per goal, each with its own cross-validated penalty."""
    models = []
    for position in range(len(goals)):
        b = bs[position]
        penalty = _pick_penalty(a, b, fitted, position, dim, size)
        models.append(_solve_system(a, b, penalty, dim))
    return models


# ------------------------------------------------------------- the search loop

def _distance(left, right, size):
    total = 0.0
    for c in range(size):
        diff = left[c] - right[c]
        total += diff * diff
    return total


def _taste_one(label, row):
    """Spend one tasting.  Tolerates a `label` that fills the row in place."""
    result = None
    if label is not None:
        result = label(row)
    if result is None:
        result = row
    return list(result)


def _search(rows, label, budget):
    """Spend the budget, returning what was tasted and everything now known."""
    layout = _layout(rows)
    goals = layout["goals"]
    xs = layout["xs"]
    size = layout["size"]
    raw = layout["raw"]

    observations = []        # everything with known goals (tasted or given)
    candidates = []          # positions still untasted
    for position, row in enumerate(raw):
        values = _goal_values(row, goals)
        if values is not None:
            observations.append({"position": position,
                                 "row": list(row),
                                 "values": values})
        else:
            candidates.append(position)

    state = {"layout": layout, "observations": observations, "tasted": [],
             "order": []}

    try:
        budget = int(budget)
    except (TypeError, ValueError):
        budget = BUDGET
    if budget <= 0 or not candidates:
        return state

    weights = _goal_weights(goals)
    dim = size + 1
    a = [[0.0] * dim for _ in range(dim)]
    bs = [[0.0] * dim for _ in goals]
    fitted = []

    def absorb(features, values):
        design = [1.0] + list(features)
        _add_to_gram(a, bs, design, values, dim)
        fitted.append((design, values))

    # Free observations train the surrogate without costing a tasting.
    for obs in observations:
        absorb(xs[obs["position"]], obs["values"])

    # Distance to the nearest batch whose score we know, per candidate.
    nearest = [float("inf")] * len(candidates)
    if observations and size:
        stride = max(1, (len(observations) + SEED_SAMPLE - 1) // SEED_SAMPLE)
        seeds = [xs[observations[i]["position"]]
                 for i in range(0, len(observations), stride)]
        for slot, position in enumerate(candidates):
            point = xs[position]
            nearest[slot] = min(_distance(point, seed, size) for seed in seeds)

    init = min(budget, max(MIN_INIT, int(round(budget * INIT_FRACTION))))
    models = None

    while len(state["tasted"]) < budget and candidates:
        spent = len(state["tasted"])
        usable = bool(goals) and size > 0 and len(fitted) >= max(2, MIN_INIT)

        if not usable or spent + len(observations) < 1 or spent < init:
            slot = _explore_slot(candidates, nearest, xs, size)
        else:
            models = _fit_goals(a, bs, fitted, goals, dim, size)
            slot = _exploit_slot(candidates, nearest, xs, size, models, goals,
                                 _ranges(observations, goals), weights,
                                 budget, spent, init)

        position = candidates.pop(slot)
        base = nearest.pop(slot)
        del base

        labelled = _taste_one(label, raw[position])
        state["tasted"].append(labelled)
        state["order"].append(position)

        values = _goal_values(labelled, goals)
        if values is not None:
            observations.append({"position": position, "row": labelled,
                                 "values": values})
            absorb(xs[position], values)

        if size:
            point = xs[position]
            for slot in range(len(candidates)):
                gap = _distance(xs[candidates[slot]], point, size)
                if gap < nearest[slot]:
                    nearest[slot] = gap

    return state


def _explore_slot(candidates, nearest, xs, size):
    """The batch that covers new ground: farthest from everything known.

    With nothing known yet every distance is infinite, so the most typical
    batch (closest to the average readings, i.e. the origin once standardized)
    is tasted first -- a sensible anchor rather than an oddity.
    """
    if not size:
        return 0
    if all(gap == float("inf") for gap in nearest):
        best = 0
        best_norm = None
        for slot, position in enumerate(candidates):
            norm = sum(value * value for value in xs[position])
            if best_norm is None or norm < best_norm:
                best_norm = norm
                best = slot
        return best

    best = 0
    best_gap = None
    for slot in range(len(candidates)):
        gap = nearest[slot]
        if best_gap is None or gap > best_gap:
            best_gap = gap
            best = slot
    return best


def _exploit_slot(candidates, nearest, xs, size, models, goals, ranges,
                  weights, budget, spent, init):
    """The most promising batch: predicted score plus a shrinking novelty bonus."""
    remaining = max(0, budget - spent - 1)
    span = max(1, budget - init)
    kappa = KAPPA_END + (KAPPA_START - KAPPA_END) * min(1.0, remaining / span)

    gaps = [math.sqrt(nearest[slot]) if nearest[slot] != float("inf") else 0.0
            for slot in range(len(candidates))]
    widest = max(gaps) if gaps else 0.0

    best = 0
    best_value = None
    for slot, position in enumerate(candidates):
        features = xs[position]
        predicted = [step2._ridge_predict(coef, features) for coef in models]
        value = _score(predicted, goals, ranges, weights)
        if widest > 0.0:
            value += kappa * (gaps[slot] / widest)
        if best_value is None or value > best_value:
            best_value = value
            best = slot
    return best


# -------------------------------------------------------------- public: taste

def taste(rows, label, budget=BUDGET):
    """The batches to send to the panel, in the order they should be tasted.

    At most `budget` tastings are spent -- `label` is called once per batch
    chosen and never more than `budget` times.  The returned list holds those
    batches with their goals filled in, in the order they were tasted: the
    early ones spread across the cellar to learn what drives a score, the later
    ones aimed squarely at the best wine the readings can point to.

    Batches that arrive already labelled are used to inform the choice but are
    not re-tasted and do not appear in the result.
    """
    return _search(rows, label, budget)["tasted"]


# ------------------------------------------------------------- public: choose

def choose(rows, label, budget=BUDGET):
    """The best batch found -- high `Quality+`, low `Alcohol-`.

    The same search as `taste` runs (at most `budget` tastings), and the winner
    is picked from the batches whose scores are known: Pareto-front batches
    first -- those no other tasted batch beats on both goals at once -- then
    the best weighted goal score, which is step1's ranking of an exceptional
    batch applied to what this month's budget could reach.

    Returns a single labelled row.  With no budget, no goal columns or no
    successful tasting there is nothing to compare, so the first batch is
    returned unchanged.
    """
    state = _search(rows, label, budget)
    observations = state["observations"]
    goals = state["layout"]["goals"]

    if not observations:
        if state["tasted"]:
            return state["tasted"][0]
        raw = state["layout"]["raw"]
        return list(raw[0]) if raw else []

    weights = _goal_weights(goals)
    ranges = _ranges(observations, goals)
    ranked = sorted(
        observations,
        key=lambda obs: (-_score(obs["values"], goals, ranges, weights),
                         obs["position"]),
    )

    pool = ranked[:PARETO_MAX]
    numeric = {}
    for obs in pool:
        row = list(obs["row"])
        for position, (index, _name, _weight) in enumerate(goals):
            if index < len(row):
                row[index] = obs["values"][position]
        numeric[obs["position"]] = row

    front = [
        obs for obs in pool
        if not any(step1._dominates(numeric[other["position"]],
                                    numeric[obs["position"]], goals)
                   for other in pool if other is not obs)
    ]

    return (front[0] if front else ranked[0])["row"]


# ------------------------------------------------------------------ reporting

def plan(rows, label, budget=BUDGET):
    """`taste` plus the surrounding detail, for when the winemaker asks why.

    A dict with the batches `tasted` (in order), their row positions in the
    original table (`order`), the `best` batch found, the Pareto `frontier`
    among everything known, and how many tastings were actually spent.
    """
    state = _search(rows, label, budget)
    observations = state["observations"]
    goals = state["layout"]["goals"]

    best = None
    frontier = []
    if observations and goals:
        weights = _goal_weights(goals)
        ranges = _ranges(observations, goals)
        ranked = sorted(
            observations,
            key=lambda obs: (-_score(obs["values"], goals, ranges, weights),
                             obs["position"]),
        )
        pool = ranked[:PARETO_MAX]
        numeric = {}
        for obs in pool:
            row = list(obs["row"])
            for position, (index, _name, _weight) in enumerate(goals):
                if index < len(row):
                    row[index] = obs["values"][position]
            numeric[obs["position"]] = row
        frontier = [
            obs["row"] for obs in pool
            if not any(step1._dominates(numeric[other["position"]],
                                        numeric[obs["position"]], goals)
                       for other in pool if other is not obs)
        ]
        best = frontier[0] if frontier else ranked[0]["row"]

    return {
        "tasted": state["tasted"],
        "order": state["order"],
        "spent": len(state["tasted"]),
        "budget": budget,
        "best": best,
        "frontier": frontier,
        "known": len(observations),
    }


def frontier(rows, label, budget=BUDGET):
    """The trade-off curve found: tasted batches nothing else beats on both goals."""
    return plan(rows, label, budget)["frontier"]


# ------------------------------------------------------------------ convenience

def load_csv(path):
    """step1's loader, re-exported so a caller needs only this module."""
    return step1.load_csv(path)


def hide_goals(rows, marker="?"):
    """A copy of a labelled table with its goal cells blanked out.

    Handy for trying the search on data whose scores are already known: the
    goals come back only through `label`, exactly as they would in the cellar.
    """
    names = step1.column_names(rows)
    goals = step1.goal_columns(names)
    hidden = [list(names)]
    for row in rows[1:]:
        copy = list(row)
        for index, _name, _weight in goals:
            if index < len(copy):
                copy[index] = marker
        hidden.append(copy)
    return hidden


def labeller(rows):
    """A `label` function for a table whose true goals are known.

    Looks a batch up by its lab readings and returns the fully labelled row,
    counting the calls in `labeller.calls` so a budget can be checked.
    """
    names = step1.column_names(rows)
    lab = [index for index, _name in step1.lab_columns(names)]

    def key(row):
        return tuple(_number(row[index]) if index < len(row) else None
                     for index in lab)

    table = {}
    for row in rows[1:]:
        table.setdefault(key(row), list(row))

    def label(row):
        label.calls += 1
        return list(table.get(key(row), row))

    label.calls = 0
    return label
