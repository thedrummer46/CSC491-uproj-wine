"""step6.py -- explaining the scores for the winemaker's AI assistant.

Two requests are answered here.

    "Which two or three readings matter most for whether a batch scores well?"
        -> blame(train, k=3) -> [column name, ...], most important first

    "Our low-scoring batches: which lab readings are dragging them down?"
        -> dragging(train) -> [(column name, 'high'|'low'), ...], worst first

Data layout is step1's: `rows` is a list of lists whose first element is the
header (strings) and whose remaining elements are numeric rows, with "Name+"
meaning maximize, "Name-" meaning minimize and a bare "Name" being a lab
reading.  Header parsing, goal/lab column lookup, the correlation helper, the
linear solver, the ridge fit and the normal-equation bookkeeping all come from
step1/step2/step4/step5 rather than being written again.

Only *lab readings* are ever named by either function.  `Alcohol-` is a goal
the cellar wants to keep low, not a knob to blame a bad score on, so it is
left out of both answers along with `Quality+` itself -- exactly the columns
step1's `lab_columns` keeps.

How `blame` ranks a reading
---------------------------
Two views of "matters", blended, because each fails on its own:

  * *Permutation importance.*  A ridge regression is fitted on
    [1, readings, readings squared] -- the squared terms let sulphates or
    sulphur dioxide help up to a point and then stop, which is the usual shape
    in a cellar and something a straight line cannot say.  Each reading's
    column is then shuffled within held-out batches and the extra error that
    causes is measured.  That is how much the model's accuracy actually leans
    on the reading, curvature included, and it is computed out of fold so a
    reading cannot look important just by being memorized.
  * *Plain correlation with the score.*  Permutation importance shares the
    credit between readings that say the same thing (density and fixed acidity
    move together), and can leave both looking dispensable.  Correlation keeps
    a reading that tracks the score on its own from being hidden behind its
    partner, and it is the thing a winemaker can check by eye.

The blend is 70% permutation importance, 30% correlation, each normalized to
its own maximum first so neither units nor scale decide the ranking.

How `dragging` decides "too high" or "too low"
----------------------------------------------
Poor batches (`Quality+` below 6, step4's own threshold for a batch worth
sending to the panel) are compared against the rest, reading by reading, with
Cliff's delta: the chance a poor batch reads higher than a good one, mapped to
-1..+1.  It is a rank measure, so a few freak batches cannot move it and no
assumption about the spread of a reading is needed -- the same reason step1's
`summary` reports medians.  Positive means poor batches read high on that
reading, negative means they read low.

A difference only counts as *dragging* if it is also on a reading that bears
on the score, so severity is the size of the difference weighted by that
reading's `blame` importance.  Readings whose difference does not clear the
usual "small effect" bar (|delta| 0.147) are left out: saying nothing is the
honest answer for a reading that looks the same in good and bad batches.

Cost
----
The ridge statistics X'X and X'y are accumulated once over all 1279 rows, and
each fold's training system is got by *subtracting* that fold's own statistics
(step5's downdate trick) instead of refitting -- so choosing the penalty costs
a handful of 23x23 solves rather than 25 passes over the data.  The shuffles
are a few hundred thousand dot products.  Both functions share one cached
analysis, so the pair together is well under a second on 1279 rows: nowhere
near the 90 second budget.
"""

import math
import random
from statistics import median

import step1
import step2
import step4
import step5

# --- ridge penalties searched when fitting the explanatory model.  The grid
# --- reaches high because, with squared terms in the design, heavy shrinkage
# --- is sometimes genuinely the best description of the cellar.
PENALTIES = (0.03, 0.3, 3.0, 30.0, 300.0)
CV_FOLDS = step2.CV_FOLDS        # same fold count step2 validates with
PERM_REPEATS = 3                 # shuffles per reading per fold
PERM_SEED = 20241118

CORR_SHARE = 0.3                 # weight of plain correlation in the blend
DEFAULT_K = 3                    # "two or three readings"

POOR_BELOW = step4.QUALITY_THRESHOLD   # a batch scoring under this is poor
MIN_DELTA = 0.147                # the conventional "small effect" bar
MIN_IMPORTANCE_WEIGHT = 0.25     # a reading that matters little still counts a bit

_ANALYSIS_CACHE = {}


# ------------------------------------------------------------------ small bits

def _normalized(values):
    """`values` scaled so the largest is 1.0; all zeros stay all zeros."""
    peak = max(values) if values else 0.0
    if peak <= 0.0:
        return [0.0] * len(values)
    return [value / peak for value in values]


def _cliffs_delta(poor, good):
    """Chance a poor batch reads higher than a good one, mapped to -1..+1.

    Computed from tie-corrected midranks (one sort) rather than by comparing
    every pair, so a few hundred batches against a few hundred is instant.
    Positive means the poor batches read high on this column.
    """
    n_poor = len(poor)
    n_good = len(good)
    if not n_poor or not n_good:
        return 0.0

    merged = sorted([(value, 0) for value in poor] + [(value, 1) for value in good])
    total = n_poor + n_good
    rank_sum = 0.0
    i = 0
    while i < total:
        j = i
        while j + 1 < total and merged[j + 1][0] == merged[i][0]:
            j += 1
        midrank = (i + j + 2) / 2.0          # ranks are 1-based
        for position in range(i, j + 1):
            if merged[position][1] == 0:
                rank_sum += midrank
        i = j + 1

    u = rank_sum - n_poor * (n_poor + 1) / 2.0
    return 2.0 * (u / (n_poor * n_good)) - 1.0


def _subtract(a, b, fold_a, fold_b, dim):
    """X'X and X'y with one fold's contribution taken back out.

    Only the upper triangle is ever filled, which is exactly what step5's
    solver reads, so the difference needs no mirroring.
    """
    out_a = [[a[r][c] - fold_a[r][c] for c in range(dim)] for r in range(dim)]
    out_b = [b[r] - fold_b[r] for r in range(dim)]
    return out_a, out_b


# --------------------------------------------------------- permutation importance

def _permutation_importance(xs, ys, size):
    """Extra hold-out error caused by shuffling each reading, one entry per reading.

    The penalty is chosen first by the same fold split, so the shuffles are
    judged against the best honest fit of the cellar rather than an arbitrary
    one.  Returns zeros when there are too few batches to hold anything out.
    """
    n = len(xs)
    folds = min(CV_FOLDS, n)
    if folds < 2 or n < 2 * folds or n < 10:
        return [0.0] * size

    designs = [step4._design(row) for row in xs]
    dim = 2 * size + 1

    total_a = [[0.0] * dim for _ in range(dim)]
    total_b = [0.0] * dim
    for design, y in zip(designs, ys):
        step5._add_to_gram(total_a, [total_b], design, [y], dim)

    members = {}
    for i in range(n):
        members.setdefault(i % folds, []).append(i)

    # One fit per fold and penalty, each from a subtracted system.
    coefs = {}
    errors = dict.fromkeys(PENALTIES, 0.0)
    for fold, ids in members.items():
        fold_a = [[0.0] * dim for _ in range(dim)]
        fold_b = [0.0] * dim
        for i in ids:
            step5._add_to_gram(fold_a, [fold_b], designs[i], [ys[i]], dim)
        learn_a, learn_b = _subtract(total_a, total_b, fold_a, fold_b, dim)
        for penalty in PENALTIES:
            coef = step5._solve_system(learn_a, learn_b, penalty, dim)
            coefs[(fold, penalty)] = coef
            errors[penalty] += sum(
                abs(step2._ridge_predict(coef, designs[i][1:]) - ys[i]) for i in ids
            )

    best_penalty = min(PENALTIES, key=lambda penalty: errors[penalty])

    rng = random.Random(PERM_SEED)
    increase = [0.0] * size
    rounds = 0
    for fold, ids in members.items():
        coef = coefs[(fold, best_penalty)]
        count = len(ids)
        base = sum(abs(step2._ridge_predict(coef, designs[i][1:]) - ys[i])
                   for i in ids) / count
        for c in range(size):
            original = [xs[i][c] for i in ids]
            for _repeat in range(PERM_REPEATS):
                shuffled = list(original)
                rng.shuffle(shuffled)
                total = 0.0
                for position, i in enumerate(ids):
                    design = list(designs[i])
                    value = shuffled[position]
                    design[1 + c] = value
                    design[1 + size + c] = value * value
                    total += abs(step2._ridge_predict(coef, design[1:]) - ys[i])
                increase[c] += total / count - base
        rounds += PERM_REPEATS

    if not rounds:
        return [0.0] * size
    # A reading whose shuffle *helps* carries no information; floor it at zero
    # rather than letting noise turn into negative importance.
    return [max(0.0, value / rounds) for value in increase]


# --------------------------------------------------------------- the analysis

def _build_analysis(train):
    """Everything both answers need: lab columns, their importance, the scores."""
    names = step1.column_names(train)
    data = step1.data_rows(train) if names else []
    target = step2._target_index(names) if names else 0
    lab = [(index, name) for index, name in step1.lab_columns(names)
           if index != target]

    blank = {
        "names": names,
        "target": target,
        "lab": lab,
        "ys": [],
        "columns": [],
        "scores": [],
        "perm": [],
        "corr": [],
        "usable": False,
    }
    if not data or not lab:
        return blank

    ys = [row[target] for row in data]
    columns = [[row[index] for row in data] for index, _name in lab]
    size = len(lab)

    # Standardized readings: the squared terms in the design would otherwise be
    # numerically enormous, and one penalty has to mean the same thing for a pH
    # around 3 as for a sulphur dioxide reading in the hundreds.
    means = []
    scales = []
    for column in columns:
        mu = sum(column) / len(column)
        var = sum((value - mu) ** 2 for value in column) / len(column)
        sd = math.sqrt(var)
        means.append(mu)
        scales.append(sd if sd > 1e-12 else 1.0)
    xs = [[(columns[c][i] - means[c]) / scales[c] for c in range(size)]
          for i in range(len(data))]

    # Correlation is scale-free, so the raw readings serve.
    corr = [abs(step2._pearson(columns[c], ys)) for c in range(size)]
    perm = _permutation_importance(xs, ys, size)

    perm_n = _normalized(perm)
    corr_n = _normalized(corr)
    scores = [(1.0 - CORR_SHARE) * perm_n[c] + CORR_SHARE * corr_n[c]
              for c in range(size)]

    return {
        "names": names,
        "target": target,
        "lab": lab,
        "ys": ys,
        "columns": columns,
        "scores": scores,
        "perm": perm,
        "corr": corr,
        "usable": True,
    }


def _analysis(train):
    """Cached analysis for this exact `train` list (built at most once).

    The cache value keeps a reference to `train`, which both pins the entry for
    the life of the split and stops the id() key being recycled onto a
    different list -- the same trick step2 and step3 use.
    """
    key = (id(train), len(train))
    hit = _ANALYSIS_CACHE.get(key)
    if hit is not None:
        return hit[1]
    result = _build_analysis(train)
    _ANALYSIS_CACHE[key] = (train, result)
    return result


def _ranked(info):
    """[(score, column position, name)] for the lab readings, best first."""
    order = [(info["scores"][position], position, name)
             for position, (_index, name) in enumerate(info["lab"])]
    order.sort(key=lambda item: (-item[0], item[1]))
    return order


# -------------------------------------------------------------- public: blame

def blame(train, k=DEFAULT_K):
    """The `k` lab readings that matter most for `Quality+`, most important first.

    Never names a goal column: `Quality+` is the thing being explained and
    `Alcohol-` is a goal of its own, so both are left out and only the lab
    readings -- the measurements a winemaker can actually act on -- are ranked.

    Importance blends how much the model's hold-out accuracy leans on a reading
    (shuffled out of fold, with curvature allowed) and how plainly the reading
    tracks the score on its own.  Ties keep the original column order, so the
    answer is deterministic.
    """
    info = _analysis(train)
    try:
        wanted = int(k)
    except (TypeError, ValueError):
        wanted = DEFAULT_K
    if wanted < 1:
        wanted = 1
    wanted = min(wanted, len(info["lab"]))
    if not wanted:
        return []
    if not info["usable"]:
        # Nothing to learn from: fall back to the header's own order, which at
        # least names real lab readings rather than inventing a ranking.
        return [name for _index, name in info["lab"][:wanted]]
    return [name for _score, _position, name in _ranked(info)[:wanted]]


def importance(train):
    """The whole ranking behind `blame`: [(name, score)], most important first.

    `score` is the blended 0..1 importance -- 1.0 for the strongest reading in
    this cellar -- for when the winemaker wants to see how far ahead the top
    readings really are.
    """
    info = _analysis(train)
    if not info["usable"]:
        return [(name, 0.0) for _index, name in info["lab"]]
    return [(name, score) for score, _position, name in _ranked(info)]


# ----------------------------------------------------------- public: dragging

def _split_groups(ys):
    """(poor row indices, good row indices): poor is `Quality+` below 6.

    If every batch is on one side of 6 there is nothing to contrast, so the
    cellar is split at its own median score instead -- "our weaker half"
    against "our stronger half", which is still an answerable question.
    """
    poor = [i for i, y in enumerate(ys) if y < POOR_BELOW]
    good = [i for i, y in enumerate(ys) if y >= POOR_BELOW]
    if poor and good:
        return poor, good

    middle = median(ys)
    poor = [i for i, y in enumerate(ys) if y < middle]
    good = [i for i, y in enumerate(ys) if y >= middle]
    if poor and good:
        return poor, good
    return [], []


def _drag_rows(train):
    """[(severity, position, name, direction, delta)] for the poor batches."""
    info = _analysis(train)
    if not info["usable"]:
        return []

    poor, good = _split_groups(info["ys"])
    if not poor or not good:
        return []

    peak = max(info["scores"]) if info["scores"] else 0.0
    out = []
    for position, (_index, name) in enumerate(info["lab"]):
        column = info["columns"][position]
        delta = _cliffs_delta([column[i] for i in poor],
                              [column[i] for i in good])
        if abs(delta) < MIN_DELTA:
            continue
        share = info["scores"][position] / peak if peak > 0.0 else 1.0
        weight = MIN_IMPORTANCE_WEIGHT + (1.0 - MIN_IMPORTANCE_WEIGHT) * share
        severity = abs(delta) * weight
        out.append((severity, position, name,
                    "high" if delta > 0.0 else "low", delta))
    out.sort(key=lambda item: (-item[0], item[1]))
    return out


def dragging(train):
    """Readings that are too high or too low in the poor batches, worst first.

    A poor batch is one the panel scored under 6.  Each lab reading is compared
    between those batches and the rest on ranks, so a handful of odd batches
    cannot manufacture a complaint, and the verdict is 'high' when the poor
    batches read above the good ones on that reading, 'low' when they read
    below.

    "Worst" means the largest difference on a reading that also matters for the
    score, so a reading that differs sharply but has no bearing on `Quality+`
    does not push a real culprit down the list.  Readings whose difference is
    smaller than the usual small-effect bar are left out entirely: an empty
    list is a real answer, meaning the lab sheets of the poor batches look like
    everyone else's and the trouble lies outside these readings.
    """
    return [(name, direction)
            for _severity, _position, name, direction, _delta in _drag_rows(train)]


def drag_report(train):
    """`dragging` plus the numbers behind it, for when the winemaker asks why.

    One dict per reading named, worst first, holding the `name`, the
    `direction` ('high'/'low'), Cliff's `delta` against the good batches, the
    `severity` that ordered the list, the reading's blended `importance`, and
    the typical (median) value in the poor and good batches.
    """
    info = _analysis(train)
    if not info["usable"]:
        return []
    poor, good = _split_groups(info["ys"])

    out = []
    for severity, position, name, direction, delta in _drag_rows(train):
        column = info["columns"][position]
        out.append({
            "name": name,
            "direction": direction,
            "delta": delta,
            "severity": severity,
            "importance": info["scores"][position],
            "poor_typical": median(column[i] for i in poor),
            "good_typical": median(column[i] for i in good),
            "poor_batches": len(poor),
            "good_batches": len(good),
        })
    return out


# ------------------------------------------------------------------ convenience

def load_csv(path):
    """step1's loader, re-exported so a caller needs only this module."""
    return step1.load_csv(path)
