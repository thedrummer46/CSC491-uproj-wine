"""step4.py -- the online, batch-by-batch assistant for the winemaker.

Two requests are answered here.

    "As each new batch comes off the line, tell me right away whether it's
     worth sending to the panel."
        -> worth(model, row) -> bool      (predicted Quality+ >= 6)
        -> predict(model, row) -> float

    "Keep sharpening your sense of what makes a good batch as this season's
     scores come in, without starting over."
        -> start(names) -> model
        -> learn(model, row) -> model

Data layout is step1's: a header of column names where "Name+" means maximize,
"Name-" means minimize and a bare "Name" is a lab reading.  Header parsing,
goal/lab lookup, the linear solver, the ridge fit and the neighbour weighting
all come from step1/step2 rather than being written again; what is new here is
that nothing is ever refitted from scratch.

Why it never starts over
------------------------
`learn` touches only running totals:

  * the normal-equation statistics X'X and X'y of a ridge regression on
    [1, readings, readings squared] -- one O(d^2) rank-one update per batch
    (d is a dozen readings, so a few hundred additions), and
  * running per-reading mean/variance (Welford) plus a bounded sample of past
    batches used for the nearest-neighbour half of the prediction.

The season's scores are therefore absorbed one at a time; the batches already
seen are never replayed.  Coefficients are *derived* from those statistics by
solving one small system, which happens lazily -- at most once every 32 new
batches, and once before a run of predictions.  Rescaling the neighbour sample
after that solve is a cache rebuild (a dozen multiplications per stored batch),
not a refit: no original score is re-read, no model is re-searched.

Which settings to use (how many neighbours, how hard to penalize the
regression, how to blend the two halves) is decided by *prequential* testing:
every incoming batch is predicted before it is learned from, and the absolute
error of each candidate setting is accumulated with a mild decay.  So the
assistant's own sense of what works is itself learned on the fly, from honest
before-the-fact predictions, with no hold-out split and no second pass.

Cost
----
Per `learn`: one rank-one statistics update plus one neighbour scan over the
stored sample (used for the prequential bookkeeping).  Per `predict`: one
neighbour scan and one dot product.  For the stated workload -- 1279 learns
interleaved with ~4,000 predictions -- that is a few seconds on an ordinary
laptop, far inside the 90 second budget.
"""

import heapq
import math
import random
from operator import mul
from statistics import median

import step1
import step2

QUALITY_THRESHOLD = 6.0        # "worth sending to the panel"

# --- candidate settings, scored prequentially as the season comes in
K_CANDIDATES = (3, 5, 10, 20)
RIDGE_PENALTIES = (1e-5, 1e-4, 1e-3, 1e-2, 1e-1)   # on a unit-diagonal system
BLEND_WEIGHTS = (0.0, 0.25, 0.5, 0.75, 1.0)        # weight on the kNN half
_COMBOS = tuple((k, penalty, blend)
                for k in K_CANDIDATES
                for penalty in RIDGE_PENALTIES
                for blend in BLEND_WEIGHTS)
DEFAULT_CHOICE = (5, 1e-3, 0.5)
ERROR_DECAY = 0.995            # ~200-batch memory, so late season dominates
MIN_PREQUENTIAL = 40           # before that, trust the defaults

REFRESH_EVERY = 32             # batches between coefficient solves
MAX_NEIGHBOUR_ROWS = 2000      # bounded memory for the neighbour half
MIN_ROWS_TO_MODEL = 6          # below this, answer with the typical score
SEED = 20240925


# ---------------------------------------------------------------- model shape

def _shape(header):
    """The fixed, header-derived part of a model: column roles and empty stats."""
    target = step2._target_index(header) if header else 0
    indices = [index for index in range(len(header)) if index != target]
    lab = [index for index, _name in step1.lab_columns(header) if index != target]
    size = len(indices)
    dim = 2 * size + 1          # [1, readings, readings squared]
    return {
        "names": header,
        "ncols": len(header),
        "target": target,
        "indices": indices,
        "lab_indices": lab,
        "slot": {column: position for position, column in enumerate(indices)},
        "size": size,
        "dim": dim,
        "a": [[0.0] * dim for _ in range(dim)],   # upper triangle of X'X
        "b": [0.0] * dim,                         # X'y  (b[0] is sum of scores)
        "mean": [0.0] * size,
        "m2": [0.0] * size,
        "scale": [1.0] * size,
    }


def start(names):
    """An empty model that knows only the header row `names`.

    Nothing has been tasted yet, so `predict` answers 0.0 and `worth` says no
    until the first scored batch arrives.
    """
    if names and isinstance(names[0], (list, tuple)):
        names = names[0]            # tolerate being handed a whole table
    header = [str(name) for name in names] if names else []

    model = {
        "n": 0,
        "sum_yy": 0.0,
        "low": None,
        "high": None,
        "rows": [],                 # raw readings of the stored sample
        "ry": [],                   # their scores
        "nx": [],                   # the same readings, standardized + weighted
        "nnorm": [],                # squared norms, for fast distances
        "coef": {},                 # penalty -> [intercept, slopes...]
        "fallback": 0.0,
        "errors": [0.0] * len(_COMBOS),
        "pre_n": 0,
        "choice": DEFAULT_CHOICE,
        "pending": 0,
        "rng": random.Random(SEED),
    }
    model.update(_shape(header))
    return model


def _ensure_shape(model, row):
    """Last resort: if `start` got no header, infer one from the first batch."""
    if model["size"] or len(row) < 2:
        return
    header = ["Reading%d" % index for index in range(len(row) - 1)] + ["Quality+"]
    model.update(_shape(header))


# ------------------------------------------------------------------ row layout

def _split_row(model, row):
    """(readings, score) for one batch; score is None when the row omits it.

    A full data row has its `Quality+` read off and the rest used as inputs --
    `Alcohol-` included, since it is measured in the lab before anyone tastes
    anything, exactly as step2 treats it.  A row that is only readings is
    accepted too; a shorter one has its missing readings filled in with the
    running average, which is the mildest guess available.
    """
    try:
        values = [float(value) for value in row]
    except (TypeError, ValueError):
        return None, None               # a header row, or not numbers at all

    size = model["size"]
    if size == 0:
        return None, None

    count = len(values)
    target = model["target"]
    if count >= model["ncols"] and count > target:
        return [values[index] for index in model["indices"]], values[target]
    if count == size:
        # The score column has been dropped; what is left lines up with
        # `indices` in order, so it can be used as it stands.
        return list(values), None

    features = list(model["mean"]) if model["n"] else [0.0] * size
    lab = model["lab_indices"]
    if count == len(lab):
        slot = model["slot"]
        for position, column in enumerate(lab):
            features[slot[column]] = values[position]
        return features, None

    for position in range(min(count, size)):
        features[position] = values[position]
    return features, None


def _design(features):
    """[1, readings..., readings squared...] -- the regression's input vector.

    The squared terms let a straight least-squares fit bend: sulphates or
    alcohol helping up to a point and then not is the usual shape in a cellar,
    and a purely linear fit cannot express it.  The ridge penalty keeps the
    extra freedom from running away on few batches.
    """
    design = [1.0]
    design.extend(features)
    design.extend(value * value for value in features)
    return design


def _clamp(model, value):
    """Keep a prediction inside the range of scores the panel has awarded."""
    low = model["low"]
    if low is None:
        return float(value)
    return float(min(max(value, low), model["high"]))


# ----------------------------------------------------- the two halves in use

def _knn_values(model, features):
    """{k: inverse-distance weighted mean of the k closest scores} or None.

    One scan of the stored sample serves every candidate k at once.  Distances
    are expanded as |x|^2 + |q|^2 - 2 x.q so the inner loop is a single
    `sum(map(mul, ...))`, which keeps a scan of a couple of thousand batches
    down to a couple of milliseconds.
    """
    nx = model["nx"]
    if not nx:
        return None
    scale = model["scale"]
    query = [features[c] * scale[c] for c in range(model["size"])]
    norm_q = sum(value * value for value in query)

    pairs = [
        (max(0.0, norm_q + norm_x - 2.0 * sum(map(mul, stored, query))), score)
        for stored, norm_x, score in zip(nx, model["nnorm"], model["ry"])
    ]
    keep = min(max(K_CANDIDATES), len(pairs))
    close = sorted(pairs) if len(pairs) <= keep else heapq.nsmallest(keep, pairs)
    fallback = model["fallback"]
    return {k: step2._knn_value(close, min(k, keep), fallback)
            for k in K_CANDIDATES}


def _ridge_values(model, design):
    """{penalty: regression prediction} from the coefficients last solved."""
    fallback = model["fallback"]
    inputs = design[1:]
    out = {}
    for penalty in RIDGE_PENALTIES:
        coef = model["coef"].get(penalty)
        out[penalty] = (step2._ridge_predict(coef, inputs)
                        if coef is not None else fallback)
    return out


# ------------------------------------------------------- prequential bookkeeping

def _score_candidates(model, features, y):
    """Grade every candidate setting on this batch *before* learning from it.

    Each candidate's running error is decayed a little each time, so a setting
    that only suited the first few dozen batches loses its hold as the season
    fills in.
    """
    knn = _knn_values(model, features)
    if knn is None:
        return
    ridge = _ridge_values(model, _design(features))
    errors = model["errors"]
    for position, (k, penalty, blend) in enumerate(_COMBOS):
        value = blend * knn[k] + (1.0 - blend) * ridge[penalty]
        errors[position] = (errors[position] * ERROR_DECAY
                            + abs(_clamp(model, value) - y))
    model["pre_n"] += 1


# ------------------------------------------------------------ absorbing a batch

def _absorb(model, features, y):
    """Fold one scored batch into the running statistics.  No data is replayed."""
    size = model["size"]
    n = model["n"] + 1
    mean = model["mean"]
    m2 = model["m2"]
    for c in range(size):
        value = features[c]
        delta = value - mean[c]
        mean[c] += delta / n
        m2[c] += delta * (value - mean[c])
    model["n"] = n

    design = _design(features)
    a = model["a"]
    b = model["b"]
    dim = model["dim"]
    for r in range(dim):
        dr = design[r]
        if dr == 0.0:
            b[r] += 0.0
            continue
        row = a[r]
        for c in range(r, dim):
            row[c] += dr * design[c]
        b[r] += dr * y

    model["sum_yy"] += y * y
    if model["low"] is None:
        model["low"] = model["high"] = y
    else:
        if y < model["low"]:
            model["low"] = y
        if y > model["high"]:
            model["high"] = y

    _store_neighbour(model, features, y)


def _store_neighbour(model, features, y):
    """Keep this batch in the bounded neighbour sample (reservoir sampling)."""
    rows = model["rows"]
    scale = model["scale"]
    size = model["size"]
    vector = [features[c] * scale[c] for c in range(size)]
    norm = sum(value * value for value in vector)

    if len(rows) < MAX_NEIGHBOUR_ROWS:
        rows.append(features)
        model["ry"].append(y)
        model["nx"].append(vector)
        model["nnorm"].append(norm)
        return
    # Full: replace a random slot with probability cap/n, which leaves the
    # sample a uniform draw from the whole season rather than only its start.
    slot = model["rng"].randrange(model["n"])
    if slot < MAX_NEIGHBOUR_ROWS:
        rows[slot] = features
        model["ry"][slot] = y
        model["nx"][slot] = vector
        model["nnorm"][slot] = norm


# ------------------------------------------------- deriving the usable model

def _reading_scales(model):
    """Per-reading scaling for distances: standardize, then weight by relevance.

    Both pieces come straight out of the running statistics -- the spread from
    Welford, the correlation with the score from X'X and X'y -- so this is a
    derivation, not another pass over the batches.  Weighting a reading by how
    strongly it tracks the score is step2's idea, reused: uninformative
    readings stop diluting the notion of "a nearby batch".
    """
    size = model["size"]
    n = model["n"]
    a = model["a"]
    b = model["b"]
    sum_y = b[0]
    spread_y = n * model["sum_yy"] - sum_y * sum_y

    scales = []
    for c in range(size):
        variance = model["m2"][c] / n if n else 0.0
        sd = math.sqrt(variance) if variance > 1e-24 else 1.0

        sum_x = a[0][c + 1]
        spread_x = n * a[c + 1][c + 1] - sum_x * sum_x
        if spread_x <= 0.0 or spread_y <= 0.0:
            correlation = 0.0
        else:
            correlation = ((n * b[c + 1] - sum_x * sum_y)
                           / math.sqrt(spread_x * spread_y))
        weight = max(abs(correlation), step2.MIN_FEATURE_WEIGHT)
        scales.append(math.sqrt(weight) / sd)
    return scales


def _solve_ridge(model, penalty):
    """Coefficients from the accumulated statistics, or None if degenerate.

    The stored system is rescaled to a unit diagonal before the penalty is
    added (the intercept is left unpenalized), which both conditions the solve
    -- squared readings are numerically large -- and makes one penalty mean the
    same thing whatever the units and however many batches have arrived.
    """
    dim = model["dim"]
    a = model["a"]
    b = model["b"]

    scale = []
    for r in range(dim):
        diagonal = a[r][r]
        scale.append(1.0 / math.sqrt(diagonal) if diagonal > 1e-12 else 1.0)

    matrix = [[0.0] * dim for _ in range(dim)]
    for r in range(dim):
        sr = scale[r]
        row = matrix[r]
        for c in range(dim):
            value = a[r][c] if c >= r else a[c][r]
            row[c] = value * sr * scale[c]
        if r:
            row[r] += penalty
    vector = [b[r] * scale[r] for r in range(dim)]

    solution = step2._solve(matrix, vector)
    if solution is None:
        return None
    return [solution[r] * scale[r] for r in range(dim)]


def _refresh(model):
    """Re-derive scales, coefficients and the chosen setting from the statistics.

    Called at most once every REFRESH_EVERY batches and once before a run of
    predictions, so its cost is spread thin.  Rebuilding the standardized copy
    of the neighbour sample keeps every stored batch on the scale just derived;
    batches appended since the last refresh used the previous scale, which
    drifts by very little over a few dozen batches.
    """
    model["pending"] = 0
    if not model["n"] or not model["size"]:
        return

    model["fallback"] = float(median(model["ry"])) if model["ry"] else 0.0
    if model["n"] < MIN_ROWS_TO_MODEL:
        return

    model["scale"] = _reading_scales(model)
    scale = model["scale"]
    size = model["size"]
    nx = []
    nnorm = []
    for raw in model["rows"]:
        vector = [raw[c] * scale[c] for c in range(size)]
        nx.append(vector)
        nnorm.append(sum(value * value for value in vector))
    model["nx"] = nx
    model["nnorm"] = nnorm

    model["coef"] = {penalty: _solve_ridge(model, penalty)
                     for penalty in RIDGE_PENALTIES}

    if model["pre_n"] >= MIN_PREQUENTIAL:
        errors = model["errors"]
        best = min(range(len(_COMBOS)), key=lambda index: errors[index])
        model["choice"] = _COMBOS[best]


# ------------------------------------------------------------- public: learn

def learn(model, row):
    """The model after seeing one more scored batch.  `row` includes its goals.

    Updates running statistics in place and returns the same model, so a whole
    season can be streamed through this one call.  Nothing is refitted: the
    work per batch is one rank-one update of the regression statistics plus one
    scan of the bounded neighbour sample, which is what lets the candidate
    settings be graded on an honest before-the-fact prediction of this batch.
    """
    _ensure_shape(model, row)
    features, y = _split_row(model, row)
    if features is None or y is None:
        return model               # nothing scored here to learn from

    if model["coef"] and model["n"] >= MIN_ROWS_TO_MODEL:
        _score_candidates(model, features, y)

    _absorb(model, features, y)
    model["pending"] += 1
    if model["pending"] >= REFRESH_EVERY:
        _refresh(model)
    return model


def learn_all(model, rows):
    """Stream a whole table (header row optional) through `learn`."""
    for row in rows:
        learn(model, row)
    return model


# ----------------------------------------------------------- public: predict

def predict(model, row):
    """Predicted `Quality+` for one batch, from what the model has seen so far.

    `row` may be a full data row (its score is ignored) or just the readings.
    The answer blends the nearest stored batches with the ridge regression, in
    the proportion that has been predicting incoming batches best; before
    enough batches have arrived to judge any of that, it is the typical score
    of what has been seen.  The value is held inside the range of scores the
    panel has actually awarded.
    """
    if model["pending"]:
        _refresh(model)
    if not model["n"]:
        return 0.0

    features, _y = _split_row(model, row)
    if features is None:
        return _clamp(model, model["fallback"])
    if model["n"] < MIN_ROWS_TO_MODEL or not model["coef"]:
        return _clamp(model, model["fallback"])

    k, penalty, blend = model["choice"]
    value = 0.0
    if blend > 0.0:
        knn = _knn_values(model, features)
        value += blend * (knn[k] if knn else model["fallback"])
    if blend < 1.0:
        coef = model["coef"].get(penalty)
        if coef is None:
            value += (1.0 - blend) * model["fallback"]
        else:
            value += (1.0 - blend) * step2._ridge_predict(coef,
                                                          _design(features)[1:])
    return _clamp(model, value)


# ------------------------------------------------------------- public: worth

def worth(model, row):
    """True if this batch looks worth sending to the panel (predicted 6 or more).

    The tiny tolerance stops a prediction that lands on 6 exactly from being
    turned away by floating-point dust.
    """
    return predict(model, row) >= QUALITY_THRESHOLD - 1e-9


# ------------------------------------------------------------------ reporting

def state(model):
    """What the assistant currently thinks, for when the winemaker asks why.

    `batches` seen, the `neighbours` kept, the chosen number of neighbours,
    ridge penalty and blend weight, and `error` -- the decayed average of how
    far off that setting has been on batches predicted before being learned
    from, i.e. an honest running measure of its own accuracy.
    """
    if model["pending"]:
        _refresh(model)
    k, penalty, blend = model["choice"]
    error = None
    if model["pre_n"]:
        position = _COMBOS.index(model["choice"])
        # The accumulator is decayed, so divide by the matching geometric sum
        # to read it back as an average error per batch.
        weight = (1.0 - ERROR_DECAY ** model["pre_n"]) / (1.0 - ERROR_DECAY)
        error = model["errors"][position] / weight
    return {
        "batches": model["n"],
        "neighbours": len(model["rows"]),
        "k": k,
        "penalty": penalty,
        "blend": blend,
        "error": error,
        "typical": model["fallback"],
        "range": (model["low"], model["high"]),
        "threshold": QUALITY_THRESHOLD,
    }


# ------------------------------------------------------------------ convenience

def load_csv(path):
    """step1's loader, re-exported so a caller needs only this module."""
    return step1.load_csv(path)


def start_from(rows):
    """A model started from a table's header, ready to be streamed its rows."""
    return start(step1.column_names(rows))
