"""step9.py -- the sanity check, for the winemaker's AI assistant.

Two requests are answered here.

    "Flag any lab sheet that looks wrong: a typo, a broken sensor, a reading
     that doesn't fit."
        -> odd(train, row) -> bool

    "Warn me when a batch is unlike anything we've made before, so I don't
     trust a prediction for it."
        -> novel(train, row) -> bool

Data layout is step1's: `rows` is a list of lists whose first element is the
header (strings) and whose remaining elements are numeric rows, with "Name+"
meaning maximize, "Name-" meaning minimize and a bare "Name" being a lab
reading.  Header parsing, goal/lab column lookup and CSV loading come from
step1; the target column, the linear solver and the correlation helper from
step2; the '?'-tolerant number reader and the normal-equation bookkeeping from
step5; the quantile from step8; and the spoken column names, the number
formatting and the clause joining from step7.  Nothing is rewritten here, and
-- unlike every earlier step -- no prediction of `Quality+` is needed at all:
both questions are about the lab sheet itself.

The two answers are different questions
---------------------------------------
`odd` says *this sheet is wrong*: a number that cannot be right, or that does
not fit the rest of the same sheet.  `novel` says *this sheet is probably
right but we have never made anything like it*, so a prediction for it is an
extrapolation.  A reading pinned at zero by a dead sensor is both, and that is
not a contradiction -- the first is a complaint about the paperwork, the second
a warning about the model.

What makes a sheet look wrong
-----------------------------
Five checks, each learned from `train` and each with a bar set so that *no
batch in the cellar's own history would trip it*: our own records are, by
definition, not mistakes.

  * *A number missing.*  A lab reading that is blank, '?' or not a number at
    all.  (A goal cell may be '?' -- the panel has not sat yet -- so those are
    passed over.)
  * *An impossible number.*  Zero or negative on a reading that has never been
    zero or negative here: the usual signature of a sensor that has failed to
    a rail.
  * *A reading further out than any we have recorded.*  Distance from the
    column's median in robust deviations (median absolute deviation, so a
    skewed column such as chlorides is judged on its own shape rather than on
    an assumed bell curve), against a bar just above the worst value in
    `train`.
  * *A decimal point in the wrong place.*  When such a reading becomes
    perfectly ordinary once multiplied or divided by ten or a hundred, that is
    named as the likely slip and the plausible value is reported.
  * *An ordering that never holds.*  Pairs of columns where one reading always
    sits clearly below the other across every training batch -- free sulphur
    dioxide under total sulphur dioxide being the obvious one -- are learned
    from the data and an inversion is flagged.  Nothing about wine is assumed;
    the rule has to hold in this cellar first.
  * *A reading that does not fit its own sheet.*  Each lab reading is
    regressed on all the others (ridge, standardized), and the residual is
    compared with the spread of *out-of-fold* residuals on the training rows,
    so a value can be perfectly ordinary on its own and still be flagged for
    contradicting the eleven numbers beside it.  The fold fits come from
    subtracting each fold's normal equations out of the whole (step5's and
    step6's downdate), not from refitting.

What makes a batch novel
------------------------
The average distance to the five nearest training batches, in standardized
lab-reading space, compared with the same quantity measured on the training
batches themselves (each against the others, so the yardstick is honest).  A
batch past the 99th percentile of that distribution is unlike anything we have
made.  A present reading sitting outside the whole recorded range of its column
by a clear margin also counts on its own: one unprecedented number is enough
to make a prediction an extrapolation.

Novelty is judged on the lab readings -- the part of the sheet that exists
before anyone tastes anything -- so the warning is available exactly when it
is useful, and a sheet whose goal cells are still '?' is handled as readily as
a finished one.

Cost
----
One cached pass over `train` per split: the column statistics, the learned
orderings, five folds of normal equations, and ~300 leave-one-out neighbour
scans.  That is a second or two on 1279 rows.  Each later call is one scan of
the training rows (distances expanded as |x|^2 + |q|^2 - 2 x.q, so the inner
loop is a single `sum(map(mul, ...))`) plus a dozen small dot products -- a
couple of milliseconds.  The 320 `odd` and 320 `novel` calls of a split share
the same analysis and the same per-row work, so a whole split is a few seconds,
far inside the 90 second budget.
"""

import heapq
import math
from operator import mul
from statistics import median

import step1
import step2
import step5
import step7
import step8

MAD_TO_SD = 1.4826            # median absolute deviation -> deviation units
MEANDEV_TO_SD = 1.2533        # mean absolute deviation -> deviation units

# --- "looks wrong" bars.  Each is set just past the worst thing in `train`,
# --- so the cellar's own history is never called a mistake.
EXTREME_FLOOR = 6.0           # never tighter than this many robust deviations
EXTREME_MARGIN = 1.05         # ...and 5% past the worst reading on record
MISFIT_FLOOR = 5.0            # same idea for "does not fit the rest of the sheet"
MISFIT_MARGIN = 1.05
SLIP_FACTORS = (0.1, 0.01, 10.0, 100.0)   # decimal points one or two places out
SLIP_NORMAL = 3.0             # the rescaled value has to be plainly ordinary
PAIR_CLEARANCE = 0.5          # a learned ordering must hold by half a deviation

# --- the conditional (reading-from-the-others) model
RIDGE_EPS = 1e-6              # conditioning only, per training row
CV_FOLDS = step2.CV_FOLDS     # same fold count step2 validates with
MIN_MODEL_ROWS = 20           # below this there is nothing honest to fit

# --- "unlike anything we have made"
NOVEL_K = 5                   # neighbours averaged
NOVEL_QUANTILE = 0.99         # bar: the 99th percentile of training distances
NOVEL_MARGIN = 1.15           # ...with a little room, test rows being new
NOVEL_SAMPLE = 300            # training rows used to calibrate that bar
OUTSIDE_MARGIN = 0.25         # a reading this far past the recorded range alone

_INFO_CACHE = {}


# ------------------------------------------------------------------ small bits

def _robust_scale(values, centre):
    """The spread of `values` in deviation-like units, robust to a few freaks.

    The median absolute deviation first -- a handful of odd batches cannot move
    it -- then gentler fallbacks for a column so discrete that more than half
    its rows share one value.
    """
    if not values:
        return 1.0
    spread = median(abs(value - centre) for value in values) * MAD_TO_SD
    if spread > 1e-12:
        return spread
    mean_abs = sum(abs(value - centre) for value in values) / len(values)
    if mean_abs > 1e-12:
        return mean_abs * MEANDEV_TO_SD
    mu = sum(values) / len(values)
    sd = math.sqrt(sum((value - mu) ** 2 for value in values) / len(values))
    if sd > 1e-12:
        return sd
    span = max(values) - min(values)
    return span / 4.0 if span > 1e-12 else 1.0


def _is_header(row):
    """True when no cell in `row` is a number -- i.e. it is a header row."""
    return not any(step5._number(value) is not None for value in row)


# ---------------------------------------------------------------- row plumbing

def _cells(info, row):
    """{column index -> value or None} for the columns this row carries.

    A full data row, a row with its score already dropped, and a row of lab
    readings only are all understood -- the same shapes step2's `guess` and
    step7's `why` take.  A cell that is '?', blank or not a number is kept as
    None rather than dropped, because *that* is one of the things we are asked
    to flag.  The score column is never examined: explaining the sheet is not
    the job here, and a '?' score is perfectly normal before the panel sits.
    """
    names = info["names"]
    ncols = len(names)
    target = info["target"]
    numbers = [step5._number(value) for value in row]
    count = len(numbers)

    out = {}
    if count == ncols:
        for index in range(ncols):
            out[index] = numbers[index]
    elif count == ncols - 1:
        for index in range(ncols):
            if index == target:
                continue
            out[index] = numbers[index if index < target else index - 1]
    elif count == len(info["lab"]):
        for position, index in enumerate(info["lab"]):
            out[index] = numbers[position]
    else:
        for index in range(min(count, ncols)):
            out[index] = numbers[index]

    out.pop(target, None)
    return out


def _features(info, cells):
    """Standardized lab-reading vector; a missing reading takes its median.

    Filling a gap with the typical value is the mildest guess available, and it
    keeps the neighbour scan working on a sheet that is already being flagged
    for the gap itself.
    """
    means = info["means"]
    scales = info["scales"]
    typical = info["typical"]
    out = []
    for position, index in enumerate(info["lab"]):
        value = cells.get(index)
        if value is None:
            value = typical[index]
        out.append((value - means[position]) / scales[position])
    return out


def _complete(info, cells):
    """True when every lab reading on this sheet is present and numeric."""
    return all(cells.get(index) is not None for index in info["lab"])


# ------------------------------------------- reading predicted from the others

def _gram(xs, ids, dim):
    """The full symmetric X'X of [1, readings...] over the given training rows."""
    a = [[0.0] * dim for _ in range(dim)]
    for i in ids:
        step5._add_to_gram(a, [], [1.0] + xs[i], [], dim)
    for r in range(dim):
        row = a[r]
        for c in range(r):
            row[c] = a[c][r]
    return a


def _fit_column(gram, size, t, penalty):
    """Ridge coefficients for reading `t` regressed on all the other readings.

    Both sides come out of the one accumulated system: the design is the Gram
    with column `t` left out, and the right-hand side is that same Gram's
    column `t`.  So every column's model, for every fold, costs one small solve
    rather than a pass over the data.
    """
    idx = [0] + [1 + c for c in range(size) if c != t]
    matrix = [[gram[r][c] for c in idx] for r in idx]
    vector = [gram[r][1 + t] for r in idx]
    for k in range(1, len(idx)):
        matrix[k][k] += penalty          # the intercept is left unpenalized
    return step2._solve(matrix, vector)


def _predict_column(coef, features, size, t):
    total = coef[0]
    position = 1
    for c in range(size):
        if c == t:
            continue
        total += coef[position] * features[c]
        position += 1
    return total


# --------------------------------------------------------------- neighbours

def _knn_score(info, point, k, skip=None):
    """Mean distance to the `k` nearest training batches (0.0 if there are none)."""
    xs = info["xs"]
    norms = info["norms"]
    if not xs:
        return 0.0
    norm_q = sum(value * value for value in point)

    gaps = []
    append = gaps.append
    for j, stored in enumerate(xs):
        if j == skip:
            continue
        append(max(0.0, norm_q + norms[j] - 2.0 * sum(map(mul, stored, point))))
    if not gaps:
        return 0.0
    keep = min(k, len(gaps))
    close = sorted(gaps)[:keep] if len(gaps) <= keep else heapq.nsmallest(keep, gaps)
    return sum(math.sqrt(gap) for gap in close) / len(close)


# ---------------------------------------------------------------- the analysis

def _build_info(train):
    """Everything both answers need, worked out from the training rows once."""
    names = step1.column_names(train)
    data = step1.data_rows(train) if names else []
    target = step2._target_index(names) if names else 0
    lab = ([index for index, _name in step1.lab_columns(names) if index != target]
           if names else [])
    checked = [index for index in range(len(names)) if index != target]

    info = {
        "names": names,
        "target": target,
        "lab": lab,
        "checked": checked,
        "goals": ({index for index, _name, _weight in step1.goal_columns(names)}
                  if names else set()),
        "typical": {},
        "stats": {},
        "pairs": [],
        "means": [],
        "scales": [],
        "xs": [],
        "norms": [],
        "coefs": [],
        "residual": [],
        "k": 0,
        "novel_bar": None,
        "n": 0,
        "usable": False,
    }
    if not data or not lab:
        return info

    n = len(data)
    info["n"] = n
    info["typical"] = {index: median(row[index] for row in data)
                       for index in range(len(names))}

    # --- one column at a time: where it normally sits, and how far out anything
    # --- in our own history has ever been.
    for index in checked:
        column = sorted(row[index] for row in data)
        centre = info["typical"][index]
        scale = _robust_scale(column, centre)
        spread = step8._quantile(column, 0.95) - step8._quantile(column, 0.05)
        if spread <= 1e-12:
            spread = scale
        worst = max(abs(value - centre) for value in column) / scale
        info["stats"][index] = {
            "median": centre,
            "scale": scale,
            "low": column[0],
            "high": column[-1],
            "spread": spread,
            "positive": column[0] > 0.0,
            "bar": max(EXTREME_FLOOR, worst * EXTREME_MARGIN),
        }

    # --- orderings that hold across every batch we have, with room to spare.
    for position, a in enumerate(checked):
        for b in checked[position + 1:]:
            low = None
            high = None
            for row in data:
                gap = row[b] - row[a]
                if low is None or gap < low:
                    low = gap
                if high is None or gap > high:
                    high = gap
            scale = max(info["stats"][a]["scale"], info["stats"][b]["scale"])
            clearance = PAIR_CLEARANCE * scale
            if low is not None and low > clearance:
                info["pairs"].append((a, b, scale))
            elif high is not None and high < -clearance:
                info["pairs"].append((b, a, scale))

    # --- standardized lab readings: one footing for distances and for the
    # --- reading-from-the-others fit.
    size = len(lab)
    means = []
    scales = []
    for index in lab:
        column = [row[index] for row in data]
        mu = sum(column) / n
        var = sum((value - mu) ** 2 for value in column) / n
        sd = math.sqrt(var)
        means.append(mu)
        scales.append(sd if sd > 1e-12 else 1.0)
    xs = [[(row[lab[c]] - means[c]) / scales[c] for c in range(size)]
          for row in data]
    info["means"] = means
    info["scales"] = scales
    info["xs"] = xs
    info["norms"] = [sum(value * value for value in row) for row in xs]
    info["usable"] = True

    # --- each reading predicted from the others, with honest residual spread.
    if size >= 2 and n >= MIN_MODEL_ROWS:
        dim = size + 1
        penalty = max(1e-9, RIDGE_EPS * n)
        total = _gram(xs, range(n), dim)
        coefs = [_fit_column(total, size, t, penalty) for t in range(size)]

        folds = min(CV_FOLDS, n)
        members = {}
        for i in range(n):
            members.setdefault(i % folds, []).append(i)

        residuals = [[] for _ in range(size)]
        for _fold, ids in members.items():
            piece = _gram(xs, ids, dim)
            learn = [[total[r][c] - piece[r][c] for c in range(dim)]
                     for r in range(dim)]
            for t in range(size):
                coef = _fit_column(learn, size, t, penalty)
                if coef is None:
                    continue
                for i in ids:
                    residuals[t].append(
                        xs[i][t] - _predict_column(coef, xs[i], size, t))

        info["coefs"] = coefs
        for t in range(size):
            values = residuals[t]
            if coefs[t] is None or not values:
                info["residual"].append(None)
                continue
            centre = median(values)
            scale = _robust_scale(values, centre)
            worst = max(abs(value - centre) for value in values) / scale
            info["residual"].append({
                "median": centre,
                "scale": scale,
                "bar": max(MISFIT_FLOOR, worst * MISFIT_MARGIN),
            })

    # --- how far a normal batch sits from its neighbours, measured honestly.
    k = min(NOVEL_K, n - 1)
    if k >= 1:
        stride = max(1, (n + NOVEL_SAMPLE - 1) // NOVEL_SAMPLE)
        scores = sorted(_knn_score(info, xs[i], k, skip=i)
                        for i in range(0, n, stride))
        bar = step8._quantile(scores, NOVEL_QUANTILE) * NOVEL_MARGIN
        if bar <= 0.0:
            # A cellar of near-duplicates gives no usable scale here; the
            # recorded range of each reading still answers the question.
            bar = max(scores) * NOVEL_MARGIN if scores and max(scores) > 0.0 else None
        info["k"] = k
        info["novel_bar"] = bar

    return info


def _info(train):
    """Cached analysis for this exact `train` list (built at most once).

    The cache value keeps a reference to `train`, which both pins the entry for
    the life of the split and stops the id() key being recycled onto a
    different list -- the same trick steps 2, 3, 6, 7 and 8 use.
    """
    key = (id(train), len(train))
    hit = _INFO_CACHE.get(key)
    if hit is not None:
        return hit[1]
    result = _build_info(train)
    _INFO_CACHE[key] = (train, result)
    return result


# ------------------------------------------------------------- the five checks

def _slip(stat, value):
    """A plausible value for `value` if its decimal point is misplaced, else None."""
    for factor in SLIP_FACTORS:
        candidate = value * factor
        if abs(candidate - stat["median"]) / stat["scale"] <= SLIP_NORMAL:
            return candidate
    return None


def _flaws(info, cells):
    """Everything about this sheet that looks wrong, worst first.

    A flaw is only recorded once it clears the bar learned from `train`, so an
    empty list is a real answer: the sheet reads like one of ours.
    """
    out = []

    for index in info["checked"]:
        if index not in cells:
            continue                      # the row does not carry this column
        name = info["names"][index]
        value = cells[index]

        if value is None:
            if index in info["goals"]:
                continue                  # a goal cell is '?' until tasted
            out.append({"kind": "missing", "index": index, "name": name,
                        "value": None, "severity": float("inf"),
                        "expected": info["typical"][index]})
            continue

        stat = info["stats"].get(index)
        if stat is None:
            continue

        if (stat["positive"] and value <= 0.0) or (value < 0.0 <= stat["low"]):
            out.append({"kind": "impossible", "index": index, "name": name,
                        "value": value, "severity": float("inf"),
                        "expected": stat["median"]})
            continue

        z = abs(value - stat["median"]) / stat["scale"]
        if z >= stat["bar"]:
            plausible = _slip(stat, value)
            out.append({
                "kind": "slip" if plausible is not None else "extreme",
                "index": index, "name": name, "value": value,
                "severity": z / stat["bar"], "z": z,
                "expected": plausible if plausible is not None else stat["median"],
                "recorded": (stat["low"], stat["high"]),
            })

    for a, b, scale in info["pairs"]:
        left = cells.get(a)
        right = cells.get(b)
        if left is None or right is None:
            continue
        if left - right > 1e-12:
            out.append({"kind": "order", "index": a, "name": info["names"][a],
                        "value": left, "other": info["names"][b],
                        "other_value": right,
                        "severity": 1.0 + (left - right) / scale,
                        "expected": right})

    if info["coefs"] and _complete(info, cells):
        features = _features(info, cells)
        size = len(info["lab"])
        for t, index in enumerate(info["lab"]):
            coef = info["coefs"][t]
            spread = info["residual"][t] if t < len(info["residual"]) else None
            if coef is None or spread is None:
                continue
            predicted = _predict_column(coef, features, size, t)
            residual = features[t] - predicted
            z = abs(residual - spread["median"]) / spread["scale"]
            if z >= spread["bar"]:
                out.append({
                    "kind": "misfit", "index": index,
                    "name": info["names"][index], "value": cells[index],
                    "severity": z / spread["bar"], "z": z,
                    "expected": predicted * info["scales"][t] + info["means"][t],
                })

    out.sort(key=lambda flaw: (-flaw["severity"], flaw["index"]))
    return out


def _outside(info, cells):
    """How far past the recorded range any present reading sits, in spread units."""
    worst = 0.0
    detail = None
    for index in info["checked"]:
        value = cells.get(index)
        if value is None:
            continue
        stat = info["stats"].get(index)
        if stat is None:
            continue
        spread = stat["spread"]
        excess = max((value - stat["high"]) / spread,
                     (stat["low"] - value) / spread, 0.0)
        if excess > worst:
            worst = excess
            detail = {"index": index, "name": info["names"][index],
                      "value": value, "recorded": (stat["low"], stat["high"]),
                      "excess": excess}
    return worst, detail


# ----------------------------------------------------------------- the audit

def _audit(info, row):
    """Both verdicts for one sheet, with the evidence behind each."""
    result = {
        "usable": info["usable"],
        "flaws": [],
        "odd": False,
        "novel": False,
        "distance": None,
        "bar": info.get("novel_bar"),
        "ratio": None,
        "outside": 0.0,
        "unprecedented": None,
    }
    if not info["usable"]:
        return result                     # nothing to compare this sheet against

    cells = _cells(info, row)
    flaws = _flaws(info, cells)
    distance = None
    if info["k"] and info["xs"]:
        distance = _knn_score(info, _features(info, cells), info["k"])
    outside, unprecedented = _outside(info, cells)

    bar = info["novel_bar"]
    ratio = (distance / bar) if (distance is not None and bar) else None
    far = bool(ratio is not None and ratio > 1.0)

    result.update(
        flaws=flaws,
        odd=bool(flaws),
        novel=bool(far or outside > OUTSIDE_MARGIN),
        distance=distance,
        bar=bar,
        ratio=ratio,
        outside=outside,
        unprecedented=unprecedented,
    )
    return result


# ---------------------------------------------------------------- public: odd

def odd(train, row):
    """True if this lab sheet looks wrong -- a typo, a broken sensor, a misfit.

    `row` may be a full data row, a row with its `Quality+` already dropped, or
    just the lab readings; a goal cell left as '?' is normal and never counts
    against the sheet.  Every bar is learned from `train` and set just past the
    worst case in the cellar's own history, so a batch like the ones we have
    made is not called a mistake -- `False` is the usual and expected answer.

    `odd_report` names what was wrong and why.
    """
    return _audit(_info(train), row)["odd"]


# -------------------------------------------------------------- public: novel

def novel(train, row):
    """True if this batch is unlike any batch in `train` -- don't trust a prediction.

    The judgement is on the lab readings, which exist before the panel sits: a
    batch is novel when its average distance to the five nearest training
    batches is past the 99th percentile of that same distance measured within
    `train`, or when any one reading sits clearly outside the whole range this
    cellar has ever recorded.  Either way the model would be extrapolating, and
    `guess`, `verdict` and `fix` should all be taken with caution for it.
    """
    return _audit(_info(train), row)["novel"]


# ------------------------------------------------------------------ reporting

def _flaw_text(info, flaw):
    """One flaw as a sentence a cellar hand can act on."""
    phrase = step7._phrase(flaw["name"])
    number = step7._number_text
    kind = flaw["kind"]

    if kind == "missing":
        return ("%s has no number on this sheet (we normally read about %s)"
                % (phrase, number(flaw["expected"])))
    if kind == "impossible":
        return ("%s reads %s, which it has never been here -- that looks like a "
                "failed sensor rather than a wine"
                % (phrase, number(flaw["value"])))
    if kind == "slip":
        return ("%s reads %s, further out than any batch we have recorded; %s "
                "would be ordinary, so the decimal point looks misplaced"
                % (phrase, number(flaw["value"]), number(flaw["expected"])))
    if kind == "extreme":
        low, high = flaw["recorded"]
        return ("%s reads %s, outside everything we have recorded (%s to %s)"
                % (phrase, number(flaw["value"]), number(low), number(high)))
    if kind == "order":
        return ("%s reads %s, above %s at %s, which never happens in our records"
                % (phrase, number(flaw["value"]),
                   step7._phrase(flaw["other"]), number(flaw["other_value"])))
    return ("%s reads %s, which does not fit the rest of this sheet -- those "
            "numbers point to about %s"
            % (phrase, number(flaw["value"]), number(flaw["expected"])))


def _novel_text(audit):
    """The novelty warning as a sentence, or '' when the batch is familiar."""
    if not audit["novel"]:
        return ""
    pieces = []
    if audit["ratio"] is not None and audit["ratio"] > 1.0:
        pieces.append("its readings sit %.1f times further from our nearest "
                      "batches than a normal batch does" % audit["ratio"])
    detail = audit["unprecedented"]
    if detail is not None and audit["outside"] > OUTSIDE_MARGIN:
        low, high = detail["recorded"]
        pieces.append("%s reads %s, past anything we have made (%s to %s)"
                      % (step7._phrase(detail["name"]),
                         step7._number_text(detail["value"]),
                         step7._number_text(low), step7._number_text(high)))
    if not pieces:
        pieces.append("it does not sit near anything in our records")
    return ("Unlike anything we have made: %s -- treat any prediction for it "
            "as a guess outside our experience." % step7._join(pieces))


def odd_report(train, row):
    """`odd` plus what is wrong with the sheet, for when the flag is questioned.

    A dict with the verdict (`odd`), one entry per `flaws` found -- each with
    the column `name`, the `kind` of problem ('missing', 'impossible',
    'extreme', 'slip', 'order', 'misfit'), the `value` on the sheet, the value
    we would have expected and how far past its bar the reading is (`severity`,
    1.0 being exactly at the bar) -- and the finished `sentence`.
    """
    info = _info(train)
    audit = _audit(info, row)
    flaws = [{
        "name": flaw["name"],
        "kind": flaw["kind"],
        "value": flaw["value"],
        "expected": flaw.get("expected"),
        "severity": flaw["severity"],
        "reason": _flaw_text(info, flaw),
    } for flaw in audit["flaws"]]

    if not info["usable"]:
        sentence = "There is nothing here to check this sheet against."
    elif not flaws:
        sentence = "This sheet reads like one of ours; nothing on it looks wrong."
    else:
        sentence = ("This sheet looks wrong: %s."
                    % step7._join([flaw["reason"] for flaw in flaws]))
    return {"odd": audit["odd"], "flaws": flaws, "sentence": sentence}


def novel_report(train, row):
    """`novel` plus the numbers behind it.

    A dict with the verdict (`novel`), the mean `distance` to the five nearest
    training batches, the `bar` that distance is judged against, their `ratio`,
    how far past the recorded range the most unprecedented reading sits
    (`outside`), which reading that was, and the finished `sentence`.
    """
    audit = _audit(_info(train), row)
    sentence = _novel_text(audit)
    if not sentence:
        sentence = ("This batch sits among ones we have made before, so a "
                    "prediction for it rests on real experience.")
    detail = audit["unprecedented"]
    return {
        "novel": audit["novel"],
        "distance": audit["distance"],
        "bar": audit["bar"],
        "ratio": audit["ratio"],
        "outside": audit["outside"],
        "reading": detail["name"] if detail else None,
        "sentence": sentence,
    }


def novelty(train, row):
    """How novel this batch is: 1.0 sits exactly on the bar `novel` uses.

    Above 1.0 means further from our batches than the 99th percentile of our
    own batches are from each other.  None when the cellar is too small to have
    a scale of its own.
    """
    return _audit(_info(train), row)["ratio"]


def trust(train, row):
    """True when the sheet looks right *and* the batch is one we know.

    The single question behind both requests: may I rely on what the assistant
    says about this batch?
    """
    audit = _audit(_info(train), row)
    return not audit["odd"] and not audit["novel"]


def check(train, row):
    """Both answers in words: what looks wrong, and whether to trust a prediction."""
    info = _info(train)
    audit = _audit(info, row)
    if not info["usable"]:
        return "There is nothing here to check this sheet against."

    pieces = []
    if audit["flaws"]:
        pieces.append("This sheet looks wrong: %s."
                      % step7._join([_flaw_text(info, flaw)
                                     for flaw in audit["flaws"]]))
    warning = _novel_text(audit)
    if warning:
        pieces.append(warning)
    if not pieces:
        return ("Nothing on this sheet looks wrong, and the batch sits among "
                "ones we have made before -- a prediction for it can be "
                "trusted as far as the model goes.")
    return " ".join(pieces)


def audit(train, table):
    """Every sheet in `table` worth a second look, in the order they arrive.

    `table` may carry a header row or not.  One entry per flagged sheet, each a
    dict with its `position` among the data rows, the `row` itself, the two
    verdicts (`odd`, `novel`), the reasons for them, and a `sentence`.  Sheets
    that read like ours and sit among ours are left out, so an empty list means
    the batch of paperwork is clean.
    """
    info = _info(train)
    rows = list(table) if table else []
    if rows and _is_header(rows[0]):
        rows = rows[1:]

    out = []
    for position, row in enumerate(rows):
        result = _audit(info, row)
        if not result["odd"] and not result["novel"]:
            continue
        reasons = [_flaw_text(info, flaw) for flaw in result["flaws"]]
        out.append({
            "position": position,
            "row": list(row),
            "odd": result["odd"],
            "novel": result["novel"],
            "reasons": reasons,
            "sentence": check(train, row),
        })
    return out


# ------------------------------------------------------------------ convenience

def load_csv(path):
    """step1's loader, re-exported so a caller needs only this module."""
    return step1.load_csv(path)
