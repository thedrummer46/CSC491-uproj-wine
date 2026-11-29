"""step7.py -- putting the verdict into words for the winemaker's AI assistant.

Two requests are answered here.

    "This batch was flagged as poor.  Explain why in words my cellar staff
     will understand."
        -> explain(train, row) -> one or two plain sentences

    "If a buyer asks why we rated this batch premium, give me a short reason
     I can defend."
        -> verdict(train, row) -> 'good' | 'poor'
        -> why(train, row)     -> [(column name, operator, number), ...]

Data layout is step1's: `rows` is a list of lists whose first element is the
header (strings) and whose remaining elements are numeric rows, with "Name+"
meaning maximize, "Name-" meaning minimize and a bare "Name" being a lab
reading.  Header parsing and CSV loading come from step1, the predictor is
step2's (reached through step3's memoized `_predict`), the 6-point cutoff for
"worth sending to the panel" is step4's, and the sense of which readings
matter is step6's `importance`.  Nothing about the model is rewritten here.

What a reason *is*
------------------
`verdict` is the model's call: predicted `Quality+` of 6 or more is 'good',
anything less is 'poor' -- step4's threshold, so the whole assistant says the
same thing about the same batch.

`why` then looks for the shortest honest rule of the form

    volatile acidity at least 0.66  and  alcohol at most 10.0

such that

  * every condition is true of *this* batch (so it is a reason for this batch,
    not a general remark), and
  * the past batches in `train` that satisfy all of them mostly got the same
    verdict as this batch.

The rule is grown one condition at a time, greedily, over thresholds taken
from the deciles of each reading in the cellar's own data (rounded to three
figures so a human can repeat them).  At each step the condition kept is the
one leaving the purest group of past batches; near-ties go to the reading
step6 says matters most, because a defensible reason should rest on something
the winemaker already believes drives a score.  Growing stops at three
conditions, or sooner once the group is 90% of one verdict or a further
condition would add nothing -- two readings a cellar hand can check beat five
they will not.

Every group is also required to hold at least 2% of the past batches (and
never fewer than five), so "mostly share ROW's verdict" rests on a real body
of evidence rather than on the three batches that happen to look alike.

Which columns may appear
------------------------
Every column except `Quality+` itself: the lab readings and `Alcohol-`.
Alcohol is measured before anyone tastes anything -- step2 and step4 both use
it as a predictor -- and a reason that may not mention it would be a poorer
reason, so it is allowed here even though step6's `blame` leaves it out as a
goal of its own.  `Quality+` is never used: explaining the score with the
score is no explanation at all.

Cost
----
One pass of the fitted model over the training rows gives each past batch its
predicted verdict, and the decile masks are built once, as plain Python
integers -- so testing a candidate condition against a group is a single
bitwise AND.  All of that is cached against the identity of the `train` list,
so the 320 `verdict`/`why` pairs of a split share it: a few seconds for the
one-off pass, then well under a millisecond per batch.  A whole split is a few
seconds, far inside the 90 second budget.
"""

import math
from statistics import median

import step1
import step2
import step3
import step4
import step5
import step6

POSITIVE_THRESHOLD = step4.QUALITY_THRESHOLD   # 6.0: 'good' at or above this
TOLERANCE = 1e-9                               # floating-point dust at the cutoff

# --- rule search
CUT_FRACTIONS = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
MAX_CONDITIONS = 3            # "two or three readings", never a paragraph
SUPPORT_FRACTION = 0.02       # a group must cover this share of the cellar...
MIN_SUPPORT_ROWS = 5          # ...and never fewer than this many batches
PURITY_TARGET = 0.9           # pure enough: stop adding conditions
MIN_GAIN = 0.01               # a further condition must earn its place
LABEL_MAX_ROWS = 3000         # above this, label past batches by their true score

OPERATOR_WORDS = {">=": "at least", ">": "above", "<=": "at most", "<": "below"}

# Squashed header names, spelled out the way the cellar says them aloud.
NAME_PHRASES = {
    "fixedacidity": "fixed acidity",
    "volatileacidity": "volatile acidity",
    "citricacid": "citric acid",
    "residualsugar": "residual sugar",
    "cl": "chlorides",
    "chlorides": "chlorides",
    "freeso2": "free sulphur dioxide",
    "frees02": "free sulphur dioxide",
    "totalso2": "total sulphur dioxide",
    "totals02": "total sulphur dioxide",
    "density": "density",
    "ph": "pH",
    "sulphates": "sulphates",
    "sulfates": "sulphates",
    "alcohol": "alcohol",
    "quality": "quality",
}
WORD_TAILS = ("acidity", "acid", "sugar", "dioxide", "sulphates", "sulfates")

_ANALYSIS_CACHE = {}


# ------------------------------------------------------------------ small bits

try:
    _popcount = int.bit_count          # Python 3.10+
except AttributeError:                 # pragma: no cover - older interpreters
    def _popcount(value):
        return bin(value).count("1")


def _tidy(value):
    """`value` rounded to three figures: a threshold a person can read back."""
    if value == 0.0:
        return 0.0
    magnitude = math.floor(math.log10(abs(value)))
    digits = min(6, max(0, 2 - magnitude))
    return round(value, digits)


def _number_text(value):
    return "%.6g" % value


def _phrase(name):
    """A column name as words: "Volatileacidity" -> "volatile acidity"."""
    bare = name[:-1] if name[-1:] in "+-" else name
    bare = bare.strip()
    if not bare:
        return "this reading"
    known = NAME_PHRASES.get(bare.lower())
    if known:
        return known

    parts = []
    current = bare[0]
    for character in bare[1:]:
        if character.isupper() and not current[-1].isupper():
            parts.append(current)
            current = character
        else:
            current += character
    parts.append(current)

    words = []
    for part in parts:
        lower = part.lower()
        for tail in WORD_TAILS:
            if lower != tail and lower.endswith(tail):
                head = lower[: -len(tail)]
                if head:
                    words.append(head)
                words.append(tail)
                break
        else:
            words.append(part if part.isupper() else lower)
    return " ".join(word for word in words if word)


def _condition_text(condition):
    name, operator, threshold = condition[:3]
    return "%s is %s %s" % (_phrase(name), OPERATOR_WORDS[operator],
                            _number_text(threshold))


def _join(pieces):
    if not pieces:
        return ""
    if len(pieces) == 1:
        return pieces[0]
    return ", ".join(pieces[:-1]) + " and " + pieces[-1]


def _is_good(score):
    return score >= POSITIVE_THRESHOLD - TOLERANCE


# ------------------------------------------------------------- column plumbing

def _row_values(info, row):
    """{column index -> value} for the columns this row actually carries.

    A full data row, a row with its score already dropped, and a row of lab
    readings only are all understood -- the same shapes step2's `guess` takes.
    Only values genuinely present are returned, so a condition is never built
    on a number we had to invent.
    """
    names = info["names"]
    ncols = len(names)
    target = info["target"]
    numbers = [step5._number(value) for value in row]
    count = len(numbers)

    values = {}
    if count == ncols:
        for index in range(ncols):
            values[index] = numbers[index]
    elif count == ncols - 1:
        for index in range(ncols):
            if index == target:
                continue
            values[index] = numbers[index if index < target else index - 1]
    elif count == len(info["lab_indices"]):
        for position, index in enumerate(info["lab_indices"]):
            values[index] = numbers[position]
    else:
        for index in range(min(count, ncols)):
            values[index] = numbers[index]

    return {index: value for index, value in values.items() if value is not None}


def _model_row(info, row):
    """A full-width numeric row for the predictor, gaps filled with the typical value.

    Keeps `verdict` working on a lab-sheet-only row, or on one whose goal cells
    are still '?' because the panel has not sat yet.
    """
    values = _row_values(info, row)
    typical = info["typical"]
    return [values.get(index, typical[index]) for index in range(len(info["names"]))]


def _score_of(train, row):
    """Predicted `Quality+` for one batch -- step2's model, memoized by step3."""
    info = _analysis(train)
    if not info["usable"]:
        try:
            return float(step3._predict(train, row))
        except (TypeError, ValueError):
            return 0.0
    return float(step3._predict(train, _model_row(info, row)))


# ---------------------------------------------------------------- the analysis

def _mask_from(flags):
    """A list of booleans as one integer, row 0 in the most significant bit."""
    return int("".join("1" if flag else "0" for flag in flags), 2) if flags else 0


def _importance_map(train, names, target, columns, data, ys):
    """{column index -> 0..1 relevance}: step6's ranking, extended to `Alcohol-`.

    step6 deliberately ranks only the lab readings, so a goal column such as
    `Alcohol-` gets a correlation-based stand-in on the same 0..1 footing.
    """
    try:
        ranking = dict(step6.importance(train))
    except Exception:
        ranking = {}

    correlations = {}
    for index, _name in columns:
        column = [row[index] for row in data]
        correlations[index] = abs(step2._pearson(column, ys))
    peak = max(correlations.values()) if correlations else 0.0

    out = {}
    for index, name in columns:
        score = ranking.get(name)
        if score is None:
            score = correlations[index] / peak if peak > 0.0 else 0.0
        out[index] = float(score)
    return out


def _build_analysis(train):
    """Decile masks, verdicts of the past batches, and how much each reading matters."""
    names = step1.column_names(train)
    data = step1.data_rows(train) if names else []
    target = step2._target_index(names) if names else 0

    info = {
        "names": names,
        "target": target,
        "lab_indices": [index for index, _name in step1.lab_columns(names)
                        if index != target] if names else [],
        "typical": {},
        "columns": [],
        "cuts": {},
        "importance": {},
        "n": 0,
        "all": 0,
        "good_mask": 0,
        "poor_mask": 0,
        "true_good_mask": 0,
        "floor": MIN_SUPPORT_ROWS,
        "usable": False,
    }
    if not data or len(names) < 2:
        return info

    n = len(data)
    ys = [row[target] for row in data]
    info["typical"] = {index: median(row[index] for row in data)
                       for index in range(len(names))}

    # Thresholds from the cellar's own deciles, and a bitmask per threshold so
    # intersecting groups later costs one bitwise AND.
    columns = []
    for index in range(len(names)):
        if index == target:
            continue
        values = sorted(row[index] for row in data)
        if values[0] == values[-1]:
            continue                      # a flat reading explains nothing
        entries = []
        seen = set()
        for fraction in CUT_FRACTIONS:
            threshold = _tidy(values[min(n - 1, int(fraction * n))])
            if threshold in seen:
                continue
            seen.add(threshold)
            entries.append((
                threshold,
                _mask_from([row[index] >= threshold for row in data]),
                _mask_from([row[index] <= threshold for row in data]),
            ))
        if not entries:
            continue
        columns.append((index, names[index]))
        info["cuts"][index] = entries

    if not columns:
        return info

    true_good = _mask_from([_is_good(y) for y in ys])
    if n <= LABEL_MAX_ROWS:
        # The verdict `verdict` itself would give each past batch, so a reason
        # and the call it supports can never disagree about the same batch.
        predicted_good = _mask_from([_is_good(step2.guess(train, row))
                                     for row in data])
    else:
        predicted_good = true_good

    all_mask = (1 << n) - 1
    info.update(
        columns=columns,
        importance=_importance_map(train, names, target, columns, data, ys),
        n=n,
        all=all_mask,
        good_mask=predicted_good,
        poor_mask=all_mask ^ predicted_good,
        true_good_mask=true_good,
        floor=min(max(MIN_SUPPORT_ROWS, int(SUPPORT_FRACTION * n)),
                  max(1, n // 4)),
        usable=True,
    )
    return info


def _analysis(train):
    """Cached analysis for this exact `train` list (built at most once).

    The cache value keeps a reference to `train`, which both pins the entry for
    the life of the split and stops the id() key being recycled onto a
    different list -- the same trick steps 2, 3 and 6 use.
    """
    key = (id(train), len(train))
    hit = _ANALYSIS_CACHE.get(key)
    if hit is not None:
        return hit[1]
    result = _build_analysis(train)
    _ANALYSIS_CACHE[key] = (train, result)
    return result


# ------------------------------------------------------------- the rule search

def _purity(match, positive, count):
    """(share of the group sharing the verdict, how many do) -- Laplace smoothed.

    The smoothing stops a group of six batches that happens to be unanimous
    from outranking a group of two hundred at 95%.
    """
    hits = _popcount(match & positive)
    return (hits + 1.0) / (count + 2.0), hits


def _candidates(info, values):
    """Every threshold condition that is true of this batch, with its mask."""
    out = []
    for index, name in info["columns"]:
        value = values.get(index)
        if value is None:
            continue
        for threshold, ge_mask, le_mask in info["cuts"][index]:
            if value >= threshold:
                out.append((index, name, ">=", threshold, ge_mask))
            if value <= threshold:
                out.append((index, name, "<=", threshold, le_mask))
    return out


def _pick(info, candidates, current, current_n, positive, used, floor, allow_flat):
    """The condition leaving the purest group; near-ties go to the better reading."""
    best = None
    best_key = None
    for index, name, operator, threshold, mask in candidates:
        if index in used:
            continue
        match = current & mask
        count = _popcount(match)
        if count < floor:
            continue
        if not allow_flat and count >= current_n:
            continue                      # true of everyone: says nothing
        purity, hits = _purity(match, positive, count)
        # Purity to the nearest point first, so a reading the cellar already
        # trusts wins when two conditions are equally good evidence.
        key = (round(purity, 2), info["importance"].get(index, 0.0), count, -index)
        if best_key is None or key > best_key:
            best_key = key
            best = (index, name, operator, threshold, match, count, purity, hits)
    return best


def _rule(train, row):
    """The reason behind one verdict: its conditions and the evidence for them."""
    info = _analysis(train)
    score = _score_of(train, row)
    good = _is_good(score)
    blank = {
        "conditions": [],
        "verdict": "good" if good else "poor",
        "score": score,
        "support": 0,
        "agree": 0,
        "true_hits": 0,
        "purity": None,
    }
    if not info["usable"]:
        return blank

    positive = info["good_mask"] if good else info["poor_mask"]
    if not _popcount(positive):
        # The model never gives this verdict on a past batch; fall back to what
        # the panel actually awarded, which is the next best body of evidence.
        positive = (info["true_good_mask"] if good
                    else info["all"] ^ info["true_good_mask"])
        if not _popcount(positive):
            return blank

    values = _row_values(info, row)
    candidates = _candidates(info, values)
    if not candidates:
        return blank

    conditions = []
    used = set()
    current = info["all"]
    current_n = info["n"]
    purity = _purity(current, positive, current_n)[0]

    for _step in range(MAX_CONDITIONS):
        pick = _pick(info, candidates, current, current_n, positive, used,
                     info["floor"], False)
        if pick is None and not conditions:
            # Rather than refuse to answer, allow a broad first condition.
            pick = _pick(info, candidates, current, current_n, positive, used,
                         MIN_SUPPORT_ROWS, True)
        if pick is None:
            break
        index, name, operator, threshold, match, count, new_purity, _hits = pick
        if conditions and new_purity < purity + MIN_GAIN:
            break                         # an extra condition earning nothing
        conditions.append((index, name, operator, threshold))
        used.add(index)
        current = match
        current_n = count
        purity = new_purity
        if purity >= PURITY_TARGET:
            break

    if not conditions:
        return blank

    truth = (info["true_good_mask"] if good
             else info["all"] ^ info["true_good_mask"])
    return {
        "conditions": conditions,
        "verdict": "good" if good else "poor",
        "score": score,
        "support": current_n,
        "agree": _popcount(current & positive),
        "true_hits": _popcount(current & truth),
        "purity": (_popcount(current & positive) / current_n) if current_n else None,
    }


# ------------------------------------------------------------ public: verdict

def verdict(train, row):
    """'good' if we expect the panel to score this batch 6 or more, else 'poor'.

    The score comes from step2's model fitted on `train` alone, and 6 is
    step4's own threshold for a batch worth sending to the panel, so every part
    of the assistant draws the line in the same place.  `row` may be a full
    data row (its `Quality+` is ignored), a row without the score column, or
    just the lab readings.
    """
    return "good" if _is_good(_score_of(train, row)) else "poor"


# ---------------------------------------------------------------- public: why

def why(train, row):
    """The reason for this batch's verdict as a few readable conditions.

    Returns a list of `(column name, operator, number)` triples -- operator one
    of '<', '<=', '>', '>=' -- where every condition is true of `row` and the
    past batches in `train` meeting all of them mostly got the same verdict as
    `row`.  At most three conditions, because a reason the cellar cannot check
    at a glance is not much of a reason.

    `Quality+` never appears: the score is what is being explained.  An empty
    list means no small group of readings stands behind this verdict on its
    own, and the call rests on the lab sheet as a whole.
    """
    return [(name, operator, threshold)
            for _index, name, operator, threshold in _rule(train, row)["conditions"]]


# ------------------------------------------------------------ public: explain

def explain(train, row):
    """The verdict and its reason, in one or two sentences for the cellar floor.

    For a poor batch it reads as what went wrong; for a good one as the case to
    put to a buyer -- the conditions that hold, and how the cellar's own past
    batches with the same readings were scored by the panel.
    """
    rule = _rule(train, row)
    score = rule["score"]
    good = rule["verdict"] == "good"

    opening = ("Premium: we expect the panel to score this batch about %.1f, "
               "at or above the 6 we call good."
               if good else
               "Flagged poor: we expect the panel to score this batch about "
               "%.1f, under the 6 we call good.") % score

    conditions = rule["conditions"]
    if not conditions:
        tail = ("No single reading carries that on its own -- the call rests on "
                "the lab sheet taken as a whole.")
        return opening + " " + tail

    clause = _join([_condition_text(condition) for condition in conditions])
    support = rule["support"]
    hits = rule["true_hits"]
    share = (100.0 * hits / support) if support else 0.0
    outcome = "scored 6 or better" if good else "came back under 6"
    tail = ("The reason is simple: %s -- and of our past batches that look like "
            "that, %.0f%% (%d of %d) %s."
            % (clause, share, hits, support, outcome))
    return opening + " " + tail


# ------------------------------------------------------------------ reporting

def why_report(train, row):
    """`why` plus the evidence behind it, for when the reason is challenged.

    A dict with the `verdict`, the predicted `score`, the `conditions` as
    `(name, operator, number)` triples, how many past batches meet them
    (`support`), how many of those the model gives the same verdict (`agree`),
    how many the panel actually scored on that side (`true_hits`), the
    resulting `purity`, and the finished `sentence`.
    """
    rule = _rule(train, row)
    return {
        "verdict": rule["verdict"],
        "score": rule["score"],
        "conditions": [(name, operator, threshold)
                       for _index, name, operator, threshold in rule["conditions"]],
        "support": rule["support"],
        "agree": rule["agree"],
        "true_hits": rule["true_hits"],
        "purity": rule["purity"],
        "sentence": explain(train, row),
    }


def rule_text(train, row):
    """The conditions alone, as one readable clause ('' when there are none)."""
    return _join([_condition_text(condition)
                  for condition in _rule(train, row)["conditions"]])


# ------------------------------------------------------------------ convenience

def load_csv(path):
    """step1's loader, re-exported so a caller needs only this module."""
    return step1.load_csv(path)
