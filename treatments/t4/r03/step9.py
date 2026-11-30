"""
step9.py -- Lab sheets that look wrong, and batches we have never made.

The winemaker's two closing requests, both about *trusting* a number
rather than producing one:

    "Flag any lab sheet that looks wrong: a typo, a broken sensor, a
     reading that doesn't fit."
        -> odd(train, row) -> bool

    "Warn me when a batch is unlike anything we've made before, so I don't
     trust a prediction for it."
        -> novel(train, row) -> bool

Data convention is step1's: rows[0] is the header, rows[1:] are numbers,
"+" marks a goal to maximize, "-" one to minimize, everything else is a
lab reading.  Nothing here is re-derived: header parsing, the "is this a
number?" test and the median come from step1; the score column, the
feature list, the median blank-filling and the row-to-vector step come
from step2; the robust spread of a column (median absolute deviation,
scaled to read like a standard deviation) is step8's.

Two different kinds of distrust
-------------------------------
These two questions sound alike and are not, so this file keeps them
apart on purpose:

  * `odd` is about the *paper*.  A reading that cannot be reconciled with
    the other readings on the same sheet is almost certainly a mistake --
    somebody typed 0.35 where they meant 3.5, or a probe drifted, or the
    SO2 line came back as a flat zero.  The remedy is to re-measure the
    batch.

  * `novel` is about the *wine*.  A sheet can be perfectly consistent with
    itself, every number plausible and every pair of numbers in their
    usual relationship, and still sit somewhere in the cellar's chemistry
    that nothing has ever been made in.  There is nothing to re-measure;
    the remedy is to distrust steps 2-8's prediction for it, because they
    would be extrapolating.

So an internally contradictory sheet is `odd`, an internally consistent
but unprecedented sheet is `novel`, and a reading that is off the end of
every scale the cellar has ever recorded is honestly both: it is the sort
of number a broken sensor produces, and it is also, taken at face value,
unlike anything we have made.  Both answers are returned independently and
a caller may act on either.

What makes a sheet look wrong
-----------------------------
Four checks, any one of which is enough:

1. A lab reading is blank or unreadable.  A column the cellar normally
   measures, with nothing in it, is a failed measurement.  Goal columns
   are exempt: step5's whole premise is that "Quality+" and "Alcohol-"
   legitimately read '?' until a tasting has been paid for, and a sheet
   waiting on the panel is not a wrong sheet.

2. A value that is physically impossible: negative in a column that has
   never once gone negative in the cellar's history.

3. A value off the end of the scale: outside the whole training range by
   more than a robust spread.  This is what a shifted decimal point and a
   railed sensor both look like.

4. A value that does not fit the rest of its own sheet.  Each reading is
   regressed on all the other readings -- one small ridge per reading --
   and the residual is measured in robust spreads of that reading's own
   residuals.  Density out of step with alcohol and sugar is the classic
   case: both numbers are ordinary on their own, and together they are
   impossible.

The cutoffs for 3 and 4 are *calibrated*, not guessed.  The residual
spreads come from out-of-fold predictions -- the training rows are split
five ways and each fifth is reconstructed by ridges that never saw it --
and the cutoffs are then set at a high quantile of the training sheets'
own statistics, with a floor of four spreads underneath.  "Looks wrong"
therefore means "more contradictory than all but the worst ~1% of the
sheets you have shown me", which is a claim about this cellar rather than
a constant someone typed in.

What makes a batch unlike anything we've made
---------------------------------------------
Distance in the cellar's own units.  Every reading is centred on its
median and divided by its robust spread, so no column shouts down the
others, and a batch is described by its mean distance to the ten most
similar training batches.  The same number is computed for every training
batch against its neighbours (itself excluded), and the cutoff is the 99th
percentile of those: a batch is novel when it is further from the cellar
than all but the strangest 1% of the cellar is from itself.  A reading off
the end of its training range also counts, since no amount of averaging
should let an unprecedented number pass as familiar.

With no training batches to compare against, `novel` is True -- there is
nothing a prediction could be based on -- while `odd` is False, because
with no history there is no evidence the sheet is wrong.  Silence and
suspicion are different answers and this file does not confuse them.

Speed
-----
Setup, once per training set and cached: 5 folds x 11 ridges on ~1,000
rows x 10 readings, one more ridge set on the whole lot, and one
NearestNeighbors fit -- a few tens of milliseconds all told.  No forest is
fitted (step2's is never even asked for).  Per call: one 11x11 matrix
product and one 10-neighbour query, i.e. microseconds.  320 `odd` plus 320
`novel` calls finish in well under a second, so the whole split is a
rounding error inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.linear_model import Ridge
from sklearn.model_selection import KFold
from sklearn.neighbors import NearestNeighbors

import step1
import step2
import step5
import step8


# --- how suspicious is suspicious -----------------------------------------

# Share of the cellar's own sheets the calibrated cutoffs are allowed to
# flag.  Set from the quantile side so the thresholds adapt to how noisy
# this particular cellar's measurements are.
ODD_QUANTILE = 0.995      # ~0.5% of clean sheets per check
NOVEL_QUANTILE = 0.99     # ~1% of clean batches called unprecedented

# Floors, in robust spreads, so a freakishly tidy cellar cannot calibrate
# itself into flagging ordinary variation.
Z_FLOOR = 4.0             # univariate: how far from the column's middle
RESID_Z_FLOOR = 4.0       # consistency: how far from what the sheet implies

# A value this far outside the whole observed range is off the scale.
RANGE_MARGIN = 1.0

# --- modelling knobs -------------------------------------------------------

K_NEIGHBOURS = 10         # similar batches consulted for novelty
RIDGE_ALPHA = 1.0         # readings are collinear; a little shrinkage helps
CV_FOLDS = 5              # folds used to get honest residual spreads
MIN_MODEL_ROWS = 20       # fewer sheets than this cannot support a model
RANDOM_STATE = 0
EPS = 1e-9

# One prepared cellar per training set; all 640 calls share it.
_CACHE = {}
_CACHE_LIMIT = 2


# ---------------------------------------------------------------------------
# the cellar, prepared once
# ---------------------------------------------------------------------------

def _column_stats(data, index):
    """Middle, robust spread and observed range of one column.

    None when the column holds no numbers at all in the training sheets:
    a column the cellar does not actually measure cannot be used to call
    anything wrong.
    """
    values = step1._column(data, index)
    if not values:
        return None
    column = np.asarray(values, dtype=float)
    return {
        "median": float(step1._median(values)),
        "spread": float(step8._spread(column)),
        "min": float(column.min()),
        "max": float(column.max()),
        "never_negative": bool(column.min() >= 0.0),
        "n": int(len(column)),
    }


def _fit_consistency(scaled):
    """Reconstruct each reading from all the others.

    Returns (W, b): reading j is predicted as b[j] + W[j] . x, with W[j, j]
    left at zero so a reading never explains itself.  One matrix product
    then reconstructs a whole sheet at once.
    """
    width = scaled.shape[1]
    W = np.zeros((width, width), dtype=float)
    b = np.zeros(width, dtype=float)
    for j in range(width):
        others = [c for c in range(width) if c != j]
        if not others:
            continue
        model = Ridge(alpha=RIDGE_ALPHA)
        model.fit(scaled[:, others], scaled[:, j])
        W[j, others] = np.asarray(model.coef_, dtype=float)
        b[j] = float(model.intercept_)
    return W, b


def _out_of_fold_residuals(scaled):
    """Reconstruction residuals from ridges that never saw the sheet.

    Fitting and scoring the same rows would make the residuals look
    smaller than they are, and every cutoff read off them would be too
    tight.  Five folds is enough to fix that and cheap enough to ignore.
    """
    n = len(scaled)
    residuals = np.zeros_like(scaled)
    folds = max(2, min(CV_FOLDS, n // 2))
    splitter = KFold(n_splits=folds, shuffle=True, random_state=RANDOM_STATE)
    for train_idx, test_idx in splitter.split(scaled):
        if len(train_idx) < 2:
            continue
        W, b = _fit_consistency(scaled[train_idx])
        predicted = b + scaled[test_idx] @ W.T
        residuals[test_idx] = scaled[test_idx] - predicted
    return residuals


def _knowledge(train):
    """Everything both answers are read off, computed once and cached.

    None when there is no cellar to compare against -- no header, or no
    data rows at all.
    """
    if not train or len(train) < 2:
        return None

    signature = step2._signature(train)
    cached = _CACHE.get(signature)
    if cached is not None:
        return cached

    names, goals = step1._split_header(train[0])
    target = step2._target_index(names)
    data = [row for row in train[1:]]

    # The readings a sheet can be judged by: the whole sheet except the
    # panel's own score.  Alcohol- stays in -- it is a cellar measurement
    # taken long before the panel sits, and the single most useful partner
    # for checking density and sugar (step2 makes the same call for the
    # same reason).  Quality+ is a human judgement, not chemistry, so it
    # is never reconstructed from the readings; it still gets the
    # univariate checks below, because a score can be mistyped too.
    readings = step2._feature_indices(names, target)
    goal_columns = set(index for index, _weight in goals)

    stats = {}
    for i in range(len(names)):
        detail = _column_stats(data, i)
        if detail is not None:
            stats[i] = detail
    measured = sorted(stats)

    know = {
        "signature": signature,
        "names": names,
        "target": target,
        "goal_columns": goal_columns,
        "readings": readings,
        "measured": measured,
        "stats": stats,
        # univariate
        "z_cut": Z_FLOOR,
        # consistency
        "W": None,
        "b": None,
        "resid_spread": None,
        "resid_cut": RESID_Z_FLOOR,
        # novelty
        "neighbours": None,
        "novel_cut": float("inf"),
        "centres": None,
        "spreads": None,
    }

    if not readings:
        return _remember(signature, know)

    fills = step2._fill_values(train, names, readings)
    know["fills"] = fills

    # Calibrate on complete sheets only: a median-filled blank is not
    # evidence about how much readings normally disagree.
    complete = [row for row in data
                if all(i < len(row) and step1._is_number(row[i])
                       for i in readings)]
    if len(complete) < MIN_MODEL_ROWS:
        complete = data

    X = np.asarray([step2._vector(row, readings, fills) for row in complete],
                   dtype=float)
    if len(X) == 0:
        return _remember(signature, know)

    centres = np.asarray([stats[i]["median"] if i in stats else 0.0
                          for i in readings], dtype=float)
    spreads = np.asarray([stats[i]["spread"] if i in stats else 1.0
                          for i in readings], dtype=float)
    spreads[spreads < EPS] = 1.0
    know["centres"] = centres
    know["spreads"] = spreads

    scaled = (X - centres) / spreads

    # --- how far from its own column a reading usually sits
    univariate = np.abs(scaled)
    if len(univariate):
        worst = univariate.max(axis=1)
        know["z_cut"] = max(Z_FLOOR,
                            float(np.quantile(worst, ODD_QUANTILE)))

    # --- how well a sheet usually reconstructs itself
    if len(scaled) >= MIN_MODEL_ROWS and scaled.shape[1] >= 2:
        residuals = _out_of_fold_residuals(scaled)
        spread = np.asarray([step8._spread(residuals[:, j])
                             for j in range(residuals.shape[1])], dtype=float)
        spread[spread < EPS] = 1.0
        W, b = _fit_consistency(scaled)
        know["W"], know["b"] = W, b
        know["resid_spread"] = spread
        worst = np.abs(residuals / spread).max(axis=1)
        know["resid_cut"] = max(RESID_Z_FLOOR,
                                float(np.quantile(worst, ODD_QUANTILE)))

    # --- how far from the cellar the cellar itself sits
    if len(scaled) >= 2:
        k = min(K_NEIGHBOURS, len(scaled) - 1)
        finder = NearestNeighbors(n_neighbors=k + 1).fit(scaled)
        distances, _indices = finder.kneighbors(scaled)
        # column 0 is the batch itself
        own = distances[:, 1:].mean(axis=1)
        know["neighbours"] = finder
        know["k"] = k
        know["novel_cut"] = float(np.quantile(own, NOVEL_QUANTILE))

    return _remember(signature, know)


def _remember(signature, know):
    """Keep one prepared cellar per training set, forgetting the old ones."""
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[signature] = know
    return know


# ---------------------------------------------------------------------------
# one sheet, read closely
# ---------------------------------------------------------------------------

def _scaled_row(know, row):
    """The sheet's readings on the cellar's common scale, blanks filled."""
    vector = np.asarray(step2._vector(row, know["readings"], know["fills"]),
                        dtype=float)
    return vector, (vector - know["centres"]) / know["spreads"]


def _inspect(know, row):
    """Every complaint this sheet attracts, worst first.

    Each note is a dict: the column, what is wrong with it, the value, and
    how far out it is in robust spreads.  `odd` is simply "is this list
    non-empty"; `report` reads the list out loud.
    """
    names = know["names"]
    stats = know["stats"]
    notes = []

    # 1. a reading the cellar measures, left blank on this sheet.
    for i in know["measured"]:
        if i in know["goal_columns"]:
            continue                        # '?' until a tasting is paid for
        if i >= len(row) or not step1._is_number(row[i]):
            notes.append({"column": names[i], "problem": "missing",
                          "value": None, "z": float("inf")})

    # 2 & 3. impossible, or off the end of every scale we have recorded.
    for i in know["measured"]:
        if i >= len(row) or not step1._is_number(row[i]):
            continue
        value = float(row[i])
        detail = stats[i]
        spread = detail["spread"] if detail["spread"] > EPS else 1.0
        z = abs(value - detail["median"]) / spread

        if detail["never_negative"] and value < 0.0:
            notes.append({"column": names[i], "problem": "impossible",
                          "value": value, "z": z})
            continue

        high = detail["max"] + RANGE_MARGIN * spread
        low = detail["min"] - RANGE_MARGIN * spread
        if value > high or value < low:
            notes.append({"column": names[i], "problem": "off scale",
                          "value": value, "z": z})
            continue

        if z > know["z_cut"]:
            notes.append({"column": names[i], "problem": "extreme",
                          "value": value, "z": z})

    # 4. a reading that contradicts the rest of its own sheet.
    if know["W"] is not None and know["readings"]:
        raw, scaled = _scaled_row(know, row)
        predicted = know["b"] + know["W"] @ scaled
        residual = np.abs(scaled - predicted) / know["resid_spread"]
        for slot, index in enumerate(know["readings"]):
            if index >= len(row) or not step1._is_number(row[index]):
                continue                    # already flagged as missing
            z = float(residual[slot])
            if z > know["resid_cut"]:
                notes.append({"column": names[index],
                              "problem": "does not fit the sheet",
                              "value": float(row[index]), "z": z})

    notes.sort(key=lambda note: (-note["z"], note["column"]))
    return notes


# ---------------------------------------------------------------------------
# odd: does this lab sheet look wrong?
# ---------------------------------------------------------------------------

def odd(train, row):
    """True if this lab sheet looks like a mistake rather than a wine.

    A sheet is flagged when a measured reading is blank, when a value is
    physically impossible, when it sits off the end of every scale the
    cellar has recorded, or when it cannot be reconciled with the other
    readings on the same sheet.  The cutoffs are calibrated on the
    training sheets themselves, so "wrong" means "more contradictory than
    all but the worst fraction of a percent of your own history".

    False when there is no training data: with no history, there is no
    evidence against the sheet, and inventing suspicion would be worse
    than admitting ignorance.  A goal column reading '?' is not a fault --
    step5's untasted batches are waiting on the panel, not broken.
    """
    know = _knowledge(train)
    if know is None or not row:
        return False
    return bool(_inspect(know, row))


# ---------------------------------------------------------------------------
# novel: have we ever made anything like this?
# ---------------------------------------------------------------------------

def _novelty(know, row):
    """(distance, cutoff, unprecedented reading) for one batch.

    `distance` is the mean distance, in robust spreads, to the ten most
    similar training batches.  The third item names a reading that lies
    outside the whole training range, or None.
    """
    outside = None
    for index in know["readings"]:
        if index >= len(row) or not step1._is_number(row[index]):
            continue
        detail = know["stats"].get(index)
        if detail is None:
            continue
        value = float(row[index])
        if value > detail["max"] + EPS or value < detail["min"] - EPS:
            outside = know["names"][index]
            break

    finder = know["neighbours"]
    if finder is None or know["centres"] is None:
        return float("inf"), know["novel_cut"], outside

    _raw, scaled = _scaled_row(know, row)
    distances, _indices = finder.kneighbors(scaled.reshape(1, -1),
                                            n_neighbors=know["k"])
    return float(np.mean(distances[0])), know["novel_cut"], outside


def novel(train, row):
    """True if this batch is unlike any batch in `train`.

    Unlike means one of two things.  Either the batch's ten nearest
    training neighbours are further away, in the cellar's own robust
    units, than the 99th percentile of what training batches are from each
    other -- so it sits in a corner of the chemistry nothing has been made
    in -- or one of its readings lies outside the whole range the cellar
    has ever recorded, which no amount of averaging should let pass as
    familiar.

    True when there is nothing to compare against: with no history every
    batch is unprecedented, and that is exactly when a prediction from
    steps 2-8 should not be trusted.
    """
    know = _knowledge(train)
    if know is None or not row:
        return True
    if know["neighbours"] is None and not know["readings"]:
        return True

    distance, cutoff, outside = _novelty(know, row)
    if outside is not None:
        return True
    return bool(distance > cutoff)


# ---------------------------------------------------------------------------
# convenience: the evidence behind the two answers
# ---------------------------------------------------------------------------

def diagnose(train, row):
    """Everything `odd` and `novel` were read off, for a winemaker who asks.

    A dict: both verdicts, the individual complaints about the sheet, the
    batch's distance from its nearest neighbours and the distance at which
    a batch stops being familiar.  Purely descriptive; neither answer
    depends on it.
    """
    know = _knowledge(train)
    if know is None:
        return {"odd": False, "novel": True, "notes": [],
                "reason": "no cellar to compare against"}

    notes = _inspect(know, row)
    distance, cutoff, outside = _novelty(know, row)
    return {
        "odd": bool(notes),
        "novel": bool(outside is not None or distance > cutoff),
        "notes": notes,
        "distance": distance,
        "familiar_within": cutoff,
        "unprecedented_reading": outside,
        "sheet_cutoffs": {"extreme": know["z_cut"],
                          "does not fit": know["resid_cut"]},
    }


def trust(train, row):
    """Whether a prediction for this batch is worth believing, and why.

    Returns (bool, sentence).  False when the sheet looks wrong -- fix the
    measurement first -- or when the batch is unprecedented, in which case
    the sheet may be perfect and the model is still guessing.
    """
    answer = diagnose(train, row)
    if answer["odd"]:
        note = answer["notes"][0]
        return False, ("Check the sheet before trusting any prediction: {} "
                       "{}.".format(note["column"], note["problem"]))
    if answer["novel"]:
        if answer.get("unprecedented_reading"):
            return False, ("We have never made a batch with a {} like this, "
                           "so treat any prediction as a guess."
                           .format(answer["unprecedented_reading"]))
        return False, ("This batch is unlike anything in the cellar "
                       "({:.1f} away, familiar is within {:.1f}), so treat "
                       "any prediction as a guess."
                       .format(answer["distance"], answer["familiar_within"]))
    return True, "The sheet is consistent and the batch is familiar."


def report(train, row):
    """A sentence or two the cellar can act on."""
    answer = diagnose(train, row)
    lines = []

    if answer["notes"]:
        parts = []
        for note in answer["notes"][:3]:
            if note["value"] is None:
                parts.append("{} is missing".format(note["column"]))
            else:
                parts.append("{} reads {:g} and {}".format(
                    note["column"], note["value"], note["problem"]))
        lines.append("This sheet looks wrong: " + "; ".join(parts) + ".")
    else:
        lines.append("The sheet reads cleanly -- every number fits the others.")

    ok, sentence = trust(train, row)
    if not ok and not answer["notes"]:
        lines.append(sentence)
    elif ok:
        lines.append("It is also a familiar sort of batch, so a predicted "
                     "score is worth having.")
    return " ".join(lines)


# ---------------------------------------------------------------------------
# demo / sanity check -- mirrors the stated workload
# ---------------------------------------------------------------------------

def _corrupt(row, readings, rng):
    """One sheet with one deliberate mistake, and a note of what it was.

    Three mistakes the cellar actually makes: a shifted decimal point, a
    sensor stuck at zero, and a cell nobody filled in.
    """
    spoiled = list(row)
    index = int(readings[rng.integers(0, len(readings))])
    kind = int(rng.integers(0, 3))
    if kind == 0:
        spoiled[index] = float(row[index]) * 10.0      # typo: lost a point
    elif kind == 1:
        spoiled[index] = 0.0                           # dead sensor
    else:
        spoiled[index] = ""                            # never recorded
    return spoiled, index, ("decimal point", "dead sensor", "blank")[kind]


if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.load_csv(sys.argv[1])
        names, goals = step1._split_header(table[0])
        target = step2._target_index(names)
        readings = step5._feature_indices(names, goals)

        body = table[1:]
        cut = int(len(body) * 0.8)
        train = [table[0]] + body[:cut]
        test = [table[0]] + body[cut:]

        started = time.time()
        rng = np.random.default_rng(RANDOM_STATE)

        print("Trained on {} sheets, checking {}.\n"
              .format(len(train) - 1, len(test) - 1))

        # --- odd: false alarms on clean sheets, catches on spoiled ones
        clean_flags = sum(1 for row in test[1:] if odd(train, row))
        caught = 0
        spoiled_rows = []
        for row in test[1:]:
            spoiled, _index, _kind = _corrupt(row, readings, rng)
            spoiled_rows.append(spoiled)
            if odd(train, spoiled):
                caught += 1

        print("odd:")
        print("  clean sheets flagged      : {} of {} ({:.1%})".format(
            clean_flags, len(test) - 1, clean_flags / max(1, len(test) - 1)))
        print("  spoiled sheets caught     : {} of {} ({:.1%})".format(
            caught, len(spoiled_rows), caught / max(1, len(spoiled_rows))))

        # --- novel: familiar test batches, and a batch from nowhere
        novel_flags = sum(1 for row in test[1:] if novel(train, row))

        know = _knowledge(train)
        strange = list(test[1])
        for index in readings:
            detail = know["stats"].get(index)
            if detail is not None:
                strange[index] = detail["max"] + 5.0 * detail["spread"]

        print("\nnovel:")
        print("  familiar test batches     : {} of {} flagged ({:.1%})".format(
            novel_flags, len(test) - 1, novel_flags / max(1, len(test) - 1)))
        print("  a batch from nowhere      : {}".format(
            "flagged" if novel(train, strange) else "MISSED"))
        print("  familiar means within     : {:.2f} spreads"
              .format(know["novel_cut"]))
        print("  sheet cutoffs             : extreme {:.2f}, "
              "does-not-fit {:.2f}".format(know["z_cut"], know["resid_cut"]))

        print("\nWhat the cellar would be told:")
        print("  " + report(train, test[1]))
        print("  " + report(train, spoiled_rows[0]))
        print("  " + report(train, strange))

        print("\n{} checks took {:.1f} seconds"
              .format(3 * (len(test) - 1), time.time() - started))
    else:
        print(__doc__)
