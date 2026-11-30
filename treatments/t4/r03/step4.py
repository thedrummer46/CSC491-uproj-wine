"""
step4.py -- The batch that just came off the line, judged on the spot.

Two last requests from the winemaker, answered on top of step1 (memory and
summaries), step2 (columns, feature handling, the batch forest) and step3
(the "is it real?" machinery):

    "As each new batch comes off the line, tell me right away whether it's
     worth sending to the panel."
        -> worth(model, row) -> bool

    "Keep sharpening your sense of what makes a good batch as this
     season's scores come in, without starting over."
        -> start(names) -> model
           learn(model, row) -> model      (one batch at a time, no refit)
           predict(model, row) -> float

Data convention is step1's: a header of column names, "+" marking a goal
to maximize, "-" one to minimize, everything else a lab reading.  The
score column, the feature list, the "is this a number?" test and the
blank-filling idea are all taken from step1/step2 rather than rewritten;
only the *online* part is new.

Why this model and not step2's forest
-------------------------------------
A random forest cannot be taught one row at a time -- every new score
would mean growing 200 trees again, which is exactly the "starting over"
the winemaker is asking us to avoid.  So the season is tracked by three
things that each update in constant time per batch:

  * `mean`   -- the running typical score.  Dull, but it is never wrong by
                much, and it is the only thing worth saying after one or
                two batches.
  * `linear` -- an SGD regressor fed standardized readings via
                `partial_fit`.  Picks up the broad "more alcohol, more
                sulphates, better score" trend almost immediately.
  * `knn`    -- the season's batches kept in memory (step1's `remember`
                instinct, applied to all of them) and a distance-weighted
                vote among the dozen most similar lab sheets.  Catches the
                curved, local structure a line cannot.

Nothing is ever refitted.  Column means and standard deviations are
maintained by Welford's method, so standardization improves as the season
goes on without any pass back over old data.  The linear model does get a
handful of randomly drawn past batches replayed alongside each new one --
experience replay, a few extra gradient steps, not a refit: it touches
~8 rows per call, never the whole season.

The three opinions are blended by how well each has actually been doing:
before learning from a batch, each component predicts it, and an
exponentially weighted absolute error is kept per component.  Weights are
inverse to that error, so whichever component is earning its keep this
season gets the loudest voice, with no thresholds to tune by hand.

"Worth sending to the panel" is the winemaker's own rule -- a predicted
Quality+ of 6 or more -- read literally off `predict`.

Speed
-----
Per `learn`: one Welford update, one `partial_fit` on ~9 rows, one append.
Per `predict`: one single-row linear prediction and one 1300x11 distance
sweep in numpy.  The standardized batch matrix used by the neighbours is
cached and invalidated only by `learn`, so a burst of 320 predictions
rebuilds it once.  The stated workload -- 1279 learns and ~4,000
predictions -- runs in a couple of seconds, far inside the 90 second
budget.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.linear_model import SGDRegressor

import step1
import step2


# --- the winemaker's rule --------------------------------------------------

WORTH_THRESHOLD = 6.0     # predicted Quality+ at or above this goes to the panel

# --- online learning knobs ------------------------------------------------

WARMUP = 12               # batches before the trend models are trusted at all
KNN_K = 12                # neighbouring lab sheets consulted
REPLAY = 8                # past batches replayed with each new one
ERROR_DECAY = 0.98        # memory of the per-component error tracker
ERROR_FLOOR = 0.05        # keeps a lucky component from taking all the weight
BUFFER_LIMIT = 20000      # cellar memory cap; a season is ~1,300 batches
EPS = 1e-9
RANDOM_STATE = 0


# ---------------------------------------------------------------------------
# start: a model that knows the header and nothing else
# ---------------------------------------------------------------------------

def start(names):
    """An empty model that knows only the column names.

    `names` is the header row: a list of column-name strings carrying
    step1's "+"/"-" suffixes.  The score column is identified here, once,
    and kept out of the feature list for the rest of the season -- so a row
    handed to `predict` or `worth` can never be judged using its own score.
    """
    clean, _goals = step1._split_header(list(names))
    target = step2._target_index(clean)
    features = step2._feature_indices(clean, target)
    width = len(features)

    return {
        "names": clean,
        "target": target,
        "features": features,

        # Welford state for the lab readings (one entry per feature).
        "n": 0,
        "mean": np.zeros(width, dtype=float),
        "m2": np.zeros(width, dtype=float),

        # Running description of the panel's scores seen so far.
        "y_n": 0,
        "y_mean": 0.0,
        "y_min": None,
        "y_max": None,

        # The trend models.
        "sgd": None,
        "buffer_x": [],
        "buffer_y": [],

        # Standardized copy of the buffer, rebuilt lazily after a learn.
        "stamp": 0,
        "scaled_stamp": -1,
        "scaled_x": None,
        "scaled_y": None,

        # Exponentially weighted absolute error per component.
        "error": {},
        "seen": 0,

        "rng": np.random.default_rng(RANDOM_STATE),
    }


# ---------------------------------------------------------------------------
# turning a row into numbers
# ---------------------------------------------------------------------------

def _fill(model, slot):
    """What to use when a reading is blank: the running mean for that column."""
    if model["n"] > 0:
        return float(model["mean"][slot])
    return 0.0


def _vector(model, row):
    """One batch's lab readings, blanks replaced by the running mean.

    Same shape and same column order as step2._vector, but the fills come
    from what has streamed past so far rather than from a fixed training
    table -- there is no training table in an online setting.
    """
    out = np.empty(len(model["features"]), dtype=float)
    for slot, index in enumerate(model["features"]):
        if index < len(row) and step1._is_number(row[index]):
            out[slot] = float(row[index])
        else:
            out[slot] = _fill(model, slot)
    return out


def _std(model):
    """Per-column standard deviation so far, with a safe floor."""
    n = model["n"]
    if n < 2:
        return np.ones(len(model["features"]), dtype=float)
    spread = np.sqrt(np.maximum(model["m2"] / n, 0.0))
    spread[spread < 1e-9] = 1.0
    return spread


def _standardize(model, x):
    """Put one batch on the common scale the trend models were taught on."""
    if model["n"] == 0:
        return np.asarray(x, dtype=float)
    return (np.asarray(x, dtype=float) - model["mean"]) / _std(model)


def _scaled_buffer(model):
    """The season's batches, standardized; cached between learns.

    A burst of predictions between two `learn` calls pays for this once.
    """
    if model["scaled_stamp"] == model["stamp"] and model["scaled_x"] is not None:
        return model["scaled_x"], model["scaled_y"]

    if not model["buffer_x"]:
        return None, None

    raw = np.asarray(model["buffer_x"], dtype=float)
    scaled = (raw - model["mean"]) / _std(model)
    model["scaled_x"] = scaled
    model["scaled_y"] = np.asarray(model["buffer_y"], dtype=float)
    model["scaled_stamp"] = model["stamp"]
    return model["scaled_x"], model["scaled_y"]


# ---------------------------------------------------------------------------
# the three opinions
# ---------------------------------------------------------------------------

def _linear_opinion(model, scaled):
    """The SGD line's score for one batch, or None before it has been taught.

    The line is taught on scores centred on the running mean, which keeps
    its targets near zero and its steps well behaved; the mean is added
    back here.
    """
    sgd = model["sgd"]
    if sgd is None:
        return None
    offset = float(sgd.predict(scaled.reshape(1, -1))[0])
    return model["y_mean"] + offset


def _knn_opinion(model, scaled):
    """Distance-weighted score of the most similar lab sheets seen so far."""
    X, y = _scaled_buffer(model)
    if X is None or len(y) == 0:
        return None

    k = min(KNN_K, len(y))
    gaps = X - scaled
    distance = np.einsum("ij,ij->i", gaps, gaps)      # squared, cheap
    if k < len(y):
        picked = np.argpartition(distance, k - 1)[:k]
    else:
        picked = np.arange(len(y))

    weight = 1.0 / (np.sqrt(distance[picked]) + 1e-3)
    return float(np.dot(weight, y[picked]) / np.sum(weight))


def _opinions(model, row):
    """Every component's score for one batch, keyed by name."""
    out = {}
    if model["y_n"] > 0:
        out["mean"] = float(model["y_mean"])

    if len(model["features"]) == 0:
        return out

    x = _vector(model, row)
    scaled = _standardize(model, x)

    if model["seen"] >= WARMUP:
        linear = _linear_opinion(model, scaled)
        if linear is not None:
            out["linear"] = float(linear)
        neighbours = _knn_opinion(model, scaled)
        if neighbours is not None:
            out["knn"] = float(neighbours)
    return out


def _blend(model, opinions):
    """One number from the three opinions, weighted by recent accuracy."""
    if not opinions:
        return 0.0

    total = 0.0
    weight_sum = 0.0
    for name, value in opinions.items():
        error = model["error"].get(name)
        if error is None:
            # Untested component: give it the benefit of the doubt, no more.
            error = 1.0
        weight = 1.0 / (error + ERROR_FLOOR) ** 2
        total += weight * value
        weight_sum += weight

    if weight_sum <= 0:
        return float(np.mean(list(opinions.values())))
    return total / weight_sum


# ---------------------------------------------------------------------------
# predict / worth
# ---------------------------------------------------------------------------

def predict(model, row):
    """Predicted Quality+ for one batch, from what the model has seen.

    Before any scored batch has arrived there is nothing to say and 0.0 is
    returned.  Afterwards the answer is kept inside the range of scores the
    panel has actually awarded this season -- extrapolating past a 9 or
    below a 3 would be the model talking about arithmetic, not wine.
    """
    guess = _blend(model, _opinions(model, row))

    low, high = model["y_min"], model["y_max"]
    if low is not None and high is not None:
        guess = min(max(guess, low), high)
    return float(guess)


def worth(model, row):
    """True if this batch looks worth putting in front of the panel.

    The winemaker's own rule, read straight off `predict`: a predicted
    Quality+ of 6 or more earns a tasting.
    """
    return bool(predict(model, row) >= WORTH_THRESHOLD)


# ---------------------------------------------------------------------------
# learn: one more scored batch, no refit
# ---------------------------------------------------------------------------

def _new_sgd():
    """A regressor that can be taught one batch at a time.

    Averaged constant-step SGD: no learning-rate schedule to go stale
    mid-season, and the averaged weights stop a single odd batch from
    swinging the line.
    """
    return SGDRegressor(
        loss="squared_error",
        penalty="l2",
        alpha=1e-4,
        learning_rate="constant",
        eta0=0.01,
        average=True,
        shuffle=False,
        max_iter=1,
        tol=None,
        random_state=RANDOM_STATE,
    )


def _update_readings(model, x):
    """Welford: fold one batch's readings into the running mean and spread."""
    model["n"] += 1
    delta = x - model["mean"]
    model["mean"] += delta / model["n"]
    model["m2"] += delta * (x - model["mean"])
    model["stamp"] += 1


def _update_errors(model, opinions, truth):
    """Score each component on the batch it has not yet been taught.

    This is prequential ("test then train") evaluation: the only kind of
    held-out number available when the data arrives one row at a time.
    """
    for name, value in opinions.items():
        error = abs(value - truth)
        previous = model["error"].get(name)
        if previous is None:
            model["error"][name] = error
        else:
            model["error"][name] = (ERROR_DECAY * previous
                                    + (1.0 - ERROR_DECAY) * error)


def _teach_line(model, x, y):
    """One gradient step on the new batch, plus a few replayed from memory.

    Replay is what lets a single pass through the season behave like
    several: it draws at most REPLAY old batches at random.  It is bounded
    work per call -- never a pass over the season -- so this is still
    learning, not refitting.
    """
    rows = [x]
    targets = [y]

    buffer_x = model["buffer_x"]
    if len(buffer_x) > REPLAY:
        picked = model["rng"].integers(0, len(buffer_x), REPLAY)
        for i in picked:
            rows.append(np.asarray(buffer_x[int(i)], dtype=float))
            targets.append(model["buffer_y"][int(i)])

    raw = np.asarray(rows, dtype=float)
    scaled = (raw - model["mean"]) / _std(model)
    # The line predicts the distance from a typical score, not the score.
    offsets = np.asarray(targets, dtype=float) - model["y_mean"]

    if model["sgd"] is None:
        model["sgd"] = _new_sgd()
    model["sgd"].partial_fit(scaled, offsets)


def learn(model, row):
    """Fold one more scored batch into the model and hand it back.

    Nothing is refitted: the column statistics take a Welford update, the
    line takes a bounded number of gradient steps, and the batch joins the
    season's memory.  Cost per call does not grow with the season.

    A row with no panel score still teaches the model what a normal lab
    sheet looks like -- its readings update the standardization -- but it
    cannot teach it about quality, so the trend models are left alone.
    """
    if model is None or not row:
        return model

    target = model["target"]
    x = _vector(model, row) if model["features"] else np.zeros(0, dtype=float)

    scored = (target is not None and target < len(row)
              and step1._is_number(row[target]))

    if not scored:
        if len(x):
            _update_readings(model, x)
        return model

    truth = float(row[target])

    # Test before train: how well did each component do on a batch it has
    # never seen?  This is what sets the blending weights.
    if model["seen"] > 0:
        _update_errors(model, _opinions(model, row), truth)

    # Running description of the panel's scores.
    model["y_n"] += 1
    model["y_mean"] += (truth - model["y_mean"]) / model["y_n"]
    model["y_min"] = truth if model["y_min"] is None else min(model["y_min"], truth)
    model["y_max"] = truth if model["y_max"] is None else max(model["y_max"], truth)

    if len(x):
        _update_readings(model, x)
        _teach_line(model, x, truth)

        model["buffer_x"].append([float(v) for v in x])
        model["buffer_y"].append(truth)
        if len(model["buffer_x"]) > BUFFER_LIMIT:
            # Forget the oldest batches first; a cellar's style drifts.
            drop = len(model["buffer_x"]) - BUFFER_LIMIT
            del model["buffer_x"][:drop]
            del model["buffer_y"][:drop]
        model["scaled_stamp"] = -1

    model["seen"] += 1
    return model


# ---------------------------------------------------------------------------
# convenience: hand it a whole table
# ---------------------------------------------------------------------------

def learn_all(model, rows):
    """Stream a table of scored batches through `learn`, one at a time.

    Pure convenience for callers holding step1-shaped rows; it is exactly
    a loop over `learn`, with no batching shortcut.
    """
    if not rows:
        return model
    for row in rows[1:]:
        model = learn(model, row)
    return model


# ---------------------------------------------------------------------------
# demo / sanity check -- mirrors the stated workload
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import sys
    import time

    import step3

    if len(sys.argv) > 1:
        table = step1.load_csv(sys.argv[1])
        names, _ = step1._split_header(table[0])
        target = step2._target_index(names)

        body = table[1:]
        cut = int(len(body) * 0.8)
        train, test = body[:cut], body[cut:]

        started = time.time()
        model = start(table[0])

        def score_test():
            """Exact-point accuracy and panel-worthiness over the test batches."""
            hits = 0
            counted = 0
            sent = 0
            sent_good = 0
            for row in test:
                if target is None or not step1._is_number(row[target]):
                    continue
                counted += 1
                guess = predict(model, row)
                if step3._round_half_up(guess) == step3._round_half_up(row[target]):
                    hits += 1
                if worth(model, row):
                    sent += 1
                    if float(row[target]) >= WORTH_THRESHOLD:
                        sent_good += 1
            exact = hits / counted if counted else 0.0
            precision = sent_good / sent if sent else float("nan")
            return exact, sent, precision

        print("Learning the season one batch at a time")
        print("  batches to learn from : {}".format(len(train)))
        print("  batches held back     : {}".format(len(test)))
        print()
        print("  seen   exact   sent to panel   of those, really >= 6")
        for n, row in enumerate(train, start=1):
            model = learn(model, row)
            if n % 100 == 0 or n == len(train):
                exact, sent, precision = score_test()
                print("  {:>5}  {:>5.1%}   {:>13}   {:>20}"
                      .format(n, exact, sent,
                              "n/a" if sent == 0 else "{:.1%}".format(precision)))

        print("\n  what each component contributed (lower error = louder voice):")
        for name in ("mean", "linear", "knn"):
            if name in model["error"]:
                print("    {:<8} running error {:.3f} points"
                      .format(name, model["error"][name]))

        print("\nwhole split took {:.1f} seconds".format(time.time() - started))
    else:
        print(__doc__)
