"""Step 6: diagnosis for the winemaker's assistant.

The cellar's last two questions, and the first ones where the answer is a
sentence rather than a number:

* "Which two or three readings matter most for whether a batch scores well?"
  -> ``blame(train, k=3)``
* "Our low-scoring batches: which lab readings are dragging them down?"
  -> ``dragging(train)``

Both answers name columns, so both have to be honest about *which* columns are
allowed to be named: only lab readings, never a goal column.  Naming
``Alcohol-`` as the reason ``Quality+`` is low would be reading one answer off
another, the same rule step 2 follows for its inputs.

How "matters most" is decided
-----------------------------
Not by a single model's say-so.  A forest's built-in importances are known to
favour readings with many distinct values, and a linear model's coefficients
go haywire when two readings move together (as density, alcohol and residual
sugar do in wine).  So ``blame`` asks three readers that fail in different
ways and takes the consensus:

* **permutation importance** on a held-out slice -- shuffle one reading's
  column and see how much worse the predictions get.  This is the closest
  thing to the winemaker's actual question, and it is measured on batches the
  model did not train on, so a reading cannot score well by being memorised.
* **drop-column-ish importance via the forest's own impurity gains**, which is
  cheap and stable, kept as a second opinion rather than the verdict.
* **rank correlation with Quality+** (Spearman), which needs no model at all
  and so cannot be fooled by one, and which catches a plainly monotone reading
  even when the model happens to lean on something else.

Each reader's scores are turned into ranks and averaged, so no reader's scale
can dominate; ties break on permutation importance, the reader that answers
the question most directly.

How "dragging them down" is decided
-----------------------------------
A reading is dragging the poor batches down when, in those batches, it sits
away from where the good batches keep it -- and in the direction that the
cellar's own data says costs quality.  For every lab reading we measure:

* the **gap**, as a standardised effect size (Cliff's delta, which counts how
  often a poor batch out-reads a good one, so one freak barrel cannot create
  a finding), between poor batches and good ones;
* the **direction** that hurts, from the gap's sign: a reading that runs
  higher in poor batches is reported ``'high'``, one that runs lower is
  reported ``'low'``;
* the reading's **weight**, from ``blame``'s consensus importance, so a
  reading that shifts a lot but has no bearing on the score is not reported
  ahead of one that matters.

Only readings whose gap clears a real-effect floor are reported at all; the
winemaker asked which readings are dragging the batches down, not for a ranked
list of all eleven.  Worst first means largest weighted gap first.

Cost: one forest fit on a train/test slice of 1279 rows, one permutation pass
of a few repeats, and some column arithmetic.  Each entry point is called once
per split and the shared work is cached on the train object, so the pair costs
a couple of seconds -- far inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

import step1
import step2

# "a batch scores well" as the winemaker defined it in step 4.
GOOD_SCORE = 6.0

# Default size of the shortlist: "two or three readings".
DEFAULT_K = 3

# The held-out slice permutation importance is measured on.
HOLDOUT_SHARE = 0.25
MIN_HOLDOUT_ROWS = 20

# Shuffles per reading.  A handful is enough to rank readings; more would only
# sharpen figures we do not report.
PERMUTATION_REPEATS = 5

# Forest for the diagnosis: a touch smaller than step 2's, since we need
# stable importances rather than a sharp prediction.
DIAGNOSIS_TREES = 200

# Cliff's delta below this is not a difference the winemaker could act on --
# the conventional "small effect" line.  A reading has to clear it to be
# called out as dragging anything down.
MIN_EFFECT = 0.147

# A reading whose consensus importance is this far below the best reading's is
# noise as far as the drag report is concerned.
MIN_IMPORTANCE_SHARE = 0.05

EPS = 1e-12
RANDOM_STATE = step2.RANDOM_STATE


def _header(rows):
    return step1._header(rows)


def _data_rows(rows):
    return step1._data_rows(rows)


def _as_float(value):
    return step1._as_float(value)


def _ranks(values):
    """Average ranks, 1 = smallest, ties sharing their mean rank."""
    values = np.asarray(values, dtype=float)
    if values.size == 0:
        return values
    order = np.argsort(values, kind="stable")
    ranks = np.empty(values.size, dtype=float)
    position = 0
    while position < values.size:
        stop = position
        while (
            stop + 1 < values.size
            and values[order[stop + 1]] == values[order[position]]
        ):
            stop += 1
        shared = (position + stop) / 2.0 + 1.0
        for slot in range(position, stop + 1):
            ranks[order[slot]] = shared
        position = stop + 1
    return ranks


def _spearman(x, y):
    """Rank correlation of two columns, 0.0 where it is undefined."""
    known = np.isfinite(x) & np.isfinite(y)
    if known.sum() < 3:
        return 0.0
    rx = _ranks(x[known])
    ry = _ranks(y[known])
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denominator = math.sqrt(float(rx @ rx) * float(ry @ ry))
    if denominator <= EPS:
        return 0.0
    value = float(rx @ ry) / denominator
    return value if math.isfinite(value) else 0.0


def _cliffs_delta(poor, good):
    """How often a poor batch out-reads a good one, on a -1..1 scale.

    ``+1`` means every poor batch reads higher than every good one, ``-1`` the
    reverse, ``0`` no tendency either way.  Computed by sorting rather than by
    comparing all pairs, so it stays cheap on a full cellar.
    """
    poor = poor[np.isfinite(poor)]
    good = good[np.isfinite(good)]
    if poor.size == 0 or good.size == 0:
        return 0.0
    ordered = np.sort(good)
    below = np.searchsorted(ordered, poor, side="left")
    at_or_below = np.searchsorted(ordered, poor, side="right")
    greater = below.sum()
    less = (good.size * poor.size) - at_or_below.sum()
    total = float(poor.size) * float(good.size)
    if total <= 0.0:
        return 0.0
    return (float(greater) - float(less)) / total


class _Diagnosis:
    """Everything both answers are read off, computed once per train object."""

    def __init__(self, names, importance, deltas, poor_count, good_count):
        self.names = names                # lab reading column names
        self.importance = importance      # consensus, 0..1, same order
        self.deltas = deltas              # Cliff's delta, poor vs good
        self.poor_count = poor_count
        self.good_count = good_count

    def ordered_names(self):
        """Lab readings, most important for Quality+ first."""
        order = sorted(
            range(len(self.names)),
            key=lambda i: (-self.importance[i], i),
        )
        return [self.names[i] for i in order]


def _permutation_scores(X, y, names):
    """(permutation importance, forest impurity importance) per reading.

    The permutation pass is measured on a held-out slice; when there are too
    few rows to hold any back, the forest's out-of-bag-free impurity gains
    stand in for both so the consensus still has something to average.
    """
    zeros = np.zeros(len(names), dtype=float)
    if X.shape[0] < 5 or X.shape[1] == 0:
        return zeros, zeros

    forest = RandomForestRegressor(
        n_estimators=DIAGNOSIS_TREES,
        min_samples_leaf=1,
        max_features=0.5,
        n_jobs=-1,
        random_state=RANDOM_STATE,
    )

    holdout = int(round(X.shape[0] * HOLDOUT_SHARE))
    if holdout < MIN_HOLDOUT_ROWS or X.shape[0] - holdout < MIN_HOLDOUT_ROWS:
        try:
            forest.fit(X, y)
            impurity = np.asarray(forest.feature_importances_, dtype=float)
        except Exception:
            return zeros, zeros
        return np.array(impurity, copy=True), impurity

    try:
        X_fit, X_check, y_fit, y_check = train_test_split(
            X, y, test_size=HOLDOUT_SHARE, random_state=RANDOM_STATE
        )
        forest.fit(X_fit, y_fit)
        impurity = np.asarray(forest.feature_importances_, dtype=float)
        result = permutation_importance(
            forest,
            X_check,
            y_check,
            n_repeats=PERMUTATION_REPEATS,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        shuffled = np.asarray(result.importances_mean, dtype=float)
    except Exception:
        try:
            forest.fit(X, y)
            impurity = np.asarray(forest.feature_importances_, dtype=float)
        except Exception:
            return zeros, zeros
        return np.array(impurity, copy=True), impurity

    shuffled = np.nan_to_num(shuffled, nan=0.0, posinf=0.0, neginf=0.0)
    impurity = np.nan_to_num(impurity, nan=0.0, posinf=0.0, neginf=0.0)
    # A reading whose shuffling *helped* was not carrying information.
    shuffled = np.maximum(shuffled, 0.0)
    return shuffled, impurity


def _consensus(shuffled, impurity, monotone):
    """Average of the three readers' ranks, rescaled to 0..1.

    Ranks rather than raw scores, because the three are measured in different
    units (loss increase, impurity share, correlation) and whichever happened
    to have the widest spread would otherwise decide the answer alone.
    """
    width = shuffled.size
    if width == 0:
        return shuffled
    average = (_ranks(shuffled) + _ranks(impurity) + _ranks(monotone)) / 3.0
    # Keep the direct reader as the tie-break, scaled small enough that it
    # only ever separates readings the ranks agree on.
    highest = float(np.max(shuffled)) if shuffled.size else 0.0
    if highest > EPS:
        average = average + 0.01 * (shuffled / highest)
    lowest = float(np.min(average))
    span = float(np.max(average)) - lowest
    if span <= EPS:
        return np.ones(width, dtype=float)
    return (average - lowest) / span


def _build_diagnosis(train):
    header = _header(train)
    data = _data_rows(train)

    target_index = step2._target_index(header)
    # Step 2's rule, and the rule this step has to keep: the goal columns are
    # never candidates, so neither answer can name one.
    feature_indices = [
        index
        for index in step2._feature_indices(header, target_index)
        if not step2._is_goal(header[index]) and index != target_index
    ]
    names = [str(header[index]) for index in feature_indices]

    y = step2._targets(data, target_index)
    X = step2._design_matrix(data, feature_indices)

    scored = np.isfinite(y)
    if not scored.any() or not names:
        zeros = np.zeros(len(names), dtype=float)
        return _Diagnosis(names, zeros, zeros, 0, 0)

    X, y = X[scored], y[scored]
    filled = step2._fill(X, step2._column_medians(X)) if X.size else X

    shuffled, impurity = _permutation_scores(filled, y, names)
    monotone = np.array(
        [abs(_spearman(filled[:, c], y)) for c in range(filled.shape[1])],
        dtype=float,
    )
    importance = _consensus(shuffled, impurity, monotone)

    poor = y < GOOD_SCORE
    good = ~poor
    if poor.any() and good.any():
        deltas = np.array(
            [
                _cliffs_delta(filled[poor, c], filled[good, c])
                for c in range(filled.shape[1])
            ],
            dtype=float,
        )
    else:
        deltas = np.zeros(len(names), dtype=float)

    return _Diagnosis(
        names, importance, deltas, int(poor.sum()), int(good.sum())
    )


_CACHE = {}


def _diagnosis_for(train):
    key = step2._train_key(train)
    diagnosis = _CACHE.get(key)
    if diagnosis is None:
        diagnosis = _build_diagnosis(train)
        _CACHE.clear()  # only ever one split in flight; keep memory flat
        _CACHE[key] = diagnosis
    return diagnosis


def blame(train, k=DEFAULT_K):
    """The ``k`` lab readings that matter most for Quality+, strongest first.

    Three readers that fail in different ways -- permutation importance on
    held-out batches, the forest's impurity gains, and plain rank correlation
    -- are averaged by rank, so a reading has to convince more than one of
    them to reach the top (see the module docstring).  Only lab readings are
    ever named: a goal column is never an answer to "which reading".
    """
    diagnosis = _diagnosis_for(train)
    try:
        count = int(k)
    except (TypeError, ValueError):
        count = DEFAULT_K
    if count <= 0:
        return []
    return diagnosis.ordered_names()[:count]


def dragging(train):
    """Readings that are off in the poor batches, worst first.

    A batch is poor when the panel put it below 6.  For each lab reading we
    ask how far the poor batches' readings sit from the good batches' -- as
    Cliff's delta, so a handful of odd barrels cannot manufacture a finding --
    and in which direction: ``'high'`` when poor batches run above the good
    ones on that reading, ``'low'`` when they run below.  Readings whose shift
    is too small to act on, or that carry too little weight for the score, are
    left out rather than padding the list.  Worst first is largest shift
    weighted by the reading's importance first.
    """
    diagnosis = _diagnosis_for(train)
    if not diagnosis.names or diagnosis.poor_count == 0:
        return []
    if diagnosis.good_count == 0:
        # Nothing scored well, so there is no healthy cellar to compare the
        # poor batches against; naming readings would be inventing a contrast.
        return []

    highest = (
        float(np.max(diagnosis.importance)) if diagnosis.importance.size else 0.0
    )
    floor = highest * MIN_IMPORTANCE_SHARE

    findings = []
    for position, name in enumerate(diagnosis.names):
        delta = float(diagnosis.deltas[position])
        weight = float(diagnosis.importance[position])
        if not math.isfinite(delta) or abs(delta) < MIN_EFFECT:
            continue
        if highest > EPS and weight < floor:
            continue
        severity = abs(delta) * max(weight, MIN_IMPORTANCE_SHARE)
        findings.append((severity, position, name, "high" if delta > 0.0 else "low"))

    findings.sort(key=lambda item: (-item[0], item[1]))
    return [(name, direction) for _, _, name, direction in findings]


def report(train, k=DEFAULT_K):
    """Plain-language note behind both answers.

    Not required by the cellar, but it is what the winemaker will ask next:
    the shortlist, the drag findings, and how many batches each side of the
    6-point line the comparison rests on.
    """
    diagnosis = _diagnosis_for(train)
    weights = {
        name: round(float(diagnosis.importance[i]), 3)
        for i, name in enumerate(diagnosis.names)
    }
    shifts = {
        name: round(float(diagnosis.deltas[i]), 3)
        for i, name in enumerate(diagnosis.names)
    }
    return {
        "matters_most": blame(train, k),
        "dragging_down": dragging(train),
        "importance": weights,
        "poor_vs_good_shift": shifts,
        "poor_batches": diagnosis.poor_count,
        "good_batches": diagnosis.good_count,
        "good_score_line": GOOD_SCORE,
    }
