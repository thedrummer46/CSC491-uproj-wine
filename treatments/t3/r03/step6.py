"""step6.py -- explanation and diagnosis for the winemaker's assistant.

The last two questions from the winemaker are answered here:

  * "Which two or three readings matter most for whether a batch scores
    well?"                                   ->  blame(train, k=3)
  * "Our low-scoring batches: which lab readings are dragging them down?"
                                             ->  dragging(train)

Column naming convention is the same as in the earlier steps:

    "Name+"   goal, higher is better   (e.g. Quality+)
    "Name-"   goal, lower is better    (e.g. Alcohol-)
    "Name"    ordinary lab reading

Both answers are about *lab readings*: the knobs the cellar can actually
turn.  A goal column is never named, so neither ``Quality+`` (the thing
being explained) nor ``Alcohol-`` (a goal in its own right, which the
winemaker is already trying to push down) can appear in the output --
``step1.reading_columns`` decides which columns are fair game.

How "matters most" is decided
-----------------------------
No single importance measure is trusted on its own: a correlation misses a
reading that only matters in combination, a tree's own feature importance
flatters readings with many distinct values, and mutual information is
blind to nothing but noisy.  So three signals are computed and their
*rankings* averaged (permutation importance counting double, since it is
the one that asks the question the winemaker actually asked -- how much
worse do the score estimates get if this reading is scrambled?):

  1. permutation importance of a random forest, measured on a held-out
     quarter of the cellar so a reading cannot score by being memorised;
  2. mutual information with the panel score (catches curved, non-monotone
     relationships);
  3. absolute Spearman correlation (catches the plain "more of this, better
     wine" trend).

How "dragging them down" is decided
-----------------------------------
Poor batches (``Quality+`` below 6) are compared against the rest, one
reading at a time, with the rank-biserial correlation -- the chance that a
poor batch reads higher than a good one, stretched onto -1..+1.  It is
scale-free and rank-based, so a handful of mis-keyed cells cannot invent a
problem.  Positive means the reading sits too *high* in the poor batches,
negative too *low*.  The shift is then weighted by how much the reading
matters at all (the ranking above), because a big swing in a reading that
does not move the score is not what is dragging anything down.

Cost
----
``blame`` and ``dragging`` are each called once and share one cached
analysis per training table: one random-forest fit on ~960 rows with ~10
readings, one round of permutation importance, one mutual-information pass
and a few rank sorts.  A second or two on an ordinary laptop, far inside
the 90 second budget.
"""

from __future__ import annotations

import numpy as np

import step1
import step2

from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.inspection import permutation_importance
from sklearn.model_selection import train_test_split

RANDOM_STATE = step2.RANDOM_STATE

# "Poor batches" in the winemaker's words: a panel score below 6.
POOR_THRESHOLD = 6.0

# Fewer batches than this on either side of the line and the comparison is
# anecdote rather than evidence; a tertile split is used instead.
MIN_GROUP = 8

# How the three importance signals are weighted when their ranks are averaged.
PERMUTATION_WEIGHT = 2.0
MUTUAL_INFO_WEIGHT = 1.0
SPEARMAN_WEIGHT = 1.0

# Permutation importance settings: a held-out quarter, a few scrambles each.
HOLDOUT_FRACTION = 0.25
N_REPEATS = 5
N_TREES = 300

# A rank-biserial shift smaller than this is not worth bothering the cellar
# with -- it is the sort of gap that comes and goes between vintages.
MIN_EFFECT = 0.10

# Importance never fully silences a reading in ``dragging``: a real shift in
# a middling reading still gets a quarter of its severity through.
IMPORTANCE_FLOOR = 0.25


# --------------------------------------------------------------------------
# reading the table
# --------------------------------------------------------------------------

def _prepare(train):
    """(header, reading indices, X of readings, y of panel scores).

    Rows with no recorded panel score teach us nothing about what drives the
    score, so they are dropped.  Blank or garbage cells in the readings are
    filled with that reading's median, exactly as in :mod:`step2`.
    """
    header, data = step1._split_table(train)
    if not data:
        return header, [], np.zeros((0, 0)), np.zeros(0)

    target = step2._target_index(header)
    indices = [j for j in step1.reading_columns(header) if j != target]

    fallbacks = {
        j: step1._median(step1._column_values(data, j)) for j in range(len(header))
    }

    labelled, y = [], []
    for row in data:
        value = step2._value(row, target, None)
        if value is None or not np.isfinite(value):
            continue
        labelled.append(row)
        y.append(float(value))

    if not labelled or not indices:
        return header, indices, np.zeros((0, len(indices))), np.zeros(0)

    X = step2._matrix(labelled, indices, fallbacks)
    X = np.where(np.isfinite(X), X, 0.0)
    return header, indices, X, np.asarray(y, dtype=float)


# --------------------------------------------------------------------------
# rank helpers (no scipy: ties averaged by hand)
# --------------------------------------------------------------------------

def _average_ranks(values):
    """Ranks of ``values``, 1 = smallest, ties sharing their average rank."""
    values = np.asarray(values, dtype=float)
    n = values.size
    if n == 0:
        return np.zeros(0, dtype=float)

    order = np.argsort(values, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    ranks[order] = np.arange(1, n + 1, dtype=float)

    ordered = values[order]
    start = 0
    for i in range(1, n + 1):
        if i == n or ordered[i] != ordered[start]:
            if i - start > 1:
                ranks[order[start:i]] = (start + 1 + i) / 2.0
            start = i
    return ranks


def _spearman(x, y):
    """Spearman correlation of two columns; 0.0 when either is flat."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if x.size < 3 or np.ptp(x) <= 0.0 or np.ptp(y) <= 0.0:
        return 0.0
    rx, ry = _average_ranks(x), _average_ranks(y)
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denominator = float(np.sqrt((rx * rx).sum() * (ry * ry).sum()))
    if denominator <= 0.0:
        return 0.0
    value = float((rx * ry).sum() / denominator)
    return value if np.isfinite(value) else 0.0


def _rank_biserial(poor, good):
    """Chance a poor batch reads higher than a good one, mapped onto -1..+1.

    ``+1`` means every poor batch reads higher than every good one (the
    reading is too high in poor wine), ``-1`` the reverse, ``0`` no shift.
    Ties count as half, so a reading recorded in coarse steps is handled
    sensibly rather than being credited with a shift it does not have.
    """
    poor = np.asarray(poor, dtype=float)
    good = np.asarray(good, dtype=float)
    if poor.size == 0 or good.size == 0:
        return 0.0

    combined = np.concatenate((poor, good))
    ranks = _average_ranks(combined)
    rank_sum = float(ranks[: poor.size].sum())
    u = rank_sum - poor.size * (poor.size + 1) / 2.0
    auc = u / float(poor.size * good.size)
    value = 2.0 * auc - 1.0
    return value if np.isfinite(value) else 0.0


# --------------------------------------------------------------------------
# the three importance signals
# --------------------------------------------------------------------------

def _permutation_signal(X, y):
    """How much worse the score estimates get when a reading is scrambled.

    Fitted on three quarters of the cellar and measured on the quarter held
    back, so a reading cannot earn importance by being memorised.  Returns
    ``None`` if there is too little history to hold anything back.
    """
    n = X.shape[0]
    if n < 20 or X.shape[1] == 0 or np.ptp(y) <= 0.0:
        return None

    try:
        X_fit, X_check, y_fit, y_check = train_test_split(
            X, y, test_size=HOLDOUT_FRACTION, random_state=RANDOM_STATE
        )
        forest = RandomForestRegressor(
            n_estimators=N_TREES,
            min_samples_leaf=2,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        )
        forest.fit(X_fit, y_fit)
        result = permutation_importance(
            forest,
            X_check,
            y_check,
            n_repeats=N_REPEATS,
            random_state=RANDOM_STATE,
            scoring="neg_mean_squared_error",
            n_jobs=1,
        )
        signal = np.asarray(result.importances_mean, dtype=float)
    except Exception:
        return None

    if signal.shape[0] != X.shape[1]:
        return None
    return np.where(np.isfinite(signal), signal, 0.0)


def _mutual_info_signal(X, y):
    """Mutual information with the panel score; curved trends included."""
    if X.shape[0] < 10 or X.shape[1] == 0:
        return None
    try:
        signal = mutual_info_regression(X, y, random_state=RANDOM_STATE)
    except Exception:
        return None
    signal = np.asarray(signal, dtype=float)
    if signal.shape[0] != X.shape[1]:
        return None
    return np.where(np.isfinite(signal), signal, 0.0)


def _spearman_signal(X, y):
    """Plain monotone trend strength, one reading at a time."""
    if X.shape[1] == 0:
        return None
    return np.asarray(
        [abs(_spearman(X[:, j], y)) for j in range(X.shape[1])], dtype=float
    )


def _combined_scores(X, y):
    """Weighted average of the three signals' rankings, higher = matters more."""
    d = X.shape[1]
    if d == 0:
        return np.zeros(0, dtype=float), np.zeros(0, dtype=float)

    signals = [
        (PERMUTATION_WEIGHT, _permutation_signal(X, y)),
        (MUTUAL_INFO_WEIGHT, _mutual_info_signal(X, y)),
        (SPEARMAN_WEIGHT, _spearman_signal(X, y)),
    ]

    total = 0.0
    score = np.zeros(d, dtype=float)
    for weight, signal in signals:
        if signal is None or np.ptp(signal) <= 0.0:
            continue
        # Ranks rather than raw values: the three signals live on different
        # scales and only their ordering is comparable.
        unit = (_average_ranks(signal) - 1.0) / max(d - 1, 1)
        score += weight * unit
        total += weight

    if total <= 0.0:
        # Every signal was flat or unavailable: fall back to the trend, and
        # if even that is flat the readings are genuinely indistinguishable.
        trend = _spearman_signal(X, y)
        if trend is None or np.ptp(trend) <= 0.0:
            return np.zeros(d, dtype=float), np.zeros(d, dtype=float)
        score = trend
        total = 1.0

    score = score / total
    span = float(np.ptp(score))
    unit = (score - score.min()) / span if span > 0.0 else np.ones(d, dtype=float)
    return score, unit


# --------------------------------------------------------------------------
# one analysis per training table, shared by both answers
# --------------------------------------------------------------------------

class _Analysis:
    """Importance of every lab reading, plus its shift in poor batches."""

    def __init__(self, train):
        self.header, self.indices, X, y = _prepare(train)
        self.names = [str(self.header[j]) for j in self.indices]
        self.X, self.y = X, y

        if X.shape[0] == 0 or not self.indices:
            self.score = np.zeros(len(self.indices), dtype=float)
            self.unit = np.zeros(len(self.indices), dtype=float)
            self.shift = np.zeros(len(self.indices), dtype=float)
            self.n_poor = 0
            return

        self.score, self.unit = _combined_scores(X, y)
        self.shift = self._shifts()

    # -- which batches count as poor -------------------------------------

    def _poor_mask(self):
        """Poor batches: below 6, or the bottom third if that line is useless.

        A cellar whose panel scores are all 7s, or all 4s, would leave one
        side of the line empty; comparing the bottom third against the top
        third then asks the same question of the history we actually have.
        """
        y = self.y
        poor = y < POOR_THRESHOLD
        good = ~poor
        if int(poor.sum()) >= MIN_GROUP and int(good.sum()) >= MIN_GROUP:
            return poor, good

        if y.size < 2 * MIN_GROUP or np.ptp(y) <= 0.0:
            return None, None

        low, high = np.quantile(y, [1.0 / 3.0, 2.0 / 3.0])
        poor, good = y <= low, y >= high
        if int(poor.sum()) == 0 or int(good.sum()) == 0 or np.array_equal(poor, good):
            return None, None
        return poor, good

    def _shifts(self):
        poor, good = self._poor_mask()
        if poor is None:
            self.n_poor = 0
            return np.zeros(len(self.indices), dtype=float)

        self.n_poor = int(poor.sum())
        return np.asarray(
            [
                _rank_biserial(self.X[poor, j], self.X[good, j])
                for j in range(self.X.shape[1])
            ],
            dtype=float,
        )

    # -- the two answers -------------------------------------------------

    def ranked_readings(self):
        """Reading names, most important for the panel score first."""
        order = sorted(
            range(len(self.names)), key=lambda j: (-float(self.score[j]), j)
        )
        return [self.names[j] for j in order]

    def dragging(self):
        """(name, 'high'/'low') for the readings off in the poor batches."""
        if not self.names or self.n_poor == 0:
            return []

        severity = {}
        for j, name in enumerate(self.names):
            shift = float(self.shift[j])
            if not np.isfinite(shift) or shift == 0.0:
                continue
            weight = IMPORTANCE_FLOOR + (1.0 - IMPORTANCE_FLOOR) * float(self.unit[j])
            severity[j] = abs(shift) * weight

        if not severity:
            return []

        flagged = [j for j in severity if abs(float(self.shift[j])) >= MIN_EFFECT]
        if not flagged:
            # Nothing is badly out, but the winemaker asked a question: name
            # the single worst offender rather than shrug.
            flagged = [max(severity, key=lambda j: (severity[j], -j))]

        flagged.sort(key=lambda j: (-severity[j], j))
        return [
            (self.names[j], "high" if float(self.shift[j]) > 0.0 else "low")
            for j in flagged
        ]


_CACHE = {}
_CACHE_LIMIT = 4


def _analysis(train):
    """The analysis for this training table, computed once and cached."""
    key = step2._fingerprint(train)
    found = _CACHE.get(key)
    if found is None:
        found = _Analysis(train)
        if len(_CACHE) >= _CACHE_LIMIT:
            _CACHE.clear()
        _CACHE[key] = found
    return found


# --------------------------------------------------------------------------
# "which two or three readings matter most?"
# --------------------------------------------------------------------------

def blame(train, k=3):
    """The ``k`` lab readings that matter most for ``Quality+``, best first.

    Only plain lab readings are ever named -- never a goal column -- because
    the winemaker is asking which dials to watch, and the goals are the
    things being watched.  Importance is the weighted average of three
    rankings: held-out permutation importance of a random forest (counted
    double), mutual information, and absolute Spearman correlation.
    """
    if not train or len(train) < 2:
        return []

    found = _analysis(train)
    ranked = found.ranked_readings()
    if not ranked:
        return []

    try:
        k = int(k)
    except Exception:
        k = 3
    k = max(0, min(k, len(ranked)))
    return ranked[:k]


# --------------------------------------------------------------------------
# "which readings are dragging the low-scoring batches down?"
# --------------------------------------------------------------------------

def dragging(train):
    """Readings that sit wrong in the poor batches, worst first.

    Each pair is ``(reading name, 'high' or 'low')``: ``'high'`` means the
    reading tends to run *above* where it sits in the good batches (so bring
    it down), ``'low'`` that it runs below (so bring it up).  Poor means a
    ``Quality+`` below 6; if the cellar's scores all fall on one side of
    that line, the bottom third is compared with the top third instead.

    Severity is the size of the rank-biserial shift between poor and good
    batches, weighted by how much that reading matters to the score at all,
    so the list leads with problems worth fixing rather than with the
    largest statistical wobble.  Only plain lab readings appear.
    """
    if not train or len(train) < 2:
        return []
    return _analysis(train).dragging()


# --------------------------------------------------------------------------
# transparency: the numbers behind the two answers
# --------------------------------------------------------------------------

def importances(train):
    """``{reading name: importance 0..1}`` behind :func:`blame`."""
    if not train or len(train) < 2:
        return {}
    found = _analysis(train)
    return {
        name: float(found.unit[j]) for j, name in enumerate(found.names)
    }


def shifts(train):
    """``{reading name: -1..+1 shift}`` behind :func:`dragging`.

    Positive means the reading runs high in the poor batches, negative low.
    """
    if not train or len(train) < 2:
        return {}
    found = _analysis(train)
    return {
        name: float(found.shift[j]) for j, name in enumerate(found.names)
    }
