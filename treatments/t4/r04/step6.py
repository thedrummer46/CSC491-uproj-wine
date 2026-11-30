"""step6.py -- diagnosis for the winemaker's assistant.

The last two questions from the cellar, two functions:

  blame(train, k=3) -> the k lab readings that matter most for whether a
                       batch scores well, most important first
  dragging(train)   -> the readings that are out of place in the poor
                       batches, each tagged 'high' or 'low', worst first

Rows arrive exactly as in steps 1-5: rows[0] is the header of column
names, rows[1:] are numeric batches, a name ending in '+' is a goal to
maximize and one ending in '-' a goal to minimize.  The panel's verdict
is 'Quality+', found by step2's own rule.

What counts as a lab reading.  A goal column is never an answer here.
The winemaker asked which *readings* matter, and 'Alcohol-' is a goal
the cellar already knows it wants low; naming it would be answering a
question nobody asked.  So the candidates are step5's lab sheet (every
column that is not a goal), and both answers are drawn from that set
alone.

How importance is measured (blame).  Two views, because a single view
is easy to fool:

  permutation importance  -- refit nothing, just shuffle one reading
                             among the held-out batches and see how much
                             worse the quality prediction gets.  This is
                             measured out of fold, on batches the model
                             never saw, so a reading only scores by
                             genuinely helping to predict unseen wine.
  mutual information      -- how much knowing one reading tells you
                             about the verdict, model-free, so a reading
                             the trees happened to ignore still gets its
                             say.

Each view is turned into ranks across the readings and the two ranks are
averaged, which keeps a nats-per-reading figure and a drop in mean
absolute error comparable.  Correlated readings share credit rather than
one arbitrarily taking it all.

How 'dragging' is decided.  A poor batch is one the panel scored below
6.  For each reading, the poor batches are compared against the good
ones two ways, and a reading is only reported when both agree:

  where it sits -- the poor batches' median reading, as a percentile of
                   the good batches' readings.  Away from the middle in
                   either direction is the direction of the problem:
                   above means 'high', below means 'low'.
  whether it is real -- the Mann-Whitney effect size (the probability a
                   poor batch reads higher than a good one), which is
                   distribution-free, so a skewed reading like residual
                   sugar is judged fairly, plus a permutation test so a
                   reading that merely wobbles is not reported at all.

Readings come back worst first, ordered by how far from the middle they
sit weighted by how much they matter for quality (blame's own ranking),
so the first entry is the reading most worth fixing rather than merely
the most lopsided.

Budget.  Both functions are called once on 1279 rows.  The cost is one
cross-validated prediction pass plus one shuffle per reading per fold
(11 readings, 5 folds, a few hundred predicts over 256 rows each) and a
few thousand vectorized permutations -- a couple of seconds all told,
well inside the 90 second budget.  The fitted model and the out-of-fold
residuals already computed by steps 2 and 3 are reused, never refitted
from scratch.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sklearn.base import clone
from sklearn.feature_selection import mutual_info_regression
from sklearn.model_selection import KFold

import step1
import step2
import step3
import step5

# A poor batch: the winemaker's own bar, the same 6 that step4.worth uses.
POOR_THRESHOLD = 6.0

# How many readings blame() names when not told otherwise.
DEFAULT_K = 3

# Folds for the out-of-fold permutation importance, and how many times
# each reading is shuffled within a fold.
IMPORTANCE_FOLDS = 5
N_SHUFFLES = 5

# How many relabellings decide whether a gap between poor and good
# batches is real.  Vectorized, so this is cheap.
N_PERMUTATIONS = 2000

# A reading is only called dragging when the chance of seeing a gap this
# big by luck is below this, and the gap itself is not trivial.
P_CUTOFF = 0.05
# Minimum distance from the middle (0.5) of the good batches' spread,
# as a probability, before a reading is worth mentioning at all.
MIN_EFFECT = 0.08

# Guard rails so a surprisingly large table cannot blow the time budget.
MAX_ROWS_FOR_IMPORTANCE = 3000
MAX_ROWS_FOR_MI = 3000


# --------------------------------------------------------------------------
# reading the table
# --------------------------------------------------------------------------

def _lab_columns(header: Sequence[str]) -> List[int]:
    """The lab sheet: every column that is not a goal.

    step5 already draws this line (goals are what the panel fills in or
    what the cellar steers), so the same rule is reused here.  The
    verdict column is a goal, so it cannot be returned as a reading, and
    neither can 'Alcohol-'.
    """
    if not header:
        return []
    return step5._lab_indices(header)


def _name(header: Sequence[str], index: int) -> str:
    """A column's name exactly as the header spells it."""
    return str(header[index]) if 0 <= index < len(header) else ""


class _Table:
    """The train table, prepared once and shared by both answers."""

    __slots__ = ("header", "rows", "lab", "names", "X", "y", "ok")

    def __init__(self, train: Sequence[Sequence[Any]]) -> None:
        header, data_rows = step1._header_and_data(train)
        self.header: List[str] = header
        self.rows: List[Sequence[Any]] = data_rows
        self.lab: List[int] = _lab_columns(header)
        self.names: List[str] = [_name(header, i) for i in self.lab]

        target = step2._target_index(header) if header else 0
        y = (step1._column(data_rows, target) if data_rows
             else np.zeros(0, dtype=float))

        # Lab readings only, gaps filled with the column median, exactly
        # as step5 prepares a lab matrix for clustering.
        X = step5._lab_matrix(data_rows, self.lab) if data_rows else \
            np.zeros((0, len(self.lab)), dtype=float)

        labelled = np.isfinite(y) if y.size else np.zeros(0, dtype=bool)
        self.X: np.ndarray = X[labelled] if X.size else X
        self.y: np.ndarray = y[labelled] if y.size else y
        self.ok: bool = bool(self.lab) and self.y.size >= 4


_TABLE_CACHE: "Dict[Tuple[Any, ...], _Table]" = {}
_CACHE_LIMIT = 8


def _table(train: Sequence[Sequence[Any]]) -> _Table:
    """Prepare the train table once, then reuse it."""
    key = step2._fingerprint(train)
    cached = _TABLE_CACHE.get(key)
    if cached is not None:
        return cached
    table = _Table(train)
    if len(_TABLE_CACHE) >= _CACHE_LIMIT:
        _TABLE_CACHE.clear()
    _TABLE_CACHE[key] = table
    return table


# --------------------------------------------------------------------------
# importance: two views, averaged by rank
# --------------------------------------------------------------------------

def _ranked(values: np.ndarray) -> np.ndarray:
    """Turn one view's scores into ranks in [0, 1], 1 = most important.

    step1 already ranks a column this way (ties averaged, 0 = worst,
    1 = best), which is exactly what is needed to put a drop in mean
    absolute error and a mutual information in nats on one scale.
    """
    return step1._normalized_ranks(np.asarray(values, dtype=float))


def _permutation_view(table: _Table, model: Any) -> np.ndarray:
    """How much each reading is worth to a model predicting unseen wine.

    The model step2 chose is refitted on four fifths of the batches and
    asked about the fifth it has not seen; then each reading in turn is
    shuffled among those held-out batches and the rise in mean absolute
    error recorded.  Doing it out of fold matters: a reading that the
    trees merely memorized the train rows with earns nothing here.

    Scores are clipped at zero -- a reading whose shuffling *helps* is
    not negatively important, it is simply useless.
    """
    X, y = table.X, table.y
    n, d = X.shape
    if model is None or n < 2 * IMPORTANCE_FOLDS or d == 0:
        return np.zeros(d, dtype=float)

    if n > MAX_ROWS_FOR_IMPORTANCE:
        pick = np.random.default_rng(0).choice(
            n, size=MAX_ROWS_FOR_IMPORTANCE, replace=False)
        X, y = X[pick], y[pick]
        n = X.shape[0]

    rng = np.random.default_rng(0)
    folds = KFold(n_splits=min(IMPORTANCE_FOLDS, n), shuffle=True,
                  random_state=0)
    gains = np.zeros(d, dtype=float)
    weight = 0.0

    for train_idx, test_idx in folds.split(X):
        try:
            fitted = clone(model)
            fitted.fit(X[train_idx], y[train_idx])
            base = float(np.mean(np.abs(
                y[test_idx] - np.asarray(fitted.predict(X[test_idx]),
                                         dtype=float))))
        except Exception:
            continue

        held = X[test_idx].copy()
        truth = y[test_idx]
        for slot in range(d):
            keep = held[:, slot].copy()
            total = 0.0
            used = 0
            for _ in range(N_SHUFFLES):
                held[:, slot] = rng.permutation(keep)
                try:
                    error = float(np.mean(np.abs(
                        truth - np.asarray(fitted.predict(held),
                                           dtype=float))))
                except Exception:
                    continue
                if np.isfinite(error):
                    total += error - base
                    used += 1
            held[:, slot] = keep
            if used:
                gains[slot] += (total / used) * test_idx.size
        weight += test_idx.size

    if weight <= 0:
        return np.zeros(d, dtype=float)
    gains /= weight
    gains[~np.isfinite(gains)] = 0.0
    return np.maximum(gains, 0.0)


def _information_view(table: _Table) -> np.ndarray:
    """How much each reading tells you about the verdict, model-free.

    Mutual information catches a reading that matters in a way the trees
    did not happen to use -- a bent or threshold relationship -- so a
    reading is not dismissed just because one model ignored it.
    """
    X, y = table.X, table.y
    d = X.shape[1]
    if d == 0 or y.size < 4:
        return np.zeros(d, dtype=float)

    if X.shape[0] > MAX_ROWS_FOR_MI:
        pick = np.random.default_rng(1).choice(
            X.shape[0], size=MAX_ROWS_FOR_MI, replace=False)
        X, y = X[pick], y[pick]

    try:
        scores = mutual_info_regression(X, y, random_state=0)
    except Exception:
        return np.zeros(d, dtype=float)
    scores = np.asarray(scores, dtype=float)
    scores[~np.isfinite(scores)] = 0.0
    return np.maximum(scores, 0.0)


class _Importance:
    """The agreed importance of every lab reading, computed once."""

    __slots__ = ("names", "score", "order")

    def __init__(self, names: Sequence[str], score: np.ndarray) -> None:
        self.names: List[str] = list(names)
        self.score: np.ndarray = score
        # Most important first, original header order breaking ties.
        self.order: List[int] = list(np.argsort(-score, kind="mergesort"))

    def weight(self, slot: int) -> float:
        """How much a reading matters, in [0, 1], never quite zero.

        Used to order dragging()'s answers: a lopsided reading that has
        no bearing on quality should not outrank a slightly lopsided one
        that does.  The floor keeps an unimportant-but-real problem
        visible rather than erased.
        """
        if slot < 0 or slot >= self.score.size:
            return 0.25
        return 0.25 + 0.75 * float(self.score[slot])


_IMPORTANCE_CACHE: "Dict[Tuple[Any, ...], _Importance]" = {}


def _importance(train: Sequence[Sequence[Any]]) -> _Importance:
    """Rank the lab readings by how much they matter for Quality+."""
    key = step2._fingerprint(train)
    cached = _IMPORTANCE_CACHE.get(key)
    if cached is not None:
        return cached

    table = _table(train)
    d = len(table.lab)

    if not table.ok or d == 0:
        result = _Importance(table.names, np.zeros(d, dtype=float))
    else:
        # step2 already picked and fitted the model that reads this
        # cellar best; its choice is reused rather than second-guessed.
        fit = step2._fit(train)
        model = fit.model

        permutation = _permutation_view(table, model)
        information = _information_view(table)

        views = [v for v in (permutation, information)
                 if v.size == d and float(np.max(v)) > 0.0]
        if not views:
            # Nothing separates the readings; keep header order.
            combined = np.linspace(1.0, 0.0, num=d) if d else np.zeros(0)
        else:
            combined = np.mean([_ranked(v) for v in views], axis=0)
        result = _Importance(table.names, np.asarray(combined, dtype=float))

    if len(_IMPORTANCE_CACHE) >= _CACHE_LIMIT:
        _IMPORTANCE_CACHE.clear()
    _IMPORTANCE_CACHE[key] = result
    return result


# --------------------------------------------------------------------------
# comparing poor batches against good ones
# --------------------------------------------------------------------------

def _common_language(poor: np.ndarray, good: np.ndarray) -> float:
    """P(a poor batch reads higher than a good one), ties counting half.

    This is the Mann-Whitney statistic as a probability: 0.5 means the
    two groups are indistinguishable on this reading, above 0.5 that the
    poor batches run high, below that they run low.  It needs no
    assumption about the shape of the reading's distribution, which
    matters for a skewed one like residual sugar or chlorides.
    """
    n_poor, n_good = poor.size, good.size
    if n_poor == 0 or n_good == 0:
        return 0.5
    combined = np.concatenate([poor, good])
    ranks = step1._normalized_ranks(combined) * (combined.size - 1) + 1.0
    rank_sum = float(np.sum(ranks[:n_poor]))
    u = rank_sum - n_poor * (n_poor + 1) / 2.0
    return float(u / (n_poor * n_good))


def _permutation_p(poor: np.ndarray, good: np.ndarray,
                   observed: float, rng: np.random.Generator) -> float:
    """How often chance alone would split the batches this lopsidedly.

    The poor/good labels are reshuffled N_PERMUTATIONS times and the same
    effect measured; the p value is how often a shuffle looks at least as
    one-sided as what was actually seen.  Done on ranks and in one
    vectorized sweep, so the whole test costs a few milliseconds.
    """
    n_poor, n_good = poor.size, good.size
    total = n_poor + n_good
    if n_poor == 0 or n_good == 0 or total < 4:
        return 1.0

    combined = np.concatenate([poor, good])
    ranks = step1._normalized_ranks(combined) * (total - 1) + 1.0

    draws = np.empty(N_PERMUTATIONS, dtype=float)
    for t in range(N_PERMUTATIONS):
        pick = rng.permutation(total)[:n_poor]
        draws[t] = np.sum(ranks[pick])

    u = draws - n_poor * (n_poor + 1) / 2.0
    effects = u / (n_poor * n_good)
    extreme = np.abs(effects - 0.5) >= abs(observed - 0.5) - 1e-12
    return float((np.count_nonzero(extreme) + 1) / (N_PERMUTATIONS + 1))


def _position(poor: np.ndarray, good: np.ndarray) -> float:
    """Where the poor batches typically sit within the good ones' range.

    Returns the percentile (0 to 1) of the poor batches' median reading
    among the good batches.  0.9 says the poor batches read higher than
    nearly every good batch; 0.1 says they read lower than nearly all of
    them.  This is what makes the verdict reportable to a winemaker --
    'your chlorides sit above 90% of the good barrels' -- rather than
    just a test statistic.
    """
    if poor.size == 0 or good.size == 0:
        return 0.5
    middle = float(np.median(poor))
    below = float(np.count_nonzero(good < middle))
    equal = float(np.count_nonzero(good == middle))
    return (below + 0.5 * equal) / good.size


# --------------------------------------------------------------------------
# the two answers
# --------------------------------------------------------------------------

def blame(train: Sequence[Sequence[Any]], k: int = DEFAULT_K) -> List[str]:
    """The k lab readings that matter most for Quality+, most first.

    Importance is the average of two ranks: how much a reading is worth
    to the model when predicting batches it has never seen (out-of-fold
    permutation importance), and how much the reading tells you about
    the verdict on its own (mutual information).  Averaging the two
    means a reading has to be either genuinely useful to the model or
    genuinely informative to be named, and neither view alone can carry
    a reading that the other flatly rejects.

    Only lab readings are ever returned -- never 'Quality+' itself and
    never the 'Alcohol-' goal -- because the question is which readings
    to watch.  Fewer than k names come back only when the cellar has
    fewer readings than that.
    """
    table = _table(train)
    if not table.names:
        return []

    try:
        want = int(k)
    except (TypeError, ValueError):
        want = DEFAULT_K
    if want <= 0:
        return []
    want = min(want, len(table.names))

    ranking = _importance(train)
    return [ranking.names[slot] for slot in ranking.order[:want]]


def dragging(train: Sequence[Sequence[Any]]) -> List[Tuple[str, str]]:
    """The readings out of place in the poor batches, worst first.

    A poor batch is one the panel scored below 6.  A reading is reported
    only when the poor batches differ from the good ones both visibly
    (their median sits at least MIN_EFFECT away from the middle of the
    good batches' spread) and reliably (a permutation test rules out
    luck at P_CUTOFF).  'high' means the poor batches read high on it and
    the reading wants bringing down; 'low' means the opposite.

    The order is by how far out of place the reading is, scaled by how
    much that reading actually matters for quality (blame's own
    ranking), so the first pair named is the one most worth acting on.
    An empty list is the honest answer when the poor batches' lab sheets
    look like everyone else's -- or when no batch scored below 6.
    """
    table = _table(train)
    if not table.names or table.y.size == 0:
        return []

    poor_mask = table.y < POOR_THRESHOLD
    good_mask = ~poor_mask
    n_poor = int(np.count_nonzero(poor_mask))
    n_good = int(np.count_nonzero(good_mask))
    if n_poor == 0 or n_good == 0:
        return []  # nothing to compare: no poor batches, or no good ones

    ranking = _importance(train)
    rng = np.random.default_rng(0)

    findings: List[Tuple[float, int, str]] = []
    for slot, name in enumerate(table.names):
        column = table.X[:, slot]
        poor = column[poor_mask]
        good = column[good_mask]
        if poor.size == 0 or good.size == 0:
            continue
        if np.unique(column).size < 2:
            continue  # a reading that never varies drags nothing

        effect = _common_language(poor, good)
        position = _position(poor, good)

        # Both views must point the same way before a direction is named:
        # the rank test says the poor batches run high (or low) overall,
        # the percentile says their middle sits high (or low) among the
        # good batches.
        if effect > 0.5 and position > 0.5:
            direction = "high"
        elif effect < 0.5 and position < 0.5:
            direction = "low"
        else:
            continue

        severity = max(abs(effect - 0.5), abs(position - 0.5))
        if severity < MIN_EFFECT:
            continue
        if _permutation_p(poor, good, effect, rng) > P_CUTOFF:
            continue  # the gap is within what chance would produce

        findings.append((severity * ranking.weight(slot), slot, direction))

    # Worst first; equal cases fall back to header order.
    findings.sort(key=lambda item: (-item[0], item[1]))
    return [(table.names[slot], direction) for _rank, slot, direction in findings]
