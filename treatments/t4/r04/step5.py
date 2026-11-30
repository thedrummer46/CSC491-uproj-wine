"""step5.py -- active tasting for the winemaker's assistant.

The panel is the expensive part.  Twenty tastings a month, 1279 barrels
in the cellar, and two requests:

  taste(rows, label, budget=20) -> the 20 batches to send to the panel,
                                   in the order they were tasted, each
                                   one labelled
  choose(rows, label, budget=20) -> the single best batch found: high
                                    'Quality+', low 'Alcohol-'

In this step the goal cells of every data row read '?' until tasted.
label(row) performs one tasting: hand it a row and it comes back with
its goals filled in.  Every call costs one of the budget, so the whole
job is to pick which few rows to spend it on.

How the spending is decided.  The lab sheet (everything that is *not* a
goal) is known for all 1279 batches for free, so:

  1. Standardize the lab sheets and cluster them into `budget` kinds
     (step2 already clusters by standardized lab sheet; here the number
     of kinds is simply the budget).  Taste the batch nearest each
     cluster centre -- roughly a third of the budget -- so the first
     tastings cover the cellar instead of crowding into one corner.
  2. From then on, fit a small forest on what has been tasted so far and
     score every untasted batch by the goals the winemaker named: for
     taste() that is 'find our best wine', an upper confidence bound on
     predicted quality, so a batch gets tasted either because it looks
     good or because the trees disagree about it.  For choose() the
     score is the combined goal (high '+' goals, low '-' goals) on the
     same optimistic footing, because a wine that is merely strong is
     not what was asked for.
  3. Taste the best-scoring batch, add it to what is known, repeat.

So the budget is split between learning the cellar and exploiting what
has been learned, and nothing is ever tasted twice.

Reading the goals.  Which columns are goals and which way they point is
step1's business ('+' maximize, '-' minimize), and combining several
goals into one number per batch is step1._exceptional_scores, which
ranks each goal separately so that a score out of 10 and a percentage
of alcohol can be compared at all.  That is reused here directly, so
'best' means the same thing in step5 as it did in step1.

Budget.  budget is 20, so at most 20 refits of a 120-tree forest on at
most 20 rows (milliseconds each) plus 20 scans over 1279 untasted rows.
The one real cost is the initial clustering of 1279 standardized lab
sheets into 20 kinds, a fraction of a second.  A whole split runs in a
couple of seconds, far inside the 90 second budget.
"""

from __future__ import annotations

from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

import step1
import step2

# The default month's allowance of tastings.
BUDGET = 20

# How much of the budget goes on covering the cellar before chasing the
# best batch.  A third is enough to find the shape of the data without
# spending the month on reconnaissance.
EXPLORE_FRACTION = 1.0 / 3.0

# How optimistic to be about an untasted batch: the score is the trees'
# mean prediction plus this many standard deviations of their spread.
# Above zero, so a batch the trees disagree about is worth a look.
UCB_SIGMA = 1.0

# A small forest -- it is refitted after every single tasting, on at
# most `budget` rows.
N_TREES = 120


# --------------------------------------------------------------------------
# reading the table
# --------------------------------------------------------------------------

def _goal_indices(header: Sequence[str]) -> List[Tuple[int, float]]:
    """Every goal column and its direction, by step1's rules."""
    return step1._goal_columns(header)


def _lab_indices(header: Sequence[str]) -> List[int]:
    """The lab sheet: every column that is not a goal.

    These are the readings known before the panel sits, and in this step
    they are the only cells that hold a number for an untasted batch.
    """
    goals = {index for index, _direction in _goal_columns_safe(header)}
    return [i for i in range(len(header)) if i not in goals]


def _goal_columns_safe(header: Sequence[str]) -> List[Tuple[int, float]]:
    """step1's goal columns, tolerating an empty header."""
    if not header:
        return []
    return step1._goal_columns(header)


def _quality_index(header: Sequence[str]) -> int:
    """The column the panel fills in, by step2's own rule ('Quality+')."""
    return step2._target_index(header) if header else 0


def _lab_matrix(data_rows: Sequence[Sequence[Any]],
                lab: Sequence[int]) -> np.ndarray:
    """The lab sheets of every batch as one matrix, gaps filled.

    A '?' in a goal cell never reaches here (goals are not lab columns),
    but an unreadable lab reading becomes the column's median so the row
    can still be clustered and scored.
    """
    if not lab:
        return np.zeros((len(data_rows), 0), dtype=float)
    columns = []
    for index in lab:
        column = step1._column(data_rows, index)
        finite = np.isfinite(column)
        filler = float(np.median(column[finite])) if finite.any() else 0.0
        column[~finite] = filler
        columns.append(column)
    return np.column_stack(columns)


def _value(row: Sequence[Any], index: int) -> Optional[float]:
    """One cell as a number, or None when it is still '?' (or missing)."""
    if row is None or index < 0 or index >= len(row):
        return None
    try:
        value = float(row[index])
    except (TypeError, ValueError):
        return None  # '?' lands here
    return value if np.isfinite(value) else None


def _is_labelled(row: Sequence[Any], goals: Sequence[Tuple[int, float]]) -> bool:
    """True when every goal cell on this row carries a number."""
    return all(_value(row, index) is not None for index, _direction in goals)


# --------------------------------------------------------------------------
# scoring what has been tasted
# --------------------------------------------------------------------------

def _combined_scores(header: Sequence[str],
                     labelled_rows: Sequence[Sequence[Any]]) -> np.ndarray:
    """One number per tasted batch: how well it meets *all* the goals.

    This is step1's own notion of an exceptional batch -- the mean of its
    goal ranks, high '+' goals and low '-' goals alike -- so 'best' here
    and 'exceptional' in remember() mean the same thing.  Ranking makes
    a quality score and an alcohol percentage comparable; it is computed
    among the tasted batches, which are the only ones with goals to
    rank.
    """
    if not labelled_rows:
        return np.zeros(0, dtype=float)
    return step1._exceptional_scores(header, labelled_rows)


def _optimistic(X_known: np.ndarray,
                y_known: np.ndarray,
                X_pool: np.ndarray) -> np.ndarray:
    """Score every untasted batch: predicted value, plus its uncertainty.

    A forest is fitted on the batches tasted so far and each untasted
    batch gets the mean of the trees plus UCB_SIGMA times their spread.
    The spread is the forest's own disagreement, which is large exactly
    where the cellar has not been explored, so one formula buys both
    "this looks good" and "we have no idea about this one".

    With too little tasted to fit anything, every batch looks equally
    promising and the caller falls back on covering the cellar.
    """
    n_pool = X_pool.shape[0]
    if n_pool == 0:
        return np.zeros(0, dtype=float)
    usable = np.isfinite(y_known)
    if usable.sum() < 2 or np.ptp(y_known[usable]) <= 0.0:
        return np.zeros(n_pool, dtype=float)

    forest = RandomForestRegressor(
        n_estimators=N_TREES, min_samples_leaf=1,
        random_state=0, n_jobs=-1)
    try:
        forest.fit(X_known[usable], y_known[usable])
        per_tree = np.stack(
            [tree.predict(X_pool) for tree in forest.estimators_])
    except Exception:
        return np.zeros(n_pool, dtype=float)

    mean = per_tree.mean(axis=0)
    spread = per_tree.std(axis=0)
    score = mean + UCB_SIGMA * spread
    score[~np.isfinite(score)] = float(np.mean(y_known[usable]))
    return score


# --------------------------------------------------------------------------
# covering the cellar
# --------------------------------------------------------------------------

def _seed_order(X: np.ndarray, k: int) -> List[int]:
    """`k` batches spread across the cellar, nearest cluster centre first.

    The lab sheets are standardized (as in step2.kinds, so a wide-ranging
    reading like total SO2 does not drown out pH), clustered into k
    kinds, and each kind contributes its most typical batch.  Clusters
    are visited largest first, so if the budget runs out early the
    tastings spent went on the commonest kinds of wine.
    """
    n = X.shape[0]
    if n == 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    if X.shape[1] == 0:
        step = max(n // k, 1)
        return list(range(0, n, step))[:k]

    Z = StandardScaler().fit_transform(X)
    try:
        model = KMeans(n_clusters=k, n_init=4, random_state=0).fit(Z)
    except Exception:
        step = max(n // k, 1)
        return list(range(0, n, step))[:k]

    labels = model.labels_
    members: Dict[int, List[int]] = {}
    for i, label in enumerate(labels):
        members.setdefault(int(label), []).append(i)

    picks: List[Tuple[int, int]] = []  # (cluster size, representative row)
    for label, group in members.items():
        block = Z[group] - model.cluster_centers_[label]
        d2 = np.einsum("ij,ij->i", block, block)
        picks.append((len(group), group[int(np.argmin(d2))]))

    picks.sort(key=lambda pair: -pair[0])
    return [index for _size, index in picks]


# --------------------------------------------------------------------------
# the one tasting loop behind both answers
# --------------------------------------------------------------------------

def _run(rows: Sequence[Sequence[Any]],
         label: Callable[[Sequence[Any]], Sequence[Any]],
         budget: int,
         target: str) -> Tuple[List[Sequence[Any]], List[int], List[str]]:
    """Spend the budget on tastings, newest knowledge guiding the next pick.

    `target` is 'quality' to hunt the highest 'Quality+' alone, or
    'combined' to hunt the best compromise across every goal (high '+',
    low '-').  Returns the labelled rows in the order tasted, their
    indices into the data rows, and the header.
    """
    header, data_rows = step1._header_and_data(rows)
    n = len(data_rows)
    tasted: List[Sequence[Any]] = []
    order: List[int] = []
    if n == 0 or budget <= 0 or label is None:
        return tasted, order, header

    goals = _goal_columns_safe(header)
    lab = _lab_indices(header)
    quality = _quality_index(header)
    X = _lab_matrix(data_rows, lab)

    budget = min(int(budget), n)
    n_seed = max(int(round(budget * EXPLORE_FRACTION)), 1)
    n_seed = min(n_seed, budget)
    seeds = _seed_order(X, n_seed)

    untasted = np.ones(n, dtype=bool)

    def taste_one(index: int) -> None:
        """Send one batch to the panel and file the verdict."""
        labelled = label(data_rows[index])
        if labelled is None:
            labelled = data_rows[index]
        tasted.append(labelled)
        order.append(index)
        untasted[index] = False

    # Phase 1: cover the cellar, so the model below starts informed.
    for index in seeds:
        if len(tasted) >= budget:
            break
        if untasted[index]:
            taste_one(index)

    # Phase 2: spend what is left on the most promising batch each time,
    # refitting after every tasting -- one tasting is a big change when
    # only a handful have been done.
    while len(tasted) < budget:
        pool = np.flatnonzero(untasted)
        if pool.size == 0:
            break

        if target == "combined":
            y = _combined_scores(header, tasted)
        else:
            y = np.array(
                [_value(row, quality) if _value(row, quality) is not None
                 else np.nan for row in tasted], dtype=float)

        scores = _optimistic(X[order], y, X[pool])
        if scores.size == 0 or not np.any(np.isfinite(scores)):
            taste_one(int(pool[0]))
            continue
        taste_one(int(pool[int(np.argmax(scores))]))

    return tasted, order, header


# --------------------------------------------------------------------------
# the two answers
# --------------------------------------------------------------------------

def taste(rows: Sequence[Sequence[Any]],
          label: Callable[[Sequence[Any]], Sequence[Any]],
          budget: int = BUDGET) -> List[Sequence[Any]]:
    """The batches to send to the panel this month, in the order tasted.

    The question is "which 20 to taste to find our best wine", so the
    hunt is for the top 'Quality+': a third of the budget covers the
    kinds of wine in the cellar, and the rest goes to whichever untasted
    batch has the highest optimistic predicted quality, refitted after
    every verdict.  Each returned row is the labelled row that label()
    handed back, and label() is called at most `budget` times -- never
    twice on the same batch.
    """
    tasted, _order, _header = _run(rows, label, budget, target="quality")
    return tasted


def choose(rows: Sequence[Sequence[Any]],
           label: Callable[[Sequence[Any]], Sequence[Any]],
           budget: int = BUDGET) -> Optional[Sequence[Any]]:
    """The best batch found: high 'Quality+' while staying low in alcohol.

    Both goals count here, so the hunt is guided by step1's combined goal
    score rather than quality alone -- a strong wine that scored well is
    not the batch that was asked for.  The winner is the tasted batch
    with the best combined score, which is the same yardstick remember()
    uses to call a batch exceptional.  At most `budget` tastings are
    spent; with an empty table there is nothing to return.
    """
    tasted, _order, header = _run(rows, label, budget, target="combined")
    if not tasted:
        return None

    scores = _combined_scores(header, tasted)
    if scores.size == 0 or not np.any(np.isfinite(scores)):
        return tasted[0]
    # Ties go to the batch tasted first, which is the better explored one.
    return tasted[int(np.argmax(scores))]
