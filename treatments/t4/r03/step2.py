"""
step2.py -- Predicting the panel's score, and sorting the cellar into kinds.

Two requests from the winemaker, answered here:

    "Before the panel sits, estimate what score this new batch will get
     from its lab sheet alone."
        -> guess(train, row) -> float

    "Group our batches into a few kinds, and tell me what score to expect
     from each kind."
        -> kinds(train) -> [(group_rows, expected_quality), ...]

Data convention is step1's: rows[0] is the header, rows[1:] are numbers,
and a "+"/"-" suffix marks a goal column.  Everything that step1 already
knows how to do (reading the header, medians, loading the CSV) is imported
rather than rewritten.

Modelling notes
---------------
* The target is the maximize-goal called Quality ("Quality+").  It is never
  used as an input, so `guess` is honest even though the test row that is
  handed to it still carries its true score in that slot.
* Everything else on the lab sheet is an input, including "Alcohol-".
  Alcohol is a measured cellar reading available long before the panel
  sits; it is a goal in its own right, but withholding it from the model
  would throw away the single most informative number on the sheet.
* A random forest does the predicting: it needs no tuning, it is immune to
  the differing units of the columns, and it copes with the curved
  relationship between sulphates/alcohol and perceived quality.
* Blanks are filled with the training median for that column -- the same
  "typical batch" notion step1.summary already provides.

Speed
-----
`guess` is called 320 times with the same `train` list, so the forest is
fitted once and cached (keyed on the identity *and* the contents of the
train rows, so a new split never reuses a stale model).  Fitting a few
hundred rows takes well under a second; 320 single-row predictions take a
couple more.  `kinds` tries k = 2..6 once.  A full split finishes in a few
seconds, comfortably inside the 90 second budget.
"""

from __future__ import annotations

import math

import numpy as np

from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import step1


# Forest size: past ~200 trees the error curve is flat on a few hundred rows.
N_TREES = 200
RANDOM_STATE = 0

# Candidate numbers of "kinds" to show the winemaker.  More than a handful
# of groups is not something anyone can act on in a cellar.
K_CANDIDATES = (2, 3, 4, 5, 6)

# Fitted models, keyed by training set.  A couple of entries is plenty:
# the caller reuses one train list for a whole split.
_CACHE = {}
_CACHE_LIMIT = 4


# ---------------------------------------------------------------------------
# columns
# ---------------------------------------------------------------------------

def _target_index(names):
    """Index of the column the panel scores, or None if it is absent.

    Preference order: a maximize goal literally called Quality, then any
    maximize goal, then nothing.
    """
    maximize = [i for i, name in enumerate(names) if name.endswith("+")]
    for i in maximize:
        if names[i][:-1].strip().lower() == "quality":
            return i
    if maximize:
        return maximize[0]
    return None


def _feature_indices(names, target):
    """Every column that may be fed to the model: the whole sheet but the target."""
    return [i for i in range(len(names)) if i != target]


def _fill_values(rows, names, features):
    """Per-feature median, used wherever a reading is blank or unparsable."""
    typical = step1.summary(rows)
    fills = {}
    for i in features:
        value = typical.get(names[i])
        fills[i] = float(value) if value is not None else 0.0
    return fills


def _vector(row, features, fills):
    """One batch as a feature vector, with blanks replaced by medians."""
    out = []
    for i in features:
        if i < len(row) and step1._is_number(row[i]):
            out.append(float(row[i]))
        else:
            out.append(fills[i])
    return out


# ---------------------------------------------------------------------------
# fitting, once per training set
# ---------------------------------------------------------------------------

def _signature(train):
    """Cheap fingerprint distinguishing one train list from another.

    id() alone is unsafe (a freed list's address can be recycled), so the
    header and the two end rows are compared as well.
    """
    def frozen(row):
        return tuple(str(cell) for cell in row)

    body = train[1:]
    ends = (frozen(body[0]), frozen(body[-1])) if body else ()
    return (len(train), frozen(train[0]), ends)


def _fit(train):
    """Return the model bundle for `train`, fitting it on first use."""
    if not train:
        return None

    key = id(train)
    signature = _signature(train)
    cached = _CACHE.get(key)
    if cached is not None and cached["signature"] == signature:
        return cached

    names, _goals = step1._split_header(train[0])
    target = _target_index(names)
    features = _feature_indices(names, target)
    fills = _fill_values(train, names, features)

    # Only rows with a real score can teach the model anything.
    data = [row for row in train[1:]
            if target is not None and target < len(row)
            and step1._is_number(row[target])]

    labels = [float(row[target]) for row in data] if data else []
    baseline = step1._median(labels) if labels else 0.0

    bundle = {
        "signature": signature,
        "names": names,
        "target": target,
        "features": features,
        "fills": fills,
        "rows": data,
        "baseline": baseline,
        "forest": None,
    }

    if len(data) >= 2 and features:
        X = np.asarray([_vector(row, features, fills) for row in data],
                       dtype=float)
        y = np.asarray(labels, dtype=float)
        forest = RandomForestRegressor(
            n_estimators=N_TREES,
            min_samples_leaf=1,
            random_state=RANDOM_STATE,
        )
        forest.fit(X, y)
        bundle["forest"] = forest
        bundle["X"] = X
        bundle["y"] = y

    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = bundle
    return bundle


# ---------------------------------------------------------------------------
# guess: the score this batch should expect
# ---------------------------------------------------------------------------

def guess(train, row):
    """Predicted Quality+ for one batch, learned only from `train`.

    Falls back to the typical training score when there is nothing to learn
    from -- an empty or score-less training set, or a header with no goal.
    """
    bundle = _fit(train)
    if bundle is None:
        return 0.0

    forest = bundle["forest"]
    if forest is None:
        return float(bundle["baseline"])

    vector = np.asarray([_vector(row, bundle["features"], bundle["fills"])],
                        dtype=float)
    return float(forest.predict(vector)[0])


# ---------------------------------------------------------------------------
# kinds: a few recognizable sorts of batch
# ---------------------------------------------------------------------------

def _best_labels(X):
    """Cluster the lab sheets and return the most convincing labelling.

    k is chosen by silhouette score, which rewards groups that are tight
    and well separated; it keeps the answer at "a few kinds" without the
    winemaker having to pick a number.
    """
    n = len(X)
    if n < 4:
        return np.zeros(n, dtype=int)

    scaled = StandardScaler().fit_transform(X)

    best_labels = None
    best_score = -2.0
    for k in K_CANDIDATES:
        if k >= n:
            break
        labels = KMeans(n_clusters=k, n_init=10,
                        random_state=RANDOM_STATE).fit_predict(scaled)
        if len(set(labels)) < 2:
            continue
        score = silhouette_score(scaled, labels)
        if score > best_score:
            best_score, best_labels = score, labels

    if best_labels is None:
        return np.zeros(n, dtype=int)
    return best_labels


def kinds(train):
    """Split the batches into kinds, each with the score to expect from it.

    Returns a list of (group_rows, expected_quality) pairs.  `group_rows` is
    a standalone table -- header first, then that kind's batches -- so it can
    be handed straight back to step1.summary or step1.remember.  The expected
    score is the group's median actual Quality (step1's notion of typical),
    or the model's own prediction if that kind has no scored batches.
    Best-scoring kind first.
    """
    bundle = _fit(train)
    if bundle is None:
        return []

    header = [list(train[0])]
    names = bundle["names"]
    target = bundle["target"]
    features = bundle["features"]
    fills = bundle["fills"]

    # Cluster on the lab sheet alone, so the kinds describe how a batch was
    # made -- not how it scored.
    data = [row for row in train[1:]]
    if not data or not features:
        return [(header[0:1] + [list(row) for row in data],
                 float(bundle["baseline"]))] if data else []

    X = np.asarray([_vector(row, features, fills) for row in data],
                   dtype=float)
    labels = _best_labels(X)

    groups = []
    for label in sorted(set(int(v) for v in labels)):
        members = [list(row) for row, own in zip(data, labels)
                   if int(own) == label]
        if not members:
            continue
        group_rows = [list(train[0])] + members

        expected = None
        if target is not None:
            expected = step1.summary(group_rows).get(names[target])
        if expected is None:
            # No panel scores in this kind: ask the forest about its average
            # member instead of inventing a number.
            expected = guess(train, _average_row(group_rows, bundle))
        groups.append((group_rows, float(expected)))

    groups.sort(key=lambda pair: -pair[1])
    return groups


def _average_row(group_rows, bundle):
    """A synthetic representative batch: the median reading in every column."""
    typical = step1.summary(group_rows)
    row = []
    for i, name in enumerate(bundle["names"]):
        value = typical.get(name)
        if value is None:
            value = bundle["fills"].get(i, 0.0)
        row.append(float(value))
    return row


# ---------------------------------------------------------------------------
# demo / sanity check
# ---------------------------------------------------------------------------

def _mae(train, test, target):
    """Mean absolute error of `guess` over held-out batches."""
    errors = []
    for row in test[1:]:
        if target is not None and target < len(row) and step1._is_number(row[target]):
            errors.append(abs(guess(train, row) - float(row[target])))
    return sum(errors) / len(errors) if errors else float("nan")


if __name__ == "__main__":
    import sys

    if len(sys.argv) > 1:
        table = step1.load_csv(sys.argv[1])
        names, _ = step1._split_header(table[0])
        target = _target_index(names)

        body = table[1:]
        cut = len(body) // 2
        train = [table[0]] + body[:cut]
        test = [table[0]] + body[cut:]

        print("Guessing the panel's score from the lab sheet alone:")
        print("  batches trained on : {}".format(len(train) - 1))
        print("  batches tested     : {}".format(len(test) - 1))
        print("  mean error         : {:.3f} points"
              .format(_mae(train, test, target)))
        baseline = step1._median(
            [float(r[target]) for r in train[1:]
             if target is not None and step1._is_number(r[target])])
        print("  always-guess-{:.2f} : {:.3f} points".format(
            baseline,
            sum(abs(baseline - float(r[target])) for r in test[1:]
                if step1._is_number(r[target])) / max(1, len(test) - 1)))

        print("\nKinds of batch in the cellar:")
        for n, (group, expected) in enumerate(kinds(table), start=1):
            print("  kind {}: {:>4} batches, expect {:.2f}"
                  .format(n, len(group) - 1, expected))
            typical = step1.summary(group)
            notable = ", ".join(
                "{}={:.3g}".format(name, typical[name])
                for name in names[:4] if typical.get(name) is not None)
            print("          typical: {}".format(notable))
    else:
        print(__doc__)
