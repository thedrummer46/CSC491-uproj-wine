"""Step 4 helpers for the winemaker's AI assistant.

The last two requests, both about the season as it happens:

  * ``worth(model, row)``  -> is this batch, fresh off the line, worth the
                              panel's time?  (predicted ``Quality+`` >= 6)
  * ``learn(model, row)``  -> fold one newly scored batch into what we know,
                              without ever starting over.

The model is deliberately cheap to update.  Everything it knows is kept as
*running totals* -- how many batches, the sum of each reading, the sums of
every pair of readings, the sums of reading-times-score.  One new batch nudges
those totals in a fixed amount of work (no pass over the history, no refit),
and from the totals alone a ridge regression can be read off exactly as if it
had been fitted on the whole season.  That solve is done lazily: once after
new batches have arrived, then reused by every prediction until the next
batch lands, so a block of 320 predictions costs one solve.

On top of the straight-line part sits a small local correction: a bounded,
representative sample of past batches (kept by reservoir sampling, so it stays
fair as the season grows) is consulted for the nearest handful, and their
leftover errors are averaged in.  That lets the model pick up bends the
straight line misses while staying fast.

Rows arrive in the shape used throughout: a list of lists whose first element
is the header row of strings, every later row holding numbers.  Here ``start``
is handed just that header, and ``learn`` is handed one data row at a time
with its goals included.  :mod:`step1` reads the header and pulls numbers
safely out of a row; :mod:`step2` says which column the panel decides and how
many neighbours get a vote.

Plain Python 3, standard library only.
"""

from heapq import nsmallest
from math import sqrt
import random

import step1
import step2

# The winemaker's bar: a batch is worth the panel's time at this score.
GOOD_ENOUGH = 6.0

# Mild regularization on standardized readings: keeps the very first few
# batches from producing wild slopes, costs almost nothing later.
RIDGE = 1e-2

# How many past batches the local correction may remember.  Bounded so that
# predictions stay quick no matter how long the season runs.
STORE_CAP = 300

# How many of those get a vote, and how much of their leftover error is
# believed.  Half: enough to bend the line, not enough to chase noise.
K_NEIGHBOURS = step2.K_NEIGHBOURS
CORRECTION_WEIGHT = 0.5

# No local correction until there is a crowd to average over.
MIN_FOR_CORRECTION = 20

_EPS = step2._EPS


# ------------------------------------------------------------- linear algebra

def _solve(aug, m):
    """Gaussian elimination with partial pivoting; ``None`` if singular.

    ``aug`` is an ``m x (m+1)`` augmented matrix and is consumed in place.
    """
    for col in range(m):
        piv = col
        best = abs(aug[col][col])
        for r in range(col + 1, m):
            v = abs(aug[r][col])
            if v > best:
                piv, best = r, v
        if best <= 1e-12:
            return None
        if piv != col:
            aug[col], aug[piv] = aug[piv], aug[col]
        prow = aug[col]
        inv = 1.0 / prow[col]
        for r in range(col + 1, m):
            rr = aug[r]
            f = rr[col] * inv
            if f:
                for c in range(col, m + 1):
                    rr[c] -= f * prow[c]

    out = [0.0] * m
    for r in range(m - 1, -1, -1):
        rr = aug[r]
        total = rr[m]
        for c in range(r + 1, m):
            total -= rr[c] * out[c]
        out[r] = total / rr[r]
    return out


# ------------------------------------------------------------- the empty model

def start(names):
    """A model that knows only the column names: no batches seen yet.

    Every column except the one the panel decides is treated as evidence
    (``Alcohol-`` included: the lab measures it, so it is on the sheet).
    Readings with no spread sort themselves out at solve time.
    """
    header = [str(n).strip() for n in (names or [])]
    target = step2._target_column(header)
    features = [i for i in range(len(header)) if i != target]
    d = len(features)
    return {
        "header": header,
        "target": target,
        "features": features,
        # running totals -- the whole memory of the straight-line part
        "n": 0,
        "sy": 0.0,
        "syy": 0.0,
        "sx": [0.0] * d,
        "sxy": [0.0] * d,
        "sxx": [[0.0] * d for _ in range(d)],  # upper triangle only
        # bounded sample of past batches, for the local correction
        "store": [],
        "seen": 0,
        "rnd": random.Random(4),
        # lazily solved view of the totals above
        "fit": None,
        "dirty": True,
    }


# ------------------------------------------------------------------- learning

def _raw(model, row):
    """One batch's readings, with anything unreadable filled in as typical."""
    n = model["n"]
    sx = model["sx"]
    out = []
    for pos, i in enumerate(model["features"]):
        v = step1._value(row, i)
        if v is None:
            v = sx[pos] / n if n else 0.0
        out.append(v)
    return out


def learn(model, row):
    """Fold one freshly scored batch into the model and hand it back.

    The running totals are nudged in place -- the work done here depends only
    on how many readings a sheet has, never on how many batches came before,
    so nothing is refitted.  A row whose ``Quality+`` cannot be read teaches
    nothing and is ignored.  The same model object is returned (mutated), so
    ``model = learn(model, row)`` and a bare ``learn(model, row)`` behave
    alike.
    """
    target = model["target"]
    y = step1._value(row, target) if target is not None else None
    if y is None:
        return model

    x = _raw(model, row)
    d = len(x)

    model["n"] += 1
    model["sy"] += y
    model["syy"] += y * y

    sx = model["sx"]
    sxy = model["sxy"]
    sxx = model["sxx"]
    for a in range(d):
        xa = x[a]
        sx[a] += xa
        sxy[a] += xa * y
        rowa = sxx[a]
        for b in range(a, d):
            rowa[b] += xa * x[b]

    # Reservoir sampling: the kept sample stays a fair picture of the season.
    model["seen"] += 1
    store = model["store"]
    if len(store) < STORE_CAP:
        store.append((x, y))
    else:
        j = model["rnd"].randrange(model["seen"])
        if j < STORE_CAP:
            store[j] = (x, y)

    model["dirty"] = True
    return model


# -------------------------------------------------------- reading off the fit

def _fit(model):
    """The solved view of the running totals, rebuilt only when stale.

    Centred, standardized ridge regression straight from the sums, plus the
    leftover error of each remembered batch for the local correction.
    """
    if not model["dirty"] and model["fit"] is not None:
        return model["fit"]

    d = len(model["features"])
    n = model["n"]

    if n == 0:
        fit = {"mean": 0.0, "mu": [0.0] * d, "sd": [0.0] * d,
               "w": [0.0] * d, "pairs": []}
        model["fit"] = fit
        model["dirty"] = False
        return fit

    mu = [s / n for s in model["sx"]]
    muy = model["sy"] / n

    # Centred scatter matrix, from the raw cross-product sums.
    sxx = model["sxx"]
    cov = [[0.0] * d for _ in range(d)]
    for a in range(d):
        for b in range(a, d):
            v = sxx[a][b] - n * mu[a] * mu[b]
            cov[a][b] = v
            cov[b][a] = v

    sd = []
    for a in range(d):
        var = cov[a][a] / n
        sd.append(sqrt(var) if var > _EPS else 0.0)

    live = [a for a in range(d) if sd[a] > 0.0]
    w = [0.0] * d
    if n > 1 and live:
        m = len(live)
        aug = [[0.0] * (m + 1) for _ in range(m)]
        sxy = model["sxy"]
        for p, a in enumerate(live):
            arow = aug[p]
            for q, b in enumerate(live):
                arow[q] = cov[a][b] / (n * sd[a] * sd[b])
            arow[p] += RIDGE
            arow[m] = (sxy[a] - n * mu[a] * muy) / (n * sd[a])
        sol = _solve(aug, m)
        if sol is not None:
            for p, a in enumerate(live):
                w[a] = sol[p]

    # Remembered batches, standardized once, with what the line gets wrong.
    pairs = []
    for x, y in model["store"]:
        vec = []
        for a in range(d):
            s = sd[a]
            vec.append((x[a] - mu[a]) / s if s else 0.0)
        pred = muy
        for a in range(d):
            wa = w[a]
            if wa:
                pred += wa * vec[a]
        pairs.append((tuple(vec), y - pred))

    fit = {"mean": muy, "mu": mu, "sd": sd, "w": w, "pairs": pairs}
    model["fit"] = fit
    model["dirty"] = False
    return fit


def _scaled(fit, model, row):
    """One batch as standardized readings (missing ones sit at typical)."""
    mu = fit["mu"]
    sd = fit["sd"]
    out = []
    for pos, i in enumerate(model["features"]):
        s = sd[pos]
        if not s:
            out.append(0.0)
            continue
        v = step1._value(row, i)
        out.append(0.0 if v is None else (v - mu[pos]) / s)
    return out


# ----------------------------------------------------------------- prediction

def predict(model, row):
    """Predicted ``Quality+`` for one batch, from the season so far.

    A straight line through the readings seen to date, nudged by the leftover
    errors of the nearest remembered batches.  Before any batch has been
    learned there is nothing to go on and ``0.0`` comes back; after one batch
    the answer is simply that batch's score.
    """
    fit = _fit(model)
    if model["n"] == 0:
        return 0.0

    vec = _scaled(fit, model, row)
    w = fit["w"]
    pred = fit["mean"]
    for a, wa in enumerate(w):
        if wa:
            pred += wa * vec[a]

    pairs = fit["pairs"]
    if len(pairs) >= MIN_FOR_CORRECTION:
        far = []
        for v, resid in pairs:
            total = 0.0
            for p, q in zip(v, vec):
                e = p - q
                total += e * e
            far.append((total, resid))

        k = min(K_NEIGHBOURS, len(far))
        near = nsmallest(k, far, key=lambda t: t[0])

        exact = [r for dsq, r in near if dsq <= _EPS]
        if exact:
            fix = sum(exact) / len(exact)
        else:
            total_w = 0.0
            total = 0.0
            for dsq, resid in near:
                weight = 1.0 / dsq
                total += weight * resid
                total_w += weight
            fix = total / total_w if total_w > 0.0 else 0.0
        pred += CORRECTION_WEIGHT * fix

    return float(pred)


def worth(model, row):
    """True when this batch looks worth sending to the panel.

    The bar is a predicted ``Quality+`` of 6 or more.  A model that has seen
    nothing yet has no grounds to recommend anything, so it says no.
    """
    return bool(predict(model, row) >= GOOD_ENOUGH)


# ------------------------------------------------------------------ self-check

if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.read_csv(sys.argv[1])
        header, rows = step1._split(table)
        tgt = step2._target_column(header)

        # Alternate rows into train and test for a quick honest check.
        train = rows[0::2]
        test = rows[1::2]

        began = time.time()
        model = start(header)
        checkpoints = []
        for count, row in enumerate(train, 1):
            learn(model, row)
            if count % 100 == 0 or count == len(train):
                right = 0
                scored = 0
                sent = 0
                good_sent = 0
                for t in test:
                    truth = step1._value(t, tgt)
                    if truth is None:
                        continue
                    scored += 1
                    guess = predict(model, t)
                    if int(guess + 0.5) == int(truth + 0.5):
                        right += 1
                    if worth(model, t):
                        sent += 1
                        if truth >= GOOD_ENOUGH:
                            good_sent += 1
                checkpoints.append((count, right / float(scored or 1),
                                    sent, good_sent))
        elapsed = time.time() - began

        print("learned on %d batches, tested on %d" % (len(train), len(test)))
        print("%-10s %-10s %s" % ("seen", "accuracy", "sent to panel"))
        for count, acc, sent, good in checkpoints:
            share = (100.0 * good / sent) if sent else 0.0
            print("%-10d %-10.3f %d  (%.0f%% really good)"
                  % (count, acc, sent, share))
        print("\ntotal time: %.1fs" % elapsed)
