"""Step 7: say why -- in words the cellar staff and a buyer will both accept.

Data layout (the same as steps 1-6):

    rows[0]  -> header, a list of column-name strings
    rows[1:] -> one list of numbers per batch

A column name ending in ``+`` is a goal to maximise, one ending in ``-`` a
goal to minimise; every other column is a plain lab reading.

Three requests are answered:

* ``verdict(train, row)`` -- ``'good'`` or ``'poor'``: good when the batch's
  predicted ``Quality+`` is 6 or more, the winemaker's own line.
* ``why(train, row)``     -- the handful of conditions on the batch's own
  readings that put it where it is: ``[(column name, operator, number), ...]``
  with the operator one of ``'<'``, ``'<='``, ``'>'``, ``'>='``.  Every
  condition is true of this batch, and the past batches that meet all of them
  mostly ended up with the same verdict.
* ``explain(train, row)`` -- the verdict and that reason as one or two plain
  sentences, with the supporting count, so it can be read out to staff or
  quoted to a buyer.

Why a rule and not a weight
---------------------------
The score itself comes from step 2, so step 7 can never disagree with the
rest of the assistant about whether a batch is good.  What step 7 adds is a
*reason of the right shape*: cellar staff act on thresholds ("volatile
acidity is above 0.6"), not on regression coefficients, and a buyer wants a
claim that can be checked against the cellar's own records.  So the reason is
a short conjunction of threshold conditions, grown greedily:

1. Start with the whole scored history.
2. Of every threshold that *this batch satisfies* (so the reason is always
   true of the batch in front of you), add the one that leaves the matching
   past batches most uniformly on the side of this batch's verdict, provided
   enough of them still match to mean anything (``MIN_SUPPORT_*``).
3. Stop at three conditions, or as soon as the match is already clean
   (``TARGET_PURITY``), or when another condition would not buy a real
   improvement -- a short reason that holds is worth more than a long one.

Thresholds are taken from the deciles of each reading across the cellar and
rounded to a readable number of decimals *before* anything is counted, so the
number quoted is exactly the number that was tested.

Honesty
-------
A batch's own ``Quality+`` is never read: it is the thing being explained and
is unknown for a new batch, so it is excluded from the conditions as well.
The other goal (``Alcohol-``) *is* allowed, because it is a lab reading taken
before the panel sits, step 2 predicts from it, and it is a fair thing to
quote a buyer; set ``USE_OTHER_GOALS = False`` to restrict the reasons to the
plain bench readings alone.  The "mostly share this verdict" claim is checked
against the panel's real past verdicts, which is what makes it defensible.

Cost
----
One cached build per ``train`` list: the deciles of each reading and one bin
index per batch per reading.  Each ``why`` is then a greedy walk of at most
three rounds, and each round is one pass over the still-matching batches
(a few thousand integer increments) plus a prefix sweep over ~11 readings x
10 bins -- a couple of milliseconds, so all 320 test batches cost under a
second on top of step 2's own predictions.  A whole train/test split lands
well inside the budget.
"""

import bisect
import math

import step2

#: A batch is good at this predicted ``Quality+`` or better.
GOOD_AT = 6.0

MAXIMISE = "+"
MINIMISE = "-"

#: Allow the other goal columns (e.g. ``Alcohol-``) in the reasons -- see above.
USE_OTHER_GOALS = True

#: Thresholds offered per reading: the interior deciles of the cellar.
BINS = 10

#: A reason is at most this many conditions; staff will not act on more.
MAX_CONDITIONS = 3

#: Past batches that must still match for a condition to be worth adding.
MIN_SUPPORT_FRACTION = 0.02
MIN_SUPPORT_ABS = 12

#: Stop adding conditions once the match is this clean, and never add one
#: that buys less than ``MIN_GAIN`` of extra agreement.
TARGET_PURITY = 0.90
MIN_GAIN = 0.01

#: If the first attempt cannot reach this much agreement, try again allowing
#: a narrower (but still reportable) group and one more condition.
RESCUE_PURITY = 0.60
RESCUE_SUPPORT = 5
RESCUE_CONDITIONS = 4

#: Readable names for the sentences in ``explain`` (``why`` always returns the
#: header's own spelling, so the caller can match columns up).
FRIENDLY = {
    "fixedacidity": "fixed acidity",
    "volatileacidity": "volatile acidity",
    "citricacid": "citric acid",
    "residualsugar": "residual sugar",
    "cl": "chloride",
    "chlorides": "chloride",
    "freeso2": "free SO2",
    "frees02": "free SO2",
    "totalso2": "total SO2",
    "totals02": "total SO2",
    "density": "density",
    "ph": "pH",
    "sulphates": "sulphates",
    "alcohol": "alcohol",
    "quality": "quality",
}

#: Words for the operators, so the sentences read like a cellar note.
WORDS = {"<": "under", "<=": "at most", ">": "over", ">=": "at least"}

_TINY = 1e-12
_EPS = 1e-9


# ---------------------------------------------------------------- helpers


def _split(rows):
    """Return ``(header, data)`` with the header as plain strings."""
    if not rows:
        return [], []
    header = [str(name) for name in rows[0]]
    data = [row for row in rows[1:] if row is not None]
    return header, data


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return 0.0
    middle = n // 2
    if n % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _decimals(spread):
    """How many decimals a threshold on a reading of this spread needs.

    Density moves in the fourth decimal and free SO2 in whole units; one
    fixed precision would either be unreadable or throw a reading away.
    """
    if spread <= _TINY:
        return 3
    unit = spread / 200.0
    if unit >= 1.0:
        return 0
    return int(min(6, math.ceil(-math.log10(unit))))


def _number(value):
    """A threshold or reading written the way it would be on a cellar sheet."""
    value = float(value)
    if abs(value - round(value)) < 1e-9 and abs(value) < 1e6:
        return "%d" % int(round(value))
    text = "%.6f" % value
    text = text.rstrip("0").rstrip(".")
    return text if text not in ("", "-") else "0"


def _friendly(name):
    """A readable version of a column name, for the sentences only."""
    clean = str(name).strip()
    while clean and clean[-1] in (MAXIMISE, MINIMISE):
        clean = clean[:-1].strip()
    key = clean.lower().replace(" ", "").replace("_", "").replace("-", "")
    if key in FRIENDLY:
        return FRIENDLY[key]
    # Fall back to splitting a run-together header: "FreeSugar" -> "Free Sugar".
    out = []
    for i, ch in enumerate(clean):
        if i and ch.isupper() and not clean[i - 1].isupper() and clean[i - 1] != " ":
            out.append(" ")
        out.append(ch)
    return "".join(out) if out else "this reading"


# ------------------------------------------------------------- the rule base


class _Rules(object):
    """Everything step 7 learns from one ``train`` list, built once.

    Reuses step 2's reading of the header (which column the panel score is)
    and of a single cell, so the verdict being explained is the verdict the
    rest of the assistant would give.
    """

    def __init__(self, train):
        self.train = train  # keeps the list alive, so id() stays meaningful
        self.scores = {}    # predicted quality, memoised per lab sheet
        self._cache = {}    # grown reasons, memoised per (verdict, lab sheet)
        header, data = _split(train)
        self.header = header
        self.target = step2._target_index(header) if header else None
        self.columns = []
        self.index_of = {}
        self.good_share = 0.0
        self.ready = False

        if self.target is None:
            return  # no panel score on the sheet: nothing to explain

        # Only batches the panel has actually scored can back a claim up.
        kept, labels = [], []
        for row in data:
            score = step2._value(row, self.target)
            if score is None:
                continue
            kept.append(row)
            labels.append(1 if score >= GOOD_AT - _EPS else 0)
        if not kept:
            return

        self.labels = labels
        self.n = len(kept)
        self.good_share = sum(labels) / float(self.n)
        self.columns = self._candidate_columns(header)
        if not self.columns:
            return

        for index in self.columns:
            self.index_of[header[index]] = index

        # Deciles per reading, rounded once, then one bin index per batch.
        self.edges = []
        self.bins = []
        for index in self.columns:
            values = [step2._value(row, index) for row in kept]
            seen = [v for v in values if v is not None]
            edges = self._edges(seen)
            fill = _median(seen) if seen else 0.0
            self.edges.append(edges)
            self.bins.append(
                [
                    bisect.bisect_right(edges, v if v is not None else fill)
                    for v in values
                ]
            )

        self.offsets = []
        size = 0
        for edges in self.edges:
            self.offsets.append(size)
            size += len(edges) + 1
        self.size = size

        d = len(self.columns)
        self.codes = [
            tuple(self.offsets[a] + self.bins[a][i] for a in range(d))
            for i in range(self.n)
        ]
        self.all_rows = list(range(self.n))
        self.support_floor = max(MIN_SUPPORT_ABS, int(self.n * MIN_SUPPORT_FRACTION))
        self.ready = True

    # ------------------------------------------------------------ the sheet

    def _candidate_columns(self, header):
        """Columns a reason may cite: never the panel score itself."""
        plain, goals = [], []
        for i, name in enumerate(header):
            if i == self.target:
                continue
            clean = name.strip()
            if clean.endswith(MAXIMISE) or clean.endswith(MINIMISE):
                goals.append(i)
            else:
                plain.append(i)
        if USE_OTHER_GOALS:
            return sorted(plain + goals)
        return plain

    def _edges(self, values):
        """Interior deciles of one reading, rounded and strictly increasing.

        Rounding happens here, before any batch is counted, so the number a
        condition quotes is exactly the number that was tested -- a threshold
        tidied up afterwards would no longer describe the group it came from.
        """
        if len(values) < 2:
            return []
        ordered = sorted(values)
        low, high = ordered[0], ordered[-1]
        if high - low <= _TINY:
            return []  # a reading that never varies can explain nothing
        places = _decimals(high - low)
        out = []
        for i in range(1, BINS):
            raw = ordered[int(i * len(ordered) / BINS)]
            cut = round(raw, places)
            if cut <= low + _TINY or cut > high:
                continue  # a cut outside the data splits nothing
            if out and cut <= out[-1] + _TINY:
                continue
            out.append(cut)
        return out

    def _row_bins(self, row):
        """``(value, bin)`` per citable reading for one batch, ``None`` if unread."""
        out = []
        for a, index in enumerate(self.columns):
            value = step2._value(row, index)
            if value is None:
                out.append(None)
            else:
                out.append((value, bisect.bisect_right(self.edges[a], value)))
        return out

    # ----------------------------------------------------- growing a reason

    def _grow(self, target, row_bins, floor, max_conditions):
        """Greedily add conditions this batch satisfies; purest group wins.

        Returns ``(conditions, matched, hits, purity)``: the conditions in the
        order they were added (most telling first), how many past batches meet
        them all, how many of those share ``target``, and that share.

        Each round tallies the still-matching batches into the decile bins of
        every reading at once, then sweeps the bins as a running prefix, so
        all ~100 candidate thresholds are costed in one pass over the group.
        """
        labels = self.labels
        codes = self.codes
        rows = self.all_rows
        total = len(rows)
        hits = sum(1 for i in rows if labels[i] == target)
        purity = hits / float(total) if total else 0.0
        conditions = []
        used = set()
        d = len(self.columns)
        current = rows

        while len(conditions) < max_conditions:
            if conditions and purity >= TARGET_PURITY:
                break  # already a clean reason; more conditions only confuse

            tot = [0] * self.size
            good = [0] * self.size
            total_good = 0
            for i in current:
                if labels[i]:
                    total_good += 1
                    for c in codes[i]:
                        tot[c] += 1
                        good[c] += 1
                else:
                    for c in codes[i]:
                        tot[c] += 1
            total = len(current)

            best = None
            for a in range(d):
                item = row_bins[a]
                if item is None:
                    continue  # this batch has no reading here to cite
                edges = self.edges[a]
                if not edges:
                    continue
                own_bin = item[1]
                off = self.offsets[a]
                run_tot = 0
                run_good = 0
                for j in range(len(edges)):
                    run_tot += tot[off + j]
                    run_good += good[off + j]
                    # Only the side this batch falls on can be part of its reason.
                    if own_bin <= j:
                        op = "<"
                        n_sub = run_tot
                        g_sub = run_good
                    else:
                        op = ">="
                        n_sub = total - run_tot
                        g_sub = total_good - run_good
                    if n_sub < floor or (op, a) in used:
                        continue
                    hit = g_sub if target else n_sub - g_sub
                    share = hit / float(n_sub)
                    key = (share, n_sub)  # cleanest first, then best supported
                    if best is None or key > best[0]:
                        best = (key, a, j, op, n_sub, hit)

            if best is None:
                break
            (share, _support), a, j, op, n_sub, hit = best
            if conditions and share < purity + MIN_GAIN:
                break  # nothing left worth saying

            bins_a = self.bins[a]
            if op == "<":
                current = [i for i in current if bins_a[i] <= j]
            else:
                current = [i for i in current if bins_a[i] >= j + 1]
            conditions.append((self.header[self.columns[a]], op, self.edges[a][j]))
            used.add((op, a))
            purity = share
            hits = hit
            total = n_sub

        return conditions, total, hits, purity

    def analyse(self, row, target):
        """The reason for one batch, memoised by its lab sheet.

        ``why`` and ``explain`` ask the same question about the same batch, so
        the walk is done once.
        """
        key = None
        try:
            key = (target, tuple(row))
        except TypeError:
            key = None
        if key is not None:
            got = self._cache.get(key)
            if got is not None:
                return got

        row_bins = self._row_bins(row)
        result = self._grow(target, row_bins, self.support_floor, MAX_CONDITIONS)
        if result[3] < RESCUE_PURITY:
            # A batch can sit in a corner of the cellar that the wide groups
            # cannot separate; allow a tighter group and one more condition
            # rather than hand back a reason that does not hold up.
            floor = max(RESCUE_SUPPORT, int(self.n * 0.005))
            alternative = self._grow(target, row_bins, floor, RESCUE_CONDITIONS)
            if alternative[3] > result[3] + _TINY:
                result = alternative

        if key is not None:
            self._cache[key] = result
        return result


# ------------------------------------------------------- one-slot cache


_CACHED = None


def _rules(train):
    """Build (or reuse) the rule base for ``train``.

    Cached against the list's identity, exactly as the earlier steps cache
    theirs; holding a reference keeps that identity from being recycled.
    """
    global _CACHED
    if _CACHED is not None and _CACHED.train is train and len(_CACHED.train) == len(train):
        return _CACHED
    _CACHED = _Rules(train)
    return _CACHED


def _score(train, row):
    """Predicted ``Quality+`` for one batch, memoised by its lab sheet."""
    rules = _rules(train)
    key = None
    try:
        key = tuple(row)
    except TypeError:
        key = None
    if key is not None and key in rules.scores:
        return rules.scores[key]
    value = float(step2.guess(train, row))
    if key is not None:
        rules.scores[key] = value
    return value


def _phrase(rules, row, condition):
    """One condition as cellar English: "volatile acidity 0.84, at least 0.64"."""
    name, op, threshold = condition
    index = rules.index_of.get(name)
    value = step2._value(row, index) if index is not None else None
    label = _friendly(name)
    word = WORDS.get(op, op)
    if value is None:
        return "%s %s %s" % (label, word, _number(threshold))
    return "%s %s, %s %s" % (label, _number(value), word, _number(threshold))


# ---------------------------------------------------------------- answers


def verdict(train, row):
    """``'good'`` if this batch's predicted ``Quality+`` is 6 or more, else ``'poor'``.

    The score is step 2's, so the verdict here and the score elsewhere in the
    assistant are always the same number.  The batch's own panel score, if the
    sheet happens to carry one, is never consulted.
    """
    if row is None:
        return "poor"
    return "good" if _score(train, row) >= GOOD_AT - _EPS else "poor"


def why(train, row):
    """Conditions on this batch's readings that put it on the side it is on.

    Returns ``[(column name, operator, number), ...]``, most telling first.
    Every condition is true of ``row``, and the past batches that meet all of
    them mostly carry the same verdict as ``row`` -- checked against the
    panel's real scores, which is what makes the reason defensible rather than
    merely plausible.  The panel score itself never appears as a condition.
    """
    if row is None:
        return []
    rules = _rules(train)
    if not rules.ready:
        return []
    target = 1 if verdict(train, row) == "good" else 0
    conditions = rules.analyse(row, target)[0]
    return [(name, op, float(threshold)) for name, op, threshold in conditions]


def explain(train, row):
    """The verdict and its reason, in one or two sentences anyone can use.

    For a flagged batch this is what to tell the cellar: the readings that
    put it there, and how the matching past batches turned out.  For a premium
    batch it is the same thing read the other way -- a short claim, with the
    count from the cellar's own records behind it, that a buyer can check.
    """
    if row is None:
        return "No batch was given, so there is nothing to explain."

    rules = _rules(train)
    score = _score(train, row)
    good = score >= GOOD_AT - _EPS

    if not rules.ready:
        return (
            "There are no scored batches on file to compare this one against, "
            "so the assistant cannot stand behind a verdict yet."
        )

    if good:
        opening = (
            "Premium: the panel should score this batch about %s, at or above the "
            "%s a good batch needs." % ("%.1f" % score, _number(GOOD_AT))
        )
    else:
        opening = (
            "Poor: the panel should score this batch about %s, under the %s a good "
            "batch needs." % ("%.1f" % score, _number(GOOD_AT))
        )

    conditions, matched, hits, purity = rules.analyse(row, 1 if good else 0)
    if not conditions:
        return (
            opening
            + " Nothing in its lab readings sets it apart from the rest of the "
            "cellar, so the call rests on the readings taken together rather "
            "than on any one of them."
        )

    joined = "; ".join(_phrase(rules, row, c) for c in conditions)
    share = int(round(100.0 * purity))
    outcome = "scored %s or better" % _number(GOOD_AT) if good else "came back poor"

    if purity >= 0.5:
        reason = (
            "The reason is %s -- of the %d past batches that read like that, %d "
            "(%d%%) %s." % (joined, matched, hits, share, outcome)
        )
    else:
        reason = (
            "The readings behind it are %s, though only %d of the %d past batches "
            "that read like that (%d%%) %s, so treat this one as a borderline "
            "call." % (joined, hits, matched, share, outcome)
        )
    return opening + " " + reason
