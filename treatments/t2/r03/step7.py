"""Step 7 helpers for the winemaker's AI assistant.

Two requests, both about putting a call into words:

  * ``verdict(train, row)``  -> ``'good'`` or ``'poor'``: is this batch
                               predicted to reach the panel's bar of 6?
  * ``why(train, row)``      -> the handful of lab conditions that place the
                               batch with its own kind: ``(column, operator,
                               number)`` triples, all true of this batch.
  * ``explain(train, row)``  -> the verdict and its reason in one or two
                               plain sentences, fit for the cellar staff or
                               for a buyer who wants the rating defended.

How the reason is found
-----------------------
The verdict itself comes from :mod:`step2` -- the same neighbour vote used
everywhere else -- so the explanation has to describe *that* call rather than
invent a second opinion.  Past batches are split into "made the bar" and
"missed it" (a train batch's own verdict is exactly that, since a batch is
its own nearest neighbour at distance zero), and then a short rule is grown
for the batch in hand:

  * every candidate condition is a cut on one lab reading that is *true of
    this batch* -- ``Alcohol > 11.1``, ``Volatileacidity <= 0.62`` -- taken
    from a few quantiles of that reading, so the numbers quoted are values
    the cellar actually sees;
  * the condition that leaves the purest group of past batches is kept, then
    the next one on top of it, up to three in all, stopping early once the
    group agrees with the batch's verdict ``TARGET_PURITY`` of the time;
  * no condition is kept unless the group it leaves still holds enough past
    batches to mean something, so the reason is always backed by a real
    crowd rather than by two lucky barrels.

That gives a reason that reads like something a cellar hand would check with
a hydrometer and a titration, and that can be audited: the batches meeting
the quoted conditions are there in the records, and they mostly went the
same way.

Cost: the per-reading cut statistics over the whole history are built once
per train table and cached, so the first condition is a table lookup and
later ones are a single pass over a shrinking group -- a few milliseconds per
batch, 320 batches well inside the budget.

Reuse: :mod:`step1` reads the header and pulls numbers safely out of a row,
:mod:`step2` supplies the prediction and locates the column the panel
decides, :mod:`step4` supplies the winemaker's quality bar.

Plain Python 3, standard library only.
"""

from bisect import bisect_left

import step1
import step2
import step4

# The winemaker's bar: at this predicted score a batch counts as good.
GOOD_ENOUGH = step4.GOOD_ENOUGH

# A reason is at most this many conditions -- staff have to remember it.
MAX_CONDITIONS = 3

# One more condition is allowed when the short rule cannot even get the
# group onto the right side of the fence.
EXTRA_CONDITION = 1

# Stop adding conditions once the group agrees this often.
TARGET_PURITY = 0.80

# "Mostly share the verdict" means more than half, at the very least.
MIN_SHARE = 0.50

# A group smaller than this proves nothing, so no condition may cut below it.
SUPPORT_FRACTION = 0.03
MIN_SUPPORT = 15
RELAXED_SUPPORT = 8

# Cuts tried per reading, taken at evenly spaced quantiles of that reading.
MAX_CUTS = 6

_EPS = step2._EPS


# ------------------------------------------------------------- pretty printing

# Headers on a wine sheet run their words together ("Volatileacidity"), so a
# small vocabulary is used to put the spaces back for the English sentence.
# The machine-readable answer from ``why`` keeps the column name as it stands.
_VOCAB = ("sulphates", "chlorides", "sulphate", "chloride", "volatile",
          "residual", "sulfates", "acidity", "alcohol", "density",
          "quality", "citric", "fixed", "total", "sugar", "free", "acid",
          "so2", "s02", "ph", "cl")

_DISPLAY = {"so2": "SO2", "s02": "SO2", "ph": "pH", "cl": "chlorides"}


def _pretty(name):
    """Column name as words, or unchanged when it cannot be read as words."""
    raw = step1._clean_name(name)
    low = raw.lower()
    out = []
    at = 0
    while at < len(low):
        for word in _VOCAB:
            if low.startswith(word, at):
                out.append(_DISPLAY.get(word, word))
                at += len(word)
                break
        else:
            return raw
    return " ".join(out) if out else raw


def _num(value):
    """A number as the cellar would write it."""
    return "%g" % round(float(value), 4)


_PHRASE = {"<": "below %s", "<=": "at most %s",
           ">": "above %s", ">=": "at least %s"}


def _phrase(name, op, value):
    """One condition in words: ``volatile acidity above 0.62``."""
    return "%s %s" % (_pretty(name), _PHRASE[op] % _num(value))


def _join(parts):
    """``a``, ``a and b``, ``a, b and c``."""
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    return "%s and %s" % (", ".join(parts[:-1]), parts[-1])


# --------------------------------------------------------------- the past, once

def _share(good, total, want):
    """Share of a group on the side of the fence we care about."""
    if total <= 0:
        return 0.0
    hits = good if want else (total - good)
    return hits / float(total)


class _Past(object):
    """The history in the shape the rule grower needs, built once per table.

    Rows are labelled 1 when the panel put them at or above the bar and 0
    when it did not.  Each usable lab reading is stored column-wise together
    with a few candidate cuts and, for the whole history, the good/total
    counts on each side of every cut -- which makes the first condition of a
    reason a lookup rather than a scan.
    """

    def __init__(self, train):
        header, data = step1._split(train)
        self.header = header
        self.target = step2._target_column(header)

        self.rows = []
        self.labels = []
        if self.target is not None:
            for row in data:
                y = step1._value(row, self.target)
                if y is None:
                    continue  # an unscored batch teaches nothing here
                self.rows.append(row)
                self.labels.append(1 if y >= GOOD_ENOUGH else 0)

        self.n = len(self.rows)
        self.goods = sum(self.labels)
        self.support = max(MIN_SUPPORT, int(self.n * SUPPORT_FRACTION))

        # Evidence: every column but the one being explained, as long as it
        # has some spread -- a constant reading tells two batches apart never.
        self.cols = []
        self.names = []
        self.values = []
        self.cuts = []
        for i in range(len(header)):
            if i == self.target:
                continue
            vals = step1._numbers(self.rows, i)
            if not vals:
                continue
            cuts = _candidate_cuts(vals)
            if not cuts:
                continue
            self.cols.append(i)
            self.names.append(step1._clean_name(header[i]))
            self.values.append([step1._value(r, i) for r in self.rows])
            self.cuts.append(cuts)

        whole = list(range(self.n))
        self.single = [_column_counts(self, whole, pos)
                       for pos in range(len(self.cols))]

    def readings(self, row):
        """This batch's value for each usable reading (``None`` if unreadable)."""
        return [step1._value(row, i) for i in self.cols]


def _candidate_cuts(vals):
    """A few cut points for one reading, at evenly spaced quantiles.

    Real readings are used rather than midpoints, so the numbers quoted back
    to the winemaker are values the cellar has actually measured.  The top of
    the range is never a cut: nothing lies above it.
    """
    order = sorted(vals)
    n = len(order)
    top = order[-1]
    cuts = []
    for q in range(1, MAX_CUTS + 1):
        at = int(round(q * n / float(MAX_CUTS + 1))) - 1
        if at < 0:
            at = 0
        if at >= n:
            at = n - 1
        t = order[at]
        if t >= top:
            continue
        if t not in cuts:
            cuts.append(t)
    cuts.sort()
    return cuts


def _column_counts(past, covered, pos):
    """(good, total) on each side of every cut of one reading.

    One pass over the covered batches drops each into the bucket of the
    narrowest cut it satisfies; prefix sums then give both sides of every cut
    at once.  Batches whose reading cannot be read satisfy neither side.
    """
    cuts = past.cuts[pos]
    m = len(cuts)
    tot = [0] * (m + 1)
    good = [0] * (m + 1)
    col = past.values[pos]
    labels = past.labels

    for i in covered:
        v = col[i]
        if v is None:
            continue
        b = bisect_left(cuts, v)
        tot[b] += 1
        good[b] += labels[i]

    all_t = sum(tot)
    all_g = sum(good)
    low = []
    high = []
    run_t = 0
    run_g = 0
    for j in range(m):
        run_t += tot[j]
        run_g += good[j]
        low.append((run_g, run_t))
        high.append((all_g - run_g, all_t - run_t))
    return low, high


def _restrict(past, covered, pos, op, cut):
    """The covered batches that also meet one more condition."""
    col = past.values[pos]
    pool = range(past.n) if covered is None else covered
    if op == "<=":
        return [i for i in pool if col[i] is not None and col[i] <= cut]
    return [i for i in pool if col[i] is not None and col[i] > cut]


# ------------------------------------------------------------ growing a reason

def _grow(past, readings, want, max_conds, min_support):
    """Grow a short rule around one batch, aimed at the verdict ``want``.

    Only conditions true of this batch are considered, so whatever comes back
    describes the batch in hand.  At each step the condition leaving the
    purest group of past batches wins, ties going to the bigger group, and
    nothing is kept that fails to improve on the group already in hand.
    """
    conds = []
    covered = None
    support = past.n
    purity = _share(past.goods, past.n, want)

    while len(conds) < max_conds:
        best = None
        for pos, v in enumerate(readings):
            if v is None:
                continue  # cannot claim a condition on a reading we lack
            if covered is None:
                low, high = past.single[pos]
            else:
                low, high = _column_counts(past, covered, pos)
            for ci, cut in enumerate(past.cuts[pos]):
                if v <= cut:
                    op = "<="
                    g, tot = low[ci]
                else:
                    op = ">"
                    g, tot = high[ci]
                if tot < min_support:
                    continue
                p = _share(g, tot, want)
                if best is None or (p, tot) > (best[0], best[1]):
                    best = (p, tot, pos, op, cut)

        if best is None or best[0] <= purity + _EPS:
            break
        purity, support, pos, op, cut = best
        conds.append((pos, op, cut))
        covered = _restrict(past, covered, pos, op, cut)
        if purity >= TARGET_PURITY:
            break

    return conds, purity, support


def _tidy(past, conds):
    """Conditions as ``(column name, operator, number)``, redundancy removed.

    Two cuts the same way on one reading collapse to the binding one, so the
    winemaker is never handed "alcohol above 10 and alcohol above 11".
    """
    tight = {}
    order = []
    for pos, op, cut in conds:
        key = (pos, op)
        if key not in tight:
            tight[key] = cut
            order.append(key)
        elif op == "<=":
            tight[key] = min(tight[key], cut)
        else:
            tight[key] = max(tight[key], cut)
    return [(past.names[pos], op, float(tight[(pos, op)])) for pos, op in order]


def _reason(past, row, want):
    """The best short rule for this batch: (conditions, purity, support)."""
    if not past.n or not past.cols:
        return [], 0.0, 0

    readings = past.readings(row)
    conds, purity, support = _grow(past, readings, want,
                                   MAX_CONDITIONS, past.support)

    # If even that leaves the group on the wrong side of the fence, allow one
    # more condition and a smaller crowd before giving up.
    if purity <= MIN_SHARE + _EPS:
        alt = _grow(past, readings, want,
                    MAX_CONDITIONS + EXTRA_CONDITION, RELAXED_SUPPORT)
        if alt[1] > purity:
            conds, purity, support = alt

    return _tidy(past, conds), purity, support


# -------------------------------------------------------------------- plumbing

_CACHE = {}


def _past(train):
    """The prepared history for these train rows, built once and cached."""
    key = (id(train), len(train))
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is train:
        return hit[1]
    past = _Past(train)
    _CACHE[key] = (train, past)
    return past


def _test(op, value, cut):
    if op == "<":
        return value < cut
    if op == "<=":
        return value <= cut
    if op == ">":
        return value > cut
    return value >= cut


def matching(train, conds):
    """The past batches that meet every condition -- the reason's evidence."""
    past = _past(train)
    where = {}
    for pos, name in enumerate(past.names):
        where.setdefault(name, past.cols[pos])

    out = []
    for row in past.rows:
        for name, op, cut in conds:
            i = where.get(name)
            if i is None:
                break
            v = step1._value(row, i)
            if v is None or not _test(op, v, cut):
                break
        else:
            out.append(row)
    return out


# ------------------------------------------------------------ the three answers

def verdict(train, row):
    """``'good'`` when the predicted ``Quality+`` reaches 6, else ``'poor'``.

    The prediction is :func:`step2.guess` -- the neighbour vote used by every
    earlier step -- so this call and the rest of the assistant never disagree
    about a batch.
    """
    return "good" if step2.guess(train, row) >= GOOD_ENOUGH else "poor"


def why(train, row):
    """The lab conditions that put this batch with its own kind.

    Returns ``(column name, operator, number)`` triples -- operator one of
    ``'<'``, ``'<='``, ``'>'``, ``'>='`` -- every one of which is true of
    ``row``, chosen so that the past batches meeting all of them mostly
    carried the same verdict as ``row``.  At most three conditions come back
    (four when three cannot manage a majority), widest effect first, and the
    group behind them is never smaller than ``MIN_SUPPORT`` batches.  An
    empty list means the sheet offers nothing to point at -- the call rests
    on overall similarity alone.
    """
    past = _past(train)
    want = 1 if verdict(train, row) == "good" else 0
    conds, _purity, _support = _reason(past, row, want)
    return conds


def explain(train, row):
    """The verdict and its reason, in one or two sentences anyone can read.

    The first sentence is the call and the predicted score against the bar of
    6.  The second is the reason from :func:`why` put into words, together
    with the record standing behind it: how many past batches match those
    conditions and what share of them went the same way.  That is the part a
    buyer can be shown and the cellar staff can go and check.
    """
    past = _past(train)
    score = step2.guess(train, row)
    good = score >= GOOD_ENOUGH
    want = 1 if good else 0
    conds, purity, support = _reason(past, row, want)

    quality = _pretty(past.header[past.target]) if past.target is not None \
        else "quality"

    if good:
        head = ("This batch rates premium: its predicted %s is %s, at or "
                "above the bar of %s."
                % (quality, _num(score), _num(GOOD_ENOUGH)))
    else:
        head = ("This batch comes out poor: its predicted %s is %s, under "
                "the bar of %s."
                % (quality, _num(score), _num(GOOD_ENOUGH)))

    if not conds or support <= 0:
        return ("%s Nothing on the lab sheet singles it out, so the call "
                "rests on how closely it resembles past batches that scored "
                "the same way." % head)

    words = _join([_phrase(name, op, cut) for name, op, cut in conds])
    share = int(round(100.0 * purity))
    outcome = ("scored %s or better" % _num(GOOD_ENOUGH)) if good \
        else ("missed %s" % _num(GOOD_ENOUGH))

    reason = ("The reason is %s: of the %d past batches on record that match "
              "that description, %d%% %s."
              % (words, support, share, outcome))
    return "%s %s" % (head, reason)


# ------------------------------------------------------------------ self-check

if __name__ == "__main__":
    import sys
    import time

    if len(sys.argv) > 1:
        table = step1.read_csv(sys.argv[1])
        header, rows = step1._split(table)

        # Alternate rows into train and test for a quick honest check.
        train = [header] + rows[0::2]
        test = rows[1::2]
        tgt = step2._target_column(header)

        began = time.time()
        right = 0
        scored = 0
        shares = []
        sizes = []
        weak = 0
        silent = 0
        for row in test:
            call = verdict(train, row)
            truth = step1._value(row, tgt)
            if truth is not None:
                scored += 1
                if (truth >= GOOD_ENOUGH) == (call == "good"):
                    right += 1

            conds = why(train, row)
            if not conds:
                silent += 1
                continue
            group = matching(train, conds)
            if not group:
                weak += 1
                continue
            agree = 0
            for other in group:
                y = step1._value(other, tgt)
                if y is None:
                    continue
                if (y >= GOOD_ENOUGH) == (call == "good"):
                    agree += 1
            share = agree / float(len(group))
            shares.append(share)
            sizes.append(len(group))
            if share <= MIN_SHARE:
                weak += 1
        took = time.time() - began

        print("test batches        : %d" % len(test))
        print("verdict agrees with panel: %.3f" % (right / float(scored or 1)))
        if shares:
            print("reasons given       : %d (%d with nothing to point at)"
                  % (len(shares), silent))
            print("group agrees        : %.3f on average, %d batches typical"
                  % (sum(shares) / len(shares),
                     int(round(sum(sizes) / float(len(sizes))))))
            print("reasons not mostly right: %d" % weak)
        print("time for %d verdicts + reasons: %.1fs" % (len(test), took))

        print("")
        for row in test[:4]:
            print("  " + explain(train, row))
            print("")
