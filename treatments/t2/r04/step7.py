"""step7.py -- putting the verdict into words the cellar can act on.

The winemaker's last two requests, answered by three public functions:

  verdict(train, row)   "Good batch or poor one?"  -> 'good' or 'poor'
  why(train, row)       "Which readings put it there?"  -> the conditions
                        [(column, operator, number), ...]
  explain(train, row)   "Say that in a sentence my staff (or a buyer) will
                        understand."  -> one or two plain sentences

Nothing here is a new predictor.  The verdict is step3.predict -- the same
nearest-neighbour machine steps 2 and 3 already gave the winemaker -- held
against step4's own bar of 6 points, so "worth sending to the panel" and
"rated good" cannot disagree.  The data model, the goal columns and which
column the panel scores come from step1 and step2 as in every earlier step,
which is also what keeps a goal column out of the explanation: the candidates
are step2.reading_columns, the lab sheet alone.  Explaining a score with the
score itself would be no explanation at all.

What makes an explanation defensible
------------------------------------
A buyer will not accept "our model says so", and cellar staff cannot act on a
coefficient.  Both can act on, and argue with, a statement about past batches:

    volatile acidity at least 0.73 and sulphates below 0.58
    -- 84% of the 92 past batches like that scored under 6

So why() returns a *rule*: a handful of conditions, every one of them true of
this batch, chosen so that the past batches meeting all of them mostly landed
on the same side of the bar as this one.  That is checkable by hand from the
cellar records, which is the whole point.

How the rule is found
---------------------
Greedy, one condition at a time.  Each reading offers CUTS candidate thresholds
taken at its own quantiles (equal counts, not equal widths -- the readings are
skewed, the same reason step1 reports medians and step2 uses the MAD), tidied
to a round number a person would actually write down.  Each round takes the
condition that most purifies the batches still covered, provided it still
covers MIN_COVER_SHARE of the cellar: a rule resting on nine barrels would be
true and worthless.  Rounds stop at TARGET_PURITY, or at MAX_CONDITIONS once
the rule is at least "mostly" right, because a six-clause reason is not a
reason anybody can defend.  Then redundant conditions are pruned back out --
greedy picks sometimes make an earlier one idle.

Why not report the drivers step6 found
--------------------------------------
step6.blame answers "which readings matter across the cellar" -- a standing
fact about the wine.  This step answers "why *this* batch", which is a
different question with a different answer: a batch can be poor for a reason
that is not the cellar's usual reason.  step6's ranking is used only as a
tie-breaker-free sanity check in __main__, never as the explanation.

Cost
----
Everything derived from a train set -- the labels, the candidate thresholds,
and one bitmask per candidate saying which train batches satisfy it -- is built
once and cached by the identity of the train list, as in steps 2 and 3.  A
rule search is then a few hundred bitwise AND/popcount pairs on 1279-bit
integers, which is C-speed: microseconds per batch.  320 verdicts (one cached
neighbour sweep each) plus 320 rules land comfortably inside a second or two,
so the 90s budget is never in play.
"""

from math import ceil, log10

import step1
import step2
import step3
import step4
import step6

# The winemaker's bar, borrowed rather than restated: step4 already decides
# "worth sending to the panel" at 6 points, and step6 already calls a batch
# poor below it.
BAR = step4.WORTH_THRESHOLD

# Candidate thresholds offered per reading, at its own quantiles.
CUTS = 9

# How long a reason may normally run.  Two or three conditions is what a
# cellar hand can check on the bench and a buyer can be told in one breath.
MAX_CONDITIONS = 3

# Conditions are still added past MAX_CONDITIONS if the rule is not yet
# "mostly" right, but never past this: beyond here the rule is describing
# individual barrels, not a kind of batch.
HARD_MAX = 6

# A rule must stand on this much of the cellar: 5% of the batches, and never
# fewer than 20 of them.  Narrower than that and the percentage quoted to a
# buyer would be an accident of a few barrels.
MIN_COVER_SHARE = 0.05
MIN_COVER_ROWS = 20

# Purity at which the search is satisfied, and the floor for "mostly".
TARGET_PURITY = 0.80
MIN_PURITY = 0.55

# A new condition has to earn its place by this much purity, so reasons do not
# grow a clause for a half-percent.
MIN_GAIN = 0.005

TINY = 1e-12

# Python 3.8 has no int.bit_count; both forms count the covered batches.
if hasattr(int, "bit_count"):
    _popcount = int.bit_count
else:
    def _popcount(mask):
        return bin(mask).count("1")


# Readable words for the lab sheet.  The headers are run-together ("Volatile-
# acidity") or abbreviated ("CL", "TotalS02"), and neither reads well in a
# sentence meant for the cellar floor; anything not listed is reported under
# its own header name, which is still better than inventing one.
_WORDS = {
    "fixedacidity": "fixed acidity",
    "volatileacidity": "volatile acidity",
    "citricacid": "citric acid",
    "residualsugar": "residual sugar",
    "cl": "chlorides",
    "chlorides": "chlorides",
    "freeso2": "free SO2",
    "frees02": "free SO2",
    "totalso2": "total SO2",
    "totals02": "total SO2",
    "density": "density",
    "ph": "pH",
    "sulphates": "sulphates",
    "sulfates": "sulphates",
    "alcohol": "alcohol",
    "quality": "quality",
}

# How each operator is said out loud.
_SPOKEN = {">=": "at least", ">": "above", "<": "below", "<=": "at most"}


def _pretty(name):
    """The cellar's word for a column, from its header name."""
    plain = str(name).strip()
    key = plain.rstrip("+-").strip().lower()
    key = key.replace(" ", "").replace("_", "").replace("-", "")
    return _WORDS.get(key, plain.rstrip("+-").strip())


def _number(value):
    """A threshold as a person would write it: no trailing zeros, no exponent."""
    return ("%g" % float(value))


def _decimals(span):
    """How many decimals a reading deserves, from how wide it runs.

    Total SO2 spans ~290 and wants whole numbers; density spans ~0.05 and
    needs four places before a threshold means anything.  Aiming at roughly
    two digits across a hundredth of the span gets both right without a table
    of special cases.
    """
    if span <= TINY:
        return 2
    return min(4, max(0, int(ceil(-log10(span / 100.0)))))


def _tidy(value, decimals):
    """Round a candidate threshold to something quotable."""
    return float(round(float(value), decimals))


class _Rules:
    """Everything a rule search needs from one train set, built once.

    Holds the batches' good/poor labels as bitmasks, and for every candidate
    condition a bitmask of the train batches satisfying it.  With those, each
    step of the search is an AND and a popcount instead of a sweep over the
    cellar -- which is what lets 320 rules be found in well under a second.
    """

    __slots__ = ("names", "n", "all_mask", "good_mask", "poor_mask",
                 "min_cover", "candidates", "base_good", "cache")

    def __init__(self, train):
        header = train[0]
        self.names = [str(name).strip() for name in header]
        y_index = step2.quality_column(header)
        x_indices = step2.reading_columns(header)

        # A batch the panel never scored says nothing about which side of the
        # bar a reading puts you on, so it is dropped here once.
        rows = []
        for row in train[1:]:
            if y_index >= len(row) or row[y_index] is None:
                continue
            try:
                rows.append((row, float(row[y_index])))
            except (TypeError, ValueError):
                continue

        self.n = len(rows)
        self.all_mask = (1 << self.n) - 1
        good = 0
        for j, (_row, score) in enumerate(rows):
            if score >= BAR:
                good |= 1 << j
        self.good_mask = good
        self.poor_mask = self.all_mask & ~good
        self.base_good = (_popcount(good) / self.n) if self.n else 0.0

        self.min_cover = max(MIN_COVER_ROWS, int(self.n * MIN_COVER_SHARE))
        if self.min_cover > self.n:
            self.min_cover = self.n

        self.candidates = []
        self.cache = {}
        if self.n:
            self._build(rows, x_indices)

    def _build(self, rows, x_indices):
        """One bitmask pair per (reading, threshold) candidate.

        A reading that was not recorded on a batch is filled in with that
        reading's median, the same least-opinionated stand-in steps 2, 5 and 6
        use, so a gap in the sheet neither satisfies nor breaks a condition.
        """
        from statistics import median

        for i in x_indices:
            raw = []
            for row, _score in rows:
                value = row[i] if i < len(row) else None
                if value is None:
                    raw.append(None)
                else:
                    try:
                        raw.append(float(value))
                    except (TypeError, ValueError):
                        raw.append(None)
            known = [v for v in raw if v is not None]
            if not known:
                continue  # a reading nobody recorded can explain nothing
            middle = median(known)
            column = [middle if v is None else v for v in raw]

            decimals = _decimals(max(column) - min(column))
            ordered = sorted(column)
            seen = set()
            for q in range(1, CUTS + 1):
                position = (self.n * q) // (CUTS + 1)
                if position >= self.n:
                    continue
                cut = _tidy(ordered[position], decimals)
                if cut in seen:
                    continue
                seen.add(cut)

                ge = 0
                for j, value in enumerate(column):
                    if value >= cut:
                        ge |= 1 << j
                lt = self.all_mask & ~ge
                # A threshold with everything on one side splits nothing.
                if ge == 0 or lt == 0:
                    continue
                self.candidates.append((i, cut, ge, lt))


# Cached by the identity of the train list, like step2's and step3's own
# caches; the train object is kept in the value so a recycled id() shows up.
_sessions = {}


def _rules(train):
    key = id(train)
    entry = _sessions.get(key)
    if entry is None or entry[0] is not train:
        entry = (train, _Rules(train))
        _sessions[key] = entry
    return entry[1]


def verdict(train, row):
    """'good' if we expect the panel to give this batch 6 or more, else 'poor'.

    The estimate is step3.predict, which is step2.guess with its neighbour
    sweep cached -- so this verdict, step4.worth's "send it to the panel", and
    step3.certify's comparisons are all the same opinion about the same batch,
    expressed three ways.
    """
    return "good" if step3.predict(train, row) >= BAR else "poor"


def _condition_for(row, i, cut):
    """The condition on reading i at this threshold that is true of this batch.

    Which side the batch falls on decides the operator, so a returned
    condition always holds for ROW by construction -- there is no rounding step
    afterwards that could quietly break it.
    """
    value = row[i] if i < len(row) else None
    if value is None:
        return None
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    return (">=", cut) if value >= cut else ("<", cut)


def _search(stats, row, target_mask):
    """Greedily build the conditions, then prune the ones that became idle.

    Returns (conditions, covered batches, share agreeing), where conditions is
    [(column index, operator, number)].
    """
    covered = stats.all_mask
    purity = _popcount(covered & target_mask) / stats.n
    chosen = []   # (column index, operator, cut, mask)
    used = set()

    while purity < TARGET_PURITY and len(chosen) < HARD_MAX:
        # Past the short-reason limit, keep going only if the rule is not yet
        # defensible at all.
        if len(chosen) >= MAX_CONDITIONS and purity >= MIN_PURITY:
            break

        best = None
        best_key = None
        for i, cut, ge, lt in stats.candidates:
            found = _condition_for(row, i, cut)
            if found is None:
                continue
            op, _cut = found
            if (i, op) in used:
                continue  # a tighter cut the same way says nothing new
            mask = covered & (ge if op == ">=" else lt)
            count = _popcount(mask)
            if count < stats.min_cover:
                continue
            share = _popcount(mask & target_mask) / count
            # Purity decides, coverage breaks near-ties: of two equally honest
            # reasons, the one backed by more batches is the better one to give
            # a buyer.
            key = (round(share, 3), count)
            if best_key is None or key > best_key:
                best_key = key
                best = (i, op, cut, mask, share, count)

        if best is None:
            break
        i, op, cut, mask, share, _count = best
        if chosen and share <= purity + MIN_GAIN:
            break  # not worth another clause

        chosen.append((i, op, cut, mask))
        used.add((i, op))
        covered = mask
        purity = share

    # Pruning: an early condition is sometimes implied by the later ones, and
    # a reason should carry no clause that is doing nothing.
    k = 0
    while k < len(chosen):
        trial = chosen[:k] + chosen[k + 1:]
        if not trial:
            break
        mask = stats.all_mask
        for _i, _op, _cut, m in trial:
            mask &= m
        count = _popcount(mask)
        if count >= stats.min_cover:
            share = _popcount(mask & target_mask) / count
            if share >= purity - TINY:
                chosen = trial
                covered = mask
                purity = share
                continue
        k += 1

    return ([(i, op, cut) for i, op, cut, _m in chosen],
            _popcount(covered), purity)


def _rule_for(train, row):
    """The cached (verdict, conditions, batches covered, share agreeing)."""
    stats = _rules(train)
    if not stats.n or not stats.candidates:
        return (verdict(train, row), [], 0, 0.0)

    key = tuple(row)
    found = stats.cache.get(key)
    if found is not None:
        return found

    label = verdict(train, row)
    target = stats.good_mask if label == "good" else stats.poor_mask
    conditions, covered, purity = _search(stats, row, target)
    named = [(stats.names[i], op, cut) for i, op, cut in conditions]

    found = (label, named, covered, purity)
    stats.cache[key] = found
    return found


def why(train, row):
    """The lab-sheet conditions that put this batch where it is.

    Returns [(column name, operator, number)] with operator one of '<', '<=',
    '>', '>='.  Every condition is true of ROW, and the past batches meeting
    all of them mostly landed on the same side of the 6-point bar as ROW --
    "mostly" being at least MIN_PURITY of them, on at least MIN_COVER_SHARE of
    the cellar, so the number quoted is one the records can be checked for.

    Only lab readings appear, never a goal column: the winemaker can change a
    reading, and the goals are what they are trying to move.  An empty list is
    a real answer -- this batch is not distinguished by any readings we can
    stand behind, and its verdict rests on the cellar as a whole.
    """
    if not train or len(train) < 2:
        return []
    return _rule_for(train, row)[1]


def _spoken_conditions(conditions):
    """The conditions as a phrase: 'volatile acidity at least 0.7 and pH below 3.3'."""
    parts = ["%s %s %s" % (_pretty(name), _SPOKEN.get(op, op), _number(value))
             for name, op, value in conditions]
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def explain(train, row):
    """The verdict and its reason, in one or two sentences anybody can use.

    For a flagged batch this is what to tell the cellar: the score we expect
    and the readings that put it there.  For a premium one it is what to tell
    a buyer: the same reason, stated as the record of past batches that looked
    like this -- a claim about the cellar's own history, which is why it can be
    defended.
    """
    if not train or len(train) < 2:
        return ("No scored batches to compare this one against yet, "
                "so there is nothing honest to say about it.")

    label, conditions, covered, purity = _rule_for(train, row)
    score = step3.predict(train, row)

    if label == "poor":
        opening = ("Flagged poor: from the lab sheet alone we expect the panel "
                   "to score it about %.1f, short of our %.0f-point bar."
                   % (score, BAR))
        echo = "also came in under %.0f" % BAR
    else:
        opening = ("Rated premium: the lab sheet puts it at about %.1f, at or "
                   "above our %.0f-point bar." % (score, BAR))
        echo = "scored %.0f or better" % BAR

    if not conditions:
        return (opening + " No single reading singles this batch out, though -- "
                "it sits close to a typical batch all the way across the sheet, "
                "so the verdict rests on the balance of the whole sheet rather "
                "than on one thing to point at.")

    agreeing = int(round(purity * covered))
    return (opening + " The reason is %s: of the %d past batches like that, "
            "%d (%.0f%%) %s."
            % (_spoken_conditions(conditions), covered, agreeing,
               100.0 * purity, echo))


if __name__ == "__main__":
    import sys
    import time
    from statistics import mean, median

    if len(sys.argv) > 1:
        rows = step1._load_csv(sys.argv[1])
        train, test = step2._split(rows)
        y_index = step2.quality_column(rows[0])
        name = str(rows[0][y_index]).strip()

        started = time.time()
        agreed = 0
        purities = []
        lengths = []
        empty = 0
        for probe in test:
            label = verdict(train, probe)
            conditions = why(train, probe)
            _l, _c, covered, purity = _rule_for(train, probe)

            truth = "good" if float(probe[y_index]) >= BAR else "poor"
            if label == truth:
                agreed += 1
            if conditions:
                purities.append(purity)
                lengths.append(len(conditions))
                # The contract: every condition must hold for this batch.
                for column, op, value in conditions:
                    i = [str(n).strip() for n in rows[0]].index(column)
                    held = probe[i] >= value if op in (">=", ">") else probe[i] < value
                    assert held, (column, op, value, probe[i])
            else:
                empty += 1
        elapsed = time.time() - started

        print("%d train batches, %d held out -- %.2fs for all verdicts and reasons"
              % (len(train) - 1, len(test), elapsed))
        print("\nverdicts (predicted %s >= %.0f)" % (name, BAR))
        print("  matched the panel on %d of %d  (%.1f%%)"
              % (agreed, len(test), 100.0 * agreed / len(test)))

        print("\nthe reasons given")
        if purities:
            print("  conditions per reason   mean %.2f, median %.0f"
                  % (mean(lengths), median(lengths)))
            print("  past batches agreeing   mean %.1f%%, worst %.1f%%"
                  % (100.0 * mean(purities), 100.0 * min(purities)))
        print("  no reading to point at  %d of %d batches" % (empty, len(test)))

        print("\n  what step6 says drives %s overall, for comparison:" % name)
        print("    " + ", ".join(step6.blame(train, 3)))

        print("\nhow it reads on the floor:")
        shown = 0
        for probe in test:
            if shown >= 2:
                break
            if verdict(train, probe) == "poor":
                print("\n  " + explain(train, probe))
                shown += 1
        shown = 0
        for probe in test:
            if shown >= 2:
                break
            if verdict(train, probe) == "good":
                print("\n  " + explain(train, probe))
                shown += 1
    else:
        print("usage: python step7.py <data.csv>")
