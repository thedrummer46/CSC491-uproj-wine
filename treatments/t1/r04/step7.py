"""Step 7: putting the verdict into words the cellar can use.

Two requests are answered here:

    verdict(train, row) -> 'good' | 'poor'
        The call itself: 'good' when the batch's predicted Quality+ is 6 or
        more, 'poor' below that.

    why(train, row) -> [(column name, operator, number), ...]
        The reason behind the call, as conditions on the lab sheet.  Every
        condition returned is true of this batch, and the past batches that
        meet all of them mostly ended up with the same standing -- so the
        reason is not a story about the batch, it is a pointer at the part of
        the cellar's own record the batch belongs to.

    explain(train, row) -> str
        The same thing in one or two sentences: "This batch comes out poor
        ... because of high volatile acidity ... and of the 96 past batches
        that match on those readings, 83% also scored under 6."

        That one string serves both of the winemaker's questions.  For a
        flagged batch it tells the cellar staff which readings to look at;
        for a premium batch it is a reason a buyer can check, because the
        claim it makes is a count of real past batches rather than an appeal
        to the model's confidence.

The verdict comes from step 2's nearest-neighbour model, so the explanation
explains the number the assistant would otherwise report, and nothing here
can disagree with step 3's certification about the same batch.

How the reason is found.  A linear "this reading contributed +0.3" breakdown
is not what was asked for: cellar staff act on thresholds, and a buyer can
check a threshold.  So the reason is grown as a short rule.  Starting from
the whole cellar, conditions are added one at a time -- each one chosen from
a fixed grid of per-column quantiles, and only ever a condition that is
already true of this batch -- taking at each step whichever condition leaves
the purest group of past batches behind.  Purity is the share of that group
that shares this batch's verdict, judged by a Laplace estimate so a rule
cannot win by narrowing down to six flattering batches.  Growth stops at
three conditions, or earlier once the group is clean enough to be worth
stating; a rule that cannot reach a real majority is retried with a lower
support floor and up to five conditions, and the better of the two is kept.

Only lab readings appear in a reason.  Quality+ is the thing being
explained, and Alcohol- is a declared objective in its own right, so
neither is used as evidence -- exactly the columns step 2's model predicts
from, which is what keeps the reason an explanation of the verdict rather
than a second opinion drawn from different information.

Purity is measured against the panel's recorded scores for the past
batches, not against the model's own guesses about them.  That is the
stronger and more defensible claim: "83% of the batches that looked like
this really did score under 6" is a fact about the cellar, while agreement
with the model would only be a fact about the model.

Cost: the per-column quantile grid is turned once per training set into
integer bitmasks of the batches satisfying each condition -- about 240 masks
in all -- and cached.  Growing one rule is then a few hundred bitwise ANDs
and popcounts over 1279-bit integers, which is why 320 verdicts and 320
reasons for one split take a fraction of a second rather than minutes.
"""

import math

import step1
import step2

# The score the cellar calls good; at or above it a batch is premium.
GOOD_AT_LEAST = 6.0

# Quantiles of each reading used as candidate thresholds.  A fixed grid
# (rather than thresholds read off the batch in hand) is what lets every
# candidate's satisfying set be precomputed once and reused for all 320
# batches.
GRID = (0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)

# A rule must stand on this many past batches before it is quoted.  Below
# the floor a group says more about its own handful of batches than about
# the cellar; the relaxed floor is only reached when the strict pass cannot
# find a real majority at all.
MIN_SUPPORT_FRACTION = 0.02
MIN_SUPPORT_FLOOR = 15
RELAXED_SUPPORT = 8

# Rule length: short enough for staff to act on and for a buyer to check.
MAX_TERMS = 3
RELAXED_TERMS = 5

# Stop growing once the group is this pure; retry harder if it is not even a
# clear majority.
TARGET_PURITY = 0.80
MOSTLY = 0.60

# Thresholds are reported to this many decimals, rounded away from the
# batch's own reading so a rounded condition still holds for it.
DECIMALS = 4

_CACHE_LIMIT = 4
_MEMO_LIMIT = 2048

EPS = 1e-12


if hasattr(int, "bit_count"):
    _popcount = int.bit_count
else:  # pragma: no cover - older interpreters
    def _popcount(value):
        return bin(value).count("1")


# -- reading the sheet -----------------------------------------------------


def _reading_indices(header):
    """Lab-reading columns: everything not declared a goal.

    These are the columns step 2 predicts from, so a reason built out of
    them explains the prediction with the same information the prediction
    had.  Quality+ is the thing explained; Alcohol- is its own objective.
    """
    return [
        i
        for i, name in enumerate(header)
        if not (str(name).endswith("+") or str(name).endswith("-"))
    ]


def _is_good(value, direction):
    """Whether a recorded panel score counts as good."""
    if direction < 0:
        return value <= GOOD_AT_LEAST
    return value >= GOOD_AT_LEAST


class _Facts(object):
    """Everything about one training set a reason is grown from.

    Holds, per lab reading, the set of past batches satisfying each
    candidate condition, as a bitmask over the training rows.  Batches with
    no recorded Quality+ are left out of every mask: they cannot testify
    about what a group of batches scored.
    """

    def __init__(self, train):
        self.ok = False
        self.header = []
        self.cols = []
        self.candidates = {}
        self.medians = {}
        self.labelled = 0
        self.n_labelled = 0
        self.good_mask = 0
        self.poor_mask = 0

        if not train or len(train) < 2:
            return

        self.header = step1._header(train)
        goal_index, direction = step2._goal_index(self.header)
        self.goal_index = goal_index
        self.direction = direction if direction else 1.0
        if goal_index is None:
            return

        self.cols = _reading_indices(self.header)
        if not self.cols:
            return

        data = step1._data(train)
        n = len(data)
        if n == 0:
            return

        bits = [1 << i for i in range(n)]

        good = 0
        poor = 0
        for i, row in enumerate(data):
            score = (
                step2._to_float(row[goal_index]) if len(row) > goal_index else None
            )
            if score is None:
                continue
            if _is_good(score, self.direction):
                good |= bits[i]
            else:
                poor |= bits[i]

        self.good_mask = good
        self.poor_mask = poor
        self.labelled = good | poor
        self.n_labelled = _popcount(self.labelled)
        if self.n_labelled < 2:
            return

        for index in self.cols:
            pairs = []
            for i, row in enumerate(data):
                value = step2._to_float(row[index]) if len(row) > index else None
                if value is not None:
                    pairs.append((value, i))
            if len(pairs) < 2:
                continue
            pairs.sort(key=lambda pair: pair[0])
            values = [pair[0] for pair in pairs]
            if values[0] == values[-1]:
                # A reading that never varies cannot tell two batches apart.
                continue

            self.medians[index] = step1._quantile(values, 0.5)

            thresholds = sorted(set(step1._quantile(values, q) for q in GRID))
            conditions = []

            # "reading <= t": sweep upward, accumulating the batches below t.
            mask = 0
            p = 0
            for t in thresholds:
                while p < len(pairs) and values[p] <= t:
                    mask |= bits[pairs[p][1]]
                    p += 1
                held = mask & self.labelled
                count = _popcount(held)
                if 0 < count < self.n_labelled:
                    conditions.append(("<=", t, held))

            # "reading >= t": the same sweep from the top.
            mask = 0
            p = len(pairs) - 1
            for t in reversed(thresholds):
                while p >= 0 and values[p] >= t:
                    mask |= bits[pairs[p][1]]
                    p -= 1
                held = mask & self.labelled
                count = _popcount(held)
                if 0 < count < self.n_labelled:
                    conditions.append((">=", t, held))

            if conditions:
                self.candidates[index] = conditions

        self.ok = bool(self.candidates)


_CACHE = {}


def _facts_for(train):
    """Build the masks once per training set and reuse them.

    verdict and why are each called 320 times with the same train rows, so
    the quantile grid and its masks are built on the first call only.
    """
    key = id(train)
    cached = _CACHE.get(key)
    if cached is not None and cached[0] is train and cached[1] == len(train):
        return cached[2]

    facts = _Facts(train)
    if len(_CACHE) >= _CACHE_LIMIT:
        _CACHE.clear()
    _CACHE[key] = (train, len(train), facts)
    return facts


# -- growing a reason ------------------------------------------------------


def _purity(agree, total):
    return agree / float(total) if total else 0.0


def _grow(facts, row, target_mask, min_support, max_terms):
    """Greedily add conditions true of ``row`` that purify its group.

    Returns (conditions, support, agreement).  Each condition is kept only
    if it improves the Laplace-smoothed purity, which is what stops the rule
    from chasing a cleaner group that is too small to mean anything.
    """
    mask = facts.labelled
    total = facts.n_labelled
    if total <= 0:
        return [], 0, 0

    agree = _popcount(mask & target_mask)
    score = (agree + 1.0) / (total + 2.0)

    chosen = []
    used = set()

    for _ in range(max_terms):
        best = None
        for index, conditions in facts.candidates.items():
            if index in used:
                # One condition per reading: easier to act on, and two
                # thresholds on the same column rarely add real evidence.
                continue
            value = step2._to_float(row[index]) if len(row) > index else None
            if value is None:
                # A reading this batch does not carry cannot be quoted as a
                # reason for it.
                continue
            for op, threshold, cond_mask in conditions:
                if op == "<=":
                    if not value <= threshold:
                        continue
                elif not value >= threshold:
                    continue

                group = mask & cond_mask
                count = _popcount(group)
                if count < min_support:
                    continue
                hit = _popcount(group & target_mask)
                candidate_score = (hit + 1.0) / (count + 2.0)
                key = (candidate_score, count, -index)
                if best is None or key > best[0]:
                    best = (key, index, op, threshold, group, count, hit, candidate_score)

        if best is None:
            break
        if best[7] <= score + 1e-12:
            break

        _key, index, op, threshold, group, count, hit, candidate_score = best
        chosen.append((index, op, threshold))
        used.add(index)
        mask = group
        total = count
        agree = hit
        score = candidate_score

        if _purity(agree, total) >= TARGET_PURITY:
            break

    return chosen, total, agree


def _round_out(op, threshold):
    """Round a threshold away from the batch, so the condition still holds."""
    value = round(threshold, DECIMALS)
    step = 10.0 ** (-DECIMALS)
    if op == "<=" and value < threshold:
        value = round(value + step, DECIMALS)
    elif op == ">=" and value > threshold:
        value = round(value - step, DECIMALS)
    return float(value)


_MEMO = {}


def _row_key(train, row):
    try:
        return (id(train), len(train), tuple(str(v) for v in row))
    except TypeError:
        return None


def _predict(train, row):
    return float(step2.guess(train, row))


def _reason(train, row):
    """The whole answer for one batch, computed once and memoised.

    Returns (verdict, prediction, conditions, support, agreement) where the
    conditions carry original column indices; ``why`` turns them into names
    and ``explain`` turns them into English.
    """
    key = _row_key(train, row)
    if key is not None:
        cached = _MEMO.get(key)
        if cached is not None:
            return cached

    prediction = _predict(train, row)
    facts = _facts_for(train)
    direction = facts.direction if facts.header else 1.0
    good = _is_good(prediction, direction)
    label = "good" if good else "poor"

    if not facts.ok or row is None:
        result = (label, prediction, [], 0, 0)
    else:
        target = facts.good_mask if good else facts.poor_mask
        floor = int(facts.n_labelled * MIN_SUPPORT_FRACTION)
        if floor < MIN_SUPPORT_FLOOR:
            floor = MIN_SUPPORT_FLOOR
        if floor > facts.n_labelled:
            floor = facts.n_labelled

        conditions, support, agree = _grow(facts, row, target, floor, MAX_TERMS)

        if _purity(agree, support) < MOSTLY:
            # The strict pass could not find a group that mostly agrees with
            # the verdict.  Allow a smaller, longer-described corner of the
            # cellar rather than quoting a rule that proves nothing.
            alt_c, alt_s, alt_a = _grow(
                facts, row, target, RELAXED_SUPPORT, RELAXED_TERMS
            )
            if (_purity(alt_a, alt_s), alt_s) > (_purity(agree, support), support):
                conditions, support, agree = alt_c, alt_s, alt_a

        result = (label, prediction, conditions, support, agree)

    if key is not None:
        if len(_MEMO) >= _MEMO_LIMIT:
            _MEMO.clear()
        _MEMO[key] = result
    return result


# -- plain English ---------------------------------------------------------

_NICE = {
    "fixedacidity": "fixed acidity",
    "volatileacidity": "volatile acidity",
    "citricacid": "citric acid",
    "residualsugar": "residual sugar",
    "cl": "chloride level",
    "chlorides": "chloride level",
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


def _pretty(name):
    """A column name as the cellar would say it out loud."""
    text = str(name).rstrip("+-").strip()
    flat = "".join(ch for ch in text.lower() if ch.isalnum())
    if flat in _NICE:
        return _NICE[flat]

    out = []
    for i, ch in enumerate(text):
        if i and ch.isupper() and not text[i - 1].isupper():
            out.append(" ")
        out.append(ch)
    return "".join(out).replace("_", " ").strip().lower() or text


def _fmt(value):
    return ("%g" % round(float(value), DECIMALS))


def _phrase(facts, index, op, threshold):
    """One condition as a noun phrase: 'high volatile acidity (0.61 or more)'."""
    nice = _pretty(facts.header[index]) if index < len(facts.header) else "a reading"
    middle = facts.medians.get(index)
    number = _fmt(threshold)

    if op == "<=":
        side = middle is not None and threshold <= middle + EPS
        if side:
            return "low %s (%s or less)" % (nice, number)
        return "%s at %s or less" % (nice, number)

    side = middle is not None and threshold >= middle - EPS
    if side:
        return "high %s (%s or more)" % (nice, number)
    return "%s at %s or more" % (nice, number)


def _join(parts):
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    if len(parts) == 2:
        return "%s and %s" % (parts[0], parts[1])
    return "%s, and %s" % (", ".join(parts[:-1]), parts[-1])


# -- the three answers -----------------------------------------------------


def verdict(train, row):
    """'good' if the batch's predicted Quality+ is 6 or more, else 'poor'.

    The prediction is step 2's, taken from the lab sheet alone, so the call
    never reads the batch's own panel score even when the sheet carries one.
    """
    label, _pred, _conds, _support, _agree = _reason(train, row)
    return label


def why(train, row):
    """Conditions on the lab sheet that place this batch with its verdict.

    Every condition holds for ``row``, and the past batches meeting all of
    them mostly carry the same standing as the verdict -- so the list is a
    reason the winemaker can check against the cellar's own record, not a
    restatement of the model's confidence.  Thresholds are rounded away from
    the batch's own readings, so rounding can never cost a condition its
    truth.  An empty list means no short rule held up, and the explanation
    says so rather than inventing one.
    """
    _label, _pred, conditions, _support, _agree = _reason(train, row)
    facts = _facts_for(train)
    out = []
    for index, op, threshold in conditions:
        name = facts.header[index] if index < len(facts.header) else str(index)
        out.append((name, op, _round_out(op, threshold)))
    return out


def explain(train, row):
    """The verdict and its reason, in one or two plain sentences.

    Good batches get a line a buyer can be shown: the readings behind the
    rating, and how the past batches sharing those readings actually scored.
    Poor batches get the same thing pointed the other way, which is what the
    cellar staff need in order to know what to change.
    """
    label, prediction, conditions, support, agree = _reason(train, row)
    facts = _facts_for(train)

    phrases = [_phrase(facts, i, op, t) for i, op, t in conditions]
    reason = _join(phrases)
    share = int(round(100.0 * _purity(agree, support))) if support else 0

    if label == "good":
        opening = (
            "We rate this batch premium: its lab sheet points to a score of "
            "about %s, at or above the 6 the cellar calls good" % _fmt(prediction)
        )
        if reason:
            first = "%s, on the strength of %s." % (opening, reason)
            second = (
                " Of the %d past batches in the cellar that match on those "
                "readings, %d%% scored 6 or better, so the rating rests on our "
                "own record rather than on one taster's opinion."
                % (support, share)
            )
            return first + second
        return (
            opening
            + ". No single reading carries it: the sheet is simply sound all "
            "the way across."
        )

    opening = (
        "This batch comes out poor: its lab sheet points to a score of about "
        "%s, under the 6 the cellar calls good" % _fmt(prediction)
    )
    if reason:
        first = "%s, and what pulls it down is %s." % (opening, reason)
        second = (
            " Of the %d past batches in the cellar with readings like that, "
            "%d%% also came in under 6, so that is where to look first."
            % (support, share)
        )
        return first + second
    return (
        opening
        + ". No one reading stands out as the cause -- it is the sheet as a "
        "whole that sits with our weaker batches."
    )
