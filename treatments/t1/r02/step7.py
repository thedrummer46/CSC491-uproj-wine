"""step7.py -- putting the verdict into words for the winemaker's AI assistant.

Two requests about *telling someone why* are answered here:

  * "This batch was flagged as poor.  Explain why in words my cellar staff
    will understand."                                   -> explain(train, row)
  * "If a buyer asks why we rated this batch premium, give me a short reason
    I can defend."                                      -> why(train, row)
                                                           explain(train, row)

Rows always arrive as a list of lists whose first element is the header row
of strings; the remaining rows hold numbers.  A column name ending in "+" is
a goal to maximize, one ending in "-" is a goal to minimize, and every other
column is an ordinary lab reading.  The column being judged is the panel
score ("Quality+"), and a batch is called premium ("good") when its predicted
score is 6 or better.

Where the verdict comes from
----------------------------
From the step 2 predictor, unchanged: the batch's own score column is never
read, so the verdict can be given before the panel sits.  Nothing is refitted
here -- the model is fitted once per train list and every batch's estimate is
cached, which is what keeps 320 verdicts plus 320 reasons down to seconds.

Where the reason comes from
---------------------------
A reason has to be checkable by the person hearing it, so it is given as a
handful of conditions on the lab sheet -- "volatile acidity above 0.64 and
alcohol at or below 10.1" -- rather than as model weights.  Two properties
are guaranteed:

  * every condition is true of this batch, so staff can read it off the sheet
    in front of them, and
  * the past batches that satisfy all of them mostly ended up on the same
    side of the 6-point line as this one, so the reason is backed by the
    cellar's own history and the share is quoted in explain().

The conditions are found greedily.  Each lab reading is cut at its own
quantiles; of all the cuts that are true of this batch, the one whose
matching past batches are purest in this batch's verdict is taken, then the
search repeats inside that group, up to three conditions or until the group
is clean enough.  A group is never allowed to shrink below a floor, because a
reason that holds for four past batches is a coincidence, not an argument.
Thresholds are real values from the history, so no condition splits the
cellar somewhere no batch has ever sat.

"Quality+" itself is never named -- that would answer with the question --
but "Alcohol-" is fair game: it is a goal the cellar would like held down,
yet it is still a number printed on the lab sheet before the panel sits, and
it is one of the readings staff can actually act on.

Cost
----
One fit of the step 2 model, one estimate per batch, and one greedy search
per batch: each search is three passes over the surviving history, i.e.
milliseconds.  A whole train/test split is a few seconds.

Plain Python 3 / standard library only.
"""

import bisect

import step2

MAXIMIZE = "+"
MINIMIZE = "-"

# The premium line: a predicted panel score of 6 or better is "good".
GOOD_SCORE = 6.0

# How the reason is built.
BINS = 16                # quantile cuts offered per lab reading
MAX_CONDITIONS = 3       # a reason longer than this is not a reason
TARGET_PURITY = 0.85     # clean enough to stop adding conditions
MIN_SHARE = 0.03         # a reason must cover this share of the history...
MIN_SUPPORT = 15         # ...and at least this many past batches
_EPSILON = 1e-9


# --------------------------------------------------------------------------
# small helpers
# --------------------------------------------------------------------------

_as_number = step2._as_number


def _laplace(good, total):
    """Purity of a group, nudged towards 50% so tiny groups cannot win."""
    return (good + 1.0) / (total + 2.0)


def _number(value):
    """A threshold as a short, readable number."""
    if value == int(value) and abs(value) < 1e9:
        return str(int(value))
    return "%.4g" % value


# Names the cellar staff actually use, keyed by the squashed column name.
_FRIENDLY = {
    "fixedacidity": "fixed acidity",
    "volatileacidity": "volatile acidity",
    "citricacid": "citric acid",
    "residualsugar": "residual sugar",
    "cl": "chlorides",
    "chlorides": "chlorides",
    "freeso2": "free SO2",
    "freeso02": "free SO2",
    "freesulfurdioxide": "free SO2",
    "totalso2": "total SO2",
    "totals02": "total SO2",
    "totalsulfurdioxide": "total SO2",
    "density": "density",
    "ph": "pH",
    "sulphates": "sulphates",
    "sulfates": "sulphates",
    "alcohol": "alcohol",
    "quality": "quality",
}

_WORDING = {
    "<": "below",
    "<=": "at or below",
    ">": "above",
    ">=": "at or above",
}


def _friendly(name):
    """A column name as plain English."""
    core = str(name).strip()
    while core and core[-1] in (MAXIMIZE, MINIMIZE):
        core = core[:-1]
    core = core.strip()
    if not core:
        return "that reading"

    key = core.lower().replace(" ", "").replace("_", "")
    if key in _FRIENDLY:
        return _FRIENDLY[key]

    # Fall back on splitting camelCase into words: "FixedAcidity" -> "fixed
    # acidity".  An all-capitals name is left alone, since it is an acronym.
    if core.isupper():
        return core
    pieces = []
    for character in core.replace("_", " "):
        if character.isupper() and pieces and pieces[-1] not in (" ",) \
                and not pieces[-1].isupper():
            pieces.append(" ")
        pieces.append(character)
    return "".join(pieces).lower()


# --------------------------------------------------------------------------
# the explainer: a fitted predictor plus a binned copy of the history
# --------------------------------------------------------------------------

class _Explainer(object):
    """Everything needed to judge one batch and to argue the judgement."""

    def __init__(self, train):
        # Hold our own reference to the fitted model, so that step 2's cache
        # being recycled for another table cannot cost us a refit.
        self.model = step2._model_for(train)
        self.header = self.model.header
        self.target = self.model.target

        # "Good" normally means a higher score, but if the column being
        # predicted is itself a minimized goal, good means lower.
        self.direction = 1
        if (self.target is not None and self.target < len(self.header)
                and self.header[self.target].endswith(MINIMIZE)):
            self.direction = -1

        # Every column except the score itself is something staff can read
        # off the lab sheet, so every one of them may appear in a reason.
        self.columns = [
            index for index in range(len(self.header)) if index != self.target
        ]
        self.width = len(self.columns)

        self._labels_and_bins()
        self._scores = {}
        self._reasons = {}

    # -- preparing the history --------------------------------------------

    def _labels_and_bins(self):
        """Label every past batch good/poor and bin its lab readings."""
        rows = []
        labels = []
        for row in self.model.data:
            score = None
            if self.target is not None and self.target < len(row):
                score = _as_number(row[self.target])
            if score is None:
                # No panel score on record: fall back on what the model
                # would have said, rather than dropping the batch.
                score = self.model.predict(row) if self.model.scores else None
            if score is None:
                continue
            rows.append(row)
            labels.append(1 if self.is_good(score) else 0)

        self.labels = labels
        self.label_total = [labels.count(0), labels.count(1)]

        # Quantile cuts and a typical value per column, from these batches.
        self.edges = []
        self.typical = []
        for index in self.columns:
            values = []
            for row in rows:
                if index < len(row):
                    number = _as_number(row[index])
                    if number is not None:
                        values.append(number)
            values.sort()
            self.edges.append(self._cuts(values))
            self.typical.append(values[len(values) // 2] if values else 0.0)

        self.bins = [self._bins_of(row, fill=True) for row in rows]

    def _cuts(self, ordered):
        """Distinct quantile cut points of one column; never the maximum."""
        count = len(ordered)
        if count < 2 or ordered[0] >= ordered[-1]:
            return []
        cuts = []
        for b in range(1, BINS):
            value = ordered[(count * b) // BINS]
            if value < ordered[-1] and (not cuts or value > cuts[-1]):
                cuts.append(value)
        return cuts

    def _bins_of(self, row, fill=False):
        """Which bin each reading of a row falls in; None when unreadable.

        Binning with bisect_left makes the bin index exact: a value sits in
        bin b or lower exactly when it is <= the b'th cut, which is what lets
        a whole column's worth of candidate conditions be counted at once.
        """
        found = []
        length = len(row)
        for position, index in enumerate(self.columns):
            cuts = self.edges[position]
            number = _as_number(row[index]) if index < length else None
            if number is None and fill:
                number = self.typical[position]
            if number is None or not cuts:
                found.append(None)
            else:
                found.append(bisect.bisect_left(cuts, number))
        return found

    # -- the verdict -------------------------------------------------------

    def is_good(self, score):
        if self.direction < 0:
            return score <= GOOD_SCORE
        return score >= GOOD_SCORE

    def score(self, row):
        """Predicted panel score for one batch, cached per row object."""
        key = id(row)
        hit = self._scores.get(key)
        if hit is not None and hit[0] is row:
            return hit[1]
        value = float(self.model.predict(row))
        self._scores[key] = (row, value)
        return value

    # -- the reason --------------------------------------------------------

    def reason(self, row):
        """(conditions, batches covered, share agreeing) for one batch.

        Cached per row object, since verdict(), why() and explain() all tend
        to ask about the same batch.
        """
        key = id(row)
        hit = self._reasons.get(key)
        if hit is not None and hit[0] is row:
            return hit[1]
        answer = self._search(row)
        self._reasons[key] = (row, answer)
        return answer

    def _floor(self):
        """The fewest past batches a reason is allowed to rest on."""
        total = len(self.labels)
        if total <= 0:
            return 0
        floor = max(MIN_SUPPORT, int(round(total * MIN_SHARE)))
        floor = min(floor, max(1, total // 4))
        return max(1, min(floor, total))

    def _search(self, row):
        """Greedily grow conditions that are true here and pure in history."""
        total = len(self.labels)
        want = 1 if self.is_good(self.score(row)) else 0
        if not total or not self.width:
            return [], 0, 0.0

        query = self._bins_of(row)
        labels = self.labels
        active = list(range(total))
        hits = self.label_total[want]
        floor = self._floor()
        chosen = []

        while len(chosen) < MAX_CONDITIONS:
            size = len(active)
            if size <= floor or hits >= size * TARGET_PURITY:
                break
            current = _laplace(hits, size)

            best = None
            for position in range(self.width):
                here = query[position]
                if here is None:
                    continue
                cuts = self.edges[position]
                if not cuts:
                    continue

                # One pass over the survivors tallies this column, after
                # which every cut in both directions is free to score.
                width = len(cuts) + 1
                tally = [0] * width
                agree = [0] * width
                for i in active:
                    b = self.bins[i][position]
                    tally[b] += 1
                    if labels[i] == want:
                        agree[b] += 1
                run_n = 0
                run_g = 0
                prefix = []
                for b in range(width):
                    run_n += tally[b]
                    run_g += agree[b]
                    prefix.append((run_n, run_g))

                # "<= cut" is true of this batch for any cut at or above its
                # own bin; "> cut" for any cut below it.
                for c in range(here, len(cuts)):
                    n, g = prefix[c]
                    if n < floor or n >= size:
                        continue
                    score = _laplace(g, n)
                    if score > current + _EPSILON:
                        if best is None or (score, n) > (best[0], best[1]):
                            best = (score, n, g, position, "<=", c)
                for c in range(0, here):
                    n = size - prefix[c][0]
                    g = hits - prefix[c][1]
                    if n < floor or n >= size:
                        continue
                    score = _laplace(g, n)
                    if score > current + _EPSILON:
                        if best is None or (score, n) > (best[0], best[1]):
                            best = (score, n, g, position, ">", c)

            if best is None:
                break  # nothing left to say that the history would back

            _, _, g, position, operator, c = best
            if operator == "<=":
                active = [i for i in active if self.bins[i][position] <= c]
            else:
                active = [i for i in active if self.bins[i][position] > c]
            hits = g
            chosen.append((position, operator, self.edges[position][c]))

        size = len(active)
        purity = (hits / float(size)) if size else 0.0
        return self._merge(chosen), size, purity

    def _merge(self, chosen):
        """Drop conditions a later, tighter one on the same column absorbed.

        Keeping only the strictest threshold per column and direction leaves
        the set of matching past batches exactly as it was, so the quoted
        share still describes the reason that is handed back.
        """
        strictest = {}
        order = []
        for position, operator, threshold in chosen:
            key = (position, operator)
            if key not in strictest:
                strictest[key] = threshold
                order.append(key)
            elif operator == "<=":
                strictest[key] = min(strictest[key], threshold)
            else:
                strictest[key] = max(strictest[key], threshold)
        return [
            (self.header[self.columns[position]], operator,
             float(strictest[(position, operator)]))
            for position, operator in order
        ]


_CACHE = {}


def _explainer_for(train):
    """Fit once per train list; later calls are near-free.

    The train list is kept in the cache entry, so its id() cannot be reused
    by another object while the entry is alive.
    """
    key = (id(train), len(train) if train else 0)
    entry = _CACHE.get(key)
    if entry is not None and entry[0] is train:
        return entry[1]
    explainer = _Explainer(train)
    _CACHE.clear()
    _CACHE[key] = (train, explainer)
    return explainer


# --------------------------------------------------------------------------
# "good or poor?"
# --------------------------------------------------------------------------

def verdict(train, row):
    """'good' when the batch's predicted panel score is 6 or better.

    The batch is judged from its lab readings alone: if the row still carries
    a score column of its own, it is ignored, exactly as it would be for a
    batch the panel has not tasted yet.
    """
    if row is None:
        return "poor"
    explainer = _explainer_for(train)
    return "good" if explainer.is_good(explainer.score(row)) else "poor"


# --------------------------------------------------------------------------
# "give me a short reason I can defend"
# --------------------------------------------------------------------------

def why(train, row):
    """Conditions on the lab sheet that explain this batch's verdict.

    Each item is (column name, operator, number) with the operator one of
    '<', '<=', '>', '>='.  Every condition is true of `row`, and the past
    batches that satisfy all of them mostly landed on the same side of the
    6-point line as `row` -- so the reason is both checkable on the sheet in
    front of the staff and backed by the cellar's own history.

    Strongest condition first.  An empty list means no small set of readings
    stood out: the verdict rests on the lab sheet as a whole.
    """
    if row is None:
        return []
    conditions, _, _ = _explainer_for(train).reason(row)
    return conditions


# --------------------------------------------------------------------------
# "explain it in words my cellar staff will understand"
# --------------------------------------------------------------------------

def _phrase(conditions):
    """The conditions as one English clause."""
    parts = [
        "%s %s %s" % (_friendly(name), _WORDING.get(operator, operator),
                      _number(threshold))
        for name, operator, threshold in conditions
    ]
    if len(parts) == 1:
        return parts[0]
    return ", ".join(parts[:-1]) + " and " + parts[-1]


def explain(train, row):
    """The verdict and its reason, in one or two plain sentences.

    Written to be read out: what we expect the panel to give the batch, which
    side of the 6-point line that puts it on, the readings behind the call,
    and how the past batches that match those readings actually scored.
    """
    if row is None:
        return "There is no batch here to judge."

    explainer = _explainer_for(train)
    score = explainer.score(row)
    good = explainer.is_good(score)
    conditions, covered, purity = explainer.reason(row)

    if explainer.direction < 0:
        side = "at or below" if good else "above"
        same = ("scored %s or less" % _number(GOOD_SCORE)) if good \
            else ("scored above %s" % _number(GOOD_SCORE))
    else:
        side = "at or above" if good else "below"
        same = ("scored %s or better" % _number(GOOD_SCORE)) if good \
            else ("scored below %s" % _number(GOOD_SCORE))

    label = "premium" if good else "poor"
    opening = (
        "We rate this batch %s: from its lab sheet alone we expect the panel "
        "to put it at about %s, %s our %s-point line."
        % (label, _number(round(score, 1)), side, _number(GOOD_SCORE))
    )

    if not conditions:
        return opening + (
            " No one or two readings stand out as the cause -- the call comes "
            "from the lab sheet as a whole, which most resembles batches that "
            "%s." % same
        )

    share = int(round(purity * 100.0))
    batches = "batch" if covered == 1 else "batches"
    return opening + (
        " The reason is its %s: of the %d past %s on our books that match "
        "that description, %d%% %s."
        % (_phrase(conditions), covered, batches, share, same)
    )
