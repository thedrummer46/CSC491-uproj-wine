"""Step 8: the smallest change to the chemistry that would lift a batch.

Data layout (the same as steps 1-7):

    rows[0]  -> header, a list of column-name strings
    rows[1:] -> one list of numbers per batch

A column name ending in ``+`` is a goal to maximise, one ending in ``-`` a
goal to minimise; every other column is a plain lab reading.

One request is answered, in two shapes:

* ``fix(train, row)``                      -- "this batch is heading for a
  poor score; what is the smallest change to its chemistry that would lift
  it?"
* ``fix(train, row, only=[...])``          -- the same question with the
  cellar's real constraint attached: "if we can only adjust sulphates and
  acidity, how should we change them to move this batch up a grade?"

The answer is a dict mapping lab-reading column names to the **new value**
that reading should have, e.g. ``{'Sulphates': 0.78, 'Volatileacidity':
0.52}``.  Only the readings that need to move appear; a reading left out
stays as it is.  An empty dict means no change inside plausible cellar
practice was predicted to lift the batch.

What may be changed
-------------------
Only plain lab readings.  A goal column is never an answer: ``Quality+`` is
the thing being lifted, and ``Alcohol-`` is the winemaker's *other* goal, not
a knob on the bench -- offering to raise alcohol would be answering a
different question (and trading one goal away for the other).  So the knobs
here are exactly step 6's ``blame`` columns, which is why the two steps tell
one story: ``blame`` says which readings matter, ``fix`` says where to put
them.

``only`` is matched forgivingly, because the winemaker types what they say:
exact header spelling first, then case- and punctuation-insensitively, then
as a substring -- so ``only=['sulphates', 'acidity']`` picks up
``Sulphates``, ``Fixedacidity`` and ``Volatileacidity``.  Names that match
nothing, or that name a goal, are ignored; if nothing is left to adjust the
answer is an empty dict.

How far counts as "up a grade"
------------------------------
The score comes from step 2, so step 8 can never disagree with the rest of
the assistant about what a batch is worth.  The batch's current predicted
grade is its score rounded to a whole number (step 3's rounding), and the
aim is the next whole grade up.  When that next grade is the good line
(``GOOD_AT``), the aim is raised to the line itself rather than the rounding
boundary, so that steps 4 and 7 would also call the fixed batch good --
a lift the winemaker can see reflected everywhere in the assistant.  The aim
is never set above the best score the panel has ever given.

How "smallest" is decided
-------------------------
Every reading is measured in its own standard deviations across the cellar,
so a shift of 0.1 in sulphates and a shift of 0.1 in total SO2 are not
pretended to be the same size.  Between two changes that both reach the aim,
the one touching fewer readings wins; between two that touch the same number,
the one moving the least (summed in those standard deviations) wins.  Every
proposed value is clipped to the range the cellar's own batches occupy
(``LOW_PERCENTILE``..``HIGH_PERCENTILE``), so the advice stays inside
practice rather than extrapolating into chemistry no one has made, and it is
rounded to the precision that reading is written at -- density in the fourth
decimal, free SO2 in whole units.

The search itself: one pass over every single-reading change (several step
sizes in each direction, plus "where the good batches sit"), which is enough
on its own for most batches; then, only if no single change reaches the aim,
a narrow beam that adds a second and third reading, probing the readings that
looked most promising alone.  Whatever is found is then polished -- drop any
reading whose change turns out not to be needed, and bisect each remaining
change back towards the original reading while the aim still holds -- because
the first thing found that works is rarely the smallest thing that works.

If the aim cannot be reached at all, the best genuine improvement found is
returned rather than nothing: a batch that can only be moved part of the way
is still worth moving.

Honesty
-------
The batch's own ``Quality+`` is never read -- it is the thing being predicted,
and is unknown for a batch still in tank.  Every verdict about a proposed
change comes from step 2's model, fitted on ``train`` alone.

Cost
----
``fix`` is called once per poor batch with the same ``train`` list, so step
2's model is built once and reused, and every prediction is memoised against
the sheet it came from.  Each call is capped twice over -- at ``MAX_EVALS``
model queries and at ``TIME_BUDGET`` seconds -- and the calls share a
``TOTAL_BUDGET`` for the whole split, after which the per-call allowance
drops to ``MIN_TIME_BUDGET``.  Fifty batches therefore cannot overrun
whatever the model build leaves of the 90 seconds, however awkward the
cellar; the caps degrade the answer gracefully instead of the run.
"""

import math
import time

import step2

MAXIMISE = "+"
MINIMISE = "-"

#: A batch is good at this predicted ``Quality+`` or better (steps 4 and 7).
GOOD_AT = 6.0

#: When the next grade up is the good grade, aim for the line itself so the
#: whole assistant agrees the batch has crossed it.
REQUIRE_GOOD_LINE = True

#: Step sizes offered per reading, in standard deviations of that reading,
#: tried in both directions.  Small ones first, so cheap fixes are found
#: cheaply; large ones because a nearest-neighbour model can be flat until a
#: reading moves far enough to land among different batches.
STEPS = (0.25, 0.5, 1.0, 1.5, 2.0)

#: Proposed values are kept inside the cellar's own practice.
LOW_PERCENTILE = 0.02
HIGH_PERCENTILE = 0.98

#: No recipe cites more than this many readings; the cellar will not act on
#: more, and a longer list is no longer a "smallest change".
MAX_COLUMNS = 3

#: Width of the beam when a second or third reading is needed, and how many
#: readings are re-probed at that point (the ones that promised most alone).
BEAM = 2
PROBE_COLUMNS = 5

#: Hard caps per call, and a shared cap for the whole train/test split.
MAX_EVALS = 250
TIME_BUDGET = 0.9
TOTAL_BUDGET = 45.0
MIN_TIME_BUDGET = 0.2

#: Bisection rounds used to shrink each change back towards the original.
POLISH_STEPS = 4

#: Spellings the winemaker is likely to use, mapped onto header spellings.
ALIASES = {
    "chloride": "cl",
    "chlorides": "cl",
    "salt": "cl",
    "va": "volatileacidity",
    "volatile": "volatileacidity",
    "fixed": "fixedacidity",
    "citric": "citricacid",
    "sugar": "residualsugar",
    "freesulphurdioxide": "freeso2",
    "totalsulphurdioxide": "totalso2",
    "sulfites": "freeso2",
    "ph": "ph",
    "acid": "acidity",
}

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


def _lab_indices(header):
    """Columns that may be changed: not a ``+`` goal, not a ``-`` goal."""
    out = []
    for i, name in enumerate(header):
        clean = name.strip()
        if clean.endswith(MAXIMISE) or clean.endswith(MINIMISE):
            continue
        out.append(i)
    return out


def _mean(values):
    return sum(values) / float(len(values)) if values else 0.0


def _median(values):
    ordered = sorted(values)
    n = len(ordered)
    if not n:
        return 0.0
    middle = n // 2
    if n % 2:
        return float(ordered[middle])
    return (ordered[middle - 1] + ordered[middle]) / 2.0


def _percentile(ordered, fraction):
    """Linear-interpolated percentile of an already sorted list."""
    n = len(ordered)
    if not n:
        return 0.0
    if n == 1:
        return float(ordered[0])
    position = fraction * (n - 1)
    low = int(math.floor(position))
    high = int(math.ceil(position))
    if low == high:
        return float(ordered[low])
    weight = position - low
    return float(ordered[low] * (1.0 - weight) + ordered[high] * weight)


def _round_half_up(value):
    """Round to the nearest whole number, halves away from zero.

    The panel records whole scores, so "which grade is this batch" means
    "which whole number does the estimate round to" -- and 5.5 is a 6, as in
    step 3.
    """
    if value >= 0:
        return float(math.floor(value + 0.5))
    return -float(math.floor(-value + 0.5))


def _decimals(spread):
    """How many decimals a value of this reading is written with.

    Density moves in the fourth decimal and free SO2 in whole units; one
    fixed precision would either be unreadable or throw a reading away.
    """
    if spread <= _TINY:
        return 3
    unit = spread / 200.0
    if unit >= 1.0:
        return 0
    return int(min(6, math.ceil(-math.log10(unit))))


def _key(name):
    """Normalised column name, for matching what the winemaker typed.

    Trailing goal marks, case, spaces and punctuation are dropped, and a
    zero standing in for the letter O is put back, so ``TotalS02`` and
    ``total SO2`` are the same reading.
    """
    clean = str(name).strip()
    while clean and clean[-1] in (MAXIMISE, MINIMISE):
        clean = clean[:-1].strip()
    out = []
    for ch in clean.lower():
        if ch.isalnum():
            out.append("o" if ch == "0" else ch)
    return "".join(out)


# ------------------------------------------------------------- the bench


class _Bench(object):
    """What step 8 learns from one ``train`` list: the knobs and their scale.

    Reuses step 2's reading of the header (which column the panel score is)
    and of a single cell, and step 2's model for every verdict, so the fix and
    the score it is judged by can never come apart.
    """

    def __init__(self, train):
        self.train = train  # keeps the list alive, so id() stays meaningful
        header, data = _split(train)
        self.header = header
        self.target = step2._target_index(header) if header else None
        self.labs = []
        self.info = {}
        self.cache = {}
        self.low_score = None
        self.high_score = None
        self.ready = False

        if self.target is None:
            return  # no panel score on the sheet: nothing to lift

        # Only batches the panel has scored can tell us what a change is worth.
        kept, scores = [], []
        for row in data:
            score = step2._value(row, self.target)
            if score is None:
                continue
            kept.append(row)
            scores.append(score)
        if len(scores) < 2:
            return

        self.low_score = min(scores)
        self.high_score = max(scores)
        good = [i for i, s in enumerate(scores) if s >= GOOD_AT - _EPS]

        for index in _lab_indices(header):
            column = [
                v for v in (step2._value(row, index) for row in kept) if v is not None
            ]
            if len(column) < 2:
                continue
            mean = _mean(column)
            var = _mean([(v - mean) ** 2 for v in column])
            sd = math.sqrt(var)
            if sd <= _TINY:
                continue  # a reading the cellar never varies is not a knob
            ordered = sorted(column)
            low = _percentile(ordered, LOW_PERCENTILE)
            high = _percentile(ordered, HIGH_PERCENTILE)
            if high - low <= _TINY:
                continue
            good_column = [
                v
                for v in (step2._value(kept[i], index) for i in good)
                if v is not None
            ]
            self.info[index] = {
                "sd": sd,
                "low": low,
                "high": high,
                "places": _decimals(high - low),
                "median": _median(column),
                "good": _median(good_column) if good_column else _median(column),
            }
            self.labs.append(index)

        self.ready = bool(self.labs)

    # ------------------------------------------------------------ matching

    def columns_for(self, only):
        """The readings this call is allowed to change, in header order."""
        if only is None:
            return list(self.labs)
        if isinstance(only, str):
            only = [only]
        try:
            wanted = list(only)
        except TypeError:
            return []

        chosen = set()
        for name in wanted:
            key = _key(name)
            key = ALIASES.get(key, key)
            if not key:
                continue
            exact = [c for c in self.labs if _key(self.header[c]) == key]
            if not exact:
                # "acidity" should reach both acidity columns; "sulphates"
                # should not be confused by a longer header.
                exact = [c for c in self.labs if key in _key(self.header[c])]
            if not exact:
                exact = [c for c in self.labs if _key(self.header[c]) in key]
            chosen.update(exact)
        return [c for c in self.labs if c in chosen]

    # ---------------------------------------------------------- the oracle

    def predict(self, row):
        """Step 2's predicted ``Quality+``, memoised by the lab sheet."""
        try:
            key = tuple(row)
        except TypeError:
            key = None
        if key is not None:
            got = self.cache.get(key)
            if got is not None:
                return got
        value = float(step2.guess(self.train, row))
        if key is not None:
            self.cache[key] = value
        return value

    def reading(self, row, index):
        """The batch's current value for one reading, or the cellar's median.

        A reading that was never taken cannot be the baseline for "how big a
        change is this", so the typical batch stands in for it.
        """
        value = step2._value(row, index)
        if value is None:
            return self.info[index]["median"]
        return value

    def _apply(self, base_row, changes):
        row = list(base_row)
        for index, value in changes.items():
            if index < len(row):
                row[index] = value
        return row

    def _cost(self, changes, current):
        """``(readings touched, total movement in standard deviations)``."""
        total = 0.0
        for index, value in changes.items():
            total += abs(value - current[index]) / self.info[index]["sd"]
        return (len(changes), round(total, 9))

    # -------------------------------------------------------- the proposals

    def _candidates(self, index, value):
        """Values worth trying for one reading, nearest the current one first."""
        info = self.info[index]
        sd = info["sd"]
        places = info["places"]
        raw = []
        for multiple in STEPS:
            raw.append(value + multiple * sd)
            raw.append(value - multiple * sd)
        raw.append(info["good"])  # where the batches the panel liked sit

        out = []
        seen = set()
        for candidate in raw:
            if candidate < info["low"]:
                candidate = info["low"]
            elif candidate > info["high"]:
                candidate = info["high"]
            candidate = round(candidate, places)
            if abs(candidate - value) <= _TINY:
                continue  # rounds back onto the reading the batch already has
            if candidate in seen:
                continue
            seen.add(candidate)
            out.append(candidate)
        out.sort(key=lambda v: abs(v - value))
        return out

    # ------------------------------------------------------------ the search

    def search(self, row, columns, allowance):
        """The smallest change to ``columns`` that lifts ``row`` a grade."""
        stop_at = time.time() + allowance
        base_row = list(row)
        columns = [c for c in columns if c < len(base_row)]
        if not columns:
            return {}

        base = self.predict(base_row)
        if self.high_score is not None and base >= self.high_score - _EPS:
            return {}  # already predicted at the top of the panel's range

        grade = _round_half_up(base)
        aim = grade + 0.5
        if REQUIRE_GOOD_LINE and grade + 1.0 >= GOOD_AT - _EPS and aim < GOOD_AT:
            aim = GOOD_AT
        if self.high_score is not None and aim > self.high_score:
            aim = self.high_score  # never ask for a score the panel never gave
        if base >= aim - _EPS:
            aim = base + 0.5

        current = dict((c, self.reading(base_row, c)) for c in columns)
        spent = [0]
        best_hit = None   # (cost, changes) -- reaches the aim
        best_try = None   # (cost, changes, score) -- the best lift found
        gains = dict((c, float("-inf")) for c in columns)
        beam = [({}, base)]
        probe = list(columns)

        for depth in range(MAX_COLUMNS):
            pool = []
            exhausted = False
            for changes, score in beam:
                for index in probe:
                    if index in changes:
                        continue
                    for value in self._candidates(index, current[index]):
                        if spent[0] >= MAX_EVALS or time.time() > stop_at:
                            exhausted = True
                            break
                        trial = dict(changes)
                        trial[index] = value
                        result = self.predict(self._apply(base_row, trial))
                        spent[0] += 1
                        if depth == 0 and result - base > gains[index]:
                            gains[index] = result - base
                        cost = self._cost(trial, current)
                        if result >= aim - _EPS:
                            if best_hit is None or cost < best_hit[0]:
                                best_hit = (cost, trial)
                            continue
                        if result > base + _EPS:
                            if best_try is None or (-result, cost) < (
                                -best_try[2],
                                best_try[0],
                            ):
                                best_try = (cost, trial, result)
                            pool.append((result, cost, trial))
                    if exhausted:
                        break
                if exhausted:
                    break
            if best_hit is not None or exhausted:
                break
            if depth + 1 >= MAX_COLUMNS or not pool:
                break
            # Carry the most promising partial recipes forward, and re-probe
            # only the readings that did something on their own.
            pool.sort(key=lambda item: (-item[0], item[1]))
            beam = [(item[2], item[0]) for item in pool[:BEAM]]
            probe = sorted(columns, key=lambda c: -gains[c])[:PROBE_COLUMNS]

        if best_hit is not None:
            changes = self._polish(base_row, best_hit[1], current, aim, stop_at, spent)
        elif best_try is not None:
            # The aim is out of reach inside plausible practice; a partial
            # lift is still worth having, so keep the gain it did find.
            changes = self._polish(
                base_row, best_try[1], current, best_try[2] - _EPS, stop_at, spent
            )
        else:
            return {}

        return dict(
            (self.header[index], float(changes[index])) for index in sorted(changes)
        )

    def _polish(self, base_row, changes, current, threshold, stop_at, spent):
        """Make a working recipe the smallest working recipe.

        First drop any reading the recipe turns out not to need -- greedy
        search adds a reading because it helped at the time, not because it is
        still required once the others are in place.  Then bisect each
        remaining change back towards the reading the batch already has, which
        typically halves the movement asked of the cellar.
        """
        fallback = dict(changes)
        changes = dict(changes)

        order = sorted(
            changes, key=lambda c: abs(changes[c] - current[c]) / self.info[c]["sd"]
        )
        for index in order:
            if len(changes) <= 1:
                break
            if time.time() > stop_at:
                break
            trial = dict(changes)
            del trial[index]
            result = self.predict(self._apply(base_row, trial))
            spent[0] += 1
            if result >= threshold - _EPS:
                changes = trial

        for index in list(changes):
            places = self.info[index]["places"]
            low = current[index]      # no change at all
            high = changes[index]     # the change that is known to work
            for _round in range(POLISH_STEPS):
                if time.time() > stop_at:
                    break
                middle = round((low + high) / 2.0, places)
                if abs(middle - high) <= _TINY or abs(middle - low) <= _TINY:
                    break
                trial = dict(changes)
                trial[index] = middle
                result = self.predict(self._apply(base_row, trial))
                spent[0] += 1
                if result >= threshold - _EPS:
                    high = middle
                    changes[index] = middle
                else:
                    low = middle
            if abs(changes[index] - current[index]) <= _TINY:
                del changes[index]

        return changes if changes else fallback


# ------------------------------------------------------- one-slot cache


_CACHED = None
_SPENT = [0.0]


def _bench(train):
    """Build (or reuse) the bench for ``train``.

    Cached against the list's identity, exactly as the earlier steps cache
    theirs; holding a reference keeps that identity from being recycled.  A
    fresh cellar also resets the shared time budget, since that is a budget
    per train/test split.
    """
    global _CACHED
    if _CACHED is not None and _CACHED.train is train and len(_CACHED.train) == len(train):
        return _CACHED
    _CACHED = _Bench(train)
    _SPENT[0] = 0.0
    return _CACHED


# ---------------------------------------------------------------- answer


def fix(train, row, only=None):
    """The smallest change to this batch's chemistry predicted to lift it.

    Returns ``{column name: new value}`` for the lab readings that should
    move -- the new value the reading should have, not the difference -- and
    an empty dict if nothing inside the cellar's own practice is predicted to
    help (or if there is nothing adjustable left to try).

    The aim is the next whole grade up, taken to the good line itself when
    that next grade is the good one, judged by step 2's model so the lift
    shows up everywhere else in the assistant.  Goal columns are never
    touched: ``Quality+`` is what is being lifted and ``Alcohol-`` is the
    winemaker's other goal, not a knob on the bench.

    ``only`` restricts the answer to the readings the cellar can actually
    adjust, named however the winemaker says them -- ``only=['sulphates',
    'acidity']`` adjusts sulphates and both acidities and nothing else.
    """
    if row is None:
        return {}
    bench = _bench(train)
    if not bench.ready:
        return {}

    columns = bench.columns_for(only)
    if not columns:
        return {}

    allowance = TIME_BUDGET if _SPENT[0] < TOTAL_BUDGET else MIN_TIME_BUDGET
    started = time.time()
    try:
        return bench.search(row, columns, allowance)
    finally:
        _SPENT[0] += time.time() - started
