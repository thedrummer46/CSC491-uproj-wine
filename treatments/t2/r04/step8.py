"""step8.py -- "what would we actually change in the cellar?"

The winemaker's last two requests, answered by one public function:

  fix(train, row, only=None)   "This batch is heading for a poor score.  What
                                is the smallest change to its chemistry that
                                would lift it?"  And, with ONLY: "if we can
                                only adjust sulphates and acidity, how should
                                we change those to move it up a grade?"

Returns {column name: new value} -- the new readings only, so an empty dict
means "nothing we can reach from here would help" and a one-entry dict means
one dial on one tank.

Nothing here is a new predictor.  The score a candidate change would earn is
step3.predict -- step2's nearest-neighbour machine with its sweep cached --
and "up a grade" is measured against step4's own 6-point bar, the same bar
step6 calls poor below and step7 gives verdicts against.  So a batch that
fix() says is lifted is a batch step7.verdict would afterwards call 'good',
and the two cannot disagree.  The data model, the goal columns and which
columns are mere lab readings come from step1 and step2 as in every earlier
step, which is what keeps a goal column out of the answer: changing Quality+
in the spreadsheet is not a change to the wine.

What "smallest" has to mean
---------------------------
Not the fewest millilitres, and not the smallest number of changed columns on
its own.  Sulphates move over tenths and total SO2 over hundreds, so the raw
size of a change says nothing about how hard it is; and a winemaker would
rather move one reading a long way than four readings a little.  So the cost
of a change is measured the way the rest of the assistant measures readings:

  * each reading's move is divided by its own robust spread (step2._spread,
    the same divisor steps 2, 5 and 6 use), so one unit of cost is "one
    typical batch-to-batch difference in that reading", comparable across the
    sheet;
  * the moves are added up, not squared and rooted -- a sum penalizes
    touching a second tank, where a Euclidean length barely notices it, and
    touching fewer tanks is what the winemaker actually means by small;
  * ties are broken by the number of readings touched, then by the predicted
    score, so of two equally cheap fixes we hand over the one that disturbs
    the cellar least and, failing that, the one that lands highest.

Where the candidate changes come from
-------------------------------------
Not from inverting a model.  step2 explained why there is no fitted surface
here to invert, and a gradient on a nearest-neighbour predictor is a staircase
-- flat almost everywhere and undefined at the steps.  What the cellar does
have is 1279 past batches, and the useful ones are the batches that scored
well.  So the moves offered are the ones the records vouch for: for each
reading, the levels at which good batches actually sit (their quantiles),
plus the readings of individual good batches that already resemble this one.
Every proposal is therefore a chemistry some real wine in this cellar has had,
which is both the reason to believe it is reachable and the reason the
winemaker can check it.

The search over those candidates
--------------------------------
Cheapest-first, one reading at a time, which is exactly the shape of the
request.  Try every single-reading move; if any of them lifts the batch over
the bar, the cheapest is the answer and no second tank is touched.  Otherwise
keep the few most promising partial moves and extend each by one more reading
(beam search, BEAM wide, at most MAX_READINGS deep).  Because the moves are
explored in increasing cost, the first lift found at a given depth is the
cheapest one at that depth, and depth is itself the thing the winemaker wants
minimized.

If the bar is out of reach -- which happens, some batches are poor on every
reading at once -- the function does not give up and return nothing: it
returns the cheapest change that raised the predicted score at all, since "we
cannot make this premium but here is how to make it better" is a useful
answer and an empty dict is not.  Only when nothing helps is the dict empty.

With ONLY, the whole search runs over just those columns.  Names are matched
the way a person would write them ("sulphates", "Sulphates", "volatile
acidity" for "Volatileacidity"), goal columns are refused outright, and a name
nothing matches is reported through unmatched(), because silently fixing a
batch by moving a reading the winemaker did not authorize would be worse than
saying so.

Cost
----
Everything derived from a train set -- the good batches, the per-reading
spreads, and the candidate levels -- is built once and cached by the identity
of the train list, as in steps 2, 3 and 7.  A fix is then at most
MAX_READINGS rounds of (BEAM partial moves) x (readings x levels) predictions,
each prediction one step3-cached neighbour sweep over ~1000 train rows times
11 columns.  That is a few thousand sweeps per batch, and the 50 poorly
scoring test batches share the one preparation pass: a handful of seconds for
the split on an ordinary laptop, well inside the 90s budget.  LEVELS and BEAM
are the two dials that trade accuracy for time if a cellar ever has a much
wider sheet.
"""

from statistics import median

import step1
import step2
import step3
import step4
import step7

# The bar a fix is aiming at, borrowed rather than restated: step4 decides
# "worth sending to the panel" here, step6 calls a batch poor below it, and
# step7 gives its verdicts against it.
BAR = step4.WORTH_THRESHOLD

# Candidate levels offered per reading, taken at the quantiles of that
# reading among the batches that scored well.  Nine covers the range the good
# batches actually occupy without proposing nine near-identical tank moves.
LEVELS = 9

# Good batches resembling this one whose readings are also offered wholesale.
# A level that worked for a batch like this one is better evidence than a
# cellar-wide quantile, so these go in as well.
PEERS = 12

# Partial moves carried from one round to the next.  Wide enough that a
# cheap first move which only pays off alongside a second one survives,
# narrow enough that the search stays a few thousand predictions.
BEAM = 6

# Most readings a fix may ask the cellar to change.  Beyond three tanks it is
# not a correction any more, it is a different wine.
MAX_READINGS = 3

# A move must raise the predicted score by this much to count as helping at
# all, so a fix is never built out of floating-point dust.
MIN_LIFT = 0.01

# A reading is not reported as changed unless it moves this far in its own
# spreads: a proposal that rounds to the value already in the tank is noise.
MIN_MOVE = 0.02

TINY = 1e-12


def _names(header):
    return [str(name).strip() for name in header]


def _key(name):
    """A column name reduced to what a person typing it would agree on."""
    plain = str(name).strip().rstrip("+-").strip().lower()
    return plain.replace(" ", "").replace("_", "").replace("-", "")


class _Cellar:
    """Everything a fix needs from one train set, built once.

    Holds the lab readings' indices, one robust spread per reading (the cost
    yardstick), and the candidate levels each reading may be moved to, drawn
    from the batches that scored at or above the bar.
    """

    __slots__ = ("header", "names", "x_indices", "y_index", "spreads",
                 "levels", "good_rows", "good_points", "scales", "middles",
                 "by_key", "goal_keys")

    def __init__(self, train):
        self.header = train[0]
        self.names = _names(train[0])
        self.y_index = step2.quality_column(train[0])
        self.x_indices = step2.reading_columns(train[0])

        goals = set(i for i, _d in step1.goal_columns(train[0]))
        self.goal_keys = set(_key(self.names[i]) for i in goals
                             if i < len(self.names))

        # Readings by the name a person would type, for ONLY matching.
        self.by_key = {}
        for i in self.x_indices:
            if i < len(self.names):
                self.by_key.setdefault(_key(self.names[i]), i)

        rows = []
        for row in train[1:]:
            if self.y_index >= len(row) or row[self.y_index] is None:
                continue
            try:
                rows.append((row, float(row[self.y_index])))
            except (TypeError, ValueError):
                continue

        # One column per reading, gaps filled with that reading's median --
        # the same least-opinionated stand-in steps 2, 5, 6 and 7 use.
        columns = {}
        for i in self.x_indices:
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
            middle = median(known) if known else 0.0
            columns[i] = [middle if v is None else v for v in raw]

        self.middles = dict((i, median(columns[i]) if columns[i] else 0.0)
                            for i in self.x_indices)

        # The cost yardstick: a reading's own robust spread, over every batch,
        # so the divisor does not depend on which batches scored well.
        self.spreads = {}
        for i in self.x_indices:
            column = columns[i]
            self.spreads[i] = step2._spread(column) if column else 1.0

        # The batches worth imitating, and their readings, kept whole so a
        # resembling good batch can be offered as a package of levels.
        self.good_rows = [row for row, score in rows if score >= BAR]

        self.levels = {}
        for i in self.x_indices:
            good = []
            for row in self.good_rows:
                value = row[i] if i < len(row) else None
                if value is None:
                    continue
                try:
                    good.append(float(value))
                except (TypeError, ValueError):
                    continue
            if not good:
                good = list(columns[i])
            self.levels[i] = self._quantiles(good)

        # Scaled vectors of the good batches, for finding the ones that
        # resemble a given batch.  Scaled by the same spreads, so "resembles"
        # here means what it means everywhere else in the assistant.
        self.good_points = [self._vector(row) for row in self.good_rows]
        self.scales = [self.spreads[i] for i in self.x_indices]

    def _quantiles(self, values):
        """LEVELS levels spanning where the good batches sit on this reading.

        Equal counts, not equal widths: the readings are skewed (chlorides and
        residual sugar carry long right tails, which is why step1 reports
        medians and step2 uses the MAD), and equal-width levels on a skewed
        reading would propose a handful of extremes nobody has ever made.
        """
        ordered = sorted(values)
        n = len(ordered)
        if n == 0:
            return []
        out = []
        seen = set()
        for q in range(1, LEVELS + 1):
            position = (n * q) // (LEVELS + 1)
            if position >= n:
                position = n - 1
            value = float(ordered[position])
            if value in seen:
                continue
            seen.add(value)
            out.append(value)
        return out

    def _vector(self, row):
        """One batch's readings, each divided by its own spread."""
        out = []
        for i in self.x_indices:
            value = row[i] if i < len(row) else None
            if value is None:
                value = self.middles[i]
            else:
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    value = self.middles[i]
            out.append(value / self.spreads[i])
        return out

    def peers(self, row, count=PEERS):
        """The good batches whose lab sheets most resemble this one.

        Their readings are offered as candidate levels alongside the
        quantiles: "this is what the nearest wine that scored well looked
        like" is the most concrete advice the records can give.
        """
        if not self.good_points:
            return []
        target = self._vector(row)
        ranked = sorted(range(len(self.good_points)),
                        key=lambda j: step2._squared_distance(
                            target, self.good_points[j]))
        return [self.good_rows[j] for j in ranked[:count]]


# Cached by the identity of the train list, like steps 2, 3 and 7; the train
# object is kept in the value so a recycled id() is detected.
_sessions = {}


def _cellar(train):
    key = id(train)
    entry = _sessions.get(key)
    if entry is None or entry[0] is not train:
        entry = (train, _Cellar(train))
        _sessions[key] = entry
    return entry[1]


# The names from the last call's ONLY that matched no lab reading.
_unmatched = []


def unmatched():
    """Names from the last fix()'s ONLY that matched no lab reading.

    Including a goal column, which is refused: "adjust the quality" is not a
    change to the chemistry.  Kept here rather than raised, so a typo in a
    restriction list costs the winemaker an explanation and not a crash.
    """
    return list(_unmatched)


def _allowed(cellar, only):
    """Which reading indices this fix may touch.

    With ONLY unset, every lab reading.  With ONLY given, those of its names
    that match a lab reading -- a goal column never does, by construction,
    since the candidates come from step2.reading_columns.
    """
    global _unmatched
    _unmatched = []

    if only is None:
        return list(cellar.x_indices)

    if isinstance(only, str):
        only = [only]

    chosen = []
    for name in only:
        i = cellar.by_key.get(_key(name))
        if i is None:
            _unmatched.append(str(name).strip())
            continue
        if i not in chosen:
            chosen.append(i)
    return chosen


def _candidates(cellar, row, allowed):
    """{reading index: [levels to try]}, nearest-to-current first.

    Each reading's levels are the good batches' quantiles plus the readings of
    the good batches that resemble this one, with anything too close to the
    current value dropped -- proposing the level already in the tank is not a
    change.  Ordering them by how far they are from the current value is what
    makes the beam search try cheap moves before expensive ones.
    """
    peer_levels = {}
    for peer in cellar.peers(row):
        for i in allowed:
            value = peer[i] if i < len(peer) else None
            if value is None:
                continue
            try:
                peer_levels.setdefault(i, []).append(float(value))
            except (TypeError, ValueError):
                continue

    out = {}
    for i in allowed:
        current = _value_of(cellar, row, i)
        spread = cellar.spreads[i]
        pool = list(cellar.levels.get(i, [])) + peer_levels.get(i, [])

        kept = []
        seen = set()
        for value in pool:
            if abs(value - current) / spread < MIN_MOVE:
                continue
            marker = round(value, 6)
            if marker in seen:
                continue
            seen.add(marker)
            kept.append(value)

        kept.sort(key=lambda value: abs(value - current))
        if kept:
            out[i] = kept
    return out


def _value_of(cellar, row, i):
    """A batch's current reading, with a gap read as the cellar's median."""
    value = row[i] if i < len(row) else None
    if value is None:
        return cellar.middles[i]
    try:
        return float(value)
    except (TypeError, ValueError):
        return cellar.middles[i]


def _cost(cellar, row, moves):
    """How big a change this is, in typical batch-to-batch differences.

    Summed, not squared and rooted, because touching a second tank should cost
    the winemaker something -- see the note at the top of the module.
    """
    total = 0.0
    for i, value in moves.items():
        total += abs(value - _value_of(cellar, row, i)) / cellar.spreads[i]
    return total


def _applied(cellar, row, moves):
    """ROW with the proposed readings written in, everything else untouched."""
    out = list(row)
    for i, value in moves.items():
        if i < len(out):
            out[i] = value
    return out


def _score(train, cellar, row, moves, memo):
    """The predicted Quality+ of ROW once these moves are made.

    step3.predict, which is step2.guess with its neighbour sweep cached, so
    the number a fix is judged by is the same number step7.verdict and
    step4.worth would give the changed batch afterwards.
    """
    key = tuple(sorted((i, round(value, 10)) for i, value in moves.items()))
    found = memo.get(key)
    if found is None:
        found = step3.predict(train, _applied(cellar, row, moves))
        memo[key] = found
    return found


def _better(a, b):
    """Is proposal A the one to hand over, rather than B?

    Cheapest first, then fewest tanks touched, then highest predicted score:
    the winemaker asked for the smallest change, and of two equally small ones
    wants the one that disturbs least and lands highest.
    """
    if b is None:
        return True
    cost_a, count_a, score_a = a
    cost_b, count_b, score_b = b
    if cost_a < cost_b - TINY:
        return True
    if cost_a > cost_b + TINY:
        return False
    if count_a != count_b:
        return count_a < count_b
    return score_a > score_b


def fix(train, row, only=None):
    """The smallest change to this batch's chemistry predicted to lift it.

    Returns {lab reading name: new value} -- only the readings that change, so
    the winemaker reads it as a work order for the cellar.  The levels offered
    are ones that batches in this cellar have actually had, and the change is
    judged by step3.predict against step4's 6-point bar, so a fix that clears
    the bar is one step7.verdict would afterwards call premium.

    "Smallest" is measured in each reading's own robust spread and summed over
    the readings touched, so moving one tank a long way beats moving four a
    little -- see the note at the top of the module.

    With ONLY, only those columns are moved; a goal column can never be among
    them, and names that match nothing are reported by unmatched() rather than
    raised.  An empty dict is a real answer: nothing we can reach from here,
    within the columns allowed, is predicted to help this batch at all.
    """
    if not train or len(train) < 2 or row is None:
        return {}

    cellar = _cellar(train)
    if not cellar.x_indices:
        return {}

    allowed = _allowed(cellar, only)
    if not allowed:
        return {}

    base = step3.predict(train, row)
    candidates = _candidates(cellar, row, allowed)
    if not candidates:
        return {}

    memo = {}
    names = cellar.names

    # The best lift that does not reach the bar, kept as the fallback answer:
    # "we cannot make this premium, but this is how to make it better" beats
    # handing back nothing.
    best_partial = None
    best_partial_key = None

    # Partial moves carried between rounds: [(key, moves, score)].
    beam = [((), {}, base)]
    depth = min(MAX_READINGS, len(allowed))

    for _round in range(depth):
        reached = None
        reached_key = None
        extended = []

        for _key_so_far, moves, _score_so_far in beam:
            for i, levels in candidates.items():
                if i in moves:
                    continue
                for value in levels:
                    trial = dict(moves)
                    trial[i] = value
                    score = _score(train, cellar, row, trial, memo)
                    cost = _cost(cellar, row, trial)
                    ranking = (cost, len(trial), score)

                    if score >= BAR:
                        if _better(ranking, reached_key):
                            reached_key = ranking
                            reached = trial
                    elif score >= base + MIN_LIFT:
                        if _better(ranking, best_partial_key):
                            best_partial_key = ranking
                            best_partial = trial

                    extended.append((cost, -score, trial))

        # The bar was cleared at this depth, so this is the shallowest fix
        # there is, and the cheapest at that depth.  Nothing deeper can be
        # smaller, so stop here rather than touching another tank.
        if reached is not None:
            return _as_order(cellar, names, reached)

        if not extended:
            break

        # Carry the cheapest, highest-scoring partial moves forward.
        extended.sort(key=lambda item: (item[0], item[1]))
        beam = []
        seen = set()
        for cost, negative, trial in extended:
            marker = tuple(sorted((i, round(v, 10)) for i, v in trial.items()))
            if marker in seen:
                continue
            seen.add(marker)
            beam.append((marker, trial, -negative))
            if len(beam) >= BEAM:
                break

        if not beam:
            break

    if best_partial is not None:
        return _as_order(cellar, names, best_partial)
    return {}


def _as_order(cellar, names, moves):
    """The moves as the winemaker reads them: {column name: new value}.

    Keyed by the header's own column names (not the prettified ones step7
    speaks), because this is a work order that has to line up with the lab
    sheet.  Values are rounded to the precision the reading deserves, from how
    wide it runs -- step7._decimals already works that out, so it is reused.
    """
    order = {}
    for i, value in sorted(moves.items()):
        spread = cellar.spreads[i]
        decimals = step7._decimals(spread * 4.0)
        order[names[i]] = float(round(float(value), max(2, decimals)))
    return order


def _describe(cellar, row, order):
    """One line per changed reading: the cellar's word for it, and the move."""
    parts = []
    names = cellar.names
    lookup = dict((names[i], i) for i in cellar.x_indices if i < len(names))
    for name, value in order.items():
        i = lookup.get(name)
        if i is None:
            parts.append("%s -> %g" % (name, value))
            continue
        current = _value_of(cellar, row, i)
        direction = "up" if value > current else "down"
        parts.append("%s %s from %g to %g (%.2f spreads)"
                     % (step7._pretty(name), direction, current, value,
                        abs(value - current) / cellar.spreads[i]))
    return parts


if __name__ == "__main__":
    import sys
    import time
    from statistics import mean, median

    if len(sys.argv) > 1:
        rows = step1._load_csv(sys.argv[1])
        train, test = step2._split(rows)
        cellar = _cellar(train)
        y_index = step2.quality_column(rows[0])
        name = str(rows[0][y_index]).strip()

        # The batches the winemaker would bring to this step: the ones our own
        # predictor flags as heading for a poor score.
        poor = [probe for probe in test if step7.verdict(train, probe) == "poor"]
        poor = poor[:50]

        print("%d train batches, %d held out, %d flagged poor"
              % (len(train) - 1, len(test), len(poor)))

        started = time.time()
        orders = [fix(train, probe) for probe in poor]
        elapsed = time.time() - started

        lifted = 0
        empty = 0
        sizes = []
        touched = []
        for probe, order in zip(poor, orders):
            if not order:
                empty += 1
                continue
            moves = dict((cellar.names.index(n), v) for n, v in order.items())
            after = step3.predict(train, _applied(cellar, probe, moves))
            if after >= BAR:
                lifted += 1
            sizes.append(_cost(cellar, probe, moves))
            touched.append(len(order))

        print("  %.2fs for all %d fixes (%.2fs each)\n"
              % (elapsed, len(poor), elapsed / max(1, len(poor))))
        print("  lifted over the %.0f-point bar   %d of %d"
              % (BAR, lifted, len(poor)))
        print("  improved but short of the bar  %d" % (len(sizes) - lifted))
        print("  nothing reachable helped       %d" % empty)
        if sizes:
            print("  readings touched               mean %.2f, median %.0f"
                  % (mean(touched), median(touched)))
            print("  size of change (spreads)       mean %.2f, median %.2f"
                  % (mean(sizes), median(sizes)))

        print("\nhow the work orders read:")
        shown = 0
        for probe, order in zip(poor, orders):
            if shown >= 3 or not order:
                continue
            before = step3.predict(train, probe)
            moves = dict((cellar.names.index(n), v) for n, v in order.items())
            after = step3.predict(train, _applied(cellar, probe, moves))
            print("\n  batch at %s %.1f, expect %.1f -> %.1f:"
                  % (name, float(probe[y_index]), before, after))
            for line in _describe(cellar, probe, order):
                print("    " + line)
            shown += 1

        # The second request: the cellar can only reach two of the dials.
        print("\n\nif we can only adjust sulphates and acidity:")
        restricted = ["Sulphates", "Volatileacidity", "Fixedacidity", "CitricAcid"]
        started = time.time()
        shown = 0
        lifted = 0
        counted = 0
        for probe in poor:
            order = fix(train, probe, only=restricted)
            counted += 1
            if order:
                moves = dict((cellar.names.index(n), v) for n, v in order.items())
                if step3.predict(train, _applied(cellar, probe, moves)) >= BAR:
                    lifted += 1
            if shown < 3 and order:
                before = step3.predict(train, probe)
                moves = dict((cellar.names.index(n), v) for n, v in order.items())
                after = step3.predict(train, _applied(cellar, probe, moves))
                print("\n  batch at %s %.1f, expect %.1f -> %.1f:"
                      % (name, float(probe[y_index]), before, after))
                for line in _describe(cellar, probe, order):
                    print("    " + line)
                shown += 1
        elapsed = time.time() - started

        print("\n  %.2fs for %d restricted fixes" % (elapsed, counted))
        print("  lifted over the bar on those dials alone  %d of %d"
              % (lifted, counted))
        if unmatched():
            print("  names we could not match: " + ", ".join(unmatched()))
    else:
        print("usage: python step8.py <data.csv>")
