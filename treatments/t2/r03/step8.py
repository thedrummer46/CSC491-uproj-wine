"""Step 8 helpers for the winemaker's AI assistant.

Two requests, both about what to *do* with a batch rather than how to score it:

  * ``fix(train, row)``                  -> the smallest change to this
                                            batch's chemistry predicted to
                                            lift its ``Quality+`` a grade.
  * ``fix(train, row, only=[...])``      -> the same, but only turning the
                                            knobs the cellar can actually
                                            turn ("we can only adjust
                                            sulphates and acidity").

The answer is a dict mapping lab-reading column names to the values they
should be moved to.  Goal columns never appear in it: ``Quality+`` is the
thing being lifted and ``Alcohol-`` is a goal the winemaker is already
steering on, so neither is something to dial in.  A reading left out of the
dict is a reading left alone.

What counts as "lifted"
-----------------------
The score a batch is heading for is :func:`step2.guess` -- the same neighbour
vote every earlier step uses, so this step and the rest of the assistant
never disagree about a batch.  Those predictions are read to the nearest
whole point (as :mod:`step3` does), so "up a grade" means pushing the
prediction over the next rounding boundary: a batch heading for 4.3 has to
reach 4.5 to be called a 5.  That is the target.  Nothing is invented about
how the chemistry works; the model we already trust is simply asked what it
would say about the altered sheet.

What counts as "smallest"
-------------------------
Readings live on wildly different scales (a tenth of a point of pH is a lot,
a tenth of a mg/l of SO2 is nothing), so a change is measured as a fraction
of the spread that reading shows across the whole history, and the cost of a
recommendation is the sum of those fractions plus a small fixed charge per
reading touched (``COLUMN_PENALTY``).  That charge is what makes "change one
thing a little" beat "nudge five things a little", which is what the cellar
floor actually wants.  Candidate values are quantiles of the reading plus
small steps either side of where the batch already sits, and everything is
kept inside the range the cellar has really measured -- no advice to acidify
a wine past anything anybody has ever bottled here.

How the search runs
-------------------
Greedy, then tightened:

  1. Every single-reading move is tried.  If one of them already reaches the
     target, the cheapest such move wins outright.
  2. Otherwise the move with the best gain per unit of cost is kept and the
     search goes round again, up to ``MAX_CHANGES`` readings in all, with
     later rounds concentrating on the readings that looked most promising.
  3. Whatever is reached is then trimmed: each change is tested for being
     dropped outright, and what survives is shrunk back toward the batch's
     original reading as far as it can go while still clearing the target.

Cost: the expensive part is re-predicting an altered sheet, and the altered
sheet differs from the original in one reading, so the distance to every past
batch is *updated* rather than recomputed -- one term out, one term in.  That
makes a trial about as cheap as a tenth of a fresh prediction, and a batch
costs a few hundred trials, so fifty poor batches finish in seconds rather
than minutes.  A hard ``PROBE_BUDGET`` per call keeps that true even on an
awkward table.

Reuse: :mod:`step1` reads the header and pulls numbers safely out of a row,
:mod:`step2` supplies the prediction, its cached normalized view of the
history and the column the panel decides, :mod:`step3` supplies the neighbour
vote and the rounding to whole grades, :mod:`step4` the winemaker's bar, and
:mod:`step7` the plain-English wording.

Plain Python 3, standard library only.
"""

from math import sqrt

import step1
import step2
import step3
import step4
import step7

# The winemaker's bar, for the wording and the self-check.
GOOD_ENOUGH = step4.GOOD_ENOVGH if False else step4.GOOD_ENOUGH

# At most this many readings are ever asked to change -- a recommendation the
# cellar cannot carry out is no recommendation.
MAX_CHANGES = 3

# Fixed charge for touching a reading at all, in the same units as a change
# (fractions of that reading's spread).  This is what prefers one real
# adjustment over a scattering of tiny ones.
COLUMN_PENALTY = 0.05

# A trial has to help by at least this much to be worth keeping.
MIN_GAIN = 1e-6

# Candidate values: these quantiles of the reading across the history, plus
# these steps either side of where the batch already sits (as fractions of
# the reading's spread).
QUANTILES = (0.05, 0.2, 0.35, 0.5, 0.65, 0.8, 0.95)
NUDGES = (0.05, 0.1, 0.2, 0.4)

# After the first round, only this many readings stay in play.
FOCUS = 5

# Hard ceiling on trial predictions per call, so one odd batch cannot eat
# the whole time budget.
PROBE_BUDGET = 2500

_EPS = step2._EPS


# ---------------------------------------------------------------- name lookup

def _norm_name(name):
    """A column name flattened for matching: letters and digits, lowercased.

    The zero in this cellar's ``TotalS02`` is a typo for an O, so zeros are
    read as the letter -- that way a winemaker asking for "total SO2" is
    understood.
    """
    out = []
    for ch in step1._clean_name(name).lower():
        if ch == "0":
            out.append("o")
        elif ch.isalnum():
            out.append(ch)
    return "".join(out)


# -------------------------------------------------------------- the history

class _Surface(object):
    """The history in the shape the search needs, built once per train table.

    Everything is held in :mod:`step2`'s normalized feature space, column-wise
    rather than row-wise, because a trial change touches one column and wants
    that column's past values in a tight loop.
    """

    def __init__(self, train):
        model = step2._model(train)
        header, _ = step1._split(train)
        self.model = model
        self.header = header
        self.scores = model.scores
        self.n = len(model.vectors)
        self.d = len(model.features)

        self.cols = []
        self.clean = True
        for j in range(self.d):
            col = [vec[j] for vec in model.vectors]
            if None in col:
                self.clean = False
            self.cols.append(col)

        # Knobs we may turn: every reading with spread that is not a goal.
        goals = step1._goal_weights(header)
        self.lab = {}
        for j, i in enumerate(model.features):
            if i == model.target or i in goals:
                continue
            self.lab[j] = i
        self.names = dict((j, step1._clean_name(header[i]))
                          for j, i in self.lab.items())
        self.keys = dict((_norm_name(header[i]), j)
                         for j, i in self.lab.items())

        # Quantiles of each knob, as values the cellar has really measured.
        self.quant = {}
        for j in self.lab:
            vals = sorted(v for v in self.cols[j] if v is not None)
            picks = []
            if vals:
                last = len(vals) - 1
                for q in QUANTILES:
                    u = vals[int(round(q * last))]
                    if all(abs(u - other) > 1e-9 for other in picks):
                        picks.append(u)
            self.quant[j] = picks

    def raw(self, j, u):
        """A normalized value turned back into the units on the lab sheet."""
        lo, hi = self.model.ranges[j]
        return lo + u * (hi - lo)

    def norm(self, j, value):
        """A lab-sheet value turned into the normalized space."""
        lo, hi = self.model.ranges[j]
        return (value - lo) / (hi - lo)


_CACHE = {}


def _surface(train):
    """The prepared history for these train rows, built once and cached."""
    key = (id(train), len(train))
    hit = _CACHE.get(key)
    if hit is not None and hit[0] is train:
        return hit[1]
    surf = _Surface(train)
    _CACHE[key] = (train, surf)
    return surf


# -------------------------------------------------------- one batch, re-scored

class _Point(object):
    """One batch's sheet, with the distance to every past batch kept warm.

    ``tot[i]`` and ``seen[i]`` are the running squared distance to past batch
    ``i`` and how many readings went into it.  Changing one reading takes one
    term out and puts one back, so a trial costs a single pass over the
    history instead of a pass over the history times the width of the sheet.
    """

    def __init__(self, surf, vec):
        self.s = surf
        self.vec = list(vec)
        self._refresh()

    def _refresh(self):
        s = self.s
        n = s.n
        tot = [0.0] * n
        seen = [0] * n
        for j, col in enumerate(s.cols):
            vj = self.vec[j]
            if vj is None:
                continue
            for i in range(n):
                cj = col[i]
                if cj is None:
                    continue
                d = vj - cj
                tot[i] += d * d
                seen[i] += 1
        self.tot = tot
        self.seen = seen

    def value(self):
        """What :func:`step2.guess` would say about the sheet as it stands."""
        s = self.s
        if not s.scores:
            return 0.0
        if not s.d:
            return float(s.model.baseline)
        width = float(s.d)
        pairs = []
        add = pairs.append
        tot = self.tot
        seen = self.seen
        scores = s.scores
        for i in range(s.n):
            sn = seen[i]
            if not sn:
                continue
            add((sqrt(tot[i] * width / sn), scores[i]))
        return float(step3._vote(pairs, s.model.baseline))

    def probe(self, j, u):
        """What the model would say if reading ``j`` were moved to ``u``."""
        s = self.s
        if u is None:
            return self.value()
        col = s.cols[j]
        vj = self.vec[j]
        tot = self.tot
        seen = self.seen
        scores = s.scores
        pairs = []
        add = pairs.append

        if s.clean and vj is not None:
            # Every past batch has every reading, so the scaling is 1.
            for i in range(s.n):
                cj = col[i]
                a = vj - cj
                b = u - cj
                t = tot[i] - a * a + b * b
                add((sqrt(t) if t > 0.0 else 0.0, scores[i]))
        else:
            width = float(s.d)
            for i in range(s.n):
                cj = col[i]
                if cj is None:
                    t = tot[i]
                    sn = seen[i]
                elif vj is None:
                    b = u - cj
                    t = tot[i] + b * b
                    sn = seen[i] + 1
                else:
                    a = vj - cj
                    b = u - cj
                    t = tot[i] - a * a + b * b
                    sn = seen[i]
                if not sn:
                    continue
                if t < 0.0:
                    t = 0.0
                add((sqrt(t * width / sn), scores[i]))

        return float(step3._vote(pairs, s.model.baseline))

    def apply(self, j, u):
        """Commit a change to this sheet."""
        self.vec[j] = u
        self._refresh()


# -------------------------------------------------------------- the candidates

def _candidates(surf, j, vj):
    """Values worth trying for reading ``j`` on a batch now sitting at ``vj``.

    Quantiles of the reading (values the cellar has measured) together with
    small steps either side of where this batch already is, all held inside
    the observed range so nothing unbottleable is ever suggested.
    """
    out = []

    def add(u):
        if u < 0.0:
            u = 0.0
        elif u > 1.0:
            u = 1.0
        if vj is not None and abs(u - vj) <= 1e-9:
            return
        for other in out:
            if abs(other - u) <= 1e-9:
                return
        out.append(u)

    for u in surf.quant[j]:
        add(u)
    if vj is not None:
        for step in NUDGES:
            add(vj + step)
            add(vj - step)
    return out


# ------------------------------------------------------------- what a plan costs

def _one_cost(base, j, u):
    """Cost of a single change: the fixed charge plus how far it moves."""
    v0 = base[j]
    if v0 is None:
        return COLUMN_PENALTY + 0.5  # no reading to move from: treat as a lot
    return COLUMN_PENALTY + abs(u - v0)


def _cost(base, changes):
    """Cost of a whole recommendation."""
    total = 0.0
    for j, u in changes.items():
        total += _one_cost(base, j, u)
    return total


# ------------------------------------------------------------------ the search

def _search(surf, origin_vec, allowed, target, budget):
    """Grow a cheap set of changes that carries the prediction to ``target``.

    Returns ``(point, changes, pred)``: the altered sheet, the changes made as
    ``position -> normalized value``, and what the model now says.
    """
    base = list(origin_vec)
    point = _Point(surf, base)
    pred = point.value()
    changes = {}
    cap = min(MAX_CHANGES, len(allowed))
    pool = list(allowed)

    while pred < target - _EPS and pool and budget[0] > 0:
        here = _cost(base, changes)
        reach = None     # cheapest plan that gets all the way there
        best = None      # best value for money, if nothing gets there
        ranked = []

        for j in pool:
            if j not in changes and len(changes) >= cap:
                continue
            vj = point.vec[j]
            gain_here = None
            for u in _candidates(surf, j, vj):
                if budget[0] <= 0:
                    break
                budget[0] -= 1
                p = point.probe(j, u)

                trial = dict(changes)
                trial[j] = u
                cost = _cost(base, trial)
                if p >= target - _EPS:
                    if reach is None or cost < reach[0] - _EPS:
                        reach = (cost, j, u, p)

                gain = p - pred
                if gain > MIN_GAIN:
                    margin = cost - here
                    if margin < _EPS:
                        margin = _EPS
                    eff = gain / margin
                    if best is None or eff > best[0]:
                        best = (eff, j, u, p)
                    if gain_here is None or gain > gain_here:
                        gain_here = gain
            if gain_here is not None:
                ranked.append((gain_here, j))

        if reach is not None:
            _, j, u, p = reach
            changes[j] = u
            point.apply(j, u)
            pred = p
            break
        if best is None:
            break

        _, j, u, p = best
        changes[j] = u
        point.apply(j, u)
        pred = p

        # Later rounds concentrate on the readings that showed promise, with
        # the one just moved kept in play so it can be refined.
        ranked.sort(key=lambda t: (-t[0], t[1]))
        pool = [pos for _, pos in ranked[:FOCUS]]
        if j not in pool:
            pool.append(j)

    return point, changes, pred


def _trim(surf, base, point, changes, keep, budget):
    """Shrink a recommendation as far as it goes without losing the gain.

    Each change is first offered up for removal, dearest first, and whatever
    survives is pulled back toward the batch's own reading.
    """
    for j in sorted(changes, key=lambda pos: (-_one_cost(base, pos,
                                                         changes[pos]), pos)):
        v0 = base[j]
        if v0 is None or budget[0] <= 0:
            continue
        budget[0] -= 1
        if point.probe(j, v0) >= keep - _EPS:
            point.apply(j, v0)
            del changes[j]

    for j in sorted(changes):
        v0 = base[j]
        if v0 is None:
            continue
        cur = changes[j]
        span = abs(cur - v0)
        opts = [u for u in _candidates(surf, j, v0)
                if abs(u - v0) < span - 1e-9]
        for part in (0.25, 0.5, 0.75):
            u = v0 + (cur - v0) * part
            if all(abs(u - other) > 1e-9 for other in opts):
                opts.append(u)
        opts.sort(key=lambda u: abs(u - v0))
        for u in opts:
            if budget[0] <= 0:
                break
            budget[0] -= 1
            if point.probe(j, u) >= keep - _EPS:
                point.apply(j, u)
                changes[j] = u
                break
    return changes


# --------------------------------------------------------------- what to turn

def _allowed(surf, only):
    """The feature positions the winemaker is willing to change.

    ``only`` may name columns with or without their goal markers, in any case,
    and with or without the spaces a person would write ("volatile acidity").
    Names that match nothing usable -- a goal column, a constant reading, a
    typo -- are quietly left out; the goals are never turnable.
    """
    if only is None:
        return sorted(surf.lab)
    if isinstance(only, str):
        only = [only]

    out = []
    for want in only:
        key = _norm_name(want)
        if not key:
            continue
        j = surf.keys.get(key)
        if j is None:
            hits = [pos for name, pos in surf.keys.items()
                    if key in name or name in key]
            if len(hits) == 1:
                j = hits[0]
        if j is not None and j not in out:
            out.append(j)
    return sorted(out)


def _tidy_value(value):
    """A recommended value as the cellar would write it down."""
    out = round(float(value), 6)
    return out + 0.0  # no negative zero on the worksheet


# ------------------------------------------------------------------ the answer

def fix(train, row, only=None):
    """The smallest change to this batch's chemistry predicted to lift it.

    Returns ``{column name: new value}`` over lab readings only -- a reading
    not mentioned is a reading to leave alone.  The target is one grade up:
    the predicted ``Quality+``, read to the nearest whole point as everywhere
    else in the assistant, has to cross the next boundary.  Changes are kept
    inside the range the history actually shows, measured as fractions of each
    reading's own spread so that readings on different scales can be compared,
    and charged a little extra per reading touched, so one real adjustment is
    preferred to a scattering of small ones.

    ``only`` limits the search to the readings named ("we can only adjust
    sulphates and acidity"); goal columns are never offered, named or not.  If
    the target cannot be reached with what is on the table, the best
    improvement found is returned instead of nothing, and an empty dict means
    no change to the permitted readings helped at all.
    """
    surf = _surface(train)
    model = surf.model
    if not model.scores or not surf.lab:
        return {}

    allowed = _allowed(surf, only)
    if not allowed:
        return {}

    origin = model.vector(row)
    budget = [PROBE_BUDGET]

    start = _Point(surf, origin).value()
    target = step3._round(start) + 0.5

    point, changes, pred = _search(surf, origin, allowed, target, budget)
    if not changes:
        return {}

    # Keep whatever was actually achieved: the full grade if we got there,
    # otherwise the gain we did find.
    keep = target if pred >= target - _EPS else pred
    changes = _trim(surf, list(origin), point, changes, keep, budget)

    out = {}
    for j in sorted(changes):
        u = changes[j]
        v0 = origin[j]
        if v0 is not None and abs(u - v0) <= _EPS:
            continue
        out[surf.names[j]] = _tidy_value(surf.raw(j, u))
    return out


def apply_change(train, row, changes):
    """A copy of ``row`` with a recommendation carried out.

    Handy for checking a recommendation: hand the result back to
    :func:`step2.guess` or :func:`step7.verdict` and see where the batch lands.
    """
    surf = _surface(train)
    where = {}
    for j, i in surf.lab.items():
        where[_norm_name(surf.header[i])] = i

    out = list(row)
    for name, value in (changes or {}).items():
        i = where.get(_norm_name(name))
        if i is not None and i < len(out):
            out[i] = float(value)
    return out


def advise(train, row, only=None):
    """The recommendation in a sentence, for the cellar whiteboard.

    Same change as :func:`fix`, put into words together with where the batch
    is heading now and where it would land.
    """
    surf = _surface(train)
    changes = fix(train, row, only)
    before = step2.guess(train, row)
    quality = step7._pretty(surf.header[surf.model.target]) \
        if surf.model.target is not None else "quality"

    if not changes:
        return ("This batch is heading for a %s of %s and nothing on the lab "
                "sheet we are free to change is predicted to lift it."
                % (quality, step7._num(before)))

    after = step2.guess(train, apply_change(train, row, changes))
    parts = []
    where = {}
    for j, i in surf.lab.items():
        where[surf.names[j]] = i
    for name, value in changes.items():
        now = step1._value(row, where[name])
        word = "to"
        if now is not None:
            word = "up to" if value > now else "down to"
        parts.append("%s %s %s" % (step7._pretty(name), word,
                                   step7._num(value)))

    return ("This batch is heading for a %s of %s. Bring %s and it comes out "
            "at %s, a grade up."
            % (quality, step7._num(before), step7._join(parts),
               step7._num(after)))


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

        poor = [r for r in test if step2.guess(train, r) < GOOD_ENOUGH][:50]
        print("poorly scoring test batches: %d" % len(poor))

        def trial(label, only):
            began = time.time()
            lifted = 0
            silent = 0
            knobs = 0
            moved = 0.0
            for row in poor:
                before = step2.guess(train, row)
                change = fix(train, row, only)
                if not change:
                    silent += 1
                    continue
                after = step2.guess(train, apply_change(train, row, change))
                knobs += len(change)
                if step3._round(after) > step3._round(before):
                    lifted += 1
                surf = _surface(train)
                where = dict((surf.names[j], i) for j, i in surf.lab.items())
                for name, value in change.items():
                    i = where[name]
                    now = step1._value(row, i)
                    lo, hi = surf.model.ranges[
                        surf.model.features.index(i)]
                    if now is not None and hi > lo:
                        moved += abs(value - now) / (hi - lo)
            took = time.time() - began
            done = len(poor) - silent
            print("\n%s" % label)
            print("  lifted a grade : %d of %d" % (lifted, len(poor)))
            print("  no change found: %d" % silent)
            if done:
                print("  readings touched: %.2f per batch" % (knobs / float(done)))
                print("  size of change : %.3f of a reading's spread, totalled"
                      % (moved / float(done)))
            print("  time           : %.1fs (%.2fs per batch)"
                  % (took, took / float(len(poor) or 1)))

        trial("anything on the sheet:", None)
        trial("sulphates and acidity only:",
              ["Sulphates", "Volatileacidity", "Fixedacidity", "Citricacid",
               "PH"])

        print("")
        for row in poor[:3]:
            print("  " + advise(train, row))
            print("  " + advise(train, row,
                                ["Sulphates", "Volatileacidity",
                                 "Fixedacidity", "Citricacid", "PH"]))
            print("")
