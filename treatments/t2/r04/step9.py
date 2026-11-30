"""step9.py -- "is this lab sheet trustworthy, and have we seen its like before?"

The winemaker's last two requests, answered by two public functions:

  odd(train, row)    "Flag any lab sheet that looks wrong: a typo, a broken
                      sensor, a reading that doesn't fit."  -> True/False
  novel(train, row)  "Warn me when a batch is unlike anything we've made
                      before, so I don't trust a prediction for it."  -> True/False

Both are gatekeepers for the rest of the assistant rather than new predictors.
Everything they measure a reading against comes from the same places the
earlier steps measure readings against: step1 for the data model and which
columns are goals, step2.reading_columns for which columns are lab readings
(a goal cell is what the panel says afterwards, not something the lab can
mistype), step2._spread for the robust per-reading yardstick, and
step2._squared_distance for "how far apart are two lab sheets".  So "runs high"
and "resembles" mean here exactly what they meant in steps 2, 5, 6, 7 and 8.

Why these are two questions and not one
---------------------------------------
They both come out as "don't act on this row", and answering them with one
number would be the easy mistake.  They are different failures:

  * odd() is about the *sheet*: a number that cannot be right, or a
    combination of numbers that cannot be right together.  pH 33 is a dropped
    decimal point; free SO2 above total SO2 is arithmetically impossible; a
    density of 0.9 with that much sugar is a sensor that has drifted.  The
    wine may be fine -- the paperwork is not.  The fix is to re-run the
    sample.
  * novel() is about the *cellar*: every number is plausible, the sheet is
    sound, but we have never made anything like this, so the local averages
    steps 2-4 are built on have nothing nearby to average.  The wine is real
    and the paperwork is fine -- the prediction is the thing not to trust.
    The fix is to send it to the panel rather than guess.

A sheet can be odd without being novel (a typo lands a batch in a corner of
the cellar nobody has visited, but also outside what a sensor can report) and
novel without being odd (a genuinely unusual wine, every reading within range).
Each is reported on its own terms.

How odd() decides
-----------------
Three tests, any one of which is enough, because they catch three different
mistakes:

  1. A single reading far outside the cellar's own range for it, measured in
     robust spreads off the median (a modified z-score).  The spread is the MAD
     rather than a standard deviation for the usual reason -- chlorides and
     residual sugar carry long right tails, and a standard deviation lets those
     tails inflate the divisor until a genuine typo looks ordinary.  The
     threshold is deliberately far out (SINGLE_Z): the winemaker wants typos
     flagged, not every unusual-but-real barrel, and this test alone cannot
     tell those apart, so it is set where only a dropped decimal or a dead
     sensor reaches.

  2. A relationship between readings that the wine itself cannot break.  Free
     SO2 is a part of total SO2, so free above total is not an unusual wine,
     it is a transcription error, and no amount of data is needed to know that.
     These are declared once, matched by column name the way step8 matches
     ONLY names, and skipped silently when a cellar's sheet does not carry
     those columns.

  3. A reading that does not fit the rest of its own sheet.  This is the
     "reading that doesn't fit" in the request, and it is the one neither of
     the others catches: each reading is predicted from the batch's *other*
     readings by averaging the nearest past batches on those others alone
     (step2.guess's local average, pointed at a reading instead of at
     Quality+), and the gap is measured in that reading's spread.  A density
     of 0.994 is unremarkable in the cellar and arithmetically fine, but on a
     sheet whose sugar and alcohol both say 0.9978 it is a drifted sensor.
     Only the worst-fitting reading is judged, against FIT_Z, and only when
     the cellar has enough batches for the local average to mean anything.

How novel() decides
-------------------
Distance to the nearest train batch, over the scaled readings, compared
against how far apart the cellar's own batches normally are.  Concretely: the
train batches' own nearest-neighbour distances are collected once, and a new
batch is novel when its nearest neighbour sits further away than NOVEL_SHARE
of those -- i.e. further from the cellar than the cellar's most isolated
batches are from each other.  That is a statement about this cellar and needs
no threshold in chemical units.

Nearest-neighbour distance, and not a count inside a fixed radius or a density
estimate, because the thing being protected is specifically step2's
prediction: step2.guess averages the NEIGHBOURS closest batches, so a batch is
untrustworthy to exactly the degree that its closest batch is far.  The same
quantity that makes the prediction weak is the quantity being thresholded.

Cost
----
Everything derived from a train set -- the per-reading medians and spreads, the
scaled vectors, and the train batches' own nearest-neighbour distances -- is
built once and cached by the identity of the train list, as in steps 2, 3, 7
and 8.  That preparation is one O(n^2) sweep over the train rows on the scaled
readings (1279^2 / 2 distances over 11 columns, well under a second in plain
Python, and it is paid once per split, not once per batch).

Per batch afterwards: novel() is one sweep over the train vectors.  odd() is
the same sweep reused, plus one leave-one-reading-out local average per
reading -- 11 sweeps over the train rows, each on 10 columns.  So ~12 sweeps
per batch, 320 batches, ~1279 rows: a few tens of millions of multiplies for
the whole split, a handful of seconds.  The two functions share one cache per
batch, so calling both on the same row costs barely more than calling one, and
the stated workload (320 of each) is comfortably inside the 90s budget.
"""

from statistics import median

import step1
import step2

# How far off its own median a single reading must sit, in robust spreads,
# before the sheet is called wrong.  Set far out on purpose: this test cannot
# distinguish an unusual wine from a typo, so it only fires where no real
# reading goes -- a dropped decimal point, a sensor reading zero or railed.
SINGLE_Z = 8.0

# How badly the worst reading must disagree with the rest of its own sheet.
# Lower than SINGLE_Z because this test has corroboration: the other ten
# readings all point somewhere else, so a smaller gap is already evidence.
FIT_Z = 5.0

# Past batches averaged when predicting one reading from the others.  Matches
# step2.NEIGHBOURS, so "what the cellar expects here" is the same kind of
# local average the predictions themselves rest on.
FIT_NEIGHBOURS = step2.NEIGHBOURS

# Train batches needed before the fit test is used at all.  Below this the
# local average is itself noise, and a quiet pass is better than a guess.
MIN_FIT_ROWS = 40

# A batch is novel when its nearest train batch is further away than this
# share of the train batches' own nearest-neighbour distances.  At 0.99, a
# batch is novel when it is more isolated from the cellar than all but the
# cellar's own 1% most isolated batches -- which is what "unlike anything
# we've made" should mean.
NOVEL_SHARE = 0.99

# Floor on that distance threshold, as a multiple of the typical gap between
# neighbouring batches.  A cellar with many near-duplicate batches has a tiny
# 99th percentile, and without this floor an ordinary batch would be called
# novel for sitting a normal distance from its neighbour.
NOVEL_FLOOR = 3.0

# Relationships the wine cannot break, whatever the sheet says.  Each is
# (name, name, note): the first reading is a part of the second, so the first
# exceeding the second is arithmetic, not chemistry.  Matched by name the way
# step8 matches its ONLY list, and skipped when a cellar's sheet lacks them.
IMPOSSIBLE_PARTS = [
    ("freeso2", "totalso2", "free SO2 cannot exceed total SO2"),
]

# Readings that cannot be negative or zero on a real sheet: a zero here is a
# sensor that reported nothing, not a wine without acidity.  Citric acid is
# deliberately absent -- it is genuinely 0 in many batches.
POSITIVE_READINGS = ("fixedacidity", "volatileacidity", "density", "ph",
                     "sulphates", "alcohol", "totalso2")

TINY = 1e-12


def _key(name):
    """A column name reduced to what a person typing it would agree on.

    Same normalization step8 uses for its ONLY names and step7 for its
    spoken words, so "TotalS02", "total SO2" and "total_so2" are one column.
    """
    plain = str(name).strip().rstrip("+-").strip().lower()
    return plain.replace(" ", "").replace("_", "").replace("-", "")


class _Cellar:
    """Everything both tests need from one train set, built once.

    Holds the lab readings' indices, one median and one robust spread per
    reading (the yardstick for "far off"), the scaled reading vectors (so
    distances mean what they mean elsewhere in the assistant), and the train
    batches' own nearest-neighbour distances (the yardstick for "unlike
    anything we've made").
    """

    __slots__ = ("names", "by_key", "x_indices", "middles", "spreads",
                 "points", "novel_cutoff", "rows", "cache")

    def __init__(self, train):
        self.names = [str(name).strip() for name in train[0]]
        self.x_indices = step2.reading_columns(train[0])

        # Readings by the name a person would type, for the impossible-pair
        # and positive-reading rules.
        self.by_key = {}
        for i in self.x_indices:
            if i < len(self.names):
                self.by_key.setdefault(_key(self.names[i]), i)

        data = [list(row) for row in train[1:]]

        # One column per reading, gaps filled with that reading's median --
        # the same least-opinionated stand-in steps 2, 5, 6, 7 and 8 use.
        columns = {}
        for i in self.x_indices:
            raw = []
            for row in data:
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

        self.middles = {}
        self.spreads = {}
        for i in self.x_indices:
            column = columns[i]
            self.middles[i] = median(column) if column else 0.0
            self.spreads[i] = step2._spread(column) if column else 1.0

        # The readings as a plain table (rows x readings), in x_indices order,
        # which is what the leave-one-reading-out fit test sweeps over.
        self.rows = []
        for j in range(len(data)):
            self.rows.append([columns[i][j] for i in self.x_indices])

        # Scaled vectors: each reading divided by its own spread, exactly as
        # step2 prepares them, so total SO2 in the hundreds cannot decide
        # every distance by itself.
        self.points = []
        for values in self.rows:
            self.points.append([value / self.spreads[i]
                                for value, i in zip(values, self.x_indices)])

        self.novel_cutoff = self._novel_cutoff()
        self.cache = {}

    # -- how far apart this cellar's own batches sit ----------------------

    def _novel_cutoff(self):
        """The distance beyond which a batch is unlike anything we've made.

        Each train batch's distance to its own nearest other train batch is
        collected, and the cutoff is the NOVEL_SHARE quantile of those, with a
        floor of NOVEL_FLOOR times the typical gap.  Both terms are needed: the
        quantile alone collapses on a cellar full of near-duplicates, and the
        floor alone ignores a cellar that is genuinely spread out.

        One O(n^2) sweep, paid once per train set and shared by all 320
        batches of a split.
        """
        points = self.points
        n = len(points)
        if n < 2:
            return float("inf")  # nothing to be unlike: never cry novel

        nearest = [float("inf")] * n
        for a in range(n):
            pa = points[a]
            best = nearest[a]
            for b in range(a + 1, n):
                d = step2._squared_distance(pa, points[b])
                if d < best:
                    best = d
                if d < nearest[b]:
                    nearest[b] = d
            nearest[a] = best

        gaps = sorted(value ** 0.5 for value in nearest if value < float("inf"))
        if not gaps:
            return float("inf")

        position = int(len(gaps) * NOVEL_SHARE)
        if position >= len(gaps):
            position = len(gaps) - 1
        quantile = gaps[position]

        typical = median(gaps)
        floor = NOVEL_FLOOR * typical if typical > TINY else 0.0

        cutoff = max(quantile, floor)
        return cutoff if cutoff > TINY else float("inf")

    # -- one batch's readings --------------------------------------------

    def values_of(self, row):
        """This batch's readings in x_indices order, gaps read as the median.

        A gap is not evidence of a wrong sheet -- a blank cell is a blank
        cell -- so it is filled with the cellar's median, which puts it
        exactly where it has nothing to say about either question.
        """
        out = []
        for i in self.x_indices:
            value = row[i] if i < len(row) else None
            if value is None:
                out.append(self.middles[i])
                continue
            try:
                out.append(float(value))
            except (TypeError, ValueError):
                out.append(self.middles[i])
        return out

    def recorded(self, row, i):
        """The number actually on the sheet for reading i, or None.

        Unlike values_of, this does not substitute a median: the hard rules
        must not fire on a filled-in gap, only on a number somebody wrote.
        """
        value = row[i] if i < len(row) else None
        if value is None:
            return None
        try:
            return float(value)
        except (TypeError, ValueError):
            return None

    def vector(self, row):
        """This batch's readings, scaled by the cellar's own spreads."""
        return [value / self.spreads[i]
                for value, i in zip(self.values_of(row), self.x_indices)]


# Cached by the identity of the train list, like steps 2, 3, 7 and 8; the
# train object is kept in the value so a recycled id() is detected.
_sessions = {}


def _cellar(train):
    key = id(train)
    entry = _sessions.get(key)
    if entry is None or entry[0] is not train:
        entry = (train, _Cellar(train))
        _sessions[key] = entry
    return entry[1]


class _Look:
    """One batch's measurements, computed once and shared by both answers.

    odd() and novel() are called on the same row back to back, and both want
    the scaled vector and the distance to the nearest train batch; this is
    what stops the second call paying for the first one's sweep again.
    """

    __slots__ = ("values", "point", "nearest")

    def __init__(self, cellar, row):
        self.values = cellar.values_of(row)
        self.point = [value / cellar.spreads[i]
                      for value, i in zip(self.values, cellar.x_indices)]

        nearest = float("inf")
        for point in cellar.points:
            d = step2._squared_distance(self.point, point)
            if d < nearest:
                nearest = d
        self.nearest = nearest ** 0.5 if nearest < float("inf") else float("inf")


def _look(cellar, row):
    key = tuple(row)
    found = cellar.cache.get(key)
    if found is None:
        found = _Look(cellar, row)
        cellar.cache[key] = found
    return found


# -- test 1: a single reading nothing in the cellar comes close to ---------


def _worst_single(cellar, look):
    """The biggest modified z-score on this sheet, and which reading it is.

    Each reading's distance from the cellar's median for it, divided by that
    reading's robust spread.  Big here means "no batch we have ever made
    reports a number like this", which for a lab sheet usually means a
    decimal point in the wrong place.
    """
    worst = 0.0
    which = None
    for slot, i in enumerate(cellar.x_indices):
        spread = cellar.spreads[i]
        if spread <= TINY:
            continue
        z = abs(look.values[slot] - cellar.middles[i]) / spread
        if z > worst:
            worst = z
            which = i
    return worst, which


# -- test 2: relationships the wine cannot break --------------------------


def _breaks_arithmetic(cellar, row):
    """True when the sheet contradicts itself, whatever the cellar contains.

    Only fires on numbers actually written on the sheet, and only on
    relationships that hold by definition: a part cannot exceed its whole, and
    a reading that is always positive in wine cannot be zero or negative.  No
    data is consulted, because none is needed -- which is also why these need
    no threshold and admit no false alarm from an unusual-but-real batch.
    """
    for part_key, whole_key, _note in IMPOSSIBLE_PARTS:
        part_i = cellar.by_key.get(part_key)
        whole_i = cellar.by_key.get(whole_key)
        if part_i is None or whole_i is None:
            continue  # this cellar's sheet does not carry both columns
        part = cellar.recorded(row, part_i)
        whole = cellar.recorded(row, whole_i)
        if part is None or whole is None:
            continue
        if part > whole + TINY:
            return True

    for name_key in POSITIVE_READINGS:
        i = cellar.by_key.get(name_key)
        if i is None:
            continue
        value = cellar.recorded(row, i)
        if value is None:
            continue
        if value <= 0.0:
            return True

    return False


# -- test 3: a reading that does not fit the rest of its own sheet ---------


def _worst_misfit(cellar, look):
    """How badly the worst-fitting reading disagrees with the others, in spreads.

    For each reading in turn: find the FIT_NEIGHBOURS past batches closest to
    this one on *all the other* readings, average what they report for the
    reading being judged (distance-weighted, exactly as step2.guess averages
    panel scores), and measure the gap in that reading's spread.

    Leaving the judged reading out of the distance is the whole point: include
    it and the nearest batches are the ones that share the suspect number, and
    a drifted sensor predicts itself.  Returns (0.0, None) when the cellar is
    too small for the local average to carry any weight.
    """
    n = len(cellar.points)
    if n < MIN_FIT_ROWS:
        return 0.0, None

    k = min(FIT_NEIGHBOURS, n)
    worst = 0.0
    which = None

    for slot, i in enumerate(cellar.x_indices):
        spread = cellar.spreads[i]
        if spread <= TINY:
            continue

        target = look.point
        best = []  # (distance on the other readings, this reading's value)
        limit = float("inf")
        for j, point in enumerate(cellar.points):
            # Squared distance over every reading except the judged one.
            total = 0.0
            for s in range(len(point)):
                if s == slot:
                    continue
                gap = target[s] - point[s]
                total += gap * gap
                if total >= limit:
                    break
            else:
                value = cellar.rows[j][slot]
                if len(best) < k:
                    best.append((total, value))
                    best.sort()
                    limit = best[-1][0]
                elif total < limit:
                    best[-1] = (total, value)
                    best.sort()
                    limit = best[-1][0]

        if not best:
            continue

        # Inverse-distance blend, step2.guess's own weighting: a batch that
        # matches the other ten readings almost exactly should dominate.
        total_weight = 0.0
        blended = 0.0
        exact = None
        for d, value in best:
            if d <= 0.0:
                exact = value
                break
            weight = 1.0 / d
            blended += weight * value
            total_weight += weight

        if exact is not None:
            expected = exact
        elif total_weight > 0.0:
            expected = blended / total_weight
        else:
            expected = median([value for _d, value in best])

        z = abs(look.values[slot] - expected) / spread
        if z > worst:
            worst = z
            which = i

    return worst, which


# -- the answers ----------------------------------------------------------


def odd(train, row):
    """True when this lab sheet looks wrong rather than merely unusual.

    Three ways a sheet earns the flag, any one sufficient:

      * it contradicts itself -- free SO2 above total SO2, or a reading that
        is always positive in wine reported as zero.  No threshold and no data
        needed: this is arithmetic, and it is the clearest typo there is.
      * one reading sits SINGLE_Z robust spreads off the cellar's median for
        it, i.e. a number no batch we have made comes near -- a dropped
        decimal point or a railed sensor.
      * one reading disagrees by FIT_Z spreads with what the rest of its own
        sheet implies, judged by the past batches that match the other
        readings.  This is the "reading that doesn't fit": each number is
        plausible on its own, but they cannot all be true of one wine.

    False does not mean the wine is good -- that is step7.verdict's question.
    It means the paperwork can be believed, so the rest of the assistant may
    act on it.  With no train rows there is nothing to compare against, so
    only the self-contradiction test can speak.
    """
    if row is None:
        return False
    if not train or len(train) < 1:
        return False

    cellar = _cellar(train)
    if not cellar.x_indices:
        return False

    # Arithmetic first: it needs no train rows and admits no false alarm.
    if _breaks_arithmetic(cellar, row):
        return True

    if not cellar.points:
        return False

    look = _look(cellar, row)

    single, _which = _worst_single(cellar, look)
    if single >= SINGLE_Z:
        return True

    misfit, _which = _worst_misfit(cellar, look)
    return misfit >= FIT_Z


def novel(train, row):
    """True when this batch is unlike any batch in TRAIN.

    Measured as the distance from this batch's scaled lab sheet to the nearest
    train batch's, against how far apart the cellar's own batches sit: novel
    means further from everything we have made than all but the most isolated
    1% of our batches are from their own nearest neighbour (with a floor at
    NOVEL_FLOOR typical gaps, so a cellar of near-duplicates does not make
    every batch look novel).

    This is a warning about the *prediction*, not about the wine.  step2.guess
    and everything built on it -- step3's verdicts, step4's "worth sending",
    step7's reasons, step8's fixes -- average the nearest past batches, so when
    the nearest past batch is far away there is nothing to average and the
    number they return is an extrapolation.  A True here is the winemaker's
    cue to send the batch to the panel instead of trusting us.

    An empty or single-row train set makes everything novel in principle, but
    there is no scale to say so with, so it reports False and leaves the
    judgement to the caller.
    """
    if row is None:
        return False
    if not train or len(train) < 2:
        return False

    cellar = _cellar(train)
    if not cellar.x_indices or len(cellar.points) < 2:
        return False

    cutoff = cellar.novel_cutoff
    if cutoff == float("inf"):
        return False

    return _look(cellar, row).nearest > cutoff


def report(train, row):
    """Both warnings and the numbers behind them, for a sheet worth a look.

    {'odd', 'novel', 'worst reading', 'how far off', 'misfit reading',
     'how badly it fits', 'distance to nearest batch', 'cellar cutoff'} --
    the measurements the two booleans are made from, so the winemaker can see
    why a sheet was flagged and argue with it rather than taking it on trust.
    """
    out = {"odd": False, "novel": False}
    if row is None or not train or len(train) < 1:
        return out

    cellar = _cellar(train)
    if not cellar.x_indices:
        return out

    out["contradicts itself"] = _breaks_arithmetic(cellar, row)
    if not cellar.points:
        out["odd"] = out["contradicts itself"]
        return out

    look = _look(cellar, row)
    single, single_i = _worst_single(cellar, look)
    misfit, misfit_i = _worst_misfit(cellar, look)

    out["worst reading"] = cellar.names[single_i] if single_i is not None else None
    out["how far off"] = single
    out["misfit reading"] = cellar.names[misfit_i] if misfit_i is not None else None
    out["how badly it fits"] = misfit
    out["distance to nearest batch"] = look.nearest
    out["cellar cutoff"] = cellar.novel_cutoff

    out["odd"] = bool(out["contradicts itself"] or single >= SINGLE_Z
                      or misfit >= FIT_Z)
    out["novel"] = novel(train, row)
    return out


if __name__ == "__main__":
    import sys
    import time
    from statistics import mean

    import step1
    import step2 as _step2

    if len(sys.argv) > 1:
        rows = step1._load_csv(sys.argv[1])
        train, test = _step2._split(rows)
        cellar = _cellar(train)
        names = cellar.names

        started = time.time()
        flags = [(odd(train, probe), novel(train, probe)) for probe in test]
        elapsed = time.time() - started

        odd_count = sum(1 for o, _n in flags if o)
        novel_count = sum(1 for _o, n in flags if n)
        both = sum(1 for o, n in flags if o and n)

        print("%d train batches, %d held out -- %.2fs for all %d checks"
              % (len(train) - 1, len(test), elapsed, 2 * len(test)))
        print("  sheet looks wrong        %d of %d" % (odd_count, len(test)))
        print("  unlike anything we make  %d of %d" % (novel_count, len(test)))
        print("  both                     %d" % both)
        print("\n  (a clean split should flag few of either: these are real"
              " sheets of real wine)")

        print("\nhow far the held-out batches sit from the cellar:")
        gaps = [_look(cellar, probe).nearest for probe in test]
        print("  nearest-batch distance   mean %.3f, max %.3f"
              % (mean(gaps), max(gaps)))
        print("  cellar's novelty cutoff  %.3f" % cellar.novel_cutoff)

        # Now the real test: break some sheets on purpose and see if we notice.
        print("\ndeliberately damaged sheets:")

        def damage(row, i, factor=None, value=None):
            hurt = list(row)
            hurt[i] = value if value is not None else float(row[i]) * factor
            return hurt

        ph_i = cellar.by_key.get("ph")
        free_i = cellar.by_key.get("freeso2")
        total_i = cellar.by_key.get("totalso2")
        density_i = cellar.by_key.get("density")
        sugar_i = cellar.by_key.get("residualsugar")

        probe = test[0]
        trials = []
        if ph_i is not None:
            trials.append(("pH decimal point dropped (x10)",
                           damage(probe, ph_i, factor=10.0)))
        if density_i is not None:
            trials.append(("density sensor reads 0.9 flat",
                           damage(probe, density_i, value=0.9)))
        if free_i is not None and total_i is not None:
            swapped = list(probe)
            swapped[free_i], swapped[total_i] = probe[total_i], probe[free_i]
            trials.append(("free and total SO2 transcribed the wrong way round",
                           swapped))
        if sugar_i is not None:
            trials.append(("residual sugar typed 10x",
                           damage(probe, sugar_i, factor=10.0)))
        if ph_i is not None:
            trials.append(("pH sensor dead (reads 0)",
                           damage(probe, ph_i, value=0.0)))

        for note, hurt in trials:
            answer = report(train, hurt)
            print("  %-54s odd %-5s novel %-5s"
                  % (note, answer["odd"], answer["novel"]))
            if answer.get("how far off") is not None:
                print("      worst reading %s at %.1f spreads off the median;"
                      " %s misfits its sheet by %.1f"
                      % (answer["worst reading"], answer["how far off"],
                         answer["misfit reading"], answer["how badly it fits"]))

        print("\n  the untouched sheet, for comparison:")
        answer = report(train, probe)
        print("  %-54s odd %-5s novel %-5s"
              % ("as the lab recorded it", answer["odd"], answer["novel"]))
        print("      worst reading %s at %.1f spreads off the median;"
              " %s misfits its sheet by %.1f"
              % (answer["worst reading"], answer["how far off"],
                 answer["misfit reading"], answer["how badly it fits"]))

        # And a batch invented to be unlike the cellar: every reading pushed
        # to an extreme that is individually plausible.
        print("\na batch unlike anything in the cellar (each reading plausible):")
        stranger = list(test[0])
        for i in cellar.x_indices:
            stranger[i] = cellar.middles[i] + 4.0 * cellar.spreads[i]
        answer = report(train, stranger)
        print("  odd %-5s novel %-5s (nearest batch %.2f away, cutoff %.2f)"
              % (answer["odd"], answer["novel"],
                 answer["distance to nearest batch"], answer["cellar cutoff"]))
        print("  -- the warning the winemaker asked for: every number is one"
              " a sensor\n     could report, so the sheet is not wrong; but"
              " there is nothing\n     nearby to average, so no prediction for"
              " it should be trusted.")
    else:
        print("usage: python step9.py <data.csv>")
