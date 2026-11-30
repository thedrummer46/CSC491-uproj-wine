#!/usr/bin/env python3 -B
"""
step9.py: two warnings for the winemaker, built on ezr.py and
steps 1-8.

  "Flag any lab sheet that looks wrong: a typo, a broken sensor,
   a reading that doesn't fit."
      -> odd(train, row)

  "Warn me when a batch is unlike anything we've made before, so
   I don't trust a prediction for it."
      -> novel(train, row)

Rows arrive as a list of lists: row[0] is the header of column
names (a name ending in `+` is a goal to maximize, `-` a goal to
minimize, anything else is a lab reading), and the rest are
numbers.  TRAIN is the cellar's own record; ROW is the lab sheet
in question.  Both answers are read off the lab readings only --
a sensor fault is a fact about the sheet, not about the panel's
score, and ROW's goals may well be '?' when we are asked whether
to trust a prediction for it.

Two different questions
-----------------------
It would be easy to answer both with one distance and a
threshold, and wrong.  They fail differently, so they need
different machinery:

  odd    is about *one cell*.  A typo (0.45 keyed as 45) or a
         stuck sensor puts a single reading somewhere no batch
         has ever been, while the other eight readings look
         perfectly normal.  The sheet is not far from the cellar
         in nine dimensions -- it is impossible in one.

  novel  is about *the whole sheet*.  Every reading is plausible
         on its own; it is the combination that is new.  Nothing
         is wrong with the sheet, but the model has no batches
         near it, so its prediction is an extrapolation and the
         winemaker should not trust it.

So `odd` is per-column and `novel` is per-row, and a sheet can be
either, both, or neither.

`odd` -- a reading that doesn't fit
-----------------------------------
ezr.Num keeps a column's mean and standard deviation (Welford, in
ezr.add), and ezr.norm reads any value against them on a 0..1
logistic curve, clamped at +/-3 standard deviations.  That clamp
is the one thing we must not inherit here: it is what makes
distance well behaved for steps 4-8, and it is exactly what hides
a typo (45 and 4.5 both clamp to 1.0).  So `odd` goes back to the
Num itself and reads the z-score uncapped: |x - mu| / sd.

A z-score alone is not enough, for two reasons.

First, the mean and the spread are themselves pulled by the
outlier we are hunting -- one 45 among 640 readings inflates sd
enough to make itself look ordinary.  So each column also gets a
robust reading: the median and the inter-quartile range of
TRAIN's own values, which a handful of bad cells cannot move.  A
cell is flagged when it is beyond ZS standard deviations *or*
beyond IQRS inter-quartile ranges from the median.  Either is
enough; the robust test is the one that catches the keying error.

Second, "beyond the data" deserves its own, blunter test.  TRAIN
records what this cellar has actually measured, so a reading
outside TRAIN's whole observed range -- below every min, above
every max -- is remarkable even when the spread is wide, and a
reading far outside it is a fault.  MARGIN sets how far: a cell
past the range by more than MARGIN of the range's own width is
flagged on that ground alone.  A reading a whisker outside the
range is just a new batch, and is not flagged.

A missing cell ('?') is not odd.  ezr treats '?' as unknown
throughout (ezr.add ignores it, ezr.gap calls it far), and a
blank on a lab sheet is a blank, not a typo.  Flagging blanks
would make `odd` fire on every incomplete sheet and bury the real
faults.

Only lab readings are checked.  Goal columns are the panel's
verdict, not a sensor reading, and ROW's goals are often '?'
here; a table seen through step2._quality_only (as steps 6-8 see
it) demotes Alcohol- to a reading, so alcohol *is* checked --
it comes off an instrument like the rest.

`novel` -- unlike anything we've made before
--------------------------------------------
Here the right primitive is already in ezr and already used by
step5's acquisition and step4's prototypes: ezr.xdist, the root
mean square of per-column gaps, each gap scaled by ezr.norm into
0..1.  Distance in that space is what every earlier step means by
"these two batches look alike", so novelty should be measured the
same way rather than in some new metric of our own.

The question is what to compare that distance against.  A fixed
cutoff would be a number pulled from the air: 0.3 is close in a
tight cellar and far in a varied one.  So the yardstick comes
from TRAIN itself.  For each train row we find its own nearest
neighbour among the other train rows; that gives a distribution
of "how far apart batches we have made normally sit".  A test
batch is novel when its distance to its nearest train neighbour
lies beyond that distribution -- above the QUANT quantile of it,
times a margin FAR.  Calibrating on the data means the answer
means the same thing on any cellar, and a batch is called novel
only by the standard the cellar's own batches set.

Nearest-neighbour, not a centroid: a cellar that makes two
distinct styles has a centroid sitting between them, where no
batch has ever been.  Distance to the nearest actual batch is the
honest reading of "unlike anything we have made".

A sheet whose readings are mostly '?' is novel: ezr.gap scores an
unknown as the maximum gap of 1, so such a sheet lands far from
everything -- which is the right warning.  We have no lab sheet
to place it with, so no prediction for it should be trusted.

Cost
----
This is the one place in the eight steps where the obvious
implementation is too slow.  `novel` needs TRAIN's own
nearest-neighbour distances; done per call that is 320 x 160 x
160 distance computations, which on 1279 train rows would be
hours.  But the yardstick depends only on TRAIN, so it is
computed once per train set and cached, exactly as steps 2, 3, 7
and 8 cache theirs -- one O(n^2) pass over TRAIN, and after that
each call is one O(n) scan.

On the stated workload (160-ish train rows, 320 calls) the
calibration is ~13k distance computations and the calls are ~51k
more: well under a second.  To keep the promise on a bigger
cellar, the calibration samples at most CALIB rows, which bounds
the one-off cost no matter how long the record gets; the scan per
call stays linear in TRAIN, which at 1279 rows is still only a
few hundred thousand cell comparisons for all 320 calls.  `odd`
is one pass over nine columns per call -- free.

Both functions are pure reads: nothing is fitted to ROW, and
calling them in any order, any number of times, gives the same
answers.
"""
import random
from typing import Any

import ezr
import step1
import step2
import step3  # noqa: F401  (imported for the winemaker's step 3)
import step4  # noqa: F401  (imported for the winemaker's step 4)
import step5  # noqa: F401  (imported for the winemaker's step 5)
import step6
import step7  # noqa: F401  (imported for the winemaker's step 7)
import step8  # noqa: F401  (imported for the winemaker's step 8)
from ezr import COL, NUMS, ROW, ROWS, TBL, o

# How far from a column's middle is a reading that "doesn't fit"?
# ZS is in standard deviations (a normal reading is inside 3, so
# this is well beyond unlucky); IQRS is in inter-quartile ranges
# from the median, the robust test that a single bad cell cannot
# soften.  Either one firing is enough.
ZS = 4.5
IQRS = 3.0

# How far outside TRAIN's whole observed range is a fault rather
# than a new batch?  A fraction of the range's own width, so a
# reading just past the edge passes and a keying error does not.
MARGIN = 0.25

# A column needs this many known train values before we will call
# any of its cells odd: below that we do not know its spread well
# enough to accuse a sensor.
MIN_SEEN = 2 * step6.LEAF

# The novelty yardstick, read off TRAIN's own nearest-neighbour
# distances: a test batch is novel when it sits further from the
# cellar than FAR times this quantile of them.
QUANT = 0.9
FAR = 1.5

# Floor for that yardstick, in ezr.xdist units (0..1 over the
# whole lab sheet).  A cellar of near-duplicates would otherwise
# set a yardstick of ~0 and call every new batch novel.
FLOOR = 0.05

# Cap on the one-off calibration, so the O(n^2) pass stays cheap
# on a long record.  Sampled with ezr's own seed, so repeated
# runs agree.
CALIB = 400

# One train set at a time, as steps 2, 3, 7 and 8 do it.
_cache: dict[int, Any] = {}


def odd(train: ROWS, row: ROW) -> bool:
  """True if this lab sheet looks wrong.

  A typo, a stuck sensor, or any single reading that sits where
  no batch of ours has ever been.  Missing readings are not odd,
  and goal columns are not checked: they are the panel's verdict,
  not an instrument's."""
  st = _state(train)
  if st is None:
    return False
  return bool(oddities(train, row))


def novel(train: ROWS, row: ROW) -> bool:
  """True if this batch is unlike any batch in TRAIN.

  Measured by ezr.xdist over the lab readings -- the same
  distance steps 4 and 5 group and steer by -- against a
  yardstick read off how far TRAIN's own batches sit from each
  other.  Novel means: no past batch is near enough for a
  prediction about this one to be an interpolation."""
  st = _state(train)
  if st is None:
    return False
  return _near(st, row) > st.yardstick


#-- which cells look wrong? --------------------------------
def oddities(train: ROWS, row: ROW) -> list[tuple[str, Any, str]]:
  """The readings that look wrong, worst first.

  Each is (column name, the value, why): 'high' or 'low' says
  which way it sits.  `odd` is just "is this list non-empty",
  kept separate so the winemaker can be told *which* cell to go
  look at."""
  st = _state(train)
  if st is None:
    return []
  out = []
  for at, g in st.guards.items():
    x = row[at]
    if x == "?" or isinstance(x, str):
      continue              # a blank is a blank, not a typo
    size = _howOdd(g, x)
    if size > 0:
      out.append((size, st.view.names[at], x,
                  "high" if x > g.mid else "low"))
  out.sort(key=lambda z: -z[0])
  return [(name, x, which) for _, name, x, which in out]


def _howOdd(g: o, x: float) -> float:
  """How far out of line one cell is, or 0 if it is fine.

  Three readings of the same cell, and the strongest wins: the
  z-score (which the outlier itself has helped inflate, so it is
  the conservative one), the robust distance in inter-quartile
  ranges from the median (which it has not), and how far outside
  TRAIN's whole observed range it falls.  The returned size is
  "how many times over the limit", so cells from columns in
  wildly different units can be ranked against each other."""
  sizes = [0.0]
  if g.sd > 0:
    sizes.append(abs(x - g.mu) / g.sd / ZS)
  if g.iqr > 0:
    sizes.append(abs(x - g.mid) / g.iqr / IQRS)
  if g.width > 0:
    over = max(g.lo - x, x - g.hi)
    sizes.append(over / (MARGIN * g.width))
  big = max(sizes)
  return big if big > 1 else 0.0


def _guards(view: TBL, data: ROWS) -> dict[int, o]:
  """What a normal reading looks like, per lab reading.

  mu/sd come off ezr's own Num (already kept by ezr.add as the
  table was built), so they cost nothing.  mid/iqr/lo/hi are read
  off the sorted values: the robust middle and spread, plus the
  whole observed range.  Columns with too few known values get no
  guard at all -- we will not accuse a sensor on three readings."""
  out = {}
  for col in view.x:
    xs = sorted(r[col.at] for r in data
                if r[col.at] != "?" and not isinstance(r[col.at], str))
    if len(xs) < MIN_SEEN or type(col) is ezr.Sym:
      continue              # a symbol has no 'too high' to find
    lo, hi = xs[0], xs[-1]
    out[col.at] = o(mu=col.mu, sd=ezr.div(col),
                    mid=_quantile(xs, 0.5),
                    iqr=(_quantile(xs, 0.75) - _quantile(xs, 0.25)),
                    lo=lo, hi=hi, width=hi - lo)
  return out


def _quantile(xs: NUMS, q: float) -> float:
  "The Qth quantile of sorted XS, by nearest rank."
  if not xs:
    return 0.0
  i = int(q * (len(xs) - 1) + 0.5)
  return xs[min(len(xs) - 1, max(0, i))]


#-- how far is this batch from the cellar? -----------------
def _near(st: o, row: ROW) -> float:
  "Distance from ROW to the nearest batch in TRAIN."
  view, best = st.view, 1e30
  for r in st.rows:
    d = ezr.xdist(view, row, r)
    if d < best:
      best = d
      if best <= 0:
        break               # a duplicate: as un-novel as it gets
  return best


def _yardstick(st: o) -> float:
  """How far apart batches we have made normally sit.

  Each sampled train row's distance to its own nearest neighbour
  among the others, read at the QUANT quantile and widened by
  FAR.  Calibrating on TRAIN is what lets `novel` mean the same
  thing in a tight cellar and a varied one; FLOOR stops a cellar
  of near-duplicates from calling everything novel."""
  rows = st.rows
  if len(rows) < 2:
    return 1e30             # nothing to compare against
  if len(rows) > CALIB:
    rows = random.Random(ezr.the.Seed).sample(rows, CALIB)
  view = st.view
  gaps = []
  for i, r in enumerate(rows):
    best = 1e30
    for j, r2 in enumerate(rows):
      if i != j:
        d = ezr.xdist(view, r, r2)
        if d < best:
          best = d
    if best < 1e30:
      gaps.append(best)
  if not gaps:
    return 1e30
  gaps.sort()
  return max(FLOOR, FAR * _quantile(gaps, QUANT))


#-- state --------------------------------------------------
def _state(train: ROWS) -> o | None:
  "Everything we need about TRAIN, worked out once."
  key = id(train)
  if key not in _cache:
    _cache.clear()          # one train set at a time, as step2
    _cache[key] = _build(train)
  return _cache[key]


def _build(train: ROWS) -> o | None:
  """step6's one-goal view, the per-column guards, and the
  novelty yardstick.

  The view is step6's (and step8's): Quality+ is the one goal, so
  Alcohol- is demoted to an ordinary lab reading and is checked
  and measured like the rest of the instruments.  Both answers
  read view.x only, so no goal cell is ever involved -- which is
  what lets ROW arrive with its goals still '?'."""
  head, data = step1._split(train)
  if not data:
    return None
  view = step6._view(head, data)
  if view is None:
    view = ezr.Tbl([head] + data)      # no goals: all readings
  if not view.x:
    return None
  st = o(head=head, view=view, rows=view.rows,
         guards=_guards(view, data), yardstick=1e30)
  st.yardstick = _yardstick(st)
  return st


#-- demo ---------------------------------------------------
def _demo(file: str) -> None:
  "Split FILE in half, then flag the held-out batches."
  import time
  rows = list(ezr.csv(file))
  head, data = step1._split(rows)
  random.seed(ezr.the.Seed)
  data = random.sample(data, len(data))
  n = len(data) // 2
  train, test = [head] + data[:n], data[n:]
  st = _state(train)

  print(f"\n# {len(st.rows)} past batches, "
        f"{len(st.guards)} readings guarded")
  print(f"  novelty yardstick {ezr.say(st.yardstick, 3)} "
        "(in xdist units)")
  print(f"  {'reading':<16} {'normal':>8} {'range':>18}")
  for at, g in st.guards.items():
    print(f"  {st.view.names[at]:<16} {ezr.say(g.mid):>8} "
          f"{ezr.say(g.lo) + ' .. ' + ezr.say(g.hi):>18}")

  t0 = time.time()
  flagged = sum(1 for r in test if odd(train, r))
  strange = sum(1 for r in test if novel(train, r))
  print(f"\n# the real lab sheets ({ezr.say(time.time()-t0)} secs "
        f"for {2*len(test)} calls)")
  print(f"  {flagged} of {len(test)} flagged odd")
  print(f"  {strange} of {len(test)} flagged novel")

  print("\n# now break some sheets on purpose")
  print(f"  {'what we did':<28} {'odd?':>6} {'novel?':>7}")
  at = next(iter(st.guards))
  name = st.view.names[at]
  for what, hurt in (
      ("untouched", lambda r: r),
      (f"{step7._plain(name)} keyed x10", lambda r: _poke(r, at, 10)),
      (f"{step7._plain(name)} keyed /10", lambda r: _poke(r, at, .1)),
      ("sensor stuck at zero", lambda r: _set(r, at, 0)),
      ("one reading blank", lambda r: _set(r, at, "?")),
      ("whole sheet blank", lambda r: _blank(st, r))):
    bad = [hurt(list(r)) for r in test[:100]]
    f = sum(1 for r in bad if odd(train, r))
    s = sum(1 for r in bad if novel(train, r))
    print(f"  {what:<28} {f:>5} {s:>6}")

  print("\n# the worst cells we found in the real sheets")
  shown = 0
  for row in test:
    found = oddities(train, row)
    if found and shown < 5:
      shown += 1
      says = ", ".join(f"{step7._plain(nm)}={ezr.say(x)} ({w})"
                       for nm, x, w in found)
      print(f"  {says}")
  if not shown:
    print("  none: every real sheet reads like our own batches")


def _poke(row: ROW, at: int, by: float) -> ROW:
  "One reading, mis-keyed by a factor."
  if row[at] != "?":
    row[at] = row[at] * by
  return row


def _set(row: ROW, at: int, v: Any) -> ROW:
  "One reading, overwritten."
  row[at] = v
  return row


def _blank(st: o, row: ROW) -> ROW:
  "Every lab reading missing: nothing to place this batch with."
  for col in st.view.x:
    row[col.at] = "?"
  return row


if __name__ == "__main__":
  import sys
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
