#!/usr/bin/env python3 -B
"""
step6.py: two explanations for the winemaker, built on ezr.py
and steps 1-5.

  "Our low-scoring batches: which lab readings are dragging
   them down?"
      -> dragging(train)

  "Which two or three readings matter most for whether a batch
   scores well?"
      -> blame(train, k=3)

Rows arrive as a list of lists: row[0] is the header of column
names (a name ending in `+` is a goal to maximize, `-` a goal to
minimize, anything else is a lab reading), and the rest are
numbers.  Both goals are filled in here -- this is the cellar's
own record, not step5's blind month.

Both answers name lab readings, never goals.  A goal column is
the thing being explained; saying "Quality+ explains Quality+"
or "Alcohol- drags the score down" would be answering with the
question.  So both functions walk ezr's x columns only (ezr's
header roles already separate `+`/`-` goals from readings), and
ezr.Tbl is asked for a Quality+-only view the same way step2
does it, via step2._quality_only: Alcohol- is demoted to a
reading, so it can be *blamed* like any other reading but is not
mistaken for the thing we are scoring.

`blame` -- which readings matter most
-------------------------------------
"Matters" here means: knowing this reading tells you something
about the score.  step2 already built the machine that measures
exactly that.  ezr.cut scores a split by the weighted spread of
the two sides' ydists: a split that leaves both sides tight has
separated high scores from low ones, so the drop from the whole
set's spread down to that weighted spread is how much this one
reading explained.  ezr.candidates offers the splits to try, the
same eight-per-number ezr.tree would use.

So blame scores each reading by its *best single split*, which
is the first thing a tree would do with that column alone.  That
is a one-level read, deliberately: the winemaker asked which
readings matter, not for a rule, and a column's best cut is
comparable across columns in a way a whole subtree is not.

Two readings can win for the same reason -- Density and
Fixedacidity move together, so both split the same batches apart
and a naive top-3 would say the same thing three times.  After
the first pick, blame therefore re-scores the remaining columns
*within* the sides the winner made (the weighted sum of what
each column can still explain inside each side) and takes the
next most useful, greedily.  That is the tree's own logic -- a
second split is judged inside the first -- so a reading only
earns a place by explaining something the earlier picks left
over.  Correlated runners-up fall away on their own.

`dragging` -- what is wrong with the poor batches
-------------------------------------------------
A batch is poor when its Quality+ reads below 6, half-up, which
is step3's `_half_up` and step4's BAR: the same bar step4 sends
batches to the panel with.

For each reading, dragging compares the poor batches against the
rest.  ezr.Num summarizes each group in one pass, and ezr.same
asks whether the two sets of values can be told apart at all
(cliff's delta, Kolmogorov-Smirnov, and a Cohen effect size of
step3.NOISE).  A reading that passes ezr.same is not dragging
anything: its poor-batch values look like everyone else's, so it
is dropped, however big its raw gap.  That is the honesty check
step3 built, used here as a filter.

What survives is reported as 'high' or 'low' by which way the
poor group's mean sits -- high if poor batches run above the
good ones on this reading, low if below -- and ranked by how
far apart the two groups are, measured in pooled standard
deviations (a Cohen d).  Raw units would make a reading like
TotalS02 (tens) outrank PH (tenths) for free; standardizing
makes "worst first" mean "most out of line", which is what was
asked.

Symbolic readings (none in this CSV, but ezr allows them) have
no mean to compare, so they are ranked by how far their most
common poor-batch value's share has moved, and called 'high'
when it is over-represented among the poor batches.

Cost
----
blame: K passes, each scoring every x column's candidate splits
over the rows in hand -- 9 columns x 8 cuts x 1279 rows per
pass, a few hundred thousand cell reads for K=3.  dragging: one
pass to split the groups, then per column one ezr.same over
~1279 sorted values.  Both are well under a second on the stated
1279 rows; the 90 is not in danger.
"""
from math import sqrt
from typing import Any

import ezr
import step1  # noqa: F401  (imported for the winemaker's step 1)
import step2
import step3
import step4  # noqa: F401  (imported for the winemaker's step 4)
import step5  # noqa: F401  (imported for the winemaker's step 5)
from ezr import COL, NUMS, ROWS, TBL, Tbl

# How many readings is "two or three"?
K = 3

# A split must leave this many rows on each side to count, and
# a column gets this many cuts tried.  ezr's own tree defaults:
# blame is reading the tree's first move, so it should use the
# tree's own grain.
LEAF = ezr.the._defaults.Leaf
CUTS = ezr.the._defaults.Cuts

# The bar for a poor batch: Quality+ under 6, read half-up, the
# same bar step4 sends batches to the panel with.
BAR = step4.BAR

# A reading has to clear ezr.same before we call it dragging,
# with step3's effect size.  Anything that looks like the rest
# of the cellar is not dragging anybody down.
NOISE = step3.NOISE


def blame(train: ROWS, k: int = K) -> list[str]:
  """The K lab readings that matter most for Quality+.

  Most important first.  Never a goal column: goals are what we
  are explaining, not an explanation."""
  head, data = step1._split(train)
  if not data or k < 1:
    return []
  view = _view(head, data)
  if not view or not view.x:
    return []
  out: list[str] = []
  taken: set[int] = set()
  groups = [view.rows]                 # the sides picked so far
  while len(out) < k and len(taken) < len(view.x):
    best, won = None, 0.0
    for col in view.x:
      if col.at in taken:
        continue
      gain, sides = _gain(view, groups, col)
      if gain > won or best is None:
        best, won, kept = col, gain, sides
    if best is None or won <= 0:
      break                 # nothing left explains anything
    out.append(best.txt)
    taken.add(best.at)
    groups = kept
  return out


def dragging(train: ROWS) -> list[tuple[str, str]]:
  """The readings that are out of line in the poor batches.

  Each pair is (column name, 'high' or 'low'): 'high' means the
  poor batches run above the rest on that reading.  Worst --
  furthest out of line -- first.  Readings whose poor-batch
  values are indistinguishable from the rest are left out."""
  head, data = step1._split(train)
  if not data:
    return []
  view = _view(head, data)
  if not view or not view.x:
    return []
  poor, good = _poor(view, data)
  if not poor or not good:
    return []               # no contrast: nothing to blame
  scored = []
  for col in view.x:
    found = _outOfLine(col, poor, good)
    if found:
      size, which = found
      scored.append((size, col.txt, which))
  scored.sort(key=lambda z: -z[0])
  return [(txt, which) for _, txt, which in scored]


#-- the view ------------------------------------------------
def _view(head: list[str], data: ROWS) -> TBL | None:
  """DATA, with Quality+ the only goal.

  step2 made this view so its tree would chase one goal; we
  reuse it for the same reason, plus one of our own: the other
  goals become ordinary readings, so Alcohol- can be blamed for
  a low score instead of counting as the score."""
  tbl = Tbl([head] + data)
  if not tbl.y:
    return None
  return Tbl([step2._quality_only(head, tbl)] + data)


def _poor(view: TBL, data: ROWS) -> tuple[ROWS, ROWS]:
  "The batches that scored under the bar, and the rest."
  at = view.y[0].at
  high = view.y[0].goal == 1
  poor, good = [], []
  for row in data:
    if row[at] == "?":
      continue              # no score: neither poor nor good
    under = step3._half_up(row[at]) < BAR
    (poor if (under if high else not under) else good).append(row)
  return poor, good


#-- how much does one reading explain? ---------------------
def _gain(view: TBL, groups: list[ROWS],
          col: COL) -> tuple[float, list[ROWS]]:
  """How much spread in Quality+ this column can still explain,
  summed over the sides we have already carved out.

  Within one group, ezr.cut's own score: the weighted spread of
  the two sides a split leaves behind, subtracted from the
  group's own spread.  A column that cannot split a group
  (every value the same, or every split too lopsided) explains
  nothing there, and the group passes through whole."""
  total = sum(len(g) for g in groups)
  gain = 0.0
  sides: list[ROWS] = []
  for rows in groups:
    found = _bestCut(view, rows, col)
    if found is None:
      sides.append(rows)
      continue
    drop, yes, no = found
    gain += drop * len(rows) / total
    sides += [yes, no]
  return gain, sides


def _bestCut(view: TBL, rows: ROWS,
             col: COL) -> tuple[float, ROWS, ROWS] | None:
  """COL's best single split of ROWS, and what it buys us.

  The same measurement ezr.cut makes, over one column: score a
  split by the weighted spread of its two sides' ydists, and
  keep the tightest.  `drop` is the group's own spread less that
  -- how much of the score's variation this reading accounts
  for."""
  if len(rows) < 2 * LEAF:
    return None             # too few to split either way
  ys = [ezr.ydist(view, r) for r in rows]
  whole = ezr.adds(ys)
  if whole.n < 2 or ezr.div(whole) <= 0:
    return None             # already flat: nothing to explain
  old, ezr.the.Cuts = ezr.the.Cuts, CUTS
  try:
    tries = list(ezr.candidates(col, rows))
  finally:
    ezr.the.Cuts = old
  best, least = None, 1e30
  for _, go in tries:
    a, b = ezr.Num(), ezr.Num()
    marks = [go(r) for r in rows]      # one pass, one `go` call
    for hit, y in zip(marks, ys):
      ezr.add(a if hit else b, y)
    if a.n >= LEAF and b.n >= LEAF:
      score = (ezr.div(a)*a.n + ezr.div(b)*b.n) / (a.n + b.n)
      if score < least:
        best, least = marks, score
  if best is None:
    return None
  yes = [r for r, hit in zip(rows, best) if hit]
  no = [r for r, hit in zip(rows, best) if not hit]
  return max(0.0, ezr.div(whole) - least), yes, no


#-- how out of line is one reading? ------------------------
def _outOfLine(col: COL, poor: ROWS,
               good: ROWS) -> tuple[float, str] | None:
  """Is COL out of line in the POOR batches, and which way?

  Returns (effect size, 'high' or 'low'), or None when the two
  groups cannot be told apart.  ezr.same is the gate (step3's
  honesty check, with its NOISE effect size); the size is a
  Cohen d, so readings measured in tens and in tenths can be
  ranked against each other."""
  xs = [r[col.at] for r in poor if r[col.at] != "?"]
  ys = [r[col.at] for r in good if r[col.at] != "?"]
  if len(xs) < 2 or len(ys) < 2:
    return None
  if type(col) is ezr.Sym:
    return _symOutOfLine(xs, ys)
  if ezr.same(xs, ys, eps=NOISE):
    return None             # looks like the rest of the cellar
  a, b = ezr.adds(xs), ezr.adds(ys)
  size = _cohenD(a, b)
  if size <= 0:
    return None
  return size, ("high" if a.mu > b.mu else "low")


def _symOutOfLine(xs: list[Any],
                  ys: list[Any]) -> tuple[float, str] | None:
  """A symbolic reading, out of line by its commonest value.

  No mean to compare, so compare shares: how much more (or
  less) of the poor batches carry the value that is commonest
  among them.  'high' means over-represented."""
  a, b = ezr.adds(xs, ezr.Sym()), ezr.adds(ys, ezr.Sym())
  v = ezr.mid(a)
  if v == "?":
    return None
  here = a.has.get(v, 0) / a.n
  there = b.has.get(v, 0) / b.n
  size = abs(here - there)
  if size <= NOISE / 2:     # same share: not dragging anything
    return None
  return size, ("high" if here > there else "low")


def _cohenD(a: Any, b: Any) -> float:
  "The gap between two means, in pooled standard deviations."
  if a.n + b.n <= 2:
    return 0.0
  pool = ((a.n-1)*ezr.div(a)**2 + (b.n-1)*ezr.div(b)**2
          ) / (a.n + b.n - 2)
  return abs(a.mu - b.mu) / sqrt(pool) if pool > 0 else 0.0


#-- demo ---------------------------------------------------
def _demo(file: str) -> None:
  "Read FILE, then answer both questions about it."
  import time
  rows = list(ezr.csv(file))
  head, data = step1._split(rows)
  view = _view(head, data)
  poor, good = _poor(view, data)

  print(f"\n# {len(data)} batches: {len(poor)} scored under "
        f"{BAR}, {len(good)} at {BAR} or better")

  t0 = time.time()
  names = blame(rows, K)
  print(f"\n# the readings that matter most ({ezr.say(time.time()-t0)}"
        " secs)")
  for i, name in enumerate(names, 1):
    print(f"  {i}. {name}")

  t0 = time.time()
  bad = dragging(rows)
  print(f"\n# what is dragging the poor batches down "
        f"({ezr.say(time.time()-t0)} secs)")
  print(f"  {'reading':<16} {'':<5} {'poor':>8} {'good':>8}")
  for name, which in bad:
    at = head.index(name)
    a = ezr.adds(r[at] for r in poor if r[at] != "?")
    b = ezr.adds(r[at] for r in good if r[at] != "?")
    print(f"  {name:<16} {which:<5} {ezr.say(a.mu):>8} "
          f"{ezr.say(b.mu):>8}")
  if not bad:
    print("  nothing: the poor batches' readings look ordinary")

  skipped = [c.txt for c in view.x
             if c.txt not in {n for n, _ in bad}]
  if skipped:
    print("\n# told apart by nothing: "
          + ", ".join(skipped))


if __name__ == "__main__":
  import sys
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
