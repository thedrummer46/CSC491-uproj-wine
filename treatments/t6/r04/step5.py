#!/usr/bin/env python3 -B
"""
step5.py: two label-thrifty answers for the winemaker, built on
ezr.py and steps 1-4.

  "The panel can only taste 20 batches this month.  Which 20
   should they taste to find our best wine?"
      -> taste(rows, label, budget=20)

  "Find me a batch that scores high but stays low in alcohol,
   while tasting as few batches as possible."
      -> choose(rows, label, budget=20)

Rows arrive as a list of lists: row[0] is the header of column
names (a name ending in `+` is a goal to maximize, `-` a goal to
minimize, anything else is a lab reading), and the rest are
numbers.  What is new here is that the goal cells of every data
row -- Alcohol- and Quality+ -- are '?' until tasted.  `label`
is the panel: hand it a batch, it hands back the same batch with
its goals filled in, and that call *is* the tasting.  Twenty
calls is the whole month.

So this step is no longer about fitting a model to data we
already have; it is about deciding which twenty rows become data
at all.  That is exactly ezr.acquire: label a few at random,
split what came back into a small `best` and a larger `rest`,
then repeatedly taste whichever untasted batch sits nearest
best's centroid and furthest from rest's.  The lab readings are
known for every batch from the start, so that distance is
computable without tasting, and the two centroids are the only
thing the tasted labels are spent on.

Both goals ride along for free.  ezr.ydist scores a tasted batch
by its distance from the best it could be over *every* goal at
once, so with Quality+ maximized and Alcohol- minimized, a low
ydist already means "high score, low alcohol".  Nothing here has
to weigh one against the other: step2 narrowed the view to
Quality+ because the winemaker asked about one goal; this time
they asked about two, so we leave ezr's view alone.

taste returns the batches in the order the panel tasted them,
which is what was asked for -- not sorted, because the order is
the record of what the month actually did.  choose runs the same
acquisition and returns the single best of what came back.

One wrinkle: ezr.acquire reads `the.Few` and caps its candidate
pool at 128 of the rows, and `the.Start`/`the.Stop` set how many
labels it spends.  Over 1279 untasted batches a 128-row pool
throws away 90% of the cellar before the first tasting, so we
widen the pool to every row and set Start/Stop from the budget.
With the pool widened, each of the ~16 acquisition steps sorts
1279 rows by a distance over 9 lab readings: a few hundred
thousand cell comparisons for the whole run, far inside the 90
seconds.

Honest about the budget: acquire spends Start labels at random
before it can steer, so Start is kept small (a quarter of the
budget, never below 4 -- below 4 its sqrt-sized `best` is
degenerate).  choose spends nothing beyond its own tasting; the
row it returns is one it already paid for, so the answer costs
no extra call.
"""
from typing import Any, Callable

import ezr
import step1  # noqa: F401  (imported for the winemaker's step 1)
import step2  # noqa: F401  (imported for the winemaker's step 2)
import step3  # noqa: F401  (imported for the winemaker's step 3)
import step4  # noqa: F401  (imported for the winemaker's step 4)
from ezr import ORACLE, ROW, ROWS, TBL, Tbl

# The panel's month.
BUDGET = 20

# How much of the budget goes on the random warm-up?  acquire
# cannot steer until some labels are in, but every warm-up
# tasting is one not spent on a steered guess.  A quarter, with
# ezr's own floor of 4.
WARMUP = 0.25
WARMUP_MIN = 4


def taste(rows: ROWS, label: ORACLE,
          budget: int = BUDGET) -> ROWS:
  """The batches to send to the panel, in tasting order.

  Calls LABEL at most BUDGET times.  Each returned row is the
  labelled row LABEL handed back, so the winemaker can read the
  scores straight off them."""
  head, data = step1._split(rows)
  if not data or budget < 1:
    return []
  tbl = Tbl([head] + data)
  if not tbl.y:
    return []
  return _acquire(tbl, label, budget)


def choose(rows: ROWS, label: ORACLE,
           budget: int = BUDGET) -> ROW | None:
  """The best batch found: high Quality+, low Alcohol-.

  Tastes at most BUDGET batches, then returns the best of them
  by ezr.ydist over both goals at once.  The row comes back
  labelled -- it is one of the ones we tasted."""
  head, data = step1._split(rows)
  if not data or budget < 1:
    return None
  tbl = Tbl([head] + data)
  if not tbl.y:
    return data[0]
  tasted = _acquire(tbl, label, budget)
  if not tasted:
    return None
  # Score against a table holding only the tasted rows: the
  # unlabelled '?' goals of the other 1259 batches would tell
  # ezr.norm nothing, and ezr.ydist needs real spreads.
  lab = ezr.clone(tbl, tasted)
  return min(tasted, key=lambda r: ezr.ydist(lab, r))


#-- the acquisition ----------------------------------------
def _acquire(tbl: TBL, label: ORACLE, budget: int) -> ROWS:
  """ezr.acquire over every row, within BUDGET labels.

  ezr.acquire's defaults are tuned for a table whose goals are
  already known: `Few` caps its candidate pool at 128 rows, and
  `Start`/`Stop` are a 50-label budget.  Here nothing is known
  until tasted and the month allows 20, so all three are set
  from what we were handed, and put back after (ezr.the is
  global, and later steps read it)."""
  start = max(WARMUP_MIN, int(budget * WARMUP))
  start = min(start, budget)
  keep = {k: ezr.the[k] for k in ("Few", "Start", "Stop")}
  ezr.the.Few = len(tbl.rows)          # the whole cellar
  ezr.the.Start = start
  ezr.the.Stop = budget
  try:
    out = ezr.acquire(tbl, budget, _counted(label, budget))
  finally:
    ezr.the.update(keep)
  return out[:budget]


def _counted(label: ORACLE, budget: int) -> ORACLE:
  """LABEL, hard-stopped at BUDGET calls.

  acquire's own loop respects the cap, so this never fires in
  practice; it is here so that "calls label at most BUDGET
  times" is a property of this file and not a property of a
  library we could retune later."""
  spent = [0]

  def labelled(row: ROW) -> ROW:
    if spent[0] >= budget:
      return row            # out of month: nothing to taste with
    spent[0] += 1
    return label(row)

  return labelled


#-- demo ---------------------------------------------------
def _blinded(rows: ROWS) -> tuple[ROWS, ORACLE, Callable[[], int]]:
  """FILE's rows with every goal cell blanked, plus the oracle
  that fills them back in.  This is the winemaker's world: the
  scores exist, but only tasting reveals them."""
  head, data = step1._split(rows)
  goals = [c.at for c in Tbl([head]).y]
  truth = {}
  blind = []
  for row in data:
    hidden = list(row)
    for at in goals:
      hidden[at] = "?"
    truth[id(hidden)] = row
    blind.append(hidden)
  calls = [0]

  def label(row: ROW) -> ROW:
    calls[0] += 1
    full = truth.get(id(row))
    if full is not None:
      for at in goals:
        row[at] = full[at]
    return row

  return [head] + blind, label, lambda: calls[0]


def _demo(file: str) -> None:
  "Blind FILE's goals, then spend a month's tastings on it."
  import time
  rows = list(ezr.csv(file))
  head, data = step1._split(rows)
  tbl = Tbl([head] + data)          # the truth, for scoring only
  ys = sorted(ezr.ydist(tbl, r) for r in data)

  def rank(row: ROW) -> float:
    "Where this batch sits among all of them, as a percentile."
    y = ezr.ydist(tbl, row)
    return 100 * sum(1 for v in ys if v < y) / len(ys)

  print(f"\n# {len(data)} batches, goals hidden until tasted")
  print(f"  {', '.join(c.txt for c in tbl.y)} are the goals")

  blind, label, spent = _blinded(rows)
  t0 = time.time()
  picks = taste(blind, label, BUDGET)
  print(f"\n# the {len(picks)} to taste, in order "
        f"({spent()} tastings, {ezr.say(time.time()-t0)} secs)")
  print(f"  {'#':>3} {'ydist':>7} {'pctile':>7}   "
        f"{', '.join(c.txt for c in tbl.y)}")
  for i, row in enumerate(picks, 1):
    print(f"  {i:>3} {ezr.say(ezr.ydist(tbl,row)):>7} "
          f"{ezr.say(rank(row)):>6}%   "
          f"{', '.join(ezr.say(row[c.at]) for c in tbl.y)}")

  blind, label, spent = _blinded(rows)
  t0 = time.time()
  best = choose(blind, label, BUDGET)
  print(f"\n# the one to keep ({spent()} tastings, "
        f"{ezr.say(time.time()-t0)} secs)")
  print("  " + ", ".join(head))
  print("  " + ", ".join(ezr.say(v) for v in best))
  print(f"  ydist {ezr.say(ezr.ydist(tbl,best))}, "
        f"better than {ezr.say(100-rank(best))}% of the cellar")

  print("\n# for contrast: the same budget, taken at random")
  blind, label, spent = _blinded(rows)
  keep = ezr.the.Stop
  ezr.the.Stop = BUDGET
  try:
    straw = ezr.grabs(Tbl(blind), BUDGET, label)
  finally:
    ezr.the.Stop = keep
  lab = ezr.clone(tbl, straw)
  pick = min(straw, key=lambda r: ezr.ydist(lab, r))
  print(f"  ydist {ezr.say(ezr.ydist(tbl,pick))}, "
        f"better than {ezr.say(100-rank(pick))}% of the cellar")


if __name__ == "__main__":
  import sys
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
