#!/usr/bin/env python3 -B
"""
step5.py: two more answers for the winemaker, built on ezr.py
and step1.py.

  "The panel can only taste 20 batches this month.  Which 20
   should they taste to find our best wine?"
      -> taste(rows, label, budget=20)

  "Find me a batch that scores high but stays low in alcohol,
   while tasting as few batches as possible."
      -> choose(rows, label, budget=20)

ROWS is [header, *data]; the header names the columns (`+`
maximize, `-` minimize, the rest are lab readings).  In this step
the goal cells (Alcohol-, Quality+) of every data row arrive as
"?": nothing has been tasted yet.  LABEL(row) hands back that
same batch with its goals filled in, and each call is one
tasting, so the whole cost of an answer is how many times we
call it.  Both functions call LABEL at most BUDGET times, and
read only the lab readings when deciding what to taste next.

How taste works.  This is exactly ezr's `acquire`, handed our
LABEL as its oracle.  It tastes `-Start` batches at random, sorts
those few by `ydist` (distance to the ideal corner of goal
space), calls the top sqrt(n) of them "best" and the remainder
"rest", then repeatedly tastes the untasted batch that is
nearest the best centroid and furthest from the rest centroid.
After each tasting both centroids move, so the panel is steered
by what it has just learned.  Only the tasted batches ever have
goals, so there is no leak: the candidate ordering uses the x
columns alone.

Two small adjustments to ezr's defaults, both put back
afterwards: the candidate pool is widened from `-Few` to the
whole cellar (POOL), since with 1279 batches and 20 tastings we
can afford to look at all of them; and `-Start` is trimmed if the
budget is tiny, so the random warm-up can never eat it.  The
batches come back in the order they were tasted, which is the
order the panel should work through them.

How choose works.  Same tasting run, then the answer is the
tasted batch with the smallest `ydist` -- the one whose Quality+
and Alcohol- together sit closest to the best possible corner.
Because `ydist` normalizes each goal before comparing, "high
score" and "low alcohol" trade off on even terms rather than one
drowning the other in raw units.

Cost.  One table build plus BUDGET-`Start` passes over the pool,
each pass two distances per candidate over ~9 lab readings: a
few hundred thousand arithmetic ops, well under a second on 1279
rows, and the real expense (20 tastings) is the budget itself.
Far inside the 90s limit.
"""
# pylint: disable=bad-indentation,invalid-name,multiple-statements

import sys, random, time
import ezr
from ezr import Tbl, ydist, acquire, grabs, csv, say
import step1
from step1 import _table, _tidy

BUDGET = 20     # tastings we are allowed this month
POOL   = 2000   # most batches considered as candidates

#-- helpers ------------------------------------------------
class _Spent(Exception):
  "Raised if anything tries to taste past the budget."

def _budgeted(label, budget: int):
  "LABEL, capped at BUDGET calls, keeping what it hands back."
  got = ezr.o(rows=[], asked=set())
  def wrapped(row: list) -> list:
    if len(got.rows) >= budget: raise _Spent()
    got.asked.add(id(row))
    out = label(row)
    got.rows += [out]
    got.asked.add(id(out))
    return out
  return wrapped, got

def _scored(tbl: "ezr.TBL", row: list) -> bool:
  "Are all of ROW's goals filled in?"
  return all(row[c.at] != "?" for c in tbl.y)

#-- the two requests ---------------------------------------
def taste(rows: list[list], label, budget: int = BUDGET) -> list:
  """The batches to send to the panel, in the order to taste
  them, chosen by tasting as we go.

  ROWS is [header, *data] with every goal cell "?".  LABEL is
  called at most BUDGET times; the rows handed back are the ones
  LABEL returned, so each carries its new scores."""
  if not rows: raise ValueError("step5: no header row")
  if budget <= 0: return []
  tbl  = _table(rows)
  data = tbl.rows
  if not data: return []
  budget = min(budget, len(data))
  bite, got = _budgeted(label, budget)
  was, st = dict(Start=ezr.the.Start, Few=ezr.the.Few), \
            random.getstate()
  try:
    random.seed(ezr.the.Seed)             # same panel every run
    if budget <= 3:                       # too few to steer by
      for r in random.sample(data, budget): bite(r)
    else:
      ezr.the.Start = max(2, min(ezr.the.Start, budget // 3))
      ezr.the.Few   = min(POOL, len(data))
      acquire(tbl, budget, bite)
    while len(got.rows) < budget:         # budget left over?
      left = [r for r in data if id(r) not in got.asked]
      if not left: break
      bite(random.choice(left))
  except _Spent: pass
  finally:
    ezr.the.update(was)
    random.setstate(st)
  return list(got.rows)

def choose(rows: list[list], label, budget: int = BUDGET) -> list:
  """The best batch we can find: high Quality+, low Alcohol-,
  for at most BUDGET tastings.

  Tastes with `taste`, then returns the tasted batch closest to
  the ideal corner of goal space.  The row handed back is the
  one LABEL returned, so it carries its scores."""
  got = taste(rows, label, budget)
  if not got: return None
  lab  = Tbl([rows[0]] + got)
  good = [r for r in lab.rows if _scored(lab, r)]
  if not good: return got[0]
  return min(good, key=lambda r: ydist(lab, r))

#-- a cellar with its scores hidden ------------------------
def hide(rows: list[list]):
  """ROWS with every goal cell blanked, plus the LABEL that fills
  one batch back in (one call = one tasting) and a call counter.

  Used by the demo, and by anyone who wants to try `taste` or
  `choose` on data whose answers they already know."""
  tbl   = _table(rows)
  ats   = [c.at for c in tbl.y]
  head  = rows[0]
  blind, truth, n = [], {}, ezr.o(calls=0)
  for r in rows[1:]:
    b = list(r)
    for at in ats: b[at] = "?"
    truth[id(b)] = r
    blind += [b]
  def label(row: list) -> list:
    n.calls += 1
    src = truth.get(id(row))
    if src:
      for at in ats: row[at] = src[at]
    return row
  return [head] + blind, label, n

#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)

def eg_step5() -> None:
  "Read -File, hide its scores, then answer both questions."
  rows = list(csv(ezr.the.File))
  head, data = rows[0], rows[1:]
  full = Tbl(rows)
  ys   = sorted(ydist(full, r) for r in data)
  def place(row: list) -> float:
    "Percent of the cellar this batch beats (100 = the best)."
    d = ydist(full, row)
    return 100 * sum(1 for y in ys if y >= d) / len(ys)
  def show(tag: str, row: list, used: int, secs: float) -> None:
    print(f"  {tag:>10}: {head[full.y[-1].at]}="
          f"{say(row[full.y[-1].at])}, "
          f"{head[full.y[0].at]}={say(row[full.y[0].at])}"
          f"  ydist={say(ydist(full,row))}"
          f"  beats {say(place(row))}% of {len(data)}"
          f"  ({used} tastings, {say(secs)}s)")

  print(f"\n# taste: {BUDGET} of {len(data)} batches")
  blind, label, n = hide(rows)
  t0  = time.time()
  got = taste(blind, label, BUDGET)
  dt  = time.time() - t0
  print(f"  {'#':>3}  {head[full.y[-1].at]:>8}"
        f"  {head[full.y[0].at]:>8}   beats")
  for i, r in enumerate(got, 1):
    print(f"  {i:>3}  {say(r[full.y[-1].at]):>8}"
          f"  {say(r[full.y[0].at]):>8}"
          f"  {say(place(r)):>6}%")
  print(f"  {len(got)} tasted, {n.calls} label calls, "
        f"{say(dt)}s")

  print("\n# choose: one batch, high score and low alcohol")
  blind, label, n = hide(rows)
  t0  = time.time()
  pick = choose(blind, label, BUDGET)
  show("chosen", pick, n.calls, time.time() - t0)

  blind, label, n = hide(rows)           # the straw man
  t0   = time.time()
  rnd  = grabs(_table(blind), BUDGET, label)
  lab  = Tbl([head] + rnd)
  show("at random", min(lab.rows, key=lambda r: ydist(lab, r)),
       n.calls, time.time() - t0)
  show("the truth", step1.remember(rows)[0], len(data), 0)

if __name__ == "__main__":
  ezr.main(sys.argv[1:] or ["--step5"], globals())
