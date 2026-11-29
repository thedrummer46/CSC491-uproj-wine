#!/usr/bin/env python3 -B
"""
step5.py: two more answers for the winemaker, built on ezr.py.

  "The panel can only taste 20 batches this month.  Which 20
   should they taste to find our best wine?"
      -> taste(rows, label, budget=20)  -> the 20 tasted,
                                           in tasting order

  "Find me a batch that scores high but stays low in alcohol,
   while tasting as few batches as possible."
      -> choose(rows, label, budget=20) -> the best batch found

Rows arrive as lists: row[0] is the header of strings, the rest
are numbers -- except that now the goal cells (Alcohol-,
Quality+) of every data row are "?" until tasted.  label(row)
returns that same batch with its goals filled in, and each call
is one tasting, so the label budget is the real cost here and
everything else is free.

Four decisions shape this file.

1. ALL THE GOALS, AT ONCE -- AS IN STEP1, NOT STEP2.  step2,
   step3 and step4 were asked for one number, the panel's score,
   so they predicted Quality+ alone.  Here the ask names both
   goals in one breath: high score, low alcohol.  That is
   exactly ezr's ydist -- each goal normalized to 0..1, distance
   to the ideal corner, root-mean-squared -- so "best" means
   smallest ydist over both goals, and neither goal gets to
   outvote the other by being measured in bigger units.

2. THE BUDGET IS THE METHOD.  The lab sheet is free; the panel
   is not.  So this is ezr's `acquire`, unchanged: label a few
   batches at random, split them into a small best and a larger
   rest, and then repeatedly taste whichever UNTASTED batch
   looks most like the best and least like the rest.  Each
   tasting moves those two centroids, so the next question is
   sharper than the last.  No y value of an untasted batch is
   ever read -- the sort key is a distance over lab readings
   only -- so the 20 picks are honest picks.

   Two knobs are poked for the duration of a call, then put
   back.  `Few` is raised from 128 to every row, because with
   1279 batches on the books there is no reason to shortlist
   before we start; and `Start` is lowered if the budget is
   smaller than it, so a tiny budget cannot be overspent on the
   opening random draw.

3. THE BUDGET IS A HARD CAP, NOT A HOPE.  Every tasting goes
   through one counting wrapper around the caller's `label`.
   The wrapper records the labelled batch, in order, and if it
   is ever asked for one tasting past the budget it stops the
   search rather than spend it.  So `taste` calls `label` at
   most BUDGET times whatever happens inside, and what it
   returns is precisely the batches it paid for.

4. ONE IDEA, TWO SHAPES.  `choose` does not run a second,
   different search: it runs `taste` and then hands back the
   tasted batch with the smallest ydist.  So the answers can
   never disagree -- the batch `choose` names is always one of
   the 20 `taste` would have sent to the panel, and the panel's
   month of work and the winemaker's single bottle come out of
   the same 20 tastings.

Cost.  Per tasting, one sort of the untasted batches by two
distances over 10 lab readings: ~1279*2*10 cheap gaps, times 16
guided tastings, is a few hundred thousand operations -- well
under a second for `taste` or `choose` on 1279 rows, far inside
the 90s budget.  Building the table costs one pass; ydist is
charged only on the handful of batches actually tasted.
"""
# pylint: disable=bad-indentation,invalid-name
# pylint: disable=multiple-statements

import random
import sys
import time

import ezr
from ezr import Tbl, acquire, adds, say, ydist

#-- knobs --------------------------------------------------
BUDGET  = 20   # tastings, unless the caller says otherwise
REPEATS = 10   # demo only: how many times to re-run the month


#-- plumbing -----------------------------------------------
class _Spent(Exception):
  "Raised to stop a search that is out of tastings."


def _header(rows: list[list]) -> bool:
  "Does ROWS start with a row of column names?"
  return bool(rows) and all(isinstance(v, str) for v in rows[0])


def _spy(label, budget: int, out: list):
  """One wrapper around the caller's LABEL.

  Records each tasted batch in OUT, in tasting order, and
  refuses to spend tasting BUDGET+1.  A label that fills its
  row in place and returns nothing is handled too."""
  def f(row: list) -> list:
    if len(out) >= budget: raise _Spent()
    got = label(row)
    got = row if got is None else got
    out.append(got)
    return got
  return f


def _scored(names: list[str], rows: list[list]) -> list[list]:
  "The rows whose goal cells all came back as numbers."
  ats = [at for at, s in enumerate(names) if s[-1] in "+-!"]
  return [r for r in rows
          if all(at < len(r) and isinstance(r[at], (int, float))
                 and not isinstance(r[at], bool) for at in ats)]


#-- the two answers ----------------------------------------
def taste(rows: list[list], label, budget: int = BUDGET) -> list:
  """The batches to send to the panel: at most BUDGET of them,
  in the order they should be tasted.

  Each one is chosen from what the earlier tastings taught us,
  so the order matters: it is a search, not a shortlist.
  Returns the caller's own row objects (now carrying their
  goals), so they can be matched back against the original
  data.  `label` is called at most BUDGET times."""
  out: list = []
  if not _header(rows) or len(rows) < 2 or budget < 1:
    return out
  names, data = rows[0], rows[1:]
  budget = min(budget, len(data))
  # x columns from every batch (those cells are all in hand);
  # the goal columns stay empty here, and are only ever
  # summarized over the batches we actually taste.
  tbl  = Tbl([names] + data)
  keep = (ezr.the.Start, ezr.the.Few)
  try:
    ezr.the.Start = max(1, min(ezr.the.Start, budget))
    ezr.the.Few   = max(budget, len(data))   # shortlist nothing
    try:
      acquire(tbl, budget, _spy(label, budget, out))
    except _Spent:
      pass                                   # budget spent, stop
  finally:
    ezr.the.Start, ezr.the.Few = keep        # knobs put back
  return out[:budget]


def choose(rows: list[list], label, budget: int = BUDGET) -> list:
  """The best batch found: high Quality+, low Alcohol-, inside
  BUDGET tastings.

  "Best" is the smallest ydist over both goals at once, scored
  among the batches actually tasted -- so the answer is a batch
  a panel has really sat for, not a guess.  Returns one of the
  caller's own row objects, or None if nothing could be
  tasted."""
  seen = taste(rows, label, budget)
  if not seen: return None
  names = rows[0]
  ok    = _scored(names, seen)
  if not ok: return seen[0]        # nothing came back scored
  lab = Tbl([names] + ok)          # goals summarized over these
  return min(ok, key=lambda r: ydist(lab, r))


#-- demo ---------------------------------------------------
def _mask(rows: list[list]):
  """A blind copy of ROWS plus the label that un-blinds it.

  The goal cells are hidden, as they are in a real cellar before
  the panel sits; `label` fills one batch's goals in place and
  counts as one tasting."""
  names = rows[0]
  ats   = [at for at, s in enumerate(names) if s[-1] in "+-!"]
  data, truth = [], {}
  for r in rows[1:]:
    blind = list(r)
    for at in ats: blind[at] = "?"
    data.append(blind)
    truth[id(blind)] = r
  def label(row: list) -> list:
    full = truth[id(row)]
    for at in ats: row[at] = full[at]
    return row
  return [names] + data, label, data


def report(rows: list[list]) -> None:
  "Hide every goal, then buy them back, 20 tastings at a time."
  names = rows[0]
  full  = Tbl(rows)
  ys    = sorted(ydist(full, r) for r in full.rows)
  goals = [s for s in names if s[-1] in "+-!"]
  t0    = time.perf_counter()

  def pct(row: list) -> float:
    "Where this batch sits among all 1279: lower is better."
    y = ydist(full, row)
    return 100.0 * sum(1 for v in ys if v <= y) / len(ys)

  print(f"\n# {len(rows)-1} batches, goals hidden "
        f"({', '.join(goals)}), {BUDGET} tastings a month")
  print(f"  {'month':>6} {'acquire':>10} {'random':>10}"
        "     (best batch found, as a percentile)")
  mine, dumb = [], []
  for i in range(1, REPEATS + 1):
    blind, label, _ = _mask(rows)
    seen = taste(blind, label, BUDGET)
    a    = min(pct(r) for r in _scored(names, seen))
    blind, label, data = _mask(rows)       # a fresh, blind copy
    got  = [label(r) for r in random.sample(data, BUDGET)]
    b    = min(pct(r) for r in got)
    mine += [a]; dumb += [b]
    print(f"  {i:>6} {say(a,1):>9}% {say(b,1):>9}%")
  print(f"  {'mean':>6} {say(adds(mine).mu,1):>9}% "
        f"{say(adds(dumb).mu,1):>9}%   "
        "(random = the straw man)")

  blind, label, _ = _mask(rows)
  spent = [0]
  def counted(row: list) -> list:
    spent[0] += 1
    return label(row)
  pick = choose(blind, counted, BUDGET)
  print(f"\n# one batch, high {goals[-1]} and low {goals[0]}, "
        f"after {spent[0]} tastings")
  print("  " + "".join(f"{s:>14}" for s in names))
  print("  " + "".join(f"{say(v,2):>14}" for v in pick))
  print(f"  it is in the top {say(pct(pick),1)}% of all "
        f"{len(rows)-1} batches, by both goals at once")

  print(f"\n  all of the above took "
        f"{time.perf_counter()-t0:.1f}s (budget: 90s)")


def main(args: list[str]) -> None:
  "step5.py [csvfile]"
  file = args[0] if args else ezr.the.File
  random.seed(ezr.the.Seed)
  report(list(ezr.csv(file)))


if __name__ == "__main__":
  main(sys.argv[1:])
