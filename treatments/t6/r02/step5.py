#!/usr/bin/env python3 -B
"""
step5.py: the winemaker's last request -- spend the tastings wisely.

  label(row)                      -> one tasting: the batch, goals filled in
  taste(rows, label, budget=20)   -> the batches to send to the panel,
                                     in the order they were tasted
  choose(rows, label, budget=20)  -> the best batch found: high Quality+,
                                     low Alcohol-

Shapes are step1's: ROWS is [header, *numeric_rows].  What is new here is
that the goal cells ("Alcohol-", "Quality+") of every data row are "?"
until someone tastes that batch.  `label` is the panel: it fills in those
cells and each call costs one of the month's 20 tastings.

How this works, and why:

* The earlier steps all assumed a season of scored batches: step2 and
  step3 grew trees over Quality+, and step4 folded one scored row at a
  time into a ridge fit.  None of that applies before the panel sits.
  With 1279 batches and 20 tastings, the question is not "what model?"
  but "which 20 rows?" -- and that is exactly what ezr.acquire does, so
  this step is mostly a careful wrapper around it.

* ezr.acquire labels a few batches at random, splits them into `best`
  and `rest` by `ydist` (distance from the ideal corner of goal space --
  here high Quality and low Alcohol, weighted equally), and then
  repeatedly tastes the unlabelled batch that is nearest the `best`
  centroid and furthest from the `rest` one.  It only ever measures
  unlabelled batches on the lab readings (`xdist` walks tbl.x), so no
  goal cell is read before the panel writes it.  That is the whole
  trick: lab chemistry is free, tasting is not.

* Two knobs are poked for this job (via step2._opts, so they go back
  afterwards).  `Few` is raised to the whole table: ezr's default of 128
  candidates is sized for small data, and when we are hunting the
  extreme corner of 1279 batches, a wider pool is strictly better.
  `Start` is clipped to the budget so a tiny budget cannot overspend.

* `choose` keeps one fifth of the budget back.  It spends the rest on
  `taste`, grows ezr's tree over those labels (ezr.ranker: score a row
  by the mean ydist of its leaf), and uses it to pick the most promising
  *untasted* batches for the last few tastings.  This is ezr.holdout's
  idea -- guess widely, then confirm the top guesses -- and it is what
  lets the answer come from outside the greedy path.  The winner is then
  the best `ydist` among everything actually tasted; nothing is reported
  as "our best wine" unless the panel has drunk it.

* The budget is enforced by the counter in `_counter`, not by trust: it
  caches by row identity (so one batch is never tasted twice) and raises
  `_Spent` the moment the budget would be exceeded.  Both entry points
  catch that and report what they have.

Cost: `taste` does ~16 rounds, each one sort of 1279 rows by two
xdist calls over 11 readings -- a few hundred thousand multiplications,
well under a second.  `choose` adds one small tree plus one walk of the
untasted rows.  The 90s budget is never in danger.
"""
# pylint: disable=invalid-name,protected-access

from typing import Any, Callable
import random
import time

import ezr
from ezr import Tbl, clone, ranker, say, the, ydist
import step1
import step2

type ATOM = ezr.ATOM
type ROW = ezr.ROW
type ROWS = ezr.ROWS
type ORACLE = Callable[[ROW], ROW]

_split = step1._split          # header off the top
_known = step2._known          # is this cell a real number?
_opts = step2._opts            # poke ezr's options, then put them back

#-- knobs --------------------------------------------------
BUDGET = 20             # tastings the panel can manage this month
CHECK_FRAC = 5          # choose: keep 1/5 of them back to confirm guesses
POOL = 4096             # most candidates to rank per round
LEAF = 2                # the confirming tree runs on very few labels


#-- the panel ----------------------------------------------
def label(row: ROW) -> ROW:
  """One tasting: ROW, with its goal cells filled in.

  This is ezr.oracle's contract.  The default is the identity, because a
  row that already carries its goals needs nothing done to it; a real
  caller passes its own `label` (see `_hide` for the one the demo uses)
  and every call to it is one batch off the month's allowance.
  """
  return row


class _Spent(Exception):
  "Raised when the next tasting would break the budget."


def _counter(oracle: ORACLE, budget: int) -> tuple[ORACLE, Any]:
  """ORACLE, wrapped so it cannot overspend and keeps a diary.

  GOT.ORDER is the labelled batches in the order they were tasted, and
  GOT.SEEN maps row identity to its labelled form -- so asking twice
  about one batch costs one tasting, not two.
  """
  got = o(order=[], seen={})

  def tell(row: ROW) -> ROW:
    key = id(row)
    if key in got.seen: return got.seen[key]
    if len(got.order) >= budget: raise _Spent()
    out = oracle(row)
    out = row if out is None else out
    got.seen[key] = out
    got.order.append(out)
    return out

  return tell, got


#-- shared machinery ---------------------------------------
def _setup(rows: ROWS, budget: int) -> tuple[Any, ROWS, list[str]]:
  "A Tbl over the untasted batches, plus its header and rows."
  names, data = _split(rows)
  if not names or not data or budget < 1: return None, [], names
  return Tbl(rows), data, names        # Tbl keeps our row objects


def _spend(tbl: Any, data: ROWS, cap: int, tell: ORACLE) -> None:
  "Hand CAP tastings to ezr.acquire, with a pool wide enough to matter."
  with _opts(Few=min(len(data), POOL), Start=min(the.Start, cap),
             Stop=cap):
    try: ezr.acquire(tbl, cap, tell)
    except _Spent: pass               # the diary already has the rows


def _best(names: list[str], tasted: ROWS) -> ROW:
  """The tasted batch closest to the ideal corner of goal space.

  `ydist` over just these rows is the right call: the only scale we have
  for "high Quality, low Alcohol" is the scores the panel has actually
  awarded this month.
  """
  lab = Tbl([names] + list(tasted))
  return min(lab.rows, key=lambda r: ydist(lab, r))


#-- request 1: which 20 should they taste? -----------------
def taste(rows: ROWS, label: ORACLE = label,
          budget: int = BUDGET) -> ROWS:
  """The batches to send to the panel, in the order tasted.

  Each returned row carries its goals, because tasting it is how it got
  into the list.  `label` is called at most BUDGET times, and never
  twice on the same batch.
  """
  tbl, data, names = _setup(rows, budget)
  if tbl is None: return []
  tell, got = _counter(label, budget)
  _spend(tbl, data, budget, tell)
  return got.order


#-- request 2: find the one good, low-alcohol batch --------
def choose(rows: ROWS, label: ORACLE = label,
           budget: int = BUDGET) -> ROW:
  """The best batch we can find for at most BUDGET tastings.

  Most of the budget goes to `taste` (hunt the good corner); the last
  fifth confirms the best guesses that the hunt never reached.
  """
  tbl, data, names = _setup(rows, budget)
  if tbl is None: return None
  check = 0 if budget < 2 * CHECK_FRAC else max(1, budget // CHECK_FRAC)
  tell, got = _counter(label, budget)
  _spend(tbl, data, budget - check, tell)
  if not got.order: return None

  rest = [r for r in data if id(r) not in got.seen]
  if check and rest and len(got.order) >= 2 * LEAF:
    lab = clone(tbl, list(got.order))
    with _opts(Leaf=LEAF):
      score = ranker(lab)             # mean ydist of a row's leaf
      for row in sorted(rest, key=score)[:check]:
        try: tell(row)
        except _Spent: break
  return _best(names, got.order)


#-- demo ---------------------------------------------------
def _hide(rows: ROWS) -> tuple[ROWS, ORACLE]:
  "Blank every goal cell, and hand back the panel that can fill it in."
  names, data = _split(rows)
  goals = [at for at, s in enumerate(names) if s and s[-1] in "+-!"]
  blind, truth = [], {}
  for r in data:
    b = list(r)
    for at in goals: b[at] = "?"
    blind.append(b)
    truth[id(b)] = list(r)

  def taster(row: ROW) -> ROW:
    known = truth.get(id(row))
    if known is None: return row      # not ours: nothing to reveal
    for at in goals: row[at] = known[at]
    return row

  return [names] + blind, taster


def _report(rows: ROWS, budget: int = BUDGET) -> None:
  "Mark both answers against the truth we were hiding all along."
  names, data = _split(rows)
  full = Tbl(rows)                    # truth, for marking only
  ys = sorted(ydist(full, r) for r in data)

  def place(row: ROW) -> float:
    "Percent of all batches that beat ROW.  0 is the best wine we own."
    d = ydist(full, row)
    return 100.0 * sum(1 for y in ys if y < d) / len(ys)

  print(f"\n# {len(data)} batches, {budget} tastings, "
        f"goals: {', '.join(s for s in names if s[-1] in '+-!')}")

  blind, panel = _hide(rows)
  t0 = time.time()
  tasted = taste(blind, panel, budget)
  t1 = time.time()
  spots = sorted(place(r) for r in tasted)
  print(f"\n## taste: {len(tasted)} batches sent to the panel")
  print(f"  best of them  : top {say(spots[0])}% of the cellar")
  print(f"  median of them: top {say(spots[len(spots)//2])}%")
  print(f"  in {say(t1 - t0)}s")
  print("  the handful worth remembering (step1.remember):")
  for r in step1.remember([names] + list(tasted)):
    print("    " + ",".join(f"{say(v, 3):>7}" for v in r))

  blind, panel = _hide(rows)
  t0 = time.time()
  pick = choose(blind, panel, budget)
  t1 = time.time()
  print(f"\n## choose: one batch, {budget} tastings, {say(t1 - t0)}s")
  print("  " + ",".join(f"{n:>9}" for n in names))
  print("  " + ",".join(f"{say(v, 3):>9}" for v in pick))
  print(f"  that is the top {say(place(pick))}% of all {len(data)} batches")

  random.seed(the.Seed)
  straw = min(random.sample(data, min(budget, len(data))),
              key=lambda r: ydist(full, r))
  print(f"\n  straw man ({budget} at random) : "
        f"top {say(place(straw))}%")


def main(args: list[str]) -> None:
  "Read a CSV (default: ezr's -File) and spend one month's tastings."
  rows = list(ezr.csv(args[0] if args else the.File))
  random.seed(the.Seed)
  _report(rows)


if __name__ == "__main__":
  import sys
  main(sys.argv[1:])
