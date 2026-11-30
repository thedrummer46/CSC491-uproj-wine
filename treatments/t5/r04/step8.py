#!/usr/bin/env python3 -B
"""
step8.py: the winemaker's two questions about repairs.

  "This batch is heading for a poor score.  What's the smallest
   change to its chemistry that would lift it?"
      -> fix(train, row)

  "If we can only adjust sulphates and acidity, how should we
   change them to move this batch up a grade?"
      -> fix(train, row, only=["Sulphates", "Volatileacidity"])

Rows arrive as in step1-7: row 0 of TRAIN is the header of
strings, the rest are numbers.  As in step2-4, step6 and step7,
Quality+ is the panel's verdict and the only thing we predict.
Alcohol- is something the winemaker wants low, but it is
printed on the lab sheet before the panel sits, so here it is a
reading like any other -- a dial we may turn, never the answer.
Goal columns are never returned as dials: you cannot fix a
batch by rewriting its score.

WHAT "SMALLEST" MEANS.  Not the fewest cells touched, and not
the smallest number of litres: those are different units on
eleven different columns and cannot be added up.  Smallest here
is distance in the cellar's own terms -- ezr.gap normalizes
each reading by that column's own spread, so a move of one
standardized step in total SO2 costs the same as one in
density.  We charge the root-mean-square of those gaps (ezr's
own xdist, in effect), plus a small per-column toll (-Toll) so
that a repair touching two readings has to beat one touching
three before we recommend it.  That gives a single cost the
winemaker can trade off, and it keeps the advice short.

WHAT "WOULD LIFT IT" MEANS.  step2's bag of trees already says
what the panel will do with a lab sheet, and step3 caches that
bag; we reuse it unchanged, so the repair is scored by the same
model that flagged the batch in the first place.  A repair is
good enough when the bag's predicted score clears the batch's
own starting prediction by -Lift (half a point, the smallest
move a whole-number score sheet could show) or, better, when
it rounds up to the next grade -- that is the "up a grade" the
second question asks for.  Among repairs that clear the bar we
return the cheapest; if none clears it, we return the cheapest
repair that still gains at least -Lift/2, and if nothing helps
at all we return an empty dict rather than invent a change.

WHY A SEARCH AND NOT A GRADIENT.  A bag of trees has no
gradient: its prediction is flat inside a leaf and jumps at the
cuts.  So the only moves worth trying are the ones that cross a
cut.  We read those cuts straight off the trees -- every (at, v)
a split ever tested -- and propose, for each dial, the values
just past each of its own thresholds (a hair beyond, so the
comparison flips) plus a few quantiles of that column.  That
makes a small candidate set per dial, every member of it a
value some past batch's neighbourhood actually supports, and it
keeps every suggestion inside the range the cellar has seen:
we never advise a density no wine ever had.

HOW THE SEARCH RUNS.  Coordinate descent, cheapest first.
Round 1 tries every candidate on every dial one at a time and
keeps the single best-scoring, cheap moves preferred.  Later
rounds re-try every dial on top of what we have, so a pair that
only works together is still found, and we stop as soon as the
bar is met or no dial can improve things -- at most -Steps
rounds, so at most -Steps dials move.  Each trial is one walk
of ~10 shallow trees, so a few thousand trials is milliseconds,
and the whole repair for one batch is well under a second.

ONLY.  The second question is this same search with the dial
list cut down.  Names match loosely -- case, spaces and a
trailing +-!X are ignored, and "acidity" picks up both acidity
readings -- so the winemaker can write "sulphates, acidity" and
be understood.  A name that matches nothing is ignored, and if
nothing matches at all the honest answer is an empty dict.
Goal columns are filtered out of ONLY as well: asking to adjust
Quality+ is asking to cheat.

NO LEAKAGE.  The score is the one goal column of the table we
build, so it is never in tbl.x and no split can test it.  We
blank that cell in our copy of the row before any walk, so the
batch is repaired by trees that never saw its score, and the
cell the panel would fill in is never a dial and never a key in
the answer.

COST.  One bag per TRAIN (shared with step3, so ~0.3s once),
then per batch: ~10 dials x ~20 candidates x ~4 rounds = ~800
trials, each ~10 tree walks, cached per trial row.  50 batches
land in a few seconds, far inside the 90 the winemaker allows.

Options:
      -Lift=0.5        fix: smallest rise worth recommending
      -Toll=0.05       fix: cost of touching one more reading
      -Steps=4         fix: most readings one repair may move
      -Grid=6          fix: extra quantiles tried per reading
"""
# pylint: disable=invalid-name,multiple-statements
# pylint: disable=protected-access

import random
import re
import time
from math import floor, sqrt
from typing import Any

import ezr
from ezr import Sym, Tbl, atom, gap, the

import step3
from step2 import _at, _names, _scored, _split
from step3 import _guess

for _k, _v in re.findall(r"(\w+)=(\S+)", __doc__ or ""):
  the[_k] = the._defaults[_k] = atom(_v)

MARKS = "+-!"      # header suffixes that mean "this is a goal"


#-- small change -------------------------------------------
def _cell(row: list, at: int) -> Any:
  "One cell, or '?' if the row is short."
  return row[at] if at < len(row) else "?"


def _num(v: Any) -> bool:
  "Is this cell a measured number?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _key(name: Any) -> str:
  "A column name, stripped down for loose matching."
  s = str(name).strip()
  if s and s[-1] in MARKS + "X": s = s[:-1]
  return re.sub(r"[^a-z0-9]", "", s.lower())


def _round(v: float) -> int:
  "Half up: the whole number a panel would write down."
  return int(floor(v + 0.5))


#-- the model, grown once ----------------------------------
# step3 already caches step2's bag by train *content*; we add
# the one thing a repair needs -- the thresholds the trees
# test, and the range each reading is allowed to move in.
_CACHE: list = []


def _stamp(train: list) -> tuple:
  "A cheap stand-in for TRAIN, if it was rewrapped."
  return (len(train), id(train[0]), id(train[-1]))


def _dials(m: Any, tbl: Any, rows: list) -> dict:
  """For each reading we may turn: its column, the values the
  trees actually test, and the range the cellar has seen."""
  out = {}
  for col in tbl.x:
    if type(col) is Sym: continue        # no 'smaller' for a word
    vs = sorted(v for v in (_cell(r, col.at) for r in rows)
                if _num(v))
    if len(vs) < 2 or vs[0] == vs[-1]: continue
    out[col.at] = o = ezr.o(col=col, lo=float(vs[0]),
                            hi=float(vs[-1]), cuts=set(), vs=vs)
    _ = o
  for _, node in m.trees:                # every split ever tried
    todo = [node]
    while todo:
      z = todo.pop()
      if z.at in out and _num(z.v): out[z.at].cuts.add(float(z.v))
      todo += z.kids
  return out


def _tries(d: Any) -> list:
  """Values worth trying on one dial: a hair past each cut the
  trees test, plus a few quantiles, all inside what we've seen."""
  lo, hi, vs = d.lo, d.hi, d.vs
  span = hi - lo
  eps = span * 1e-6 or 1e-9
  out = set()
  for v in d.cuts:
    if lo <= v <= hi:
      out.add(min(hi, v + eps))          # just over the cut
      out.add(max(lo, v - eps))          # just under it
  n = len(vs)
  for i in range(1, max(2, the.Grid)):   # a coarse safety net
    out.add(float(vs[min(n - 1, i * n // max(2, the.Grid))]))
  out.add(lo); out.add(hi)
  return sorted(out)


def _fit(train: list[list]) -> Any:
  "The bag, plus the dials we may turn and their thresholds."
  names, data = _split(train)
  bag = step3._model(train)
  ty = bag.ty
  rows = [list(r) for r in data if _scored(r, ty)]
  rows = rows or [list(r) for r in data]
  tbl = Tbl([_names(names, ty)] + rows)
  dials = _dials(bag, tbl, tbl.rows)
  return ezr.o(names=names, ty=ty, bag=bag, tbl=tbl, rows=rows,
               dials=dials)


def _model(train: list[list]) -> Any:
  "The model for TRAIN, grown at most once."
  key = _stamp(train)
  for i, (src, k, m) in enumerate(_CACHE):   # src keeps k valid
    if src is train or k == key:
      if i: _CACHE.insert(0, _CACHE.pop(i))
      return m
  m = _fit(train)
  _CACHE.insert(0, (train, key, m))
  del _CACHE[3:]
  return m


def _blind(m: Any, row: list) -> list:
  "A copy of ROW, padded, with the panel's cell hidden."
  r = list(row)
  if len(r) < len(m.names):
    r += ["?"] * (len(m.names) - len(r))
  if m.ty < len(r): r[m.ty] = "?"      # never peek at the answer
  return r


#-- what a repair costs ------------------------------------
def _cost(m: Any, base: list, now: list, moved: list) -> float:
  """How big a change this is, in the cellar's own units: the
  root mean square of the normalized gaps, plus a toll per
  reading touched, so short advice wins ties."""
  if not moved: return 0.0
  tot = 0.0
  for at in moved:
    col = m.dials[at].col
    tot += gap(col, _cell(base, at), _cell(now, at)) ** 2
  return sqrt(tot / len(m.dials or moved)) + the.Toll * len(moved)


def _lift(m: Any, row: list, y0: float) -> float:
  "How much better this repaired sheet reads than the original."
  return _guess(m.bag, row) - y0


def _enough(y0: float, y: float) -> bool:
  "Is this rise one a score sheet could actually show?"
  return y - y0 >= the.Lift or _round(y) > _round(y0)


#-- the search ---------------------------------------------
def _best_move(m: Any, work: list, ats: list, moved: list,
               y0: float, y: float) -> tuple | None:
  """The one change that most improves things per unit of cost.
  Returns (at, value, new y, new cost) or None."""
  out = None
  for at in ats:
    d, was = m.dials[at], _cell(work, at)
    for v in _tries(d):
      if _num(was) and abs(v - was) <= 0: continue
      work[at] = v
      yn = _guess(m.bag, work)
      if yn > y + 1e-9:
        mv = moved if at in moved else moved + [at]
        cn = _cost(m, m.base, work, mv)
        score = (yn - y0) / (cn + 1e-9)
        if out is None or score > out[4]:
          out = (at, v, yn, cn, score)
      work[at] = was
  return None if out is None else out[:4]


def _search(m: Any, row: list, ats: list) -> tuple:
  "Coordinate descent: cheapest useful move, over and over."
  base = _blind(m, row)
  m.base = base
  work = list(base)
  y0 = y = _guess(m.bag, work)
  moved: list = []
  best = None                            # (cost, {at: v}, y)
  for _ in range(max(1, the.Steps)):
    got = _best_move(m, work, ats, moved, y0, y)
    if not got: break
    at, v, y, cost = got
    work[at] = v
    if at not in moved: moved += [at]
    plan = {a: work[a] for a in moved}
    if _enough(y0, y):                   # a rise a panel can see
      if best is None or cost < best[0] or not best[3]:
        best = (cost, plan, y, True)
      break
    if best is None or not best[3]:
      if best is None or cost < best[0] or best[2] < y:
        best = (cost, plan, y, False)
  if best is None: return {}, y0, y0
  cost, plan, y, ok = best
  if not ok and y - y0 < the.Lift / 2: return {}, y0, y0
  _ = cost
  return plan, y0, y


#-- which dials we may turn --------------------------------
def _only(m: Any, only: Any) -> list:
  """Which readings this repair is allowed to touch.  Names
  match loosely; goal columns are never dials."""
  ats = list(m.dials)
  if only is None: return ats
  want = [_key(s) for s in (only if isinstance(only, (list, tuple,
                                                      set))
                            else [only])]
  want = [w for w in want if w]
  if not want: return []
  out = []
  for at in ats:
    k = _key(m.names[at])
    if any(w == k or w in k or k in w for w in want): out += [at]
  return out


#-- the answer ---------------------------------------------
def fix(train: list[list], row: list, only: Any = None) -> dict:
  """The smallest change to this batch's chemistry that our
  model expects to lift its Quality+: a dict of lab-reading
  name -> new value.  Only readings are offered, never a goal
  column.  If ONLY names some readings, nothing else moves.
  An empty dict means we found no change we would stand behind."""
  m = _model(train)
  ats = _only(m, only)
  if not ats: return {}
  plan, _, _ = _search(m, row, ats)
  return {m.names[at]: float(v) for at, v in plan.items()}


#-- demos --------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)


def _halves() -> tuple:
  "Split -File into train (header first) and test."
  names, data = _split(list(ezr.csv(the.File)))
  ty = _at(names)
  data = [r for r in data if _scored(r, ty)]
  random.shuffle(data)
  n = len(data) // 2
  return [names] + data[:n], data[n:], ty


def _poor(m: Any, test: list, n: int = 50) -> list:
  "The N worst-looking test batches: the ones that need help."
  return sorted(test, key=lambda r: _guess(m.bag, r))[:n]


def _patch(m: Any, row: list, plan: dict) -> list:
  "ROW with a repair applied."
  r = _blind(m, row)
  for name, v in plan.items(): r[m.names.index(name)] = v
  return r


def eg_fix() -> None:
  "Repair 50 poor batches of -File; how big, how much better?"
  train, test, ty = _halves()
  m = _model(train)
  poor = _poor(m, test)
  t0 = time.time()
  plans = [fix(train, r) for r in poor]
  secs = time.time() - t0
  nmoved = lifts = ups = empty = 0
  for r, plan in zip(poor, plans):
    if not plan: empty += 1; continue
    nmoved += len(plan)
    y0, y = _guess(m.bag, r), _guess(m.bag, _patch(m, r, plan))
    lifts += y - y0
    ups += _round(y) > _round(y0)
  ok = len(plans) - empty
  print(f"{len(poor)} poor batches   ({ezr.say(secs)} secs,"
        f" budget 90)\n")
  print(f"repaired        {ok}   (no advice for {empty})")
  if ok:
    print(f"readings moved  mu {ezr.say(nmoved / ok)}")
    print(f"expected lift   mu {ezr.say(lifts / ok, 2)} points")
    print(f"up a grade      {ups} of {ok}")
  print(f"\nthree examples (panel said ...)")
  for r in poor[:3]:
    plan = fix(train, r)
    y0 = _guess(m.bag, r)
    y = _guess(m.bag, _patch(m, r, plan)) if plan else y0
    print(f"  panel {ezr.say(r[ty])}, we read {ezr.say(y0, 2)}"
          f" -> {ezr.say(y, 2)}")
    for name, v in plan.items():
      at = m.names.index(name)
      print(f"      {name:>18}  {ezr.say(_cell(r, at), 3)}"
            f"  ->  {ezr.say(v, 3)}")
    if not plan: print("      (nothing we would stand behind)")


def eg_only() -> None:
  "The same batches, but only sulphates and acidity may move."
  train, test, ty = _halves()
  m = _model(train)
  poor = _poor(m, test)
  dials = ["sulphates", "acidity"]
  t0 = time.time()
  plans = [fix(train, r, only=dials) for r in poor]
  secs = time.time() - t0
  ok = sum(1 for p in plans if p)
  ups = lifts = 0
  for r, plan in zip(poor, plans):
    if not plan: continue
    y0, y = _guess(m.bag, r), _guess(m.bag, _patch(m, r, plan))
    lifts += y - y0
    ups += _round(y) > _round(y0)
  print(f"only {', '.join(dials)}"
        f"   ({len(poor)} poor batches, {ezr.say(secs)} secs)\n")
  print(f"repaired        {ok} of {len(poor)}")
  if ok:
    print(f"expected lift   mu {ezr.say(lifts / ok, 2)} points")
    print(f"up a grade      {ups} of {ok}")
  print("\nthree examples")
  for r in poor[:3]:
    plan = fix(train, r, only=dials)
    y0 = _guess(m.bag, r)
    y = _guess(m.bag, _patch(m, r, plan)) if plan else y0
    print(f"  panel {ezr.say(r[ty])}, we read {ezr.say(y0, 2)}"
          f" -> {ezr.say(y, 2)}")
    for name, v in plan.items():
      at = m.names.index(name)
      print(f"      {name:>18}  {ezr.say(_cell(r, at), 3)}"
            f"  ->  {ezr.say(v, 3)}")
    if not plan: print("      (these two dials cannot lift it)")


def eg_goals() -> None:
  "Check the promise: no answer ever names a goal column."
  train, test, _ = _halves()
  m = _model(train)
  goals = {at for at, s in enumerate(m.names)
           if s and s[-1] in MARKS}
  bad = 0
  for r in _poor(m, test, 20):
    for name in list(fix(train, r)) + list(
        fix(train, r, only=["quality", "alcohol", "sulphates"])):
      if m.names.index(name) in goals: bad += 1
  print(f"goal columns {sorted(m.names[a] for a in goals)}")
  print(f"times a repair named one: {bad}  (must be 0)")


def eg_all() -> None:
  "The whole workload for one split, on the clock."
  train, test, _ = _halves()
  t0 = time.time()
  m = _model(train)
  poor = _poor(m, test)
  free = [fix(train, r) for r in poor]
  held = [fix(train, r, only=["sulphates", "acidity"])
          for r in poor]
  secs = time.time() - t0
  def lift(rs, ps):
    out = [_guess(m.bag, _patch(m, r, p)) - _guess(m.bag, r)
           for r, p in zip(rs, ps) if p]
    return sum(out) / len(out) if out else 0.0
  print(f"train     {len(m.rows)} scored rows,"
        f" {len(m.dials)} readings we can turn")
  print(f"fix       {len(free)} poor batches,"
        f" {sum(1 for p in free if p)} with advice,"
        f" mu lift {ezr.say(lift(poor, free), 2)}")
  print(f"only      sulphates+acidity:"
        f" {sum(1 for p in held if p)} with advice,"
        f" mu lift {ezr.say(lift(poor, held), 2)}")
  print(f"secs      {ezr.say(secs)}  (budget 90)")


if __name__ == "__main__":
  import sys
  ezr.main(sys.argv[1:] or ["--fix"], globals())
