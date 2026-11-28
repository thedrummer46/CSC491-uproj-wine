#!/usr/bin/env python3 -B
"""
step8.py: a winemaker's assistant, built on ezr.py, step1..step7.

Two questions from a cellar that wants to act, not just know:

  "This batch is heading for a poor score.  What's the smallest
   change to its chemistry that would lift it?"
      -> fix(train, row)

  "If we can only adjust sulphates and acidity, how should we
   change them to move this batch up a grade?"
      -> fix(train, row, only=["sulphates", "acidity"])

  fix(train, row, only=None) -> {column: new value, ...}
  advise(train, row, only=None) -> that plan, in one sentence
  effect(train, row, plan) -> the score before and after
  effort(train, row, plan) -> how far the plan moves the batch
  readings(train) -> the columns a cellar is allowed to move

TRAIN is [header, *data], as in step1..step7: the header names
the columns (trailing "+" = maximize, "-" = minimize, the rest
are lab readings) and every later row holds numbers.

Which cells may move?  Only lab readings.  The panel owns the
goal columns, so "Quality+" is the thing we are trying to lift
and "Alcohol-" -- a goal the panel scores, even though a meter
reads it -- is not ours to dial either.  That is step6's rule, so
we reuse step6's `prep`: it hands back the train set with every
goal column but the score removed, and step2's forest grown on
that is a model whose *every* input is something the cellar can
actually change.  No hidden lever, so "smallest change" means
what it says.  (One honest consequence: the baseline score here
is that readings-only forest's, which can differ a little from
step2/step3/step7, where alcohol is still an input.)

Where do the candidate values come from?  From the forest's own
splits, as in step7.  A regression forest is a staircase: its
answer only moves when a reading crosses a threshold some tree
cut on.  So for each reading we collect the thresholds the forest
leaned on most and, for each one, the two nearest values *seen in
the cellar* -- the largest at or below it and the smallest above
it.  Every number we suggest is therefore a reading some real
batch has actually had, not an extrapolation.

How is "smallest" measured?  In standard deviations of each
reading, summed over the cells we touch: moving sulphates by
0.1 is a bigger ask in a tight column than in a loose one.  No
single reading is asked to move more than MAXSD sds, because a
suggestion the cellar cannot act on is not a fix.

The search is greedy, at most MAXC readings deep.  At each step
we try every candidate value of every still-untouched allowed
reading, and either (a) take the cheapest single change that
already carries the batch a whole grade up, or (b) take the
change buying the most lift per sd moved and go round again.  We
stop early once a grade is won.  If nothing lifts the prediction
by more than TINY, the honest answer is an empty dict: this
forest does not believe any reachable change helps.

Two honest limits, both worth saying out loud at the tasting
table.  This is a prediction, not an intervention: the plan moves
the batch into the company of past batches that scored better,
which is step6's caveat said twice.  And the thresholds are the
ones the forest happened to cut on, so two correlated readings
can swap places between runs.

Costs: one forest (step2 builds and caches it), then per batch at
most MAXC rounds of about (readings x 2 x CUTS) predictions, each
a handful of tree walks.  Fifty poor batches against one train
set run in a few seconds, well inside the budget.
"""
# pylint: disable=invalid-name

import sys
import time
from bisect import bisect_right
from random import Random
from typing import Any

import ezr
from ezr import o, the, say
import step1
from step1 import names, data
import step2
from step2 import goalAt, model, guess, score
import step3
from step3 import isHeader, near
import step4
from step4 import PANEL
import step6
from step6 import prep
import step7
from step7 import splits, pretty, num, cell

#-- types --------------------------------------------------
type ROW   = list[Any]
type ROWS  = list[ROW]
type PLAN  = dict[str, Any]
type FIXER = o       # o(p, m, red, cands, sd, nm, byName, ...)

#-- dials --------------------------------------------------
MAXC  = 3      # most readings touched by one plan
MAXSD = 2.0    # most any one reading may move, in sds
CUTS  = 16     # thresholds kept per reading
TINY  = 0.01   # a lift smaller than this is not a lift

#-- names, said loosely ------------------------------------
def key(s: Any) -> str:
  "A column name, stripped down for matching."
  s = str(s).strip()
  if s and s[-1] in "+-!X": s = s[:-1]
  return s.lower().replace(" ", "").replace("_", "")

def wanted(term: str, nm: str) -> bool:
  "Does TERM name this column?  'acidity' names both acidities."
  a, b = key(nm), key(pretty(nm))
  if term in (a, b): return True
  return len(term) >= 3 and (term in a or term in b)

#-- the workbench, built once per train set ----------------
def Fixer(train: ROWS) -> FIXER | None:
  """The readings-only forest, plus every value worth trying.

  `cands[at]` are the values of reading AT that sit either side
  of a threshold the forest cut on; `sd[at]` prices a move there.
  """
  p = prep(train)                    # drops the other goals
  if p is None: return None
  m = model(p.red)                   # step2 caches this forest
  if m is None or not m.tbl.rows: return None
  rows = m.tbl.rows
  cuts: dict[int, list[tuple[int, Any]]] = {}
  for (at, v), k in splits(m).items(): # the forest's own staircase
    cuts.setdefault(at, []).append((k, v))
  cands, sd = {}, {}
  for at, vs in cuts.items():
    col = m.tbl.cols.get(at)
    if col is None or at == m.at: continue
    xs = sorted({r[at] for r in rows if num(cell(r, at))})
    if len(xs) < 2: continue
    vs.sort(key=lambda z: (-z[0], z[1]))   # most used first
    out = set()
    for _, v in vs[:CUTS]:
      i = bisect_right(xs, v)
      if i > 0:        out.add(xs[i-1])    # the `<= v` side
      if i < len(xs):  out.add(xs[i])      # the `>  v` side
    if out:
      cands[at] = sorted(out)
      sd[at]    = col.sd if col.sd > 0 else 1.0
  if not cands: return None
  nm = {at: p.ns[p.keep[at]] for at in range(len(p.keep))}
  return o(p=p, m=m, red=p.red, cands=cands, sd=sd, nm=nm,
           at=m.at, lo=m.lo, hi=m.hi,
           byName={key(s): at for at, s in nm.items()})

_cache: dict[int, tuple[ROWS, FIXER | None]] = {}

def fixer(train: ROWS) -> FIXER | None:
  "Workbench for TRAIN, built once: fix is called many times."
  hit = _cache.get(id(train))
  if hit and hit[0] is train: return hit[1]
  out = Fixer(train) if train and len(train) > 1 else None
  if len(_cache) > 2: _cache.clear()   # one split at a time
  _cache[id(train)] = (train, out)     # keep TRAIN alive, so
  return out                           # its id stays its own

#-- rows, reduced to the readings --------------------------
def sheet(f: FIXER, row: ROW) -> ROW:
  "ROW, cut down to the columns the forest was grown on."
  r = list(row)
  return [(r[i] if i < len(r) else "?") for i in f.p.keep]

def allowed(f: FIXER, only: Any) -> list[int]:
  """Which readings may move.  ONLY=None means all of them.

  Goal columns are never here: step6's prep already dropped
  them, so there is nothing to filter out.
  """
  ats = [at for at in f.cands if at != f.at]
  if only is None: return ats
  terms = [key(s) for s in
           ([only] if isinstance(only, str) else list(only or []))]
  return [at for at in ats
          if any(wanted(t, f.nm[at]) for t in terms if t)]

def price(f: FIXER, at: int, old: Any, new: Any) -> float:
  "How big an ask is this move, in standard deviations?"
  return abs(float(new) - float(old)) / f.sd[at]

#-- one greedy step ----------------------------------------
def best(f: FIXER, cur: ROW, now: float, ats: list[int],
         want: float) -> tuple[int, Any, float] | None:
  """The one change to make next, or None if none helps.

  Prefers the cheapest change that already wins a whole grade;
  failing that, the one buying the most lift per sd moved.
  """
  done, cheap = None, 1e30
  grab, rate  = None, 0.0
  for at in ats:
    old = cur[at]
    if not num(old): continue
    for v in f.cands[at]:
      if v == old: continue
      c = price(f, at, old, v)
      if c > MAXSD: continue             # too big an ask
      cur[at] = v
      g = guess(f.red, cur)
      cur[at] = old
      if g <= now + 1e-9: continue       # no lift, no interest
      if g >= want - 1e-9:
        if c < cheap: done, cheap = (at, v, g), c
      elif (g - now) / max(c, 1e-6) > rate:
        grab, rate = (at, v, g), (g - now) / max(c, 1e-6)
  return done or grab

def tidy(f: FIXER, base: ROW, plan: dict[int, Any],
         keep: float) -> dict[int, Any]:
  "Say each new value as coarsely as we can without losing lift."
  cur = list(base)
  for at, v in plan.items(): cur[at] = v
  for at in list(plan):
    for k in (1, 2, 3):
      v = round(float(plan[at]), k)
      if float(v).is_integer(): v = int(v)
      if v == plan[at]: break
      cur[at] = v
      if guess(f.red, cur) >= keep - 1e-9:
        plan[at] = v
        break
      cur[at] = plan[at]
  return plan

#-- request 1 and 2: the smallest change that lifts it -----
def fix(train: ROWS, row: ROW, only: Any = None) -> PLAN:
  """New values for a few lab readings, to lift ROW's Quality+.

  Returns {column name: new value}, naming at most MAXC lab
  readings and never a goal column.  ONLY, if given, is a list
  of column names (said any way: "Sulphates", "volatile
  acidity", or just "acidity") and then nothing else moves.

  The aim is one whole grade -- if the panel would say 4, aim
  for 5 -- and the search stops as soon as that is won, so the
  plan stays as small as the staircase allows.  An empty dict
  means no reachable change lifts the prediction: with ONLY
  set, that is the honest answer to "can these two readings do
  it?", and the answer is no.
  """
  f = fixer(train)
  if f is None or not row or isHeader(row): return {}
  ats = allowed(f, only)
  if not ats: return {}
  base = sheet(f, row)
  cur  = list(base)
  was  = now = guess(f.red, cur)
  want = min(f.hi, near(was) + 1)          # up one grade
  plan: dict[int, Any] = {}
  while len(plan) < MAXC:
    got = best(f, cur, now, [a for a in ats if a not in plan],
               want)
    if got is None: break
    at, v, g  = got
    plan[at]  = v
    cur[at]   = v
    now       = g
    if now >= want - 1e-9: break
  if not plan or now <= was + TINY: return {}
  plan = tidy(f, base, plan, now)
  return {f.nm[at]: v for at, v in plan.items()}

#-- reading the plan back ----------------------------------
def applied(f: FIXER, row: ROW, plan: PLAN) -> ROW:
  "This batch's sheet, with PLAN's new values written in."
  cur = sheet(f, row)
  for nm, v in (plan or {}).items():
    at = f.byName.get(key(nm))
    if at is not None and at != f.at: cur[at] = v
  return cur

def effect(train: ROWS, row: ROW,
           plan: PLAN | None = None) -> tuple[float, float]:
  "The score we expect from this batch now, and after PLAN."
  f = fixer(train)
  if f is None: return (0.0, 0.0)
  plan = fix(train, row) if plan is None else plan
  return guess(f.red, sheet(f, row)), \
         guess(f.red, applied(f, row, plan))

def effort(train: ROWS, row: ROW,
           plan: PLAN | None = None) -> float:
  "How far PLAN moves this batch, in standard deviations."
  f = fixer(train)
  if f is None: return 0.0
  plan = fix(train, row) if plan is None else plan
  base, out = sheet(f, row), 0.0
  for nm, v in (plan or {}).items():
    at = f.byName.get(key(nm))
    if at is not None and at != f.at and num(base[at]):
      out += price(f, at, base[at], v)
  return out

def readings(train: ROWS) -> list[str]:
  "The lab readings a cellar is allowed to move, in sheet order."
  f = fixer(train)
  if f is None: return []
  return [f.nm[at] for at in sorted(f.cands) if at != f.at]

#-- the plan, in words -------------------------------------
def advise(train: ROWS, row: ROW, only: Any = None) -> str:
  """The plan as one sentence, safe to read out in the cellar.

  Names only readings off this batch's own lab sheet, with the
  value it has now and the value to aim for.
  """
  f = fixer(train)
  if f is None: return "No past batches to compare this with."
  plan    = fix(train, row, only)
  was, is_ = effect(train, row, plan)
  if not plan:
    held = "" if only is None else " within those readings"
    return (f"We expect about {say(was,1)} out of 10, and "
            f"nothing we can change{held} lifts that.")
  base, bits = sheet(f, row), []
  for nm, v in plan.items():
    at  = f.byName[key(nm)]
    old = base[at]
    bits += [f"{'raise' if v > old else 'lower'} "
             f"{pretty(nm)} from {say(old,3)} to {say(v,3)}"]
  txt  = " and ".join(bits)
  txt  = txt[0].upper() + txt[1:]
  gain = " (up a grade)" if near(is_) > near(was) else ""
  return (f"We expect about {say(was,1)} out of 10. {txt}, "
          f"and we expect about {say(is_,1)}{gain}.")

#-- show me ------------------------------------------------
def eg_h() -> None:
  "Print help."
  print(__doc__)

def eg_all() -> None:
  "Load ezr's -File, split it in half, and fix the poor batches."
  t0    = time.time()
  rows  = list(ezr.csv(ezr.the.File))
  ns, d = names(rows), data(rows)
  d     = Random(the.Seed).sample(d, len(d))
  n     = len(d) // 2
  at    = goalAt(ns)
  train = [ns] + d[:n]
  test  = [r for r in d[n:] if score(r, at) is not None]
  f     = fixer(train)
  if f is None: return print("no scored rows")

  print(f"\n-- {len(test)} unseen batches ({n} train) ----")
  print(f"  readings we may move : "
        f"{', '.join(readings(train))}")
  poor = sorted(test, key=lambda r: guess(f.red, sheet(f, r)))[:50]

  k = up = sd = long = 0.0
  lift, fixed = 0.0, 0
  for r in poor:
    plan = fix(train, r)
    was, is_ = effect(train, r, plan)
    k    += 1
    if plan:
      fixed += 1
      long  += len(plan)
      lift  += is_ - was
      sd    += effort(train, r, plan)
      up    += near(is_) > near(was)
  print(f"\n-- fixing the {len(poor)} worst-looking batches ----")
  print(f"  a plan was found  : {fixed} of {int(k)}")
  if fixed:
    print(f"  plan length       : {say(long/fixed,2)} readings")
    print(f"  predicted lift    : {say(lift/fixed,2)} points")
    print(f"  size of the ask   : {say(sd/fixed,2)} sd total")
    print(f"  up a whole grade  : {int(up)} of {fixed}")

  print(f"\n-- three batches, advised ----------------------")
  for r in (poor[0], poor[len(poor)//2], poor[-1]):
    print(f"\n  panel said {say(score(r,at),2)}")
    print(f"  {advise(train, r)}")
    for nm, v in fix(train, r).items():
      old = r[ns.index(nm)]
      print(f"      {nm:>18} : {say(old,3):>8} -> {say(v,3)}")

  print(f"\n-- sulphates and acidity only ------------------")
  only = ["sulphates", "acidity"]
  for r in poor[:3]:
    print(f"\n  panel said {say(score(r,at),2)}")
    print(f"  {advise(train, r, only)}")

  print(f"\n  all of that in {say(time.time()-t0,1)} seconds")

if __name__ == "__main__":
  ezr.main(sys.argv[1:], globals())
