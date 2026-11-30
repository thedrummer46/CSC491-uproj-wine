#!/usr/bin/env python3 -B
"""
step8.py: two more answers for the winemaker, built on ezr.py,
step2.py, step4.py and step7.py.

  "This batch is heading for a poor score.  What's the smallest
   change to its chemistry that would lift it?"
      -> fix(train, row)

  "If we can only adjust sulphates and acidity, how should we
   change them to move this batch up a grade?"
      -> fix(train, row, only=["Sulphates", "Volatileacidity"])

TRAIN is ROWS = [header, *data]; the header names the columns
(`+` maximize, `-` minimize, the rest are lab readings).  ROW is
one batch: only its lab readings are read, so a batch with no
panel score yet is handled like any other.  The answer is a dict
of {lab reading: new value} -- the readings to move, and what to
move them to.  An empty dict means we found nothing worth doing.

What "lift it" means here.  step2's bagged trees already turn a
lab sheet into an expected Quality+.  The panel scores in whole
numbers, so going up a grade means getting that estimate to
round one point higher: GOAL = round(now) + 1, capped at the best
score the cellar has ever been given.  We search for the cheapest
set of moves that gets there.

What "smallest" means.  Every move is priced by ezr's `gap`: the
distance between the old and new reading *after* `norm` scales it,
so a half-point of pH and a half-point of free SO2 are compared
on even terms instead of one drowning the other in raw units.
The price of a plan is the sum of its moves, and the plan we hand
back is the cheapest one found.  Three further guards keep the
advice sane for the cellar floor:

  * new values are never invented.  Each reading's candidates are
    its own quantiles plus every threshold the bagged trees
    actually split on, so each suggestion is a value real batches
    already have, and the model's own cut-points are on offer;
  * one reading moves at most STEP (0.45) of its normalized
    range, unless nothing at all works inside that cap;
  * at most MAX (3) readings move, and the winning plan is then
    pruned -- any move that can be dropped without losing the
    grade is dropped.

How the search runs.  A small beam (BEAM wide, MAX deep) over sets
of moves.  Each state is scored by lift-per-unit-cost, so the
search leans on the moves that are paying off; states cheaper
than nothing-yet-found are kept, and any state already costing
more than the best complete plan is abandoned.  Because the trees
are piecewise constant, a move often changes nothing on its own,
so flat states are kept too (cheapest first): that is how a pair
of readings that only work together gets found.  If no plan
reaches the next grade, we hand back the biggest honest lift we
saw instead, so the winemaker still learns which way to lean.

Honest about what this is.  The trees are built from what the
cellar has recorded, so this says "past batches that looked like
this one, but with more sulphates, scored better" -- a pattern,
not a promise.  Chemistry does not move one reading at a time
(watering back moves alcohol, density and sugar at once), so read
the answer as the direction to push, to be confirmed on the
bench, and not as a guaranteed point on the panel's card.

ONLY names the readings you are allowed to touch (matched loosely,
so "sulphates" finds Sulphates).  Goal columns are never moved,
even if ONLY names them: Alcohol- and Quality+ are what we are
steering by, not knobs.  Both are read-only: no input row or list
is modified, and the row handed to the model is always a copy.

Cost.  One model and one candidate index per TRAIN, cached, so 50
batches share one fit.  Each `fix` is a few thousand bagged-tree
estimates, memoized per set of moves: well under a second per
batch, a few seconds for all 50.  Far inside the 90s budget.
"""
# pylint: disable=bad-indentation,invalid-name,multiple-statements

import sys, random, time
import ezr
from ezr import Sym, gap, csv, say
import step1
from step1 import _tidy
import step2
from step2 import guess, _model, _fingerprint
import step3
from step3 import _nearest
import step4
from step4 import PANEL, _cell
import step7
from step7 import verdict, _splits, _nice, _phrases

CUTS  = 12      # new values offered per lab reading
MAX   = 3       # most readings moved by one plan
BEAM  = 4       # partial plans carried from one round to the next
STEP  = 0.45    # most one reading may move (normalized)
CACHE = 4       # how many indexed train sets to remember
EPS   = 1e-9

#-- the values we are allowed to suggest -------------------
def _thin(vs: list, k: int) -> list:
  "At most K values, taken at evenly spaced ranks."
  if len(vs) <= k: return list(vs)
  step = len(vs) / k
  return [vs[min(len(vs)-1, int(i*step))] for i in range(k)]

def _Index(train: list[list]) -> "ezr.o":
  "Per reading: the new values on offer.  Goals get none."
  m    = _model(train)
  rows = m.tbl.rows
  sp   = _splits(m)
  cands = {}
  for c in m.tbl.x:                      # x only: no goal moves
    vs = (sorted(c.has) if type(c) is Sym else
          _thin(step7._cuts(c, rows, sp.get(c.at, ())), CUTS))
    if vs: cands[c.at] = vs
  ys = [v for v in (_cell(r, m.at) for r in rows) if v != "?"]
  return ezr.o(tbl=m.tbl, at=m.at, rows=rows, cands=cands,
               names=list(train[0]), hi=max(ys) if ys else None)

_CACHE: list = []            # [(train, fingerprint, index)]

def _index(train: list[list]) -> "ezr.o":
  "Index TRAIN once; later calls with the same rows reuse it."
  if not train: raise ValueError("step8: no header row")
  for t, _, R in _CACHE:
    if t is train: return R
  fp = _fingerprint(train)
  for _, f, R in _CACHE:
    if f == fp: return R
  R = _Index(train)
  _CACHE.insert(0, (train, fp, R))
  del _CACHE[CACHE:]
  return R

#-- which readings may move --------------------------------
def _key(s: str) -> str:
  "Loose name: no suffix, no case, no spaces."
  return s.strip().rstrip("+-!X").lower().replace(" ", "")

def _movable(R: "ezr.o", only) -> list:
  "The columns ONLY asks for, or every lab reading."
  keys = {_key(R.names[at]): at for at in R.cands}
  if only is None: return list(R.cands)
  out = []
  for s in only:
    w  = _key(str(s))
    if w in keys: out += [keys[w]]
    else:                                # a near miss still lands
      hit = [at for k, at in keys.items() if w and (w in k or k in w)]
      if len(hit) == 1: out += hit
  return [at for i, at in enumerate(out) if at not in out[:i]]

#-- pricing and applying a plan ----------------------------
def _row(R: "ezr.o", row: list) -> list:
  "ROW as a full-length copy; short rows read as unknown."
  return [_cell(row, i) for i in range(len(R.names))]

def _apply(R: "ezr.o", row: list, moves: dict) -> list:
  "A copy of ROW with MOVES made."
  out = _row(R, row)
  for at, v in moves.items(): out[at] = v
  return out

def _cost(R: "ezr.o", was: list, moves: dict) -> float:
  "What MOVES cost, in normalized units of reading."
  return sum(gap(R.tbl.cols[at], was[at], v)
             for at, v in moves.items())

#-- the search ---------------------------------------------
def _search(train: list[list], R: "ezr.o", was: list, ats: list,
            goal: float, base: float, cap: float,
            memo: dict) -> tuple:
  "Cheapest MOVES reaching GOAL; None if we never get there."
  best, beam, seen = None, [({}, base, 0.0)], set()
  def yhat(moves: dict) -> float:
    k = tuple(sorted(moves.items()))
    if k not in memo: memo[k] = guess(train, _apply(R, was, moves))
    return memo[k]
  for _ in range(MAX):
    nxt = []
    for moves, y0, c0 in beam:
      for at in ats:
        if at in moves: continue
        col = R.tbl.cols[at]
        for v in R.cands[at]:
          if v == was[at]: continue
          d = gap(col, was[at], v)
          if d > cap + EPS: continue
          c1 = c0 + d
          if best and c1 >= best[0] - EPS: continue
          m1 = dict(moves); m1[at] = v
          k1 = tuple(sorted(m1.items()))
          if k1 in seen: continue
          seen.add(k1)
          y1 = yhat(m1)
          if y1 < base - EPS: continue    # worse than doing nothing
          if y1 >= goal - EPS:
            if best is None or c1 < best[0] - EPS:
              best = (c1, y1, m1)
          else:
            nxt += [(m1, y1, c1)]
    if not nxt: break                     # flat states ride along:
    nxt.sort(key=lambda z: (-(z[1]-base)/(z[2]+0.05), z[2]))
    beam = nxt[:BEAM]                     # pairs can beat singles
  return best

def _fallback(R: "ezr.o", was: list, base: float,
              memo: dict) -> tuple:
  "No full grade?  Then the biggest honest lift we saw."
  best = None
  for k, y in memo.items():
    if not k or y <= base + EPS: continue
    moves = dict(k)
    c     = _cost(R, was, moves)
    if best is None or (y - base, -c) > (best[1] - base, -best[0]):
      best = (c, y, moves)
  return best

def _prune(R: "ezr.o", train: list[list], was: list, moves: dict,
           keep: float, memo: dict) -> dict:
  "Drop any move the plan does not need."
  out = dict(moves)
  for at in sorted(moves, key=lambda a: -gap(R.tbl.cols[a],
                                             was[a], moves[a])):
    if len(out) < 2: break
    trial = {k: v for k, v in out.items() if k != at}
    k     = tuple(sorted(trial.items()))
    if k not in memo:
      memo[k] = guess(train, _apply(R, was, trial))
    if memo[k] >= keep - EPS: out = trial
  return out

#-- the request --------------------------------------------
def fix(train: list[list], row: list, only=None) -> dict:
  """The smallest change to ROW's chemistry that we expect to
  lift its Quality+ by a grade.

  TRAIN is [header, *data].  Returns {reading: new value} -- the
  readings to move and their new values; {} if we found nothing
  that helps.  ONLY, if given, is the list of readings you are
  free to adjust; goal columns are never moved.  Only ROW's lab
  readings are read, and nothing of ROW is modified."""
  R = _index(train)
  if not R.rows: return {}
  ats = [at for at in _movable(R, only) if at in R.cands]
  if not ats: return {}
  was  = _row(R, row)
  base = guess(train, was)
  goal = _nearest(base) + 1
  if R.hi is not None: goal = min(goal, R.hi)
  if goal <= base + EPS: return {}       # already as high as we go
  memo: dict = {(): base}
  best = None
  for cap in (STEP, 1.0):                # tight advice first
    best = _search(train, R, was, ats, goal, base, cap, memo)
    if best: break
  if best is None: best = _fallback(R, was, base, memo)
  if best is None: return {}
  cost, y, moves = best
  moves = _prune(R, train, was, moves, min(goal, y), memo)
  return {R.names[at]: _tidy(v) for at, v in moves.items()}

def advise(train: list[list], row: list, only=None) -> str:
  """The same plan, in one sentence for the cellar floor."""
  R    = _index(train)
  was  = _row(R, row)
  base = guess(train, was)
  plan = fix(train, row, only)
  if not plan:
    return (f"We expect about {say(base,1)} for this batch and "
            "found no change to the readings we were allowed to "
            "touch that we think would lift it.")
  ats   = {R.names[at]: at for at in R.cands}
  after = guess(train, _apply(R, was, {ats[n]: v
                                       for n, v in plan.items()}))
  conds = [(n, "to", v) for n, v in plan.items()]
  ps    = ", ".join(f"{_nice(n)} to {say(v)}" for n, v in plan.items())
  if len(plan) > 1:
    head, tail = ps.rsplit(", ", 1)
    ps = head + " and " + tail
  return (f"We expect about {say(base,1)} for this batch.  Taking "
          f"{ps} would put batches like it at about "
          f"{say(after,1)} -- a pattern from past batches, so "
          f"confirm it on the bench before you trust it.")

#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)

def eg_step8() -> None:
  "Read -File, split it in half, then fix the poor test batches."
  rows = list(csv(ezr.the.File))
  head, data = rows[0], rows[1:]
  rng   = random.Random(ezr.the.Seed)
  shuf  = rng.sample(data, len(data))
  n     = len(shuf) // 2
  train, test = [head] + shuf[:n], shuf[n:]
  R     = _index(train)
  poor  = [r for r in test if verdict(train, r) == "poor"][:50]
  t0    = time.time()

  print(f"\n# fix: {len(poor)} poor batches, trained on {n}")
  print(f"  {'before':>7} {'after':>6} {'moves':>6} {'cost':>6}"
        "   plan")
  got = lift = cost = 0.0
  grade = 0
  for r in poor:
    was   = _row(R, r)
    base  = guess(train, was)
    plan  = fix(train, r)
    ats   = {R.names[at]: at for at in R.cands}
    moves = {ats[k]: v for k, v in plan.items()}
    after = guess(train, _apply(R, was, moves)) if moves else base
    c     = _cost(R, was, moves)
    got  += bool(moves); lift += after - base; cost += c
    grade += _nearest(after) > _nearest(base)
    if len(poor) <= 12 or got <= 6:
      print(f"  {say(base,1):>7} {say(after,1):>6} "
            f"{len(moves):>6} {say(c):>6}   "
            + ", ".join(f"{_nice(k)}={say(v)}"
                        for k, v in plan.items()))
  k = max(1, len(poor))
  print(f"\n  a plan found for {int(got)} of {len(poor)}")
  print(f"  up a whole grade  = {grade}")
  print(f"  mean lift         = {say(lift/k)} points")
  print(f"  mean cost         = {say(cost/k)} (normalized)")

  print("\n# only sulphates and acidity")
  for r in poor[:3]:
    print("  - " + advise(train, r,
                          only=["Sulphates", "Volatileacidity",
                                "Fixedacidity"]))
  print(f"\n  elapsed = {say(time.time()-t0)}s")

if __name__ == "__main__":
  ezr.main(sys.argv[1:] or ["--step8"], globals())
