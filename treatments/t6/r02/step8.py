#!/usr/bin/env python3 -B
"""
step8.py: the winemaker asks what to change.

  fix(train, row, only=None) -> {column name: new value}
       The smallest change to ROW's lab readings that our models say
       would lift its Quality+ by a grade.  ONLY, a list of column
       names, restricts the search to those readings.
  advice(train, row, only=None) -> that answer, in one sentence.

Shapes are step1's: `train` is [header, *numeric_rows] and `row` is one
numeric row.  A trailing "+" in the header is a goal to maximize, "-"
one to minimize, everything else a lab reading.  ROW's own goal cells
are never read, so a batch nobody has tasted can still be advised.

How this works, and why:

* Goal columns are never returned, and never changed during the
  search -- not even as a side effect.  This is step6's argument, and
  it matters more here than anywhere.  "Alcohol-" is not a knob in the
  cellar: it is one of the two things the panel is judging, and in wine
  data it is the strongest single correlate of quality.  So the model
  behind `fix` is built on the header step6._names produces, which
  marks every goal but the target with ezr's own "X" (skip me
  entirely).  Everything the search can see, it is also allowed to
  change.

* Two models, blended, because they fail in opposite directions.
  step3's bag of regression trees (refit here on the masked header, so
  it never tests a goal) knows exactly *where* the score jumps -- but
  between two thresholds it is flat and has no opinion.  step4's ridge
  fit over each reading and its square knows *which way* to go and how
  far, smoothly, but cannot see a cliff.  A prediction here is
  (1-RIDGE_W) of the trees plus RIDGE_W of the ridge.  Neither half
  ever reads a goal cell.

* The candidate values are not a grid.  A tree only changes its mind
  when a threshold is crossed, so for every threshold the trees
  actually use we try two real readings: the cut itself (which
  satisfies "<= v") and the next value seen above it (which breaks
  it).  Both are values the lab has really reported, so the advice is
  never "0.5600001".  A rank-spaced spread of each column is added for
  the ridge half, which cares about direction, not thresholds.  Every
  candidate is clipped to the range the cellar has really produced:
  we do not propose chemistry nobody has ever made.

* "Up a grade" is the panel's own arithmetic.  The tasting sheet takes
  whole numbers, so the target is whatever makes the predicted score
  round one higher (step3._round), and never a lift smaller than
  step3.MIN_GAP -- below that the panel's pen cannot show it.

* "Smallest" is enforced three times, not hoped for.  The search is
  greedy over at most MAX_MOVES readings, preferring cheap moves that
  buy a lot (cost is the move in pooled standard deviations of that
  column, capped at MAX_Z).  Then a prune pass drops every change the
  answer turns out not to need, and a shrink pass pulls each surviving
  change back toward the reading we started with, taking the smallest
  value that still clears the target.  If no grade is reachable we
  report the best honest lift instead, and {} if even that is noise.

Cost: one fit per train set, cached on the identity of `train` (as in
steps 2, 3, 6 and 7), so 50 calls pay for it once.  The trees are
grown with big leaves (len(rows)//LEAF_FRAC, as in step6): a shallower
tree is both quicker and a steadier witness for a counterfactual.
Each `fix` is then a few hundred cheap predictions per sweep, at most
MAX_MOVES sweeps plus the two tidying passes -- about a tenth of a
second.  One split, fit and all 50 answers, is a handful of seconds:
well inside the 90s budget.
"""
# pylint: disable=invalid-name,protected-access

from typing import Any
from bisect import bisect_right
import random
import time

import ezr
from ezr import Tbl, adds, o, say, the
import step1
import step2
import step3
import step4
import step6
import step7

type ATOM = ezr.ATOM
type ROW = ezr.ROW
type ROWS = ezr.ROWS

_split = step1._split          # header off the top
_known = step2._known          # is this cell a real number?
_target = step2._target        # which column does the panel fill in?
_opts = step2._opts            # poke ezr's options, then put them back
_round = step3._round          # round half up, like a tasting sheet

#-- knobs --------------------------------------------------
RIDGE_W = 0.35          # this much of a prediction is step4's fit
LEAF_FRAC = 64          # the trees' leaves hold len(rows)//this
CUTS = 24               # most tree thresholds to try, per reading
SPREAD = 8              # ...plus this many rank-spaced values
MAX_MOVES = 3           # a cellar cannot change more than this
MAX_Z = 2.0             # nor move one reading further than this (sds)
MIN_LIFT = 0.1          # a smaller lift is not worth reporting
NEAR = 10               # demo: neighbours in the reality check
NEAR_POOL = 150         # demo: train batches to measure against
ONLY = ["Sulphates", "acidity"]       # demo: the restricted question


#-- small helpers ------------------------------------------
def _key(s: Any) -> str:
  "A column name, stripped down to something we can match on."
  s = str(s)
  while s and s[-1] in "+-!X": s = s[:-1]
  return s.replace(" ", "").replace("_", "").lower()


def _above(vs: list, v: float) -> Any:
  "The smallest reading we have ever seen that is bigger than V."
  i = bisect_right(vs, v)
  return vs[i] if i < len(vs) else None


def _thin(vs: list, cap: int) -> list:
  "At most CAP values, rank-spaced, so the ends are kept."
  vs = list(vs)
  if len(vs) <= cap: return vs
  k = (len(vs) - 1) / (cap - 1)
  return sorted({vs[min(len(vs) - 1, round(i * k))]
                 for i in range(cap)})


def _cuts(node: Any, out: dict) -> None:
  "Every threshold the trees really use, column by column."
  if not node.kids: return
  if node.at in out and node.v != "?": out[node.at].add(node.v)
  for kid in node.kids: _cuts(kid, out)


def _pad(model: Any, row: ROW) -> ROW:
  "A working copy of ROW; short rows get '?' cells."
  row = list(row)
  if len(row) < model.wide:
    row += ["?"] * (model.wide - len(row))
  return row


#-- the model ----------------------------------------------
def _cands(c: Any, cuts: set) -> list:
  """Values worth trying for one reading.

  The thresholds (and the next real value above each), thinned to
  CUTS, plus a rank-spaced spread for the smooth half of the blend.
  """
  vals = set()
  for v in cuts:
    if c.lo <= v <= c.hi: vals.add(v)
    nxt = _above(c.vs, v)
    if nxt is not None: vals.add(nxt)
  out = _thin(sorted(vals), CUTS)
  k = max(1, len(c.vs) // (SPREAD + 1))
  out += [c.vs[i] for i in range(0, len(c.vs), k)]
  out += [c.lo, c.hi]
  return sorted({v for v in out if c.lo <= v <= c.hi})


def _columns(model: Any, rows: ROWS) -> None:
  "Per reading: its range, its spread, and what to try."
  cuts: dict[int, set] = {}
  for col in model.tbl.x:                  # x: readings, no goals
    if type(col) is ezr.Sym: continue      # thresholds only
    vs = sorted(r[col.at] for r in rows if _known(r, col.at))
    if len(vs) < 2 or vs[0] == vs[-1]: continue
    s = adds(vs)
    if s.sd <= 0: continue
    model.cols[col.at] = o(at=col.at, vs=vs, lo=vs[0], hi=vs[-1],
                           sd=s.sd, mu=s.mu, cands=[])
    cuts[col.at] = set()
  for t in model.m.trees: _cuts(t, cuts)
  for at, c in list(model.cols.items()):
    c.cands = _cands(c, cuts.get(at, set()))
    if not c.cands: del model.cols[at]
  model.keys = {at: {_key(model.names[at]),
                     _key(step7._pretty(model.names[at]))}
                for at in model.cols}


def _fit(train: ROWS) -> Any:
  "One pass over the season: the trees, the ridge fit, the knobs."
  names, data = _split(train)
  names = [str(s) for s in names]
  at = _target(names) if names else 0
  tag = names[at] if at < len(names) else "+"
  model = o(ok=False, names=names, at=at, wide=len(names),
            goal=-1 if tag[-1:] == "-" else 1, tbl=None, m=None,
            rid=None, cols={}, keys={}, rows=[], train=None)
  if not names: return model
  rows = [r for r in data if _known(r, at)]
  model.rows = rows
  if len(rows) < 2 * the.Leaf: return model
  masked = step6._names(names, at)     # goals we must not touch: "X"
  model.train = [masked] + rows        # we hold it, so its id is ours
  model.tbl = Tbl(model.train)
  with _opts(Leaf=max(the.Leaf, len(rows) // LEAF_FRAC)):
    model.m = step3._fit(model.train)  # bagged trees, no goal inputs
  if not model.m.trees: return model
  model.rid = step4.start(masked)      # the smooth second opinion
  for r in rows: step4.learn(model.rid, r)
  _columns(model, rows)
  model.ok = bool(model.cols)
  return model


_CACHE: dict[int, tuple[ROWS, Any]] = {}


def _cached(train: ROWS) -> Any:
  "One fit per train set.  We hold TRAIN, so its id cannot be reused."
  hit = _CACHE.get(id(train))
  if hit and hit[0] is train: return hit[1]
  model = _fit(train)
  if len(_CACHE) > 4: _CACHE.clear()
  _CACHE[id(train)] = (train, model)
  return model


def _pred(model: Any, row: ROW) -> float:
  "The score to expect: the trees, nudged by the ridge fit."
  y = step3._point(model.m, row)
  if model.rid is not None and model.rid.n:
    y = (1 - RIDGE_W) * y + RIDGE_W * step4.predict(model.rid, row)
  return float(y)


#-- which readings may we change? --------------------------
def _editable(model: Any, row: ROW, only: Any) -> list:
  """The readings we are allowed to turn.

  Only columns the model can see, which excludes every goal, and only
  ones this batch has a real number for: we cannot change a reading
  the lab never took.  ONLY names are matched to the header exactly,
  then by step7's spoken names ("chlorides" finds CL), then by
  substring ("acidity" finds both acids).
  """
  ats = [at for at in sorted(model.cols) if _known(row, at)]
  if only is None: return ats
  out: list[int] = []
  for want in only:
    k = _key(want)
    if not k: continue
    hits = [at for at in ats if k in model.keys[at]]
    if not hits:
      hits = [at for at in ats
              if any(k in kk or kk in k for kk in model.keys[at])]
    for at in hits:
      if at not in out: out.append(at)
  return out


#-- tidying up ---------------------------------------------
def _prune(model: Any, work: ROW, old: dict, moves: dict,
           need: float) -> None:
  "Drop every change the answer turns out not to need."
  goal = model.goal
  order = sorted(moves, key=lambda a: -abs(moves[a] - old[a])
                 / model.cols[a].sd)
  for at in order:
    work[at] = old[at]
    if _pred(model, work) * goal >= need: del moves[at]
    else: work[at] = moves[at]


def _shrink(model: Any, work: ROW, old: dict, moves: dict,
            need: float) -> None:
  "Pull every change back toward the reading we started with."
  goal = model.goal
  for at in list(moves):
    c, base, now = model.cols[at], old[at], moves[at]
    near = sorted((abs(v - base), v) for v in c.cands
                  if v != base and abs(v - base) < abs(now - base))
    for _d, v in near:
      work[at] = v
      if _pred(model, work) * goal >= need:
        moves[at] = v
        break
    else:
      work[at] = now


#-- the request: what is the smallest change? --------------
def fix(train: ROWS, row: ROW, only: Any = None) -> dict:
  """The smallest change to ROW's chemistry that should lift it.

  Returns {column name: new value}, named exactly as the header names
  them, for readings only -- a goal column is what the panel judges,
  not a knob, so it is never returned and never moved.  ONLY (a list
  of column names) keeps the answer to those readings.  An empty dict
  means "nothing we are allowed to touch will move this batch".
  """
  model = _cached(train)
  if not model.ok: return {}
  ats = _editable(model, row, only)
  if not ats: return {}
  goal = model.goal
  work = _pad(model, row)
  old = {at: work[at] for at in ats}
  y0 = y = _pred(model, work)
  want = (max(_round(y0) + 0.5, y0 + step3.MIN_GAP) if goal > 0
          else min(_round(y0) - 0.5, y0 - step3.MIN_GAP))
  need = want * goal
  moves: dict[int, float] = {}
  for _ in range(min(len(ats), MAX_MOVES)):
    pick = None
    for at in ats:
      if at in moves: continue
      c, base = model.cols[at], old[at]
      for v in c.cands:
        if v == base: continue
        z = abs(v - base) / c.sd
        if z > MAX_Z: continue
        work[at] = v
        yv = _pred(model, work)
        gain = (yv - y) * goal
        if gain <= 0: continue
        hit = yv * goal >= need
        score = (1, -z) if hit else (0, gain / (z + 0.05))
        if pick is None or score > pick[0]:
          pick = (score, at, v, yv)
      work[at] = base
    if pick is None: break
    _, at, v, y = pick
    work[at] = moves[at] = v
    if y * goal >= need: break
  if not moves: return {}
  if y * goal < need:                   # no grade: keep the best lift
    need = y * goal - 1e-9
  _prune(model, work, old, moves, need)
  _shrink(model, work, old, moves, need)
  if (_pred(model, work) - y0) * goal < MIN_LIFT: return {}
  return {model.names[at]: round(float(v), 6)
          for at, v in moves.items() if v != old[at]}


#-- the same answer, out loud ------------------------------
def advice(train: ROWS, row: ROW, only: Any = None) -> str:
  "The change to make, the way you would say it in the cellar."
  model = _cached(train)
  if not model.ok: return "Too few scored batches to advise on."
  out = fix(train, row, only)
  work = _pad(model, row)
  y0 = _pred(model, work)
  if not out:
    return (f"This batch should score about {say(y0,1)} and nothing "
            f"small will shift it: the readings we may touch do not "
            f"move the score.")
  bits = []
  for name, v in out.items():
    at = model.names.index(name)
    was = work[at]
    bits.append(f"{step7._pretty(name)} "
                f"{'up' if v > was else 'down'} from "
                f"{say(was,3)} to {say(v,3)}")
    work[at] = v
  s = bits[0] if len(bits) == 1 else (
      ", ".join(bits[:-1]) + " and " + bits[-1])
  return (f"Take {s}: that should lift this batch from about "
          f"{say(y0,1)} to about {say(_pred(model, work),1)}.")


#-- demo ---------------------------------------------------
def _answers(train: ROWS, model: Any, poor: ROWS, only: Any) -> list:
  "Ask for one fix per poor batch, and keep what we were told."
  out = []
  for row in poor:
    got = fix(train, row, only)
    work = _pad(model, row)
    y0 = _pred(model, work)
    cost = 0.0
    for name, v in got.items():
      at = model.names.index(name)
      cost += abs(v - work[at]) / model.cols[at].sd
      work[at] = v
    out.append(o(row=row, got=got, y0=y0, y1=_pred(model, work),
                 fixed=work, cost=cost))
  return out


def _marks(train: ROWS, model: Any, got: list, at: int,
           pool: ROWS, tag: str) -> None:
  "Mark the advice: did it lift us, and do real batches agree?"
  n = len(got)
  live = [g for g in got if g.got]
  print(f"\n## {tag}")
  print(f"  advice offered     : {len(live)} of {n} batches")
  if not live: return
  grade = sum(_round(g.y1) > _round(g.y0) for g in live)
  print(f"  readings changed   : "
        f"{say(sum(len(g.got) for g in live)/len(live),2)} on average")
  print(f"  size of the change : "
        f"{say(sum(g.cost for g in live)/len(live),2)} sds in total")
  print(f"  predicted lift     : "
        f"{say(sum(g.y1-g.y0 for g in live)/len(live),2)} points")
  print(f"  rounds up a grade  : {say(100*grade/len(live))}%")

  was = [step3.guess(train, g.row) for g in live]
  now = [step3.guess(train, g.fixed) for g in live]
  print(f"  step3 (alcohol in) : {say(sum(was)/len(was),2)} -> "
        f"{say(sum(now)/len(now),2)}")

  def near(r: ROW) -> float:
    ds = sorted((ezr.xdist(model.tbl, r, p), p[at]) for p in pool)
    k = min(NEAR, len(ds))
    return sum(y for _d, y in ds[:k]) / k

  a = sum(near(g.row) for g in live) / len(live)
  b = sum(near(g.fixed) for g in live) / len(live)
  print(f"  {NEAR} real lookalikes : panel gave them "
        f"{say(a,2)} -> {say(b,2)}")


def _report(rows: ROWS, most: int = 50) -> None:
  "Half the season to learn from, half held back to advise on."
  names, data = _split(rows)
  at = _target(names)
  shuffled = random.sample(data, len(data))
  n = len(shuffled) // 2
  train = [names] + shuffled[:n]
  test = [r for r in shuffled[n:] if _known(r, at)]
  model = _cached(train)
  if not model.ok or not test: return print("\n# not enough batches")
  poor = [r for r in test
          if not step7._good(r[at], model.goal)][:most]
  if not poor: return print("\n# no poor batches to advise on")

  print(f"\n# {names[at]}: {len(model.rows)} scored train batches, "
        f"{len(poor)} poor ones to advise on")
  print(f"  readings we may turn : "
        f"{', '.join(model.names[a] for a in sorted(model.cols))}")
  print(f"  goals left untouched : "
        f"{', '.join(str(s) for s in names if str(s)[-1] in '+-!')}")

  pool = random.sample(model.rows, min(NEAR_POOL, len(model.rows)))
  t0 = time.time()
  free = _answers(train, model, poor, None)
  t1 = time.time()
  held = _answers(train, model, poor, ONLY)
  t2 = time.time()
  _marks(train, model, free, at, pool, "anything in the lab sheet")
  _marks(train, model, held, at, pool,
         f"only {', '.join(ONLY)}")
  print(f"\n  ({len(poor)} free fixes: {say(t1-t0)}s; "
        f"{len(poor)} restricted: {say(t2-t1)}s)")

  print("\n## two of them, out loud")
  for g in free[:2]:
    print(f"\n  (the panel gave this batch {say(g.row[at],1)})")
    for line in [advice(train, g.row),
                 advice(train, g.row, ONLY)]:
      while len(line) > 68:
        k = line.rfind(" ", 0, 68)
        print("    " + line[:k]); line = line[k+1:]
      print("    " + line)
    print("    fix: " + "; ".join(f"{k} -> {say(v,3)}"
                                  for k, v in g.got.items()))


def main(args: list[str]) -> None:
  "Read a CSV (default: ezr's -File) and answer both requests."
  rows = list(ezr.csv(args[0] if args else the.File))
  random.seed(the.Seed)
  _report(rows)


if __name__ == "__main__":
  import sys
  main(sys.argv[1:])
