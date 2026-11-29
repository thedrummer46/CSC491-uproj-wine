#!/usr/bin/env python3 -B
"""
step7.py: the winemaker asks for the reason, in words.

  verdict(train, row)  -> 'good' or 'poor': 'good' when the batch's
                          predicted Quality+ reaches GOOD (6)
  why(train, row)      -> [(column, op, number), ...]: conditions that
                          all hold for ROW, and that pick out past
                          batches which mostly share ROW's verdict
  explain(train, row)  -> one or two plain sentences: the verdict, the
                          reason, and how many past batches back it up

Shapes are step1's: `train` is [header, *numeric_rows] and `row` is one
numeric row.  A trailing "+" in the header is a goal to maximize, "-"
one to minimize, everything else a lab reading.  ROW's own goal cells
are never read by `verdict`, so a brand new, unjudged batch can still
be flagged -- and still explained.

How this works, and why:

* The number comes from step3.  step3.guess is a bag of regression
  trees on the panel's score (step2._table hands it a Tbl whose only
  goal is Quality+, so the trees test lab readings and never the score
  itself).  We do not re-invent it: `verdict` is one call to
  step3.guess and one comparison against GOOD.  (step2.guess is not
  used: step2._model miscalls its own _score with four arguments, so
  it raises on any train set big enough to grow a tree.  step3 notes
  this and refits locally; we lean on step3.)

* A reason has to be *checkable*, not just plausible.  So `why` returns
  nothing but threshold tests on single readings, and every one of them
  is verified to hold for ROW before it is returned.  The cellar staff
  can read a condition off the lab sheet; a buyer can too.

* Where do the candidate conditions come from?  Two places, both of
  them already in the library.  First, one deliberately shallow ezr
  `tree` is grown over the whole train set, ROW is walked down it with
  `leaf`'s own rule, and the tests along that path are collected: those
  are the questions the data itself says matter, in the order it asks
  them.  Repeats on one column are merged to the tightest bound, so
  "Alcohol <= 11.3 and Alcohol <= 10.4" is reported once.  Second, for
  each reading we precompute its single most telling split (ezr
  `candidates` supplies the thresholds), which recovers a reading that
  a correlated rival beat to the cut -- the same worry step6 fixes with
  its stumps.

* Then a short greedy pass keeps only the conditions that *earn* their
  place: it adds whichever one most raises the share of matching train
  batches that agree with ROW's verdict, stopping at PURE (70%) or
  MAX_WHY (3) conditions, and never letting the matching set fall below
  MIN_N (8) batches -- a reason supported by two bottles is not a
  reason.  Purity is measured against the panel's *actual* scores, not
  our own guesses, which is what makes the sentence defensible.

* `explain` is then bookkeeping: the verdict, the conditions in
  English, and the count and purity of the past batches that match.

Cost: one fit per train set, cached on the identity of `train` (as in
step2, step3 and step6), so 320 verdicts and 320 whys pay for it once.
The fit is one shallow tree, one stump pass, and step6's importances.
Every condition's matching set is computed once and memoized as a set
of row indices, so each `why` is a handful of C-speed set
intersections.  One split, start to finish, is a few seconds -- well
inside the 90s budget.
"""
# pylint: disable=invalid-name,protected-access

from typing import Any
import random
import re
import time

import ezr
from ezr import o, say, the, tree
import step1
import step2
import step3
import step6

type ATOM = ezr.ATOM
type ROW = ezr.ROW
type ROWS = ezr.ROWS

_split = step1._split          # header off the top
_known = step2._known          # is this cell a real number?
_target = step2._target        # which column does the panel fill in?
_opts = step2._opts            # poke ezr's options, then put them back
_round = step3._round          # round half up, like a tasting sheet

#-- knobs --------------------------------------------------
GOOD = 6.0              # the line between a sound wine and a poor one
PURE = 0.70             # a reason stops once it is this clean
MIN_N = 8               # ...and never rests on fewer past batches
MAX_WHY = 3             # at most this many conditions: staff must read it
LEAF_FRAC = 32          # the reason tree's leaves hold len(rows)//this

OPS = {"<": lambda a, b: a < b, "<=": lambda a, b: a <= b,
       ">": lambda a, b: a > b, ">=": lambda a, b: a >= b}

WORDS = {"<": "below", "<=": "at or below",
         ">": "above", ">=": "at or above"}

PRETTY = {"fixedacidity": "fixed acidity",
          "volatileacidity": "volatile acidity",
          "citricacid": "citric acid",
          "residualsugar": "residual sugar",
          "cl": "chlorides", "freeso2": "free SO2",
          "totalso2": "total SO2", "totals02": "total SO2",
          "density": "density", "ph": "pH",
          "sulphates": "sulphates", "alcohol": "alcohol",
          "quality": "quality"}


#-- small helpers ------------------------------------------
def _good(y: float, goal: int = 1) -> bool:
  "Does this score reach the line?  Minimized goals go the other way."
  return y >= GOOD if goal > 0 else y <= GOOD


def _holds(row: ROW, cond: tuple) -> bool:
  "Is this condition true of ROW?  An unknown cell is never true."
  at, op, v = cond
  return _known(row, at) and OPS[op](row[at], v)


def _pretty(name: str) -> str:
  "A column name the cellar staff would say out loud."
  s = str(name)
  while s and s[-1] in "+-!X": s = s[:-1]
  key = s.replace(" ", "").replace("_", "").lower()
  if key in PRETTY: return PRETTY[key]
  s = re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s)
  return s[:1].lower() + s[1:] if s else str(name)


#-- the model ----------------------------------------------
def _mask(model: Any, cond: tuple) -> set:
  "The train batches that meet COND.  Computed once, then remembered."
  hit = model.cache.get(cond)
  if hit is None:
    at, op, v = cond
    test = OPS[op]
    hit = {i for i, r in enumerate(model.rows)
           if _known(r, at) and test(r[at], v)}
    model.cache[cond] = hit
  return hit


def _purity(model: Any, idx: set, want: str) -> float:
  "Share of these train batches whose own score agrees with WANT."
  if not idx: return 0.0
  g = len(idx & model.goodset)
  return (g if want == "good" else len(idx) - g) / len(idx)


def _stumps(model: Any) -> list:
  """Each reading's most telling single split, kept for later.

  Per column we keep the one condition that best picks out good
  batches and the one that best picks out poor ones.  ezr.candidates
  supplies the thresholds (by rank, so they sit where the data is).
  """
  out, seen = [], set()
  for col in model.tbl.x:
    if type(col) is ezr.Sym: continue          # thresholds only
    best: dict[str, tuple] = {}
    for v, _go in ezr.candidates(col, model.rows):
      for op in ("<=", ">"):
        cond = (col.at, op, v)
        idx = _mask(model, cond)
        if len(idx) < MIN_N or len(idx) == len(model.all): continue
        for want in ("good", "poor"):
          score = (_purity(model, idx, want), len(idx))
          if want not in best or score > best[want][0]:
            best[want] = (score, cond)
    for _want, (_score, cond) in best.items():
      if cond not in seen:
        seen.add(cond)
        out.append(cond)
  return out


def _fit(train: ROWS) -> Any:
  "One pass over the season: the tree, the stumps, the importances."
  names, _ = _split(train)
  names = [str(s) for s in names]
  tbl, at, rows, mu = step2._table(train)
  tag = names[at] if names and at < len(names) else "+"
  model = o(ok=False, names=names, at=at, mu=mu,
            goal=-1 if tag[-1:] == "-" else 1,
            tbl=tbl, node=None, rows=rows, goodset=set(), all=set(),
            cache={}, stumps=[], share={}, base=0.0)
  if tbl is None or len(rows) < 2: return model
  model.goodset = {i for i, r in enumerate(rows)
                   if _good(r[at], model.goal)}
  model.all = set(range(len(rows)))
  model.base = len(model.goodset) / len(rows)
  with _opts(Leaf=max(the.Leaf, len(rows) // LEAF_FRAC)):
    model.node = tree(tbl, tbl.rows)           # one shallow witness
  model.stumps = _stumps(model)
  model.share = step6._cached(train).share or {}
  model.ok = True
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


#-- request 1: good or poor? -------------------------------
def verdict(train: ROWS, row: ROW) -> str:
  """'good' when the predicted panel score reaches GOOD (6), else 'poor'.

  The prediction is step3's bag of regression trees, so ROW's own goal
  cells are never read.
  """
  model = _cached(train)
  return "good" if _good(step3.guess(train, row), model.goal) else "poor"


#-- request 2: the reason, as conditions -------------------
def _path(model: Any, row: ROW) -> list:
  """The tree's own questions about ROW, as conditions that hold.

  Walks ROW down the reason tree exactly as ezr.leaf would, keeping
  the test at every fork.  Repeats on one column collapse to the
  tightest bound; a fork on a cell we cannot read is dropped.
  """
  tight: dict[tuple, Any] = {}
  order: list[tuple] = []
  node = model.node
  while node is not None and node.kids:
    at, v, yes = node.at, node.v, node.go(row)
    node = node.kids[0 if yes else 1]
    col = model.tbl.cols.get(at)
    if col is None or type(col) is ezr.Sym: continue
    if not _known(row, at): continue
    key = (at, "<=" if yes else ">")
    if key not in tight:
      tight[key], _ = v, order.append(key)
    else:
      tight[key] = (min(tight[key], v) if key[1] == "<="
                    else max(tight[key], v))
  return [(at, op, tight[(at, op)]) for at, op in order]


def _candidates(model: Any, row: ROW) -> list:
  "Everything we could say about ROW: the tree's path, then the stumps."
  out, seen = [], set()
  for cond in _path(model, row) + model.stumps:
    if cond in seen or not _holds(row, cond): continue
    seen.add(cond)
    out.append(cond)
  return out


def _select(model: Any, row: ROW, want: str) -> tuple[list, set, float]:
  """Greedily keep the conditions that earn their place.

  Each round takes the condition that most raises the share of
  matching train batches agreeing with WANT, keeping the match above
  MIN_N batches.  Stops at PURE, at MAX_WHY conditions, or when no
  condition adds anything.
  """
  cands = _candidates(model, row)
  idx, chosen = model.all, []
  pure = _purity(model, idx, want)
  while cands and len(chosen) < MAX_WHY and pure < PURE:
    best = None
    for cond in cands:
      kid = idx & _mask(model, cond)
      if len(kid) < MIN_N: continue
      score = (round(_purity(model, kid, want), 3),
               round(model.share.get(cond[0], 0.0), 4), len(kid))
      if best is None or score > best[0]: best = (score, cond, kid)
    if best is None: break
    if chosen and best[0][0] <= pure + 0.01: break   # nothing gained
    pure, cond, idx = best[0][0], best[1], best[2]
    chosen.append(cond)
    cands = [c for c in cands if c[0] != cond[0] or c != cond]
    cands = [c for c in cands if c != cond]
  return chosen, idx, pure


def _reason(train: ROWS, row: ROW) -> Any:
  "The verdict, its conditions, and the past batches behind them."
  model = _cached(train)
  y = step3.guess(train, row)
  want = "good" if _good(y, model.goal) else "poor"
  if not model.ok:
    return o(want=want, y=y, conds=[], n=0, pure=0.0, model=model)
  conds, idx, pure = _select(model, row, want)
  return o(want=want, y=y, conds=conds, n=len(idx), pure=pure,
           model=model)


def why(train: ROWS, row: ROW) -> list[tuple[str, str, float]]:
  """Why this batch got its verdict: conditions on the lab readings.

  Each triple is (column name, one of '<' '<=' '>' '>=', number).
  Every condition is true of ROW, and the train batches that meet all
  of them mostly share ROW's verdict.  The columns are named exactly
  as the header names them, so the caller can match them back.
  """
  out = _reason(train, row)
  names = out.model.names
  return [(names[at] if at < len(names) else str(at), op, v)
          for at, op, v in out.conds if _holds(row, (at, op, v))]


#-- request 3: the reason, in words ------------------------
def _phrase(names: list[str], conds: list) -> str:
  "The conditions, read out loud."
  bits = [f"{_pretty(names[at] if at < len(names) else at)} "
          f"{WORDS[op]} {say(v, 3)}" for at, op, v in conds]
  if len(bits) == 1: return bits[0]
  return ", ".join(bits[:-1]) + " and " + bits[-1]


def explain(train: ROWS, row: ROW) -> str:
  """The verdict and its reason, in one or two plain sentences.

  Poor batches get the "what put it there" version for the cellar
  staff; good ones get the "here is what I can defend" version for a
  buyer.  Both quote the past batches that back the call up.
  """
  out = _reason(train, row)
  model = out.model
  line = say(GOOD, 1)
  score = say(out.y, 1)
  if not out.conds:
    side = ("under" if out.want == "poor" else "at or above")
    return (f"{'Poor' if out.want == 'poor' else 'Premium'}: this batch "
            f"should score about {score}, {side} our {line}-point line, "
            f"but no single reading stands out -- it is the overall "
            f"balance of the chemistry, not one fault.")
  reason = _phrase(model.names, out.conds)
  pct = round(100 * out.pure)
  if out.want == "poor":
    return (f"Poor: this batch should score about {score}, under our "
            f"{line}-point line. What puts it there is {reason}. Of the "
            f"{out.n} batches we have had scored that looked like that, "
            f"{pct}% came back poor as well.")
  return (f"Premium: this batch should score about {score}, at or above "
          f"our {line}-point line, and we can point to {reason}. "
          f"{out.n} of our scored batches matched that description and "
          f"{pct}% of them were rated {line} or better.")


#-- demo ---------------------------------------------------
def _check(model: Any, row: ROW, conds: list, want: str) -> tuple:
  "Do the conditions hold for ROW, and how clean is the match?"
  held = all(_holds(row, c) for c in conds)
  idx = model.all
  for c in conds: idx = idx & _mask(model, c)
  return held, _purity(model, idx, want), len(idx)


def _report(rows: ROWS) -> None:
  "Half the season to learn from, half held back to test the story."
  names, data = _split(rows)
  at = _target(names)
  shuffled = random.sample(data, len(data))
  n = len(shuffled) // 2
  train = [names] + shuffled[:n]
  test = [r for r in shuffled[n:] if _known(r, at)]
  if not test: return print("\n# not enough batches")

  t0 = time.time()
  model = _cached(train)
  goal = model.goal
  hits = held = mostly = 0
  pures, sizes, lens = [], [], []
  calls = []
  for row in test:
    v = verdict(train, row)
    truth = "good" if _good(row[at], goal) else "poor"
    hits += v == truth
    conds = [(model.names.index(nm) if nm in model.names else 0, op, val)
             for nm, op, val in why(train, row)]
    lens.append(len(conds))
    ok, pure, size = _check(model, row, conds, v)
    held += ok
    mostly += pure > 0.5
    pures.append(pure)
    sizes.append(size)
    calls.append((v, truth, row))
  t1 = time.time()

  print(f"\n# {names[at]}: {len(model.rows)} scored train batches, "
        f"{len(test)} never seen")
  print(f"  the line: {say(GOOD,1)} or better is 'good'   "
        f"(train batches that clear it: {say(100*model.base)}%)")
  print("\n## verdict, on the unseen batches")
  print(f"  agrees with the panel : {say(100*hits/len(test))}%")
  print("\n## why, on the unseen batches")
  print(f"  conditions per batch  : {say(sum(lens)/len(lens),2)}")
  print(f"  all of them hold      : {say(100*held/len(test))}%")
  print(f"  matching train batches: {say(sum(sizes)/len(sizes),1)}")
  print(f"  of those, agreeing    : {say(100*sum(pures)/len(pures))}%")
  print(f"  'mostly' (over half)  : {say(100*mostly/len(test))}%")
  print(f"\n  ({2*len(test)} verdict+why calls: {say(t1-t0)}s)")

  print("\n## explain, out loud")
  shown = {"poor": 0, "good": 0}
  for v, truth, row in calls:
    if shown[v] >= 2: continue
    shown[v] += 1
    print(f"\n  (panel said {say(row[at],1)}, we said {v})")
    for line in [explain(train, row)]:
      while len(line) > 68:
        k = line.rfind(" ", 0, 68)
        print("    " + line[:k]); line = line[k+1:]
      print("    " + line)
    print("    why: " + "; ".join(
        f"{nm} {op} {say(val,3)}" for nm, op, val in why(train, row)))


def main(args: list[str]) -> None:
  "Read a CSV (default: ezr's -File) and answer both requests."
  rows = list(ezr.csv(args[0] if args else the.File))
  random.seed(the.Seed)
  _report(rows)


if __name__ == "__main__":
  import sys
  main(sys.argv[1:])
