#!/usr/bin/env python3 -B
"""
step6.py: the winemaker asks what to fix.

  blame(train, k=3) -> the K lab readings that matter most for Quality+,
                       most important first
  dragging(train)   -> [(reading, 'high'|'low'), ...]: the readings that
                       sit wrong in the poor batches (Quality+ below 6),
                       worst first

Shapes are step1's: `train` is [header, *numeric_rows], a trailing "+" in
the header is a goal to maximize, "-" one to minimize, and everything else
is a lab reading.

How this works, and why:

* Neither answer may name a goal column.  That matters here more than in
  the earlier steps.  step2 and step3 *demoted* the second goal
  ("Alcohol-") to an input, because for predicting a score any number off
  the same lab sheet is fair game.  But alcohol is not a knob the
  winemaker can turn in the vineyard -- it is one of the two things being
  judged -- and in wine data it is the single strongest correlate of
  quality.  Left in the model it would soak up most of the importance and
  crowd out the readings that are actually actionable.  So here every goal
  column except the target is marked with a trailing "X", which is ezr's
  own "skip me entirely" flag (see `Cols`), and the model never sees it.

* With that header, ezr's `tree` is a regression tree on the panel's score
  that tests lab readings and nothing else.  Importance is then the
  classic one: how much squared deviation in Quality a split removes.
  ezr's `Num` already carries that number as `m2`, so for every split we
  can charge the column `m2(parent) - m2(left) - m2(right)` and sum it up.

* A single greedy tree is a poor witness: when two readings carry the same
  story, whichever gets cut first takes all the credit.  Two cheap fixes
  are applied.  TREES bootstrap trees are grown (bagging spreads the
  credit around), and each reading is also scored on its *own* best single
  split -- a stump, using ezr's `candidates` -- which recovers the
  marginal signal a correlated rival stole.  The two rankings are blended,
  STUMP of the weight on the stumps.

* `dragging` splits the scored batches at POOR (6) and asks, reading by
  reading, whether the poor batches really differ from the rest.  "Really"
  is ezr's `same`: cliff's delta, Kolmogorov-Smirnov and a cohen effect
  size must all agree the two samples are distinguishable, else the
  difference is cellar noise and the reading is not reported.  Survivors
  are ranked by effect size (a pooled-sd standardized gap, so chlorides
  and total SO2 are comparable), nudged up by the reading's importance --
  a reading that differs *and* that the trees use is the one to fix.
  'high' means the poor batches run high on that reading, 'low' low.

Cost: both answers come from one fit, cached on the identity of `train`
(as in step2 and step3), so the two calls pay for it once.  At 1279x12
that is TREES shallow trees (leaves hold at least len(rows)//LEAF_FRAC
rows, so depth stays near six) plus one stump pass: a few seconds.  The
three rank tests are all single passes over the two samples.  Well inside
the 90s budget.
"""
# pylint: disable=invalid-name,protected-access

from typing import Any
import random
import time
from math import sqrt

import ezr
from ezr import Tbl, adds, candidates, div, o, same, say, the, tree
import step1
import step2
import step3

type ATOM = ezr.ATOM
type ROW = ezr.ROW
type ROWS = ezr.ROWS

_split = step1._split          # header off the top
_known = step2._known          # is this cell a real number?
_target = step2._target        # which column does the panel fill in?
_opts = step2._opts            # poke ezr's options, then put them back

#-- knobs --------------------------------------------------
TREES = 5               # bagged trees behind the importances
LEAF_FRAC = 64          # leaves hold at least len(rows)//this
STUMP = 0.25            # this much of the blend comes from single splits
POOR = 6.0              # "a poor batch" is one scored below this
EPS = 0.35              # cohen: the smallest real effect


#-- reading the header -------------------------------------
def _names(names: list[str], at: int) -> list[str]:
  """AT is the only goal.  Any *other* goal is skipped entirely.

  ezr's `Cols` drops a column whose name ends in "X", so appending "X"
  to "Alcohol-" keeps a goal out of the model without touching the data.
  """
  out = []
  for i, s in enumerate(names):
    s = str(s)
    if not s:
      out.append("X")                      # nameless: nothing to say
    elif i == at:
      out.append(s if s[-1] in "+-" else s + "+")
    elif s[-1] in "+-!":
      out.append(s + "X")                  # a goal we must not blame
    elif s[-1] == "X":
      out.append(s)                        # already skipped upstream
    else:
      out.append(s if s[0].isupper() else s[0].upper() + s[1:])
  return out


def _readings(names: list[str], at: int) -> list[int]:
  "The columns we are allowed to talk about: lab readings only."
  return [i for i, s in enumerate(names)
          if i != at and s and str(s)[-1] not in "+-!X"]


#-- importance ---------------------------------------------
def _m2(rows: ROWS, at: int) -> float:
  "Total squared deviation of the panel's score over ROWS."
  return adds([r[at] for r in rows if _known(r, at)]).m2


def _walk(node: Any, at: int, gain: dict[int, float]) -> None:
  "Charge every split with the squared deviation it removes."
  if not node.kids: return
  drop = _m2(node.rows, at) - sum(_m2(k.rows, at) for k in node.kids)
  if node.at in gain: gain[node.at] += max(0.0, drop)
  for kid in node.kids: _walk(kid, at, gain)


def _stumps(tbl: Any, rows: ROWS, at: int,
            reads: list[int]) -> dict[int, float]:
  "Each reading on its own: the best single split it can manage."
  out = {i: 0.0 for i in reads}
  whole = _m2(rows, at)
  for col in tbl.x:
    if col.at not in out: continue
    best = 0.0
    for _v, go in candidates(col, rows):
      yes = [r for r in rows if go(r)]
      no = [r for r in rows if not go(r)]
      if len(yes) < the.Leaf or len(no) < the.Leaf: continue
      best = max(best, whole - _m2(yes, at) - _m2(no, at))
    out[col.at] = max(0.0, best)
  return out


def _shares(d: dict[int, float]) -> dict[int, float]:
  "Turn raw gains into fractions of the whole."
  total = sum(d.values())
  return {k: (v / total if total > 0 else 0.0) for k, v in d.items()}


def _blend(gain: dict[int, float], stump: dict[int, float],
           reads: list[int]) -> dict[int, float]:
  "Trees see interactions; stumps see what a rival column stole."
  a, b = _shares(gain), _shares(stump)
  out = {i: (1 - STUMP) * a.get(i, 0.0) + STUMP * b.get(i, 0.0)
         for i in reads}
  total = sum(out.values())
  if total <= 0:                        # nothing to learn: all level
    return {i: 1.0 / len(reads) for i in reads} if reads else {}
  return {i: v / total for i, v in out.items()}


#-- the model ----------------------------------------------
def _fit(train: ROWS) -> Any:
  "One pass over the season: the readings, and how much each matters."
  names, data = _split(train)
  blank = o(ok=False, names=[str(s) for s in names], at=0, goal=1,
            reads=[], rows=[], share={}, tbl=None)
  if not names: return blank
  at = _target(names)
  rows = [r for r in data if _known(r, at)]
  reads = _readings(names, at)
  blank.at, blank.goal = at, -1 if str(names[at])[-1:] == "-" else 1
  if not rows or not reads: return blank
  tbl = Tbl([_names(names, at)] + rows)
  gain = {i: 0.0 for i in reads}
  stump = _stumps(tbl, rows, at, reads)
  if len(rows) >= 2 * the.Leaf:
    rnd = random.Random(the.Seed)    # our own stream: leave `random` be
    with _opts(Leaf=max(the.Leaf, len(rows) // LEAF_FRAC)):
      for _ in range(TREES):
        bag = [rnd.choice(tbl.rows) for _ in tbl.rows]
        _walk(tree(tbl, bag), at, gain)
  return o(ok=True, names=[str(s) for s in names], at=at, tbl=tbl,
           goal=blank.goal, reads=reads, rows=rows,
           share=_blend(gain, stump, reads))


_CACHE: dict[int, tuple[ROWS, Any]] = {}


def _cached(train: ROWS) -> Any:
  "One fit per train set.  We hold TRAIN, so its id cannot be reused."
  hit = _CACHE.get(id(train))
  if hit and hit[0] is train: return hit[1]
  model = _fit(train)
  if len(_CACHE) > 4: _CACHE.clear()
  _CACHE[id(train)] = (train, model)
  return model


#-- request 1: which readings matter most? -----------------
def blame(train: ROWS, k: int = 3) -> list[str]:
  """The K lab readings that most decide whether a batch scores well.

  Most important first.  Goal columns are never returned: the answer is
  meant to name things the winemaker can change.
  """
  model = _cached(train)
  if not model.ok or k <= 0: return []
  order = sorted(model.reads, key=lambda i: (-model.share[i], i))
  return [model.names[i] for i in order[:min(k, len(order))]]


#-- request 2: what is dragging the poor batches down? -----
def dragging(train: ROWS) -> list[tuple[str, str]]:
  """Readings that sit wrong in the batches that scored below POOR.

  Each pair is (reading, 'high') when the poor batches run high on that
  reading, or (reading, 'low') when they run low.  Worst first.  A
  reading only appears if cliff's delta, KS and cohen all agree the poor
  batches really do differ there -- otherwise the gap is cellar noise.
  """
  model = _cached(train)
  if not model.ok: return []
  at, goal = model.at, model.goal
  poor, good = [], []
  for r in model.rows:
    bad = r[at] < POOR if goal > 0 else r[at] > POOR
    (poor if bad else good).append(r)
  if not poor or not good: return []
  out = []
  for i in model.reads:
    xs = [r[i] for r in poor if _known(r, i)]
    ys = [r[i] for r in good if _known(r, i)]
    if len(xs) < 2 or len(ys) < 2: continue
    if same(xs, ys, eps=EPS): continue        # inside the noise
    a, b = adds(xs), adds(ys)
    pool = sqrt(((a.n - 1) * div(a) ** 2 + (b.n - 1) * div(b) ** 2)
                / max(1, a.n + b.n - 2))
    if pool <= 0: continue                    # flat: nothing to fix
    d = (a.mu - b.mu) / pool
    out.append((model.names[i], "high" if d > 0 else "low",
                abs(d) * (1 + model.share[i])))
  out.sort(key=lambda z: -z[2])
  return [(name, way) for name, way, _ in out]


#-- demo ---------------------------------------------------
def _mask(names: list[str], at: int, keep: set[str]) -> list[str]:
  "Hide every column except the target and the KEEP readings."
  out = []
  for i, s in enumerate(names):
    s = str(s)
    if i == at or s in keep: out.append(s)
    else: out.append(s if s[-1:] == "X" else s + "X")
  return out


def _check(train: ROWS, test: ROWS, keep: list[str]) -> tuple[float, float]:
  "How well does step3 guess when only KEEP readings are left?"
  names, data = _split(train)
  at = _target(names)
  trimmed = [_mask(names, at, set(keep))] + data
  acc = step3.accuracy(trimmed, test)
  errs = [abs(step3.guess(trimmed, r) - r[at]) for r in test]
  return acc, sum(errs) / len(errs)


def _report(rows: ROWS) -> None:
  "Half the season to learn from, half held back to check the story."
  names, data = _split(rows)
  at = _target(names)
  shuffled = random.sample(data, len(data))
  n = len(shuffled) // 2
  train = [names] + shuffled[:n]
  test = [r for r in shuffled[n:] if _known(r, at)]
  if not test: return print("\n# not enough batches")

  t0 = time.time()
  top = blame(train, 3)
  drags = dragging(train)
  t1 = time.time()
  model = _cached(train)

  print(f"\n# {names[at]}: {len(model.rows)} scored batches, "
        f"{len(model.reads)} lab readings")
  print(f"  (goals left out of the model: "
        f"{', '.join(str(s) for s in names if str(s)[-1] in '+-!')})")

  print("\n## how much each reading matters")
  for i in sorted(model.reads, key=lambda j: -model.share[j]):
    bar = "#" * round(40 * model.share[i])
    print(f"  {model.names[i]:>18} {say(100*model.share[i]):>5}%  {bar}")
  print(f"\n  blame(train, 3) : {', '.join(top)}")

  poor = [r for r in model.rows if r[at] < POOR]
  print(f"\n## dragging the {len(poor)} batches under {say(POOR)}")
  if not drags: print("  nothing stands out above the noise")
  for name, way in drags:
    i = model.names.index(name)
    lo = adds([r[i] for r in poor if _known(r, i)])
    hi = adds([r[i] for r in model.rows
               if r[at] >= POOR and _known(r, i)])
    print(f"  {name:>18} too {way:<4}  poor {say(lo.mu,3):>8}"
          f"   rest {say(hi.mu,3):>8}")
  print(f"\n  (blame + dragging: {say(t1 - t0)}s)")

  allreads = [model.names[i] for i in model.reads]
  a1, m1 = _check(train, test, allreads)
  a2, m2 = _check(train, test, top)
  print(f"\n## does the short list carry the signal?")
  print(f"  all {len(allreads)} readings : mae {say(m1,3)}, "
        f"rounds to truth {say(100*a1)}%")
  print(f"  just the {len(top)}       : mae {say(m2,3)}, "
        f"rounds to truth {say(100*a2)}%")


def main(args: list[str]) -> None:
  "Read a CSV (default: ezr's -File) and answer both requests."
  rows = list(ezr.csv(args[0] if args else the.File))
  random.seed(the.Seed)
  _report(rows)


if __name__ == "__main__":
  import sys
  main(sys.argv[1:])
