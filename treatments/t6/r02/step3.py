#!/usr/bin/env python3 -B
"""
step3.py: the winemaker's last two questions.

  certify(train, a, b) -> 'A', 'B' or 'same'
                          which batch the panel will score better,
                          or 'same' when the gap is tasting noise
  accuracy(train, test) -> share of unseen batches whose guessed
                          score rounds to the true Quality+

Shapes are step1's and step2's: `train` is [header, *numeric_rows],
`a`, `b` and the members of `test` are numeric rows (`test` may carry
a header row of its own; we drop it if it is there).

How this works, and why:

* The header work is already done.  step2._target finds the column the
  panel fills in ("Quality+"), step2._names demotes any other goal
  ("Alcohol-") to a lab reading, and step2._table hands back a Tbl
  with that one goal -- so ezr's `tree` is a regression tree on the
  panel's score and never tests the score itself.  No leakage: a
  brand new, unjudged batch walks the tree on lab readings alone.

* A guess is a bag of TREES such trees, grown on bootstrap samples,
  averaged.  That is step2's recipe.  We refit it here rather than
  call step2.guess because certify needs more than the average: it
  needs the *scores of the batches that landed in the same leaves*.
  (step2._model also miscalls its own _score with four arguments, so
  step2.guess raises TypeError on any train set big enough to grow a
  tree; fitting locally sidesteps that too.)

* certify pools those neighbour scores into two samples -- the panel
  scores of the batches that look like A, and those that look like B
  -- and asks ezr.same: cliff's delta, Kolmogorov-Smirnov, and a
  cohen effect size.  If those three cannot tell the samples apart,
  the winner is noise and we say 'same'.  We also refuse any call
  whose two point estimates sit within MIN_GAP of each other, since
  the panel writes down whole numbers and a quarter point cannot
  show up on the sheet.

Cost: one fit per train set (cached on the identity of `train`, as in
step2), so 500 certify calls and one accuracy call pay for it once --
a couple of seconds at 320x12.  Each certify is then two tree walks
per tree plus three rank tests over samples thinned to CAP values,
which keeps cliff's O(n*m) small.  Well inside the 90s budget.
"""
# pylint: disable=invalid-name,protected-access

import random
import time
from math import floor

import ezr
from ezr import leaf, leafs, o, same, say, the, tree
import step1
import step2

type ATOM = ezr.ATOM
type ROW = ezr.ROW
type ROWS = ezr.ROWS

_split = step1._split          # header off the top
_known = step2._known          # is this cell a real number?
_mean = step2._mean

#-- knobs --------------------------------------------------
TREES = 6               # bagged trees behind every guess
EPS = 0.35              # cohen: the smallest real effect
MIN_GAP = 0.25          # ...and never call a gap under a quarter point
CAP = 64                # thin each neighbour sample to this many


#-- the model ----------------------------------------------
def _fit(train: ROWS) -> Any:  # noqa: F821
  """Bag of regression trees on the panel's score.

  Every leaf keeps `ys` (the panel scores that landed there) and `q`
  (their mean).  `goal` is +1 when the target is maximized.
  """
  names, _ = _split(train)
  tbl, at, rows, mu = step2._table(train)
  wide = len(names)
  tag = str(names[at]) if names and at < len(names) else "+"
  goal = -1 if tag and tag[-1] == "-" else 1
  ys = [row[at] for row in rows if _known(row, at)]
  if tbl is None or len(rows) < 2 * the.Leaf:
    return o(at=at, mu=mu, goal=goal, wide=wide, trees=[], ys=ys)
  rnd = random.Random(the.Seed)      # our own stream: leave `random` be
  trees = []
  for _ in range(TREES):
    bag = [rnd.choice(tbl.rows) for _ in tbl.rows]
    node = tree(tbl, bag)
    for lf in leafs(node):
      lf.ys = [r[at] for r in lf.rows if _known(r, at)]
      lf.q = sum(lf.ys) / len(lf.ys) if lf.ys else mu
    trees.append(node)
  return o(at=at, mu=mu, goal=goal, wide=wide, trees=trees, ys=ys)


_CACHE: dict[int, tuple[ROWS, Any]] = {}  # noqa: F821


def _cached(train: ROWS) -> Any:  # noqa: F821
  "One fit per train set.  We hold TRAIN, so its id cannot be reused."
  hit = _CACHE.get(id(train))
  if hit and hit[0] is train: return hit[1]
  model = _fit(train)
  if len(_CACHE) > 4: _CACHE.clear()
  _CACHE[id(train)] = (train, model)
  return model


#-- asking the model ---------------------------------------
def _pad(model: Any, row: ROW) -> ROW:  # noqa: F821
  "Short rows get '?' cells, which the trees already know to handle."
  row = list(row)
  if len(row) < model.wide: row += ["?"] * (model.wide - len(row))
  return row


def _leaves(model: Any, row: ROW) -> list:  # noqa: F821
  "Where ROW lands, in each tree of the bag."
  row = _pad(model, row)
  return [leaf(t, row) for t in model.trees]


def _point(model: Any, row: ROW) -> float:  # noqa: F821
  "The score to expect: the leaves' means, averaged."
  lvs = _leaves(model, row)
  if not lvs: return float(model.mu)
  return sum(lf.q for lf in lvs) / len(lvs)


def _thin(vs: list[float]) -> list[float]:
  "At most CAP values, keeping the shape of the distribution."
  if len(vs) <= CAP: return vs
  vs = sorted(vs)
  k = len(vs) / CAP
  return [vs[min(len(vs) - 1, int(i * k))] for i in range(CAP)]


def _sample(model: Any, row: ROW) -> list[float]:  # noqa: F821
  "The panel scores of the batches that look like ROW."
  out: list[float] = []
  for lf in _leaves(model, row): out += lf.ys
  return _thin(out or list(model.ys))


def _same(xs: list[float], ys: list[float]) -> bool:
  "Can three tests tell these two samples apart?  Too small = noise."
  if len(xs) < 2 or len(ys) < 2: return True
  return same(xs, ys, eps=EPS)


def guess(train: ROWS, row: ROW) -> float:
  """Predicted panel score for ROW, learned from TRAIN only.

  Same recipe as step2.guess, refit here so `certify` can also see
  each leaf's rows.
  """
  return _point(_cached(train), row)


#-- question 5: is that a real difference? -----------------
def certify(train: ROWS, a: ROW, b: ROW) -> str:
  """'A', 'B', or 'same' -- and 'same' means "that is tasting noise".

  We compare the two batches' neighbourhoods, not just their two
  numbers: the panel scores of every training batch that landed in
  the same leaves.  A winner is only announced when the point
  estimates differ by at least MIN_GAP *and* cliff's delta, KS and
  cohen all agree the two samples are different.
  """
  model = _cached(train)
  xs, ys = _sample(model, a), _sample(model, b)
  if not xs or not ys: return "same"
  pa, pb = _point(model, a), _point(model, b)
  if abs(pa - pb) < MIN_GAP: return "same"   # below the panel's pen
  if _same(xs, ys): return "same"            # inside the noise
  return "A" if (pa - pb) * model.goal > 0 else "B"


#-- question 6: how often are the guesses right? -----------
def _data(rows: ROWS) -> ROWS:
  "Batches only.  Drops a header row if one is there."
  if not rows: return []
  if any(isinstance(v, str) for v in rows[0]): return list(rows[1:])
  return list(rows)


def _round(v: float) -> int:
  "Round half up, the way a tasting sheet would."
  return floor(v + 0.5)


def accuracy(train: ROWS, test: ROWS) -> float:
  """Share of TEST batches whose guess rounds to their true score.

  Batches with no panel score cannot be marked, so they sit out; an
  empty test set scores 0.0.
  """
  model = _cached(train)
  hits = n = 0
  for row in _data(test):
    if not _known(row, model.at): continue
    n += 1
    hits += _round(_point(model, row)) == _round(row[model.at])
  return hits / n if n else 0.0


#-- demo ---------------------------------------------------
def _report(rows: ROWS) -> None:
  "Half to train on, half never seen: mark the guesses and the calls."
  names, data = _split(rows)
  at = step2._target(names)
  shuffled = random.sample(data, len(data))
  n = len(shuffled) // 2
  train = [names] + shuffled[:n]
  test = [r for r in shuffled[n:] if _known(r, at)]
  if not test: return print("\n# nothing to test")

  t0 = time.time()
  acc = accuracy(train, test)
  errs = [abs(guess(train, r) - r[at]) for r in test]
  print(f"\n# {names[at]}: {len(test)} batches we have never seen")
  print(f"  rounds to truth : {say(100 * acc)}%")
  print(f"  mae             : {say(sum(errs)/len(errs), 3)}")
  print(f"  within 1 point  : {say(100*sum(e <= 1 for e in errs)/len(errs))}%")

  goal = _cached(train).goal
  judged = []
  for _ in range(500):
    a, b = random.choice(test), random.choice(test)
    judged.append((certify(train, a, b), (a[at] - b[at]) * goal))
  sure = [(v, t) for v, t in judged if v != "same"]
  print(f"\n# 500 head-to-head calls")
  print(f"  called a winner : {len(sure)}")
  print(f"  called it noise : {len(judged) - len(sure)}")
  real = [(v, t) for v, t in sure if t != 0]
  if real:
    hit = sum((t > 0) == (v == "A") for v, t in real)
    print(f"  right, when the panel did disagree : "
          f"{say(100 * hit / len(real))}% of {len(real)}")
  quiet = [abs(t) for v, t in judged if v == "same"]
  loud = [abs(t) for _, t in sure]
  if quiet: print(f"  mean true gap, 'same'   : {say(sum(quiet)/len(quiet), 2)}")
  if loud: print(f"  mean true gap, a winner : {say(sum(loud)/len(loud), 2)}")
  print(f"\n  (one split, start to finish: {say(time.time() - t0)}s)")


def main(args: list[str]) -> None:
  "Read a CSV (default: ezr's -File) and answer both questions."
  rows = list(ezr.csv(args[0] if args else the.File))
  random.seed(the.Seed)
  _report(rows)


if __name__ == "__main__":
  import sys
  main(sys.argv[1:])
