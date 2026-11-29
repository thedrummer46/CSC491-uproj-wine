#!/usr/bin/env python3 -B
"""
step6.py: two more answers for the winemaker, built on ezr.py
and step2.py.

  "Which two or three readings matter most for whether a batch
   scores well?"
      -> blame(train, k=3)  -> K reading names, best first

  "Our low-scoring batches: which lab readings are dragging
   them down?"
      -> dragging(train)    -> [(reading, 'high'|'low'), ...]

Rows arrive as lists: train[0] is the header of strings, the
rest are numbers.  The header names the roles, so ezr reads
them for us.

Four decisions shape this file.

1. ONE GOAL, THE SAME ONE AS STEP2.  Both questions are about
   the panel's score, so we reuse step2's rule for finding that
   column (Quality+, else the last goal).  With one maximized
   goal, ezr's ydist is a monotone restatement of quality, so
   ezr's `tree` -- which splits to make ydist tight on both
   sides -- is splitting to make QUALITY tight on both sides.
   Nothing new has to be invented to measure what a reading is
   worth: the tree already pays for its splits in that currency.

2. ONLY READINGS GET NAMED, SO ONLY READINGS COMPETE.  step2
   demoted Alcohol- to a plain predictor, because alcohol is on
   the lab sheet and step2 was only asked for a number.  Here
   the answer is advice, and the ask is for lab readings -- a
   goal column must never come back.  A reading we are not
   allowed to name also must not be allowed to absorb the
   credit: left in the trees, alcohol would win most of the
   splits and silently demote the readings that carry the same
   signal.  So the other goals are dropped from the table
   outright (ezr skips any column whose name ends in X), and the
   ranking is over exactly the set of answers we are permitted
   to give.

3. WHAT "MATTERS MOST" MEANS (blame).  ezr.cut picks the split
   whose two sides have the tightest ys, and it scores that
   tightness as spread*n.  So the drop in spread*n across a
   split is what that split BOUGHT, in the library's own units.
   Credit each drop to the column that made it, sum over the
   whole tree, and divide by the total: each reading's share of
   the tightening.  That is multivariate -- a reading scores
   only for what it adds beyond the readings above it in the
   tree -- and it sees bends and interactions, which a
   correlation cannot.

   One tree is a sharp but twitchy witness, so (as in step2) we
   bag a few over resampled rows and sum the shares.  Leaves are
   held to n/LEAF_SHARE rows rather than ezr's default 4: splits
   that small are mostly noise, and they are also where most of
   the run time goes.

4. WHAT "DRAGGING THEM DOWN" MEANS (dragging).  This question is
   not about rank, it is about direction and about one reading
   at a time: the winemaker wants to hear "volatile acidity runs
   high in the bad ones".  So we cut the cellar at POOR, the
   same whole-point grain a panel scores on, and ask of each
   reading whether the poor batches really sit apart from the
   rest -- by ezr's two effect-size tests, cliff's delta (is one
   sample's rank advantage big?) and Cohen's d (is the mean gap
   big next to the scatter?).  Direction is the sign of cliff's
   delta: poor batches running above the good ones means 'high'.

   ezr.same would also chain `ks`, and we drop it here for the
   mirror of step3's reason.  step3's n was partly fake, from
   bagging; this n is real, and large -- 1,279 batches -- so ks
   will call almost any gap detectable.  "Detectable" is not
   what was asked.  A reading only gets named if its gap is BIG,
   because only a big gap is worth changing the wine over.

   blame and dragging can disagree, and that is information, not
   a bug: a reading can top blame while missing from dragging
   (it sorts the good batches from the great ones, not the poor
   ones from the rest), and vice versa (it moves with something
   else the trees preferred to split on).  Ties in blame are
   broken by the dragging evidence, so the two agree whenever
   the trees have no opinion.

Cost.  One table pass, then one ydist per row cached once, then
TREES trees over 1,279 rows with leaves of ~32: a few seconds in
total, and the demo prints the real figure.  dragging is two
sorts and two tests per reading -- milliseconds.  Both are
called once per split, and the model is cached on the identity
of the train rows, so blame and dragging together pay for one
set of trees.  Well inside 90s.
"""
# pylint: disable=bad-indentation,invalid-name
# pylint: disable=multiple-statements,protected-access
# pylint: disable=too-few-public-methods

import random
import sys
import time

import ezr
import step2
from ezr import Num, Tbl, adds, cliffs, cohen, div, say, tree
from ezr import ydist

#-- knobs --------------------------------------------------
K          = 3      # blame's default: "two or three readings"
POOR       = 6      # Quality+ under this is a poor batch
TREES      = 5      # trees bagged inside blame; 1 = one tree
LEAF_SHARE = 40     # leaves hold at least n/this rows
CLIFF      = 0.197  # rank gap this small = not worth naming
EFFECT     = 0.35   # mean gap this small = not worth naming


#-- plumbing -----------------------------------------------
def _names(names: list[str], at: int) -> list[str]:
  """Target keeps its sign; the other goals get an X, which
  tells ezr.Cols to drop them entirely -- they are goals, so
  they can never be part of the answer (decision 2)."""
  return [s if i == at else (s + "X" if s[-1] in "+-!" else s)
          for i, s in enumerate(names)]


def _scored(row: list, at: int) -> bool:
  "Does ROW carry a real panel score?"
  return (at < len(row) and isinstance(row[at], (int, float))
          and not isinstance(row[at], bool))


def _spread(rows: list[list], ys: dict) -> float:
  "Spread of these rows' ydist, times n: ezr.cut's own score."
  return div(adds(ys[id(r)] for r in rows)) * len(rows)


def _walk(node, ys: dict, out: dict) -> None:
  "Credit each split's tightening to the column that made it."
  if not node.kids: return
  a, b = node.kids
  drop = (_spread(node.rows, ys)
          - _spread(a.rows, ys) - _spread(b.rows, ys))
  if node.at in out: out[node.at] += max(0.0, drop)
  _walk(a, ys, out)
  _walk(b, ys, out)


def _delta(xs: list, ys: list) -> float:
  """Cliff's delta; both lists sorted in.  +1 means every X
  beats every Y, -1 the reverse.

  ezr.cliffs asks whether |delta| is small; here we need its
  size AND its sign, so we count pairs the same way it does and
  hand back the number itself."""
  gt = lt = j = k = 0
  for x in xs:
    while j < len(ys) and ys[j] <  x: j += 1; k = j
    while k < len(ys) and ys[k] <= x: k += 1
    gt += j; lt += len(ys) - k
  return (gt - lt) / (len(xs) * len(ys))


#-- the model ----------------------------------------------
class Model:
  "One table: the panel's score, over the lab readings only."

  def __init__(self, train: list[list]) -> None:
    self.names = list(train[0])
    self.at    = step2._target(self.names)
    # a batch with no score teaches nothing about scores
    self.tbl   = Tbl([_names(self.names, self.at)] +
                     [r for r in train[1:]
                      if _scored(r, self.at)])
    self._gains = None                 # filled in on demand
    self._seps  = None

  #-- what each reading is worth, in the trees' own currency
  def gains(self) -> dict:
    "at -> share of the total ydist tightening.  Cached."
    if self._gains is None:
      tbl  = self.tbl
      rows = tbl.rows
      out  = {c.at: 0.0 for c in tbl.x}
      if out and len(rows) >= 2 * max(1, ezr.the.Leaf):
        # one ydist per row, reused by every node of every tree
        ys  = {id(r): ydist(tbl, r) for r in rows}
        rnd = random.Random(ezr.the.Seed)   # repeatable bagging
        old = ezr.the.Leaf
        try:
          ezr.the.Leaf = max(old, len(rows) // LEAF_SHARE)
          for i in range(max(1, TREES)):
            # first tree sees all rows; the rest see resamples
            sub = rows if i == 0 else [rnd.choice(rows)
                                       for _ in rows]
            _walk(tree(tbl, sub), ys, out)
        finally:
          ezr.the.Leaf = old             # knob put back
      tot = sum(out.values()) or 1.0
      self._gains = {at: g / tot for at, g in out.items()}
    return self._gains

  #-- how far the poor batches sit from everyone else
  def seps(self) -> dict:
    """at -> o(d, big, poor, good).  d>0 means the reading runs
    HIGH in poor batches; big says the gap is worth naming.
    Cached."""
    if self._seps is None:
      self._seps = {}
      poor = [r for r in self.tbl.rows if r[self.at] <  POOR]
      good = [r for r in self.tbl.rows if r[self.at] >= POOR]
      for c in self.tbl.x:
        # "too high" needs an order, so symbols sit this out
        if type(c) is not Num: continue
        xs = sorted(r[c.at] for r in poor if r[c.at] != "?")
        gs = sorted(r[c.at] for r in good if r[c.at] != "?")
        if len(xs) < 2 or len(gs) < 2: continue
        self._seps[c.at] = ezr.o(
          d    = _delta(xs, gs),
          big  = (not cliffs(xs, gs, d=CLIFF)
                  and not cohen(xs, gs, d=EFFECT)),
          poor = adds(xs).mu, good = adds(gs).mu)
    return self._seps

  def order(self) -> list:
    """Readings, most important first: by share of the
    tightening, ties broken by the poor/good gap."""
    gains, seps = self.gains(), self.seps()
    def key(at: int) -> tuple:
      s = seps.get(at)
      return (-gains[at], -abs(s.d if s else 0),
              str(self.names[at]))
    return sorted(gains, key=key)


#-- build once, reuse for both answers ---------------------
_last = ezr.o(key=None, model=None)


def _model(train: list[list]) -> Model:
  "Cache on TRAIN's identity: blame + dragging, one set of trees."
  key = (id(train), len(train), id(train[0]))
  if _last.key != key:
    _last.key, _last.model = key, Model(train)
  return _last.model


#-- the two answers ----------------------------------------
def blame(train: list[list], k: int = K) -> list:
  """The K lab readings that matter most for Quality+, most
  important first.

  Importance is a reading's share of the tightening it buys
  inside a bag of regression trees, so it counts only what that
  reading adds beyond the readings already used above it.  Goal
  columns never appear: they are dropped before the trees are
  grown, so they cannot be named and cannot take the credit."""
  if not train or len(train) < 2 or k < 1: return []
  m = _model(train)
  return [m.names[at] for at in m.order()[:k]]


def dragging(train: list[list]) -> list:
  """The readings that are too high or too low in the poor
  batches (Quality+ below 6), worst first.

  Each pair is (reading name, 'high' or 'low'): 'high' means
  poor batches run above the rest on that reading.  Only gaps
  big enough to act on are listed -- by cliff's delta and
  Cohen's d -- so an empty list is an honest answer: nothing
  separates the poor batches by much."""
  if not train or len(train) < 2: return []
  m   = _model(train)
  out = [(m.names[at], "high" if s.d > 0 else "low", abs(s.d))
         for at, s in m.seps().items() if s.big and s.d]
  out.sort(key=lambda z: (-z[2], z[0]))
  return [(name, way) for name, way, _ in out]


#-- demo ---------------------------------------------------
def report(rows: list[list]) -> None:
  "Both answers for every batch on the books."
  train = rows
  t0    = time.perf_counter()
  m     = _model(train)
  score = m.names[m.at]
  n     = len(m.tbl.rows)
  gains = m.gains()
  seps  = m.seps()
  at_of = {m.names[c.at]: c.at for c in m.tbl.x}
  poor  = [r for r in m.tbl.rows if r[m.at] < POOR]

  print(f"\n# which readings matter most for {score} "
        f"({n} batches, {TREES} trees)")
  print(f"  {'reading':<18} {'share':>7}")
  top = blame(train, K)
  for name in top:
    print(f"  {name:<18} {100*gains[at_of[name]]:>6.1f}%"
          "   <- blame")
  for at in m.order()[K:]:
    print(f"  {m.names[at]:<18} {100*gains[at]:>6.1f}%")

  # the straw man: rank by the poor/good gap alone, one reading
  # at a time.  Where it agrees with the trees, the story is
  # simple; where it does not, something is riding along.
  flat = sorted(seps, key=lambda at: -abs(seps[at].d))[:K]
  print("  one reading at a time:      "
        + ", ".join(m.names[at] for at in flat)
        + "   (the straw man)")

  print(f"\n# what drags the {len(poor)} poor batches down "
        f"({score} < {POOR})")
  worst = dragging(train)
  if not worst:
    print("  nothing separates them by enough to act on")
  else:
    print(f"  {'reading':<18} {'runs':>5} {'poor':>9} "
          f"{'good':>9} {'delta':>7}")
    for name, way in worst:
      s = seps[at_of[name]]
      print(f"  {name:<18} {way:>5} {say(s.poor,3):>9} "
            f"{say(s.good,3):>9} {say(s.d,2):>7}")
    both = [name for name, _ in worst if name in top]
    print("\n  also top-" + f"{len(top)} for scoring well:      "
          + (", ".join(both) if both else "none"))

  print(f"\n  all of the above took "
        f"{time.perf_counter()-t0:.1f}s (budget: 90s)")


def main(args: list[str]) -> None:
  "step6.py [csvfile]"
  file = args[0] if args else ezr.the.File
  random.seed(ezr.the.Seed)
  report(list(ezr.csv(file)))


if __name__ == "__main__":
  main(sys.argv[1:])
