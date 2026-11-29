#!/usr/bin/env python3 -B
"""
step2.py: two more answers for the winemaker, built on ezr.py.

  "Before the panel sits, estimate what score this new batch
   will get from its lab sheet alone."
      -> guess(train, row)  -> predicted Quality+

  "Group our batches into a few kinds, and tell me what score
   to expect from each kind."
      -> kinds(train)       -> [(group_rows, expected), ...]

Both take ROWS as a list of lists: row[0] is the header of
strings, the rest are numbers.  The header names the roles, so
ezr reads them for us.

Two decisions shape this file.

1. ONE GOAL, NOT ALL OF THEM.  step1 asked "which batches are
   exceptional?", which is a question about every goal at once,
   so it used ydist over all of them.  Here the winemaker asks
   for one number: the panel's score, Quality+.  So we rebuild
   the table with Quality+ as the only goal and demote the other
   goal columns (here Alcohol-) back to plain lab readings --
   alcohol IS on the lab sheet, so it is fair game as a
   predictor.  With one maximized goal, ezr's ydist becomes a
   monotone restatement of quality, so ezr's `tree`, which
   splits to make ydist tight on both sides, is now splitting to
   make QUALITY tight on both sides.  That is exactly a
   regression tree, and we get it for free.

   No leakage: a tree only ever tests x columns, and quality is
   a y column, so `guess` never reads row's own score even
   though test rows arrive carrying it.

2. SAME MODEL, TWO RESOLUTIONS.  A leaf of such a tree is a
   group of batches that the lab sheet says belong together,
   plus the score they earned -- which is precisely a "kind" of
   batch.  So one idea answers both questions; the only
   difference is how fine we cut.  `guess` wants accuracy, so it
   cuts to ezr's default small leaves and averages a bag of
   trees over resampled rows (one tree is a sharp but twitchy
   witness; several disagree in different directions, and the
   disagreements cancel).  `kinds` wants a story a human can
   hold, so it grows ONE tree with the leaf size raised to
   n/KINDS: a handful of big groups, each readable with ezr.show.

   The expected score of a kind is the mean score of the batches
   in it -- the same quantity the trees in `guess` report, so
   the two answers tell one consistent story.

Cost.  `guess` is called once per test batch with the same train
rows, so the bag is built on the first call and cached by train
identity; later calls are just TREES walks down a short tree.
Building is the only real work: at 160 train rows, 11 readings
and 8 cuts per reading, one tree is ~10^5 cheap updates, so the
bag plus the kinds tree is a second or two -- far inside 90s.
"""
# pylint: disable=bad-indentation,invalid-name
# pylint: disable=multiple-statements,too-few-public-methods

import random
import sys

import ezr
from ezr import Tbl, adds, leaf, leafs, say, tree

#-- knobs --------------------------------------------------
TREES = 8    # trees bagged inside `guess`; 1 = one plain tree
KINDS = 8    # most groups `kinds` will hand back


#-- which column are we predicting? ------------------------
def _target(names: list[str]) -> int:
  "Quality+ if we have it; else the last goal in the header."
  if "Quality+" in names: return names.index("Quality+")
  goals = [at for at, s in enumerate(names) if s[-1] in "+-!"]
  if not goals:
    raise ValueError("step2: header has no goal to predict")
  return goals[-1]


def _names(names: list[str], at: int) -> list[str]:
  "Target keeps its sign; other goals become lab readings."
  return [s if i == at else (s[:-1] if s[-1] in "+-!" else s)
          for i, s in enumerate(names)]


#-- the model ----------------------------------------------
class Model:
  "Trees over the lab readings, predicting one goal column."

  def __init__(self, train: list[list]) -> None:
    names   = train[0]
    self.at = _target(names)
    # rows with no score teach us nothing about scores
    self.tbl = Tbl([_names(names, self.at)] +
                   [r for r in train[1:] if r[self.at] != "?"])
    rows     = self.tbl.rows
    self.mu  = adds(r[self.at] for r in rows).mu if rows else 0
    self.node = None            # last kinds tree, for ezr.show
    self.trees = []
    if len(rows) >= 2 * ezr.the.Leaf:
      rnd = random.Random(ezr.the.Seed)   # repeatable bagging
      for i in range(max(1, TREES)):
        # first tree sees all rows; the rest see resamples
        sub = rows if i == 0 else [rnd.choice(rows) for _ in rows]
        self.trees += [self._tree(sub)]

  def _tree(self, rows: list[list], leaf_size: int = 0):
    "One tree, each leaf tagged with the mean score inside it."
    old = ezr.the.Leaf                   # poke `the`, put it back
    try:
      ezr.the.Leaf = leaf_size or old
      node = tree(self.tbl, rows)
    finally:
      ezr.the.Leaf = old
    for z in leafs(node):
      z.y = adds(r[self.at] for r in z.rows).mu
    return node

  def guess(self, row: list) -> float:
    "Average, over the bag, of the leaf this row falls into."
    if not self.trees: return float(self.mu)   # too few rows
    return sum(leaf(t, row).y for t in self.trees) / len(self.trees)

  def kinds(self, n: int = KINDS) -> list:
    "Leaves of one coarse tree: big groups, best score first."
    rows = self.tbl.rows
    if not rows: return []
    size = max(ezr.the.Leaf, len(rows) // max(1, n))
    self.node = self._tree(rows, size)
    out = [(z.rows, float(z.y)) for z in leafs(self.node)]
    return sorted(out, key=lambda kv: -kv[1])


#-- build once, reuse for every test batch -----------------
_last = ezr.o(key=None, model=None)


def _model(train: list[list]) -> Model:
  "Cache on TRAIN's identity: 320 guesses, one model."
  key = (id(train), len(train), id(train[0]))
  if _last.key != key:
    _last.key, _last.model = key, Model(train)
  return _last.model


#-- the two answers ----------------------------------------
def guess(train: list[list], row: list) -> float:
  """Predicted Quality+ for ROW, learned from TRAIN only.

  Reads just ROW's lab readings; any score ROW happens to be
  carrying is ignored."""
  if not train or len(train) < 2: return 0.0
  return _model(train).guess(row)


def kinds(train: list[list]) -> list:
  """TRAIN's batches as a few kinds: (group_rows, expected).

  Each group holds the caller's own row objects (not copies), so
  they can be matched back against the original data.  Expected
  is the mean Quality+ of that group.  Best kind first."""
  if not train or len(train) < 2: return []
  return _model(train).kinds()


#-- demo ---------------------------------------------------
def report(rows: list[list]) -> None:
  "Train on half, guess the other half, then show the kinds."
  names = rows[0]
  data  = random.sample(rows[1:], len(rows) - 1)
  n     = len(data) // 2
  train, test = [names] + data[:n], data[n:]
  at    = _target(names)

  print(f"\n# guessing {names[at]} "
        f"({len(train)-1} train, {len(test)} test)")
  err = adds(abs(guess(train, r) - r[at]) for r in test
             if r[at] != "?")
  mu  = adds(r[at] for r in train[1:] if r[at] != "?").mu
  dumb = adds(abs(mu - r[at]) for r in test if r[at] != "?")
  print(f"  mean error, trees        {say(err.mu,3)}")
  print(f"  mean error, always {say(mu,2):<6}  "
        f"{say(dumb.mu,3)}   (the straw man)")

  groups = kinds(train)
  print(f"\n# {len(groups)} kinds of batch")
  print(f"  {'n':>5} {'expected':>10}   typical readings")
  for group, want in groups:
    tbl = ezr.clone(_model(train).tbl, group)
    best = sorted(((ezr.div(c)/(1e-32+abs(ezr.mid(c))), c)
                   for c in tbl.x), key=lambda z: z[0])[:3]
    tell = ", ".join(f"{c.txt}={say(ezr.mid(c),2)}"
                     for _, c in best)
    print(f"  {len(group):>5} {say(want,2):>10}   {tell}")

  if _model(train).node:
    print("\n# how the kinds were cut (ydist: lower is better)")
    ezr.show(_model(train).tbl, _model(train).node)


def main(args: list[str]) -> None:
  "step2.py [csvfile]"
  file = args[0] if args else ezr.the.File
  random.seed(ezr.the.Seed)
  report(list(ezr.csv(file)))


if __name__ == "__main__":
  main(sys.argv[1:])
