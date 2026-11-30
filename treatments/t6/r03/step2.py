#!/usr/bin/env python3 -B
"""
step2.py: two more answers for the winemaker, built on ezr.py
and step1.py.

  "Before the panel sits, estimate what score this new batch
   will get from its lab sheet alone."
      -> guess(train, row)

  "Group our batches into a few kinds, and tell me what score
   to expect from each kind."
      -> kinds(train)

TRAIN is ROWS = [header, *data] (the header names the columns:
`+` maximize, `-` minimize, the rest are lab readings).  ROW is
one new batch's lab sheet.

How guess works.  ezr's `tree` recursively splits rows on the
lab readings (the x columns) so that each side is tight in goal
space.  Each leaf is therefore a pocket of chemically similar
batches, and the Quality+ seen in that pocket is our estimate.
One tree is twitchy, so we grow a small bag of them on bootstrap
resamples and average; each leaf's estimate is also pulled a
little toward the overall mean, so a four-row leaf cannot shout.
Walking ROW down a tree reads only x columns, so a batch with no
score yet (or a test row whose score we are pretending not to
know) is handled the same way: nothing in ROW's y cells is read.

How kinds works.  Same tree, grown once with a bigger `-Leaf` so
we get a handful of fat groups instead of dozens of thin ones.
Each group is reported with the mean Quality+ of its batches,
best group first.  The rows handed back are the very same list
objects that came in, so the winemaker can trace a group back to
its batches.

Both are read-only: no input row or list is modified.

Cost.  One model per TRAIN, cached (checked by identity, then by
a cheap fingerprint), so the 320 guesses of a test set pay for
the trees once: a few hundred milliseconds on 320 rows, with
each later guess a handful of comparisons per tree.  `kinds` is
one more tree.  Well inside the 90s budget.
"""
# pylint: disable=bad-indentation,invalid-name,multiple-statements

import sys, random
import ezr
from ezr import tree, leaf, leafs, csv, say
import step1
from step1 import _table, _tidy

TREES  = 8     # trees in the bag used by `guess`
SHRINK = 2.0   # pseudo-rows of the global mean, added to each leaf
GROUPS = 8     # `kinds` aims for at most this many groups
CACHE  = 4     # how many fitted models to remember

#-- which column are we predicting? ------------------------
def _goalAt(tbl: "ezr.TBL") -> int:
  "Where the score lives: Quality+ if named, else the last `+` goal."
  for c in tbl.y:
    if c.txt.lower().rstrip("+-!").startswith("quality"): return c.at
  ups = [c.at for c in tbl.y if c.goal == 1]
  if ups: return ups[-1]
  if tbl.y: return tbl.y[-1].at
  raise ValueError("step2: header names no goal to predict")

def _ys(rows: list[list], at: int) -> list:
  "The known scores in ROWS."
  return [r[at] for r in rows if r[at] != "?"]

#-- fitting ------------------------------------------------
def _fit(tbl: "ezr.TBL", rows: list[list], at: int,
         mu: float) -> "ezr.NODE":
  "One tree, with a shrunk score parked on every leaf."
  node = tree(tbl, rows)
  for lf in leafs(node):
    vs = _ys(lf.rows, at)
    lf.yhat = ((sum(vs) + SHRINK*mu) / (len(vs) + SHRINK)
               if vs else mu)
  return node

def _Model(train: list[list]) -> "ezr.o":
  "Summarize TRAIN, then bag TREES trees over its rows."
  tbl  = _table(train)
  at   = _goalAt(tbl)
  rows = tbl.rows
  vs   = _ys(rows, at)
  mu   = sum(vs)/len(vs) if vs else 0
  rng  = random.Random(ezr.the.Seed)        # our own stream
  trees = []
  if len(rows) >= 2 * ezr.the.Leaf:
    for i in range(TREES):
      bag = rows if i == 0 else [rng.choice(rows)
                                 for _ in range(len(rows))]
      trees += [_fit(tbl, bag, at, mu)]
  return ezr.o(tbl=tbl, at=at, mu=mu, trees=trees)

#-- one model per train set, kept across calls -------------
_CACHE: list = []            # [(train, fingerprint, model)], newest first

def _fingerprint(train: list[list]) -> tuple:
  "Cheap, O(1) stand-in for TRAIN's contents."
  return (len(train), len(train[0]), tuple(train[0]),
          tuple(train[1]), tuple(train[len(train)//2]),
          tuple(train[-1]))

def _model(train: list[list]) -> "ezr.o":
  "Fit TRAIN once; later calls with the same rows reuse that fit."
  if not train: raise ValueError("step2: no header row")
  for t, _, m in _CACHE:
    if t is train: return m
  fp = _fingerprint(train)
  for _, f, m in _CACHE:
    if f == fp: return m
  m = _Model(train)
  _CACHE.insert(0, (train, fp, m))
  del _CACHE[CACHE:]
  return m

#-- the two requests ---------------------------------------
def guess(train: list[list], row: list) -> float:
  """Predicted Quality+ for one batch, from its lab readings only.

  TRAIN is [header, *data]; ROW's own goal cells are never read
  (they may be missing, or deliberately hidden)."""
  m = _model(train)
  if not m.trees: return float(m.mu)
  return float(sum(leaf(t, row).yhat for t in m.trees)
               / len(m.trees))

def kinds(train: list[list]) -> list:
  """A few kinds of batch: (group_rows, expected_quality) pairs,
  best expected score first.

  The groups partition TRAIN's data rows, each group holding
  batches with similar lab readings.  GROUP_ROWS are the input
  row objects themselves."""
  tbl = _table(train)
  if not tbl.rows: return []
  at   = _goalAt(tbl)
  vs   = _ys(tbl.rows, at)
  mu   = sum(vs)/len(vs) if vs else 0
  was  = ezr.the.Leaf
  try:                                  # fat leaves = few kinds
    ezr.the.Leaf = max(was, len(tbl.rows)//GROUPS)
    node = tree(tbl, tbl.rows)
  finally:
    ezr.the.Leaf = was
  out = []
  for lf in leafs(node):
    ys = _ys(lf.rows, at)
    out += [(lf.rows, _tidy(float(sum(ys)/len(ys)) if ys else mu))]
  return sorted(out, key=lambda z: -z[1])

#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)

def eg_step2() -> None:
  "Read -File, split it in half, then answer both questions."
  rows = list(csv(ezr.the.File))
  head, data = rows[0], rows[1:]
  rng   = random.Random(ezr.the.Seed)
  shuf  = rng.sample(data, len(data))
  n     = len(shuf)//2
  train, test = [head] + shuf[:n], shuf[n:]
  m     = _model(train)
  at    = m.at
  err = base = 0
  for row in test:
    if row[at] == "?": continue
    err  += abs(guess(train, row) - row[at])
    base += abs(m.mu - row[at])
  k = max(1, sum(1 for r in test if r[at] != "?"))
  print(f"\n# guess ({head[at]}): trained on {n}, tested on {k}")
  print(f"  mean abs error = {say(err/k)}")
  print(f"  (always-the-mean = {say(base/k)}, "
        f"mean = {say(m.mu)})")
  print("\n# kinds")
  print(f"  {'n':>5}   expect {head[at]}")
  for grp, q in kinds(train):
    print(f"  {len(grp):>5}   {say(q)}")

if __name__ == "__main__":
  ezr.main(sys.argv[1:] or ["--step2"], globals())
