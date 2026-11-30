#!/usr/bin/env python3 -B
"""
step2.py: two predictions for the winemaker, built on ezr.py
and step1.py.

  "Before the panel sits, estimate what score this new batch
   will get from its lab sheet alone."
      -> guess(train, row)

  "Group our batches into a few kinds, and tell me what score
   to expect from each kind."
      -> kinds(train)

Rows arrive as a list of lists: row[0] is the header of column
names (a name ending in `+` is a goal to maximize, `-` a goal to
minimize, anything else is a lab reading), and the rest are
numbers.

Both answers come from one regression tree, built once over the
lab readings (ezr's x columns) and asked to predict Quality+.

ezr.tree already does the recursive splitting we want, but it
scores a split by ezr.ydist -- the distance over *all* goals at
once.  Here the winemaker asked about one goal only, Quality+,
so we hand ezr a view of the table in which Quality+ is the only
goal: then ydist becomes a monotone read of Quality+ alone, the
tree splits to make Quality+ pure, and a leaf's rows are the
batches whose lab sheets look alike.

A leaf's expected score is the mean Quality+ of its rows, which
is what `guess` returns for any new batch that walks down to it,
and what `kinds` reports for each group.

`kinds` is the same tree, read at a coarser depth: ezr.the.Leaf
is raised so that the leaves are few and big (a "few kinds",
not a few hundred), each holding enough batches for its mean to
mean something.
"""
from typing import Any

import ezr
import step1  # noqa: F401  (imported for the winemaker's step 1)
from ezr import NODE, ROW, ROWS, TBL, Tbl

# How many kinds is "a few"?  KINDS is the target; a leaf must
# hold at least this share of the batches, so the tree cannot
# hand back more than about 1/KINDS_MIN of them.
KINDS = 8
KINDS_MIN = 0.08

# Rows per leaf for `guess`.  Small, but not 1: a single-row
# leaf would just parrot that row's score.
GUESS_LEAF = 4

# One tree per train set, keyed by the identity of the rows we
# were handed.  `guess` is called once per test batch with the
# same train rows, so without this we would rebuild the same
# tree 320 times.
_cache: dict[int, tuple[TBL, NODE]] = {}


def guess(train: ROWS, row: ROW) -> float:
  "Predicted Quality+ for one batch, from its lab readings."
  model = _model(train)
  if model is None:
    return 0.0
  tbl, node = model
  return _score(tbl, ezr.leaf(node, row))


def kinds(train: ROWS) -> list[tuple[ROWS, float]]:
  "A few kinds of batch, each with the score to expect."
  head, data = step1._split(train)
  if not data:
    return []
  tbl, node = _grow(head, data, _leaf_size(len(data)))
  out = [(leaf.rows, _score(tbl, leaf)) for leaf in ezr.leafs(node)]
  return sorted(out, key=lambda kind: -kind[1])


#-- the model ----------------------------------------------
def _model(train: ROWS) -> tuple[TBL, NODE] | None:
  "The fine-grained tree for TRAIN, built once and kept."
  key = id(train)
  if key not in _cache:
    head, data = step1._split(train)
    _cache.clear()          # one train set at a time
    _cache[key] = (None if not data else
                   _grow(head, data, GUESS_LEAF))
  return _cache[key]


def _grow(head: list[str], data: ROWS,
          leaf: int) -> tuple[TBL, NODE]:
  """A tree over the lab readings, split to make Quality+ pure.

  Two tables, sharing the same rows: TBL keeps every column, so
  a leaf's mean Quality+ can be read straight off it; VIEW hides
  the other goals, so ezr.ydist (and hence ezr.tree) sees only
  Quality+."""
  tbl  = Tbl([head] + data)
  view = Tbl([_quality_only(head, tbl)] + data)
  old, ezr.the.Leaf = ezr.the.Leaf, leaf
  try:
    node = ezr.tree(view, view.rows)
  finally:
    ezr.the.Leaf = old
  return tbl, node


def _quality_only(head: list[str], tbl: TBL) -> list[str]:
  """HEAD with every goal but the first demoted to a lab
  reading, so the tree chases that one goal.  A demoted name
  keeps its spelling otherwise, so ezr still reads it as a
  number (its first letter is upper case)."""
  goals = [c.at for c in tbl.y]
  keep = goals[0] if goals else None
  out = list(head)
  for at in goals:
    if at != keep:
      out[at] = out[at][:-1] + "_"
  return out


def _score(tbl: TBL, node: NODE) -> float:
  "Mean Quality+ over a leaf's rows."
  goals = tbl.y
  if not goals or not node.rows:
    return 0.0
  at = goals[0].at
  ys = [r[at] for r in node.rows if r[at] != "?"]
  return sum(ys) / len(ys) if ys else 0.0


def _leaf_size(n: int) -> int:
  """Rows per leaf when the winemaker wants a few kinds: enough
  that no kind is a rounding error, and few enough that a small
  cellar still splits at all."""
  return max(ezr.the.Leaf, int(n * KINDS_MIN))


#-- demo ---------------------------------------------------
def _demo(file: str) -> None:
  "Split FILE in half, then answer both questions about it."
  import random
  rows = list(ezr.csv(file))
  head, data = step1._split(rows)
  random.seed(ezr.the.Seed)
  data = random.sample(data, len(data))
  n = len(data) // 2
  train, test = [head] + data[:n], data[n:]

  tbl = Tbl(train)
  at = tbl.y[0].at
  print("\n# guesses, on held-out batches")
  print(f"  {'guess':>8} {'actual':>8}")
  err: Any = ezr.Num()
  for row in test:
    g = guess(train, row)
    ezr.add(err, abs(g - row[at]))
    if len(test) < 20 or random.random() < 0.03:
      print(f"  {ezr.say(g):>8} {ezr.say(row[at]):>8}")
  print(f"  mean error {ezr.say(err.mu)} over {err.n} batches")

  print("\n# kinds of batch")
  print(f"  {'n':>5} {'expect':>8}   typical lab sheet")
  for group, score in kinds(train):
    kind = Tbl([head] + group)
    mids = ezr.mids(kind)
    labs = ", ".join(f"{c.txt}={ezr.say(mids[c.at])}"
                     for c in kind.x)
    print(f"  {len(group):>5} {ezr.say(score):>8}   {labs}")


if __name__ == "__main__":
  import sys
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
