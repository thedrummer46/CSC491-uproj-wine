#!/usr/bin/env python3 -B
"""
step2.py: the winemaker's next two questions.

  "Before the panel sits, estimate what score this new batch
   will get from its lab sheet alone."
      -> guess(train, row)

  "Group our batches into a few kinds, and tell me what score
   to expect from each kind."
      -> kinds(train)

Options:
      -Trees=10        guess: trees in the bag
      -Kinds=8         kinds: most groups to report

Rows arrive as in step1: row 0 is the header of strings, the
rest are numbers.  Here, one goal is special.  Quality+ is the
panel's verdict, the thing we are asked to predict, so it is
the only column we ever treat as the answer.  Everything else,
Alcohol- included, is something the lab measured before the
panel sat, so it is fair game as a clue.  Alcohol is a goal
only in the sense that the winemaker would like it low; it is
still printed on the lab sheet.

HOW GUESS WORKS.  ezr's tree already splits rows so that each
side is tight on its goals.  Point it at a table whose single
goal is the panel score and it becomes a regression tree: rows
that land together are rows the lab readings could not tell
apart, and the mean score of a leaf is the best one-number
answer for anything that falls into it.

One tree on 160 rows is twitchy -- move a few rows and the top
split moves with them.  So we grow a small bag of them: each
tree sees rows drawn with replacement and only a random 70% of
the readings, and the guess is their average.  Averaging kills
most of that variance, and the random subsets stop the two or
three loudest readings from writing every tree by themselves.

NO LEAKAGE.  The score is a goal column, so it is never in
tbl.x, so no split can ever test it.  We also blank that cell
in our copy of the row before walking the trees: a guess that
peeked would score well here and badly in the cellar.

HOW KINDS WORKS.  Same tree, read differently.  Its leaves are
already a partition of the cellar into rows that look alike,
so each leaf *is* a kind, and the leaf's mean score is what to
expect from it.  The default leaf of 4 rows would hand back
dozens of kinds, which is a listing, not an answer.  So for
this question we raise the minimum leaf to n/Kinds, which caps
a binary tree at Kinds leaves: a few groups, each big enough
that its average means something.  Groups come back best
first, and together they cover every row we could learn from.

COST.  One fit is ~10 small trees over a few hundred rows:
well under a second, and it is cached, so the 320 calls to
guess after it are 320 walks down a shallow tree.  kinds grows
one more tree.  The whole split lands in about a second.
"""
# pylint: disable=invalid-name,multiple-statements

import random
import re
import time
from typing import Any

import ezr
from ezr import Tbl, atom, leaf, leafs, o, the, tree

for _k, _v in re.findall(r"(\w+)=(\S+)", __doc__ or ""):
  the[_k] = the._defaults[_k] = atom(_v)

MARKS = "+-!"   # header suffixes that mean "this is a goal"
MTRY = 0.7      # ... and how much of the lab sheet a tree sees


#-- reading the header -------------------------------------
def _split(rows: list[list]) -> tuple[list, list]:
  "Header strings, then the data rows (not copied)."
  rows = list(rows)
  if not rows: raise ValueError("step2: no header row")
  return [str(s).strip() for s in rows[0]], rows[1:]


def _at(names: list) -> int:
  "Which column is the panel score?  Quality, if we see one."
  for at, s in enumerate(names):
    if s and s[-1] in MARKS and "quality" in s.lower(): return at
  goals = [at for at, s in enumerate(names) if s and s[-1] in MARKS]
  return goals[-1] if goals else len(names) - 1


def _names(names: list, ty: int, drop: Any = ()) -> list:
  """Rewrite the header for ezr: TY is the only goal, DROP is
  skipped, and every other goal demotes to a plain reading."""
  out = []
  for at, s in enumerate(names):
    s = s or " "
    if at == ty:
      out += [s if s[-1] in MARKS else s + "+"]
    elif at in drop:
      out += [s + "X"]                 # trailing X: ezr skips it
    elif s[-1] in MARKS:
      s = s[:-1] or " "                # a goal, but still a clue
      out += [s[0].upper() + s[1:]]    # upper case: keep it a Num
    else:
      out += [s]
  return out


def _scored(row: list, ty: int) -> bool:
  "Did the panel score this batch?  Only then can we learn."
  v = row[ty] if ty < len(row) else "?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


#-- one tree -----------------------------------------------
def _grow(names: list, rows: list, ty: int,
          drop: Any = ()) -> tuple[Any, Any]:
  "A regression tree; each leaf remembers its mean score."
  tbl = Tbl([_names(names, ty, drop)] + rows)
  node = tree(tbl, tbl.rows)
  for lf in leafs(node):
    ys = [r[ty] for r in lf.rows if _scored(r, ty)]
    lf.score = sum(ys) / len(ys) if ys else None
  return tbl, node


#-- the bag ------------------------------------------------
def _fit(names: list, rows: list) -> Any:
  "Bag some trees over the scored rows."
  ty = _at(names)
  rows = [r for r in rows if _scored(r, ty)]
  ys = [r[ty] for r in rows]
  m = o(names=names, ty=ty, trees=[],
        mu=sum(ys) / len(ys) if ys else 0,
        lo=min(ys) if ys else 0, hi=max(ys) if ys else 0)
  if len(rows) < 2 * the.Leaf: return m   # too few: use the mean
  xs = [at for at in range(len(names))
        if at != ty and (names[at] or " ")[-1] != "X"]
  k = max(1, round(MTRY * len(xs)))
  rnd = random.Random(the.Seed)           # our own stream
  for _ in range(max(1, the.Trees)):
    bag = [rows[rnd.randrange(len(rows))] for _ in rows]
    keep = set(rnd.sample(xs, k)) if len(xs) > 2 else set(xs)
    m.trees += [_grow(names, bag, ty, set(xs) - keep)]
  return m


_CACHE: list = []   # guess sees one TRAIN many times: fit once


def _key(train: list) -> tuple:
  "A cheap stand-in for TRAIN, if it was rewrapped."
  return (len(train), id(train[0]), id(train[-1]))


def _model(train: list) -> Any:
  "The bag for TRAIN, grown at most once."
  key = _key(train)
  for i, (src, k, m) in enumerate(_CACHE):   # src keeps k valid
    if src is train or k == key:
      if i: _CACHE.insert(0, _CACHE.pop(i))
      return m
  names, rows = _split(train)
  m = _fit(names, rows)
  _CACHE.insert(0, (train, key, m))
  del _CACHE[4:]
  return m


#-- the two answers ----------------------------------------
def guess(train: list[list], row: list) -> float:
  """The score the panel will give this batch, read off its lab
  sheet: the average verdict of the bagged trees, held inside
  the range of scores we have actually seen."""
  m = _model(train)
  r = list(row)
  if len(r) < len(m.names):
    r += ["?"] * (len(m.names) - len(r))
  if m.ty < len(r): r[m.ty] = "?"       # never peek at the answer
  ys = []
  for _, node in m.trees:
    lf = leaf(node, r)
    if lf.score is not None: ys += [lf.score]
  y = sum(ys) / len(ys) if ys else m.mu
  return float(min(m.hi, max(m.lo, y)))


def _kinds(train: list[list]) -> tuple:
  "One coarse tree: its leaves are the kinds.  (tbl, node, ty)."
  names, rows = _split(train)
  ty = _at(names)
  rows = [r for r in rows if _scored(r, ty)]
  if not rows: return None, None, ty
  was = the.Leaf
  try:                            # cap a binary tree at Kinds
    the.Leaf = max(was, -(-len(rows) // max(2, the.Kinds)))
    tbl, node = _grow(names, rows, ty)
  finally:
    the.Leaf = was
  return tbl, node, ty


def kinds(train: list[list]) -> list:
  """A few kinds of batch, best first.  Each pair is (the rows
  of that kind, the score to expect from it).  The groups do
  not overlap, and between them they hold every scored row."""
  _, node, _ = _kinds(train)
  if node is None: return []
  out = [(lf.rows, float(lf.score)) for lf in leafs(node)
         if lf.rows and lf.score is not None]
  return sorted(out, key=lambda z: -z[1])


#-- demos --------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)


def eg_guess() -> None:
  "Train on half of -File, guess the other half."
  names, data = _split(list(ezr.csv(the.File)))
  ty = _at(names)
  data = [r for r in data if _scored(r, ty)]
  random.shuffle(data)
  n = len(data) // 2
  train, test = [names] + data[:n], data[n:]
  mu = sum(r[ty] for r in data[:n]) / max(1, n)
  t0 = time.time()
  err = base = 0
  for r in test:
    err += abs(guess(train, r) - r[ty])
    base += abs(mu - r[ty])
  secs = time.time() - t0
  print(f"goal   {names[ty]}  ({len(data)} scored rows)")
  print(f"mae    {ezr.say(err / len(test), 3)}"
        f"   always-the-mean {ezr.say(base / len(test), 3)}")
  print(f"secs   {ezr.say(secs)} for {len(test)} guesses,"
        f" {the.Trees} trees")


def eg_kinds() -> None:
  "Print the kinds of batch in -File."
  rows = list(ezr.csv(the.File))
  names, _ = _split(rows)
  ty = _at(names)
  out = kinds(rows)
  print(f"{len(out)} kinds of batch, best first ({names[ty]})")
  for i, (group, y) in enumerate(out):
    ys = [r[ty] for r in group if _scored(r, ty)]
    print(f"  kind {i + 1}:  n {len(group):>4}"
          f"   expect {ezr.say(y)}"
          f"   seen {ezr.say(min(ys))} .. {ezr.say(max(ys))}")
  tbl, node, _ = _kinds(rows)
  if node:
    print("\nhow the kinds split (ydist: 0 = the best score)")
    ezr.show(tbl, node)


if __name__ == "__main__":
  import sys
  ezr.main(sys.argv[1:] or ["--guess"], globals())
