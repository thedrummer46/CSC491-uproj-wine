#!/usr/bin/env python3 -B
"""
step3.py: two honesty checks for the winemaker, built on ezr.py,
step1.py and step2.py.

  "When you say batch A will beat batch B, tell me whether
   that's a real difference or just tasting noise."
      -> certify(train, a, b)

  "How often are your score estimates right on batches you've
   never seen before?"
      -> accuracy(train, test)

Rows arrive as a list of lists: row[0] is the header of column
names (a name ending in `+` is a goal to maximize, `-` a goal to
minimize, anything else is a lab reading), and the rest are
numbers.

Both answers are about step2's model, so both ask step2 for it
rather than growing a new one.  step2 predicts a batch's score by
walking its lab sheet down a regression tree and reading the mean
Quality+ of the leaf it lands in.  That mean is an average over a
handful of past batches, so it comes with a spread -- and the
spread is the "tasting noise" the winemaker is asking about.

`certify` therefore does not compare two numbers; it compares two
*samples*.  Batch A's leaf holds the scores of the past batches
whose lab sheets look like A's, batch B's leaf holds the same for
B, and ezr.same asks whether those two sets of scores can be told
apart at all (cliff's delta, Kolmogorov-Smirnov, and a Cohen
effect size of NOISE).  If they cannot, the gap between the two
guesses is noise and we say so.  If they can, we name the winner
by the goal's own direction (Quality+ is maximized, so the higher
mean wins; a `-` goal would reverse that).

Two batches that land in the *same* leaf are 'same' by
construction: their lab sheets put them in one group, so the
model has nothing to tell them apart with.

`accuracy` scores step2.guess the way a panel would read it: the
panel awards whole numbers, so a guess counts as right when it
rounds to the batch's true score.  Rounding is half-up, so 6.5
rounds to 7 (Python's built-in round would give 6).  Batches whose
true score is unknown are left out of the count: we cannot say
whether a guess about them was right.

Neither function looks at a test batch's own score before
answering.  `certify` reads only lab sheets; `accuracy` reads the
true score only after the guess has been made.
"""
from math import floor
from typing import Any

import ezr
import step1  # noqa: F401  (imported for the winemaker's step 1)
import step2
from ezr import NODE, NUMS, ROW, ROWS, TBL

# How big a difference is "just tasting noise"?  NOISE is a Cohen
# effect size: two leaves whose mean scores sit within NOISE
# pooled standard deviations of each other are called the same,
# on top of the rank tests ezr.same always runs.  0.35 is ezr's
# own default for "small".
NOISE = 0.35

# A leaf's scores, sorted, kept per train set.  certify is called
# 500 times over the same train rows and the same few leaves, so
# without this we would re-read and re-sort the same handful of
# numbers hundreds of times.
_ys_cache: dict[int, dict[int, NUMS]] = {}


def certify(train: ROWS, a: ROW, b: ROW) -> str:
  "'A', 'B', or 'same' if the gap between them is only noise."
  model = step2._model(train)
  if model is None:
    return "same"
  tbl, node = model
  if not tbl.y:
    return "same"
  here, there = ezr.leaf(node, a), ezr.leaf(node, b)
  if here is there:
    return "same"           # one group: nothing to tell apart
  xs, ys = _leaf_ys(train, tbl, here), _leaf_ys(train, tbl, there)
  if not xs or not ys or ezr.same(xs, ys, eps=NOISE):
    return "same"
  ga, gb = step2._score(tbl, here), step2._score(tbl, there)
  if ga == gb:
    return "same"
  # The goal says which way is better: 1 = maximize, 0 = minimize.
  wins_high = tbl.y[0].goal == 1
  return "A" if (ga > gb) == wins_high else "B"


def accuracy(train: ROWS, test: ROWS) -> float:
  "Share of TEST batches whose guessed score rounds to the truth."
  model = step2._model(train)
  if model is None:
    return 0.0
  tbl, _ = model
  if not tbl.y:
    return 0.0
  at = tbl.y[0].at
  hits = n = 0
  for row in test:
    if row[at] == "?":
      continue              # no truth to be right about
    n += 1
    hits += _half_up(step2.guess(train, row)) == _half_up(row[at])
  return hits / n if n else 0.0


#-- helpers ------------------------------------------------
def _leaf_ys(train: ROWS, tbl: TBL, node: NODE) -> NUMS:
  "The known scores in NODE's rows, sorted, kept for reuse."
  key = id(train)
  if key not in _ys_cache:
    _ys_cache.clear()       # one train set at a time, as step2
    _ys_cache[key] = {}
  seen = _ys_cache[key]
  if id(node) not in seen:
    at = tbl.y[0].at
    seen[id(node)] = sorted(r[at] for r in node.rows
                            if r[at] != "?")
  return seen[id(node)]


def _half_up(x: float) -> int:
  """Round to the nearest whole score, .5 going up -- the way a
  panel reads a number.  Python's round() would send 6.5 down."""
  return -floor(-x + 0.5) if x < 0 else floor(x + 0.5)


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
  at = ezr.Tbl(train).y[0].at

  print("\n# how often a guess rounds to the true score")
  print(f"  accuracy {ezr.say(100 * accuracy(train, test))}% "
        f"over {len(test)} unseen batches")

  print("\n# calling 500 pairs")
  calls: Any = {"A": 0, "B": 0, "same": 0}
  right = wrong = 0
  flat: Any = ezr.Num()
  for _ in range(500):
    a, b = random.choice(test), random.choice(test)
    said = certify(train, a, b)
    calls[said] += 1
    truth = ("same" if a[at] == b[at] else
             "A" if (a[at] > b[at]) == (at and True) else "B")
    truth = "same" if a[at] == b[at] else "A" if a[at] > b[at] else "B"
    if said == "same":
      ezr.add(flat, abs(a[at] - b[at]))
    else:
      right += said == truth
      wrong += said != truth and truth != "same"
  print(f"  {calls['A'] + calls['B']:>5} calls named a winner; "
        f"{right} right, {wrong} backwards")
  print(f"  {calls['same']:>5} calls said 'same'; their true "
        f"score gap averaged {ezr.say(flat.mu)}")


if __name__ == "__main__":
  import sys
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
