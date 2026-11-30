#!/usr/bin/env python3 -B
"""
step6.py: the winemaker's diagnostic questions.

  "Which two or three readings matter most for whether a batch
   scores well?"
      -> blame(train, k=3)

  "Our low-scoring batches: which lab readings are dragging
   them down?"
      -> dragging(train)

Rows arrive as in step1-5: row 0 is the header of strings, the
rest are numbers.  As in step2-4, Quality+ is the panel's
verdict and the only thing we explain.  Alcohol- is something
the winemaker wants low, but it is printed on the lab sheet
before the panel sits, so here it is a reading like any other
-- a candidate culprit, never the answer.  Neither function
may ever name a goal column, so both walk the same list of
x columns and nothing else.

TWO DIFFERENT QUESTIONS.  It is tempting to answer both with
one number, but they are not the same question.

  blame asks which readings carry information about the score
  across the *whole* cellar -- good batches included.  That is
  a question about the whole column.

  dragging asks what is wrong with the *poor* batches in
  particular, and in which direction.  A reading can matter
  enormously overall and still be perfectly normal in the poor
  batches; then it is important but it is not dragging.

So blame measures how much a reading tightens the score when
you split on it, and dragging compares poor batches against
good ones, reading by reading.

HOW BLAME WORKS.  ezr.cut already scores every candidate split
of every x column by how tight the two sides are on the goal,
and keeps the best.  We want the same scoring, but per column
rather than one winner, so we reuse ezr.candidates to propose
the splits and score them the way cut does: the n-weighted
mean spread of the goal on the two sides.  A column's blame is
how far the best split it can offer falls below the spread of
the whole set -- the variance it can explain in one question.
That is a decision tree's own notion of importance, measured
with ezr's own machinery, and it is read off the goal column
directly rather than through ydist, so a one-goal table and a
two-goal table give the same answer.

One pass over one table is twitchy, though: two correlated
readings trade places depending on which rows you happened to
get.  So blame scores each column on -Bags resamples (drawn
with replacement, the same bootstrap step2 bags its trees
over) and averages.  A reading has to win repeatedly to be
named, which is exactly what "matters most" should mean.
Ties and near-ties are broken by the stronger single-split
gain, so the order is stable from run to run.

HOW DRAGGING WORKS.  Split the cellar at -Pass: batches the
panel scored below 6 are the poor ones, the rest are the good
ones.  For each reading, ask how far the poor batches' middle
sits from the good batches' middle, in units of the good
batches' own spread -- a standardized gap, so total SO2 and
density are comparable.  Positive means the poor batches run
high on that reading, negative means they run low, and the
sign is what the winemaker gets back as 'high' or 'low'.

Two gates keep the list honest, because a list of every
reading is a listing, not an answer:

  1. The gap must be worth seeing: at least -Drag standardized
     units (0.2, a small effect by Cohen's rule of thumb).
  2. The two groups must be genuinely different on that
     reading: ezr.same -- cliff's delta, Kolmogorov-Smirnov
     and a Cohen effect size -- must fail to call them alike.

What survives comes back worst first, by the size of the gap.
If nothing survives -- a cellar whose poor batches look just
like its good ones -- the honest answer is an empty list, and
dragging returns one.

A reading can be dragging without being blamed, and vice
versa.  That is information, not a contradiction, and the
--both demo prints the two lists side by side so the winemaker
can see where they agree.

NO LEAKAGE.  The score is the one goal column in the table we
build, so it never lands in tbl.x and no split can test it.
Neither answer can name it: both iterate the x columns.  A row
the panel never scored cannot teach us anything about scores,
so it is dropped rather than guessed at.

COST.  blame is -Bags passes, each -Cuts splits per reading
over 1279 rows: about 10 x 10 x 8 x 1279 adds, a few hundred
thousand -- well under a second.  dragging is one pass per
reading plus a sort.  Both together land in a fraction of the
90 seconds the winemaker allows.

Options:
      -Pass=6          dragging: the score that counts as good
      -Drag=0.2        dragging: smallest gap worth reporting
      -Bags=10         blame: resamples per column
"""
# pylint: disable=invalid-name,multiple-statements
# pylint: disable=protected-access

import random
import re
import time
from typing import Any

import ezr
from ezr import Num, Sym, Tbl, add, atom, candidates, div, same, the

from step2 import _at, _names, _scored, _split

for _k, _v in re.findall(r"(\w+)=(\S+)", __doc__ or ""):
  the[_k] = the._defaults[_k] = atom(_v)


#-- the table ----------------------------------------------
def _tbl(train: list[list]) -> tuple:
  """TRAIN as a table whose one goal is the panel's score.
  Returns (tbl, ty): ty is that column, so nothing below has
  to guess which cell holds the answer."""
  names, rows = _split(train)
  ty = _at(names)
  rows = [list(r) for r in rows if _scored(r, ty)]
  return Tbl([_names(names, ty)] + rows), ty


def _ys(rows: list, ty: int) -> list:
  "The panel's scores, in row order."
  return [float(r[ty]) for r in rows]


#-- how much one reading explains --------------------------
def _gain(col: Any, rows: list, ys: list, whole: float) -> float:
  """How much the best single split on COL tightens the score.
  WHOLE is the spread before splitting; the answer is how far
  below it the best split can get, and never below zero."""
  best = whole
  for _, go in candidates(col, rows):
    a, b = Num(), Num()                # one pass, one `go` call
    for r, y in zip(rows, ys): add(a if go(r) else b, y)
    if a.n >= the.Leaf and b.n >= the.Leaf:
      score = (div(a) * a.n + div(b) * b.n) / (a.n + b.n)
      if score < best: best = score
  return max(0.0, whole - best)


def _gains(tbl: Any, rows: list, ty: int) -> dict:
  "Every reading's gain on these rows.  One pass per column."
  ys = _ys(rows, ty)
  if len(ys) < 2 * the.Leaf: return {c.at: 0.0 for c in tbl.x}
  whole = div(ezr.adds(ys))
  return {c.at: _gain(c, rows, ys, whole) for c in tbl.x}


#-- the first answer ---------------------------------------
def blame(train: list[list], k: int = 3) -> list:
  """The K lab readings that matter most for Quality+, most
  important first.  Never a goal column: the score is what we
  are explaining, and the other goals are readings here."""
  tbl, ty = _tbl(train)
  k = max(0, int(k))
  if not k or not tbl.x: return []
  rows = tbl.rows
  if not rows: return []
  one = _gains(tbl, rows, ty)           # the whole cellar
  mu = {at: 0.0 for at in one}
  rnd = random.Random(the.Seed)          # our own stream
  bags = max(1, the.Bags) if len(rows) >= 4 * the.Leaf else 0
  for _ in range(bags):
    bag = [rows[rnd.randrange(len(rows))] for _ in rows]
    for at, g in _gains(tbl, bag, ty).items(): mu[at] += g
  if bags:
    for at in mu: mu[at] /= bags
  else:
    mu = dict(one)
  order = sorted(mu, key=lambda at: (-mu[at], -one[at], at))
  return [tbl.names[at] for at in order[:min(k, len(order))]]


#-- the second answer --------------------------------------
def _side(rows: list, ty: int) -> tuple:
  "Poor batches, then good ones, split at -Pass."
  poor, good = [], []
  for r in rows:
    (poor if float(r[ty]) < the.Pass else good).append(r)
  return poor, good


def _col(rows: list, at: int) -> list:
  "One reading's measured values; '?' cells sit out."
  out = []
  for r in rows:
    v = r[at] if at < len(r) else "?"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
      out += [float(v)]
  return out


def dragging(train: list[list]) -> list:
  """Readings that are too high or too low in the poor batches
  (Quality+ under 6), worst first.  Each pair is (the column
  name, 'high' or 'low').  Only gaps big enough to see and
  solid enough to trust are listed, so an empty list means the
  poor batches look like the good ones."""
  tbl, ty = _tbl(train)
  if not tbl.rows: return []
  poor, good = _side(tbl.rows, ty)
  if len(poor) < 2 or len(good) < 2: return []
  out = []
  for c in tbl.x:                        # goals cannot appear
    if type(c) is Sym: continue          # no high/low for a word
    bad, ok = _col(poor, c.at), _col(good, c.at)
    if len(bad) < 2 or len(ok) < 2: continue
    sd = div(ezr.adds(ok))
    if sd <= 1e-12: continue             # a reading that never moves
    gap = (sum(bad) / len(bad) - sum(ok) / len(ok)) / sd
    if abs(gap) < the.Drag: continue     # gate 1: too small to see
    if same(bad, ok, eps=the.Eps): continue  # gate 2: not real
    out += [(tbl.names[c.at], "high" if gap > 0 else "low",
             abs(gap))]
  out.sort(key=lambda z: -z[2])
  return [(name, way) for name, way, _ in out]


#-- demos --------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)


def eg_blame() -> None:
  "The readings that matter most in -File."
  rows = list(ezr.csv(the.File))
  tbl, ty = _tbl(rows)
  t0 = time.time()
  out = blame(rows, 3)
  secs = time.time() - t0
  print(f"goal {tbl.names[ty]}   ({len(tbl.rows)} scored rows,"
        f" {len(tbl.x)} readings)\n")
  for i, name in enumerate(out, 1):
    print(f"  {i}. {name}")
  print(f"\nall readings, by mean gain over {the.Bags} resamples")
  mu = _gains(tbl, tbl.rows, ty)
  for at in sorted(mu, key=lambda a: -mu[a]):
    print(f"  {tbl.names[at]:>20}  {ezr.say(mu[at], 4)}")
  print(f"\nsecs  {ezr.say(secs)}  (budget 90)")


def eg_dragging() -> None:
  "What is wrong with the poor batches of -File."
  rows = list(ezr.csv(the.File))
  tbl, ty = _tbl(rows)
  poor, good = _side(tbl.rows, ty)
  t0 = time.time()
  out = dragging(rows)
  secs = time.time() - t0
  print(f"poor = {tbl.names[ty]} < {the.Pass}"
        f"   ({len(poor)} poor, {len(good)} good)\n")
  if not out: print("  nothing: the poor batches look normal")
  print("reading                way     poor      good")
  for name, way in out:
    at = tbl.names.index(name)
    bad, ok = _col(poor, at), _col(good, at)
    print(f"{name:>20}  {way:>5}"
          f"  {ezr.say(sum(bad) / len(bad), 3):>8}"
          f"  {ezr.say(sum(ok) / len(ok), 3):>8}")
  print(f"\nsecs  {ezr.say(secs)}  (budget 90)")


def eg_both() -> None:
  "Both answers side by side: who matters, and who is at fault."
  rows = list(ezr.csv(the.File))
  t0 = time.time()
  top = blame(rows, 3)
  bad = dragging(rows)
  secs = time.time() - t0
  ways = dict(bad)
  print("matters most for the score")
  for i, name in enumerate(top, 1):
    way = ways.get(name)
    note = f"  (and runs {way} in poor batches)" if way else ""
    print(f"  {i}. {name}{note}")
  print("\ndragging the poor batches down, worst first")
  for name, way in bad:
    star = " *" if name in top else ""
    print(f"  {name:>20}  too {way}{star}")
  print("\n(* also one of the readings that matters most)")
  print(f"\nsecs      {ezr.say(secs)}  (budget 90)")


def eg_all() -> None:
  "The whole workload for one split, on the clock."
  rows = list(ezr.csv(the.File))
  tbl, _ = _tbl(rows)
  t0 = time.time()
  top = blame(rows, 3)
  bad = dragging(rows)
  secs = time.time() - t0
  print(f"train     {len(tbl.rows)} scored rows,"
        f" {len(tbl.x)} readings")
  print(f"blame     {', '.join(top)}")
  print(f"dragging  {len(bad)} readings"
        f"   {', '.join(f'{n} too {w}' for n, w in bad)}")
  print(f"secs      {ezr.say(secs)}  (budget 90)")


if __name__ == "__main__":
  import sys
  ezr.main(sys.argv[1:] or ["--both"], globals())
