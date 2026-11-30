#!/usr/bin/env python3 -B
"""
step3.py: the winemaker's last two questions.

  "When you say batch A will beat batch B, tell me whether
   that's a real difference or just tasting noise."
      -> certify(train, a, b)   # 'A', 'B' or 'same'

  "How often are your score estimates right on batches you
   have never seen before?"
      -> accuracy(train, test)  # share rounding to Quality+

Rows arrive as in step1 and step2: row 0 of TRAIN is the header
of strings, the rest are numbers.  As in step2, "beat" means one
thing only -- the panel writes down a higher Quality+.  Alcohol-
is something the winemaker wants low, but it is printed on the
lab sheet before the panel sits, so here it stays a clue, never
the verdict.

TWO GATES BEFORE WE NAME A WINNER.  A difference has to survive
both, or the honest answer is 'same'.

  1. The panel's resolution.  Quality comes back as a whole
     number.  Two estimates that differ by less than half a
     point (-Floor) cannot show up on a score sheet, so no
     tasting could ever confirm them.  That is noise by
     definition, not by statistics.

  2. The bag's own wobble.  step2 guesses with a bag of trees,
     each grown on its own resample of the batches and its own
     slice of the lab sheet.  Those trees are a sample of the
     models the cellar's history could have supported, so their
     votes on one batch are a sample of what that batch's score
     could have been estimated to be.  We hand the two vote
     sets to ezr.same -- cliff's delta, Kolmogorov-Smirnov, and
     a Cohen effect size (-Eps) -- and if those three cannot
     tell the two sets apart, neither can we.

Only then do we point at a winner, and the direction comes from
the same number step2 would publish: the bag's average vote.

WHAT ACCURACY MEASURES.  The share of unseen batches whose
guessed score, rounded the way a panel rounds, lands exactly on
the score the panel gave.  Exact hits on an integer scale is a
hard bar -- "within one point" is the kinder number, and the
demo prints it too -- but it is the number the winemaker asked
for, so it is the number returned.  A test row with no panel
score cannot be graded, so it is skipped rather than counted
wrong.

NO LEAKAGE.  The score is the one goal column, so it is never
in tbl.x and no split can test it.  We also blank that cell in
our copy of any row before walking the trees, in certify and in
accuracy alike.  A batch is scored by trees that never saw it
being scored.

COST.  Both answers come off one bag of trees, so step3 keeps
its own cache and fits that bag once per train *content* -- not
once per call, and not once per rewrapped copy of the same rows.
After the fit (well under a second on a few hundred rows), one
guess is ~10 walks down a shallow tree, and those walks are
cached per row.  500 certify calls then cost 500 sorts of ten
numbers.  The whole split lands in about a second, far inside
the 90 the winemaker allows.

Options:
      -Floor=0.5       certify: smallest gap a panel could show
      -Eps=0.35        certify: effect size for "the same"
"""
# pylint: disable=invalid-name,multiple-statements
# pylint: disable=protected-access

import random
import re
import time
from math import floor
from typing import Any

import ezr
from ezr import atom, leaf, same, the

import step2
from step2 import _at, _scored, _split

for _k, _v in re.findall(r"(\w+)=(\S+)", __doc__ or ""):
  the[_k] = the._defaults[_k] = atom(_v)


#-- the bag, grown once ------------------------------------
# step2 already knows how to read the header and bag the
# trees; we reuse that and add the one thing this workload
# needs -- a cache that survives TRAIN being handed to us 500
# times, even if it is rewrapped on the way in.
_CACHE: list = []


def _fingerprint(names: list, rows: list) -> tuple:
  "Content key for TRAIN.  Cheap beside growing ten trees."
  return (tuple(names), len(rows),
          hash(tuple(tuple(r) for r in rows)))


def _model(train: list[list]) -> Any:
  "The bag for TRAIN's rows, grown at most once."
  names, rows = _split(train)
  key = _fingerprint(names, rows)
  for i, (k, m) in enumerate(_CACHE):
    if k == key:
      if i: _CACHE.insert(0, _CACHE.pop(i))
      return m
  m = step2._fit(names, rows)
  m.cache = {}                   # row -> the trees' votes
  _CACHE.insert(0, (key, m))
  del _CACHE[2:]
  return m


def _votes(m: Any, row: list) -> list:
  "What each tree says about ROW.  Cached: pairs repeat rows."
  k = tuple(row)
  if k in m.cache: return m.cache[k]
  r = list(row)
  if len(r) < len(m.names):
    r += ["?"] * (len(m.names) - len(r))
  if m.ty < len(r): r[m.ty] = "?"      # never peek at the answer
  out = []
  for _, node in m.trees:
    lf = leaf(node, r)
    if lf.score is not None: out += [lf.score]
  if len(m.cache) > 10000: m.cache.clear()
  m.cache[k] = out
  return out


def _guess(m: Any, row: list) -> float:
  "step2's guess, read off this bag: the average vote, in range."
  vs = _votes(m, row)
  y = sum(vs) / len(vs) if vs else m.mu
  return float(min(m.hi, max(m.lo, y)))


def _round(v: float) -> int:
  "Half up: the whole number a panel would write down."
  return int(floor(v + 0.5))


def _data(rows: list[list]) -> list:
  "Data rows of ROWS, dropping a header row if there is one."
  rows = list(rows)
  if not rows: return []
  strs = sum(1 for v in rows[0] if isinstance(v, str))
  return rows[1:] if strs > len(rows[0]) / 2 else rows


#-- the two answers ----------------------------------------
def certify(train: list[list], a: list, b: list) -> str:
  """Which batch the panel will prefer: 'A', 'B', or 'same' if
  the gap is smaller than the score sheet can show, or smaller
  than the disagreement among our own trees."""
  m = _model(train)
  d = _guess(m, a) - _guess(m, b)
  if abs(d) < the.Floor: return "same"      # gate 1: the panel
  xs, ys = _votes(m, a), _votes(m, b)
  if len(xs) > 1 and len(ys) > 1:           # gate 2: the bag
    if same(xs, ys, eps=the.Eps): return "same"
  return "A" if d > 0 else "B"


def accuracy(train: list[list], test: list[list]) -> float:
  """Share of unseen batches whose guessed score rounds to the
  score the panel actually gave.  Batches the panel never
  scored cannot be graded, so they are left out."""
  m = _model(train)
  ok = n = 0
  for r in _data(test):
    if not _scored(r, m.ty): continue
    n += 1
    if _round(_guess(m, r)) == _round(r[m.ty]): ok += 1
  return ok / n if n else 0.0


#-- demos --------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)


def _halves() -> tuple:
  "Split -File into train (header first) and test."
  names, data = _split(list(ezr.csv(the.File)))
  ty = _at(names)
  data = [r for r in data if _scored(r, ty)]
  random.shuffle(data)
  n = len(data) // 2
  return [names] + data[:n], data[n:], ty


def eg_accuracy() -> None:
  "Train on half of -File; grade the other half."
  train, test, ty = _halves()
  t0 = time.time()
  acc = accuracy(train, test)
  secs = time.time() - t0
  m = _model(train)
  near = sum(abs(_guess(m, r) - r[ty]) <= 1 for r in test)
  base = sum(_round(m.mu) == _round(r[ty]) for r in test)
  print(f"goal     {m.names[ty]}  ({len(test)} unseen batches)")
  print(f"exact    {ezr.say(100 * acc)}%"
        f"   always-the-mean {ezr.say(100 * base / len(test))}%")
  print(f"within1  {ezr.say(100 * near / len(test))}%")
  print(f"secs     {ezr.say(secs)}")


def eg_certify() -> None:
  "500 pairs of unseen batches: how do the calls hold up?"
  train, test, ty = _halves()
  pairs = [(random.choice(test), random.choice(test))
           for _ in range(500)]
  t0 = time.time()
  calls = [certify(train, a, b) for a, b in pairs]
  secs = time.time() - t0
  tally = {k: [0, 0] for k in ("A", "B", "same")}
  for (a, b), c in zip(pairs, calls):
    truth = ("A" if a[ty] > b[ty] else
             "B" if a[ty] < b[ty] else "same")
    tally[c][0] += 1
    tally[c][1] += (truth == c if c == "same" else truth == c)
  print(f"500 pairs, {ezr.say(secs)} secs\n")
  print("call   n     agreed with the panel")
  for k, (n, hit) in tally.items():
    share = f"{ezr.say(100 * hit / n)}%" if n else "-"
    print(f"{k:>4} {n:>5}     {share}")
  print("\n('same' agrees when the two batches scored equal;"
        "\n 'A'/'B' agrees when the panel ordered them that way)")


def eg_all() -> None:
  "The whole workload for one split, on the clock."
  train, test, _ = _halves()
  t0 = time.time()
  acc = accuracy(train, test)
  pairs = [(random.choice(test), random.choice(test))
           for _ in range(500)]
  calls = [certify(train, a, b) for a, b in pairs]
  secs = time.time() - t0
  nsame = sum(c == "same" for c in calls)
  print(f"accuracy  {ezr.say(100 * acc)}%"
        f" on {len(test)} unseen batches")
  print(f"certify   {len(calls)} pairs,"
        f" {nsame} called noise")
  print(f"secs      {ezr.say(secs)}  (budget 90)")


if __name__ == "__main__":
  import sys
  ezr.main(sys.argv[1:] or ["--all"], globals())
