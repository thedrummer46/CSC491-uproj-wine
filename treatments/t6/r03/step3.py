#!/usr/bin/env python3 -B
"""
step3.py: two more answers for the winemaker, built on ezr.py,
step1.py and step2.py.

  "When you say batch A will beat batch B, tell me whether that's
   a real difference or just tasting noise."
      -> certify(train, a, b)   # 'A', 'B' or 'same'

  "How often are your score estimates right on batches you've
   never seen before?"
      -> accuracy(train, test)  # share of test batches we nail

TRAIN is ROWS = [header, *data] (names ending `+` are maximized
goals, `-` minimized, the rest are lab readings).  A and B are
single lab sheets.  TEST is a list of batches, with or without a
repeated header row; its Quality+ cells are read only to mark
answers, never to make them.

How certify works.  step2 already bags trees over the lab
readings; a batch lands in one leaf per tree, and each leaf is a
pocket of chemically similar past batches.  Pooling the Quality+
actually seen in those leaves gives each batch a *spread* of
plausible scores -- it carries both the disagreement between
trees and the variability inside a pocket, which is exactly what
"tasting noise" looks like in this data.  Two spreads are then
compared with ezr's `same`: Cliff's delta (rank imbalance), the
95% Kolmogorov-Smirnov test (distribution shape), and Cohen's d
(means within 0.35 pooled standard deviations).  Agree on all
three and we say 'same'; otherwise the winner is the batch with
the higher bagged estimate from `guess`, so certify never
disagrees with step2 about direction.

This errs toward 'same'.  Saying "real" when it is noise costs
the winemaker a wasted decision; saying "same" when there is a
faint real gap costs only a missed opportunity, so the test is
deliberately the conservative one.

How accuracy works.  Panel scores are whole numbers, so a guess
counts as right when it rounds to the batch's true Quality+
(.5 always rounds up, rather than Python's round-to-even).
Batches with no score yet are skipped; the answer is the share
of the *scored* test batches, 0.0 if none.

Cost.  One model per TRAIN, cached by step2, so the 500 certify
calls and the 320 accuracy calls share one fit.  Each batch's
spread is also cached, and thinned to at most 64 values by even
rank spacing, which keeps the pairwise statistics small and
leaves the shape intact: a few hundred milliseconds for the fit,
then milliseconds per pair.  Well inside the 90s budget.
"""
# pylint: disable=bad-indentation,invalid-name,multiple-statements

import sys, random
from math import floor
import ezr
from ezr import leaf, same, csv, say
import step2
from step2 import guess, _model, _ys

SPREAD = 64     # most values kept in one batch's score spread
COHEN  = 0.35   # effect size: means this close count as noise
CACHE  = 4096   # how many spreads to remember

#-- helpers ------------------------------------------------
def _nearest(v: float) -> int:
  "To the nearest whole score, with .5 rounding up."
  return int(floor(v + 0.5))

def _thin(vs: list) -> list:
  "At most SPREAD values, taken at evenly spaced ranks."
  if len(vs) <= SPREAD: return vs
  vs, out, k = sorted(vs), [], len(vs) / SPREAD
  for i in range(SPREAD):
    out += [vs[min(len(vs) - 1, int(i * k))]]
  return out

_SPREADS: dict = {}       # (model, lab readings) -> score spread

def _spread(m: "ezr.o", row: list) -> list:
  """Plausible scores for ROW: the Quality+ of the past batches
  sharing its leaf, pooled over the bag.  Reads x cells only."""
  if not m.trees: return []
  key = (id(m), tuple(row[c.at] for c in m.tbl.x))
  if key in _SPREADS: return _SPREADS[key]
  vs = []
  for t in m.trees: vs += _ys(leaf(t, row).rows, m.at)
  vs = _thin(vs)
  if len(_SPREADS) > CACHE: _SPREADS.clear()
  _SPREADS[key] = vs
  return vs

def _data(train: list[list], test: list) -> list:
  "TEST's batches, dropping a header row if it carries one."
  if not test: return []
  head = test[0]
  if list(head) == list(train[0]): return list(test[1:])
  if (len(head) == len(train[0])
      and all(isinstance(v, str) for v in head)): return list(test[1:])
  return list(test)

#-- the two requests ---------------------------------------
def certify(train: list[list], a: list, b: list) -> str:
  """Which of two batches will score better: 'A', 'B', or 'same'
  when the gap is indistinguishable from tasting noise.

  TRAIN is [header, *data]; the goal cells of A and B are never
  read, so brand new batches are fine."""
  m      = _model(train)
  xs, ys = _spread(m, a), _spread(m, b)
  if len(xs) < 2 or len(ys) < 2: return "same"   # nothing to test
  if same(xs, ys, eps=COHEN): return "same"
  ga, gb = guess(train, a), guess(train, b)
  if ga == gb: return "same"
  return "A" if ga > gb else "B"

def accuracy(train: list[list], test: list) -> float:
  """Share of TEST batches whose guessed score rounds to their
  true Quality+.

  TRAIN is [header, *data]; TEST is a list of batches (a repeated
  header row is ignored).  Batches with no score are skipped;
  0.0 if none of them are scored."""
  m, at = (mm := _model(train)), mm.at
  hits = n = 0
  for r in _data(train, test):
    y = r[at] if at < len(r) else "?"
    if y == "?": continue
    n   += 1
    hits += _nearest(guess(train, r)) == _nearest(y)
  return hits / n if n else 0.0

#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)

def eg_step3() -> None:
  "Read -File, split it in half, then answer both questions."
  rows = list(csv(ezr.the.File))
  head, data = rows[0], rows[1:]
  rng   = random.Random(ezr.the.Seed)
  shuf  = rng.sample(data, len(data))
  n     = len(shuf) // 2
  train, test = [head] + shuf[:n], shuf[n:]
  at    = _model(train).at

  print(f"\n# accuracy ({head[at]}): trained on {n}, "
        f"tested on {len(test)}")
  print(f"  within half a point = {say(100*accuracy(train,test))}%")

  tally, right, calls = {"A": 0, "B": 0, "same": 0}, 0, 500
  for _ in range(calls):
    a, b = rng.choice(test), rng.choice(test)
    verdict = certify(train, a, b)
    tally[verdict] += 1
    if verdict != "same" and a[at] != "?" and b[at] != "?":
      truth = ("same" if a[at] == b[at] else
               "A" if a[at] > b[at] else "B")
      right += verdict == truth
  called = tally["A"] + tally["B"]
  print(f"\n# certify: {calls} pairs of unseen batches")
  for k, v in tally.items(): print(f"  {k:>5} = {v}")
  if called:
    print(f"  of the {called} calls made, "
          f"{say(100*right/called)}% matched the panel")

if __name__ == "__main__":
  ezr.main(sys.argv[1:] or ["--step3"], globals())
