#!/usr/bin/env python3 -B
"""
step3.py: two more answers for the winemaker, built on ezr.py
and step2.py.

  "When you say batch A will beat batch B, tell me whether
   that's a real difference or just tasting noise."
      -> certify(train, a, b)  -> 'A', 'B' or 'same'

  "How often are your score estimates right on batches you've
   never seen before?"
      -> accuracy(train, test) -> share of hits, 0..1

Rows arrive as lists: row[0] of TRAIN is the header of strings,
the rest are numbers.  `a` and `b` are single rows.  `test` may
be bare data rows or may carry its own header row; we look at
the first row and skip it if it is all strings.

Three decisions shape this file.

1. ONE MODEL, REUSED.  step2 already answers "what will this
   batch score?" with a bag of regression trees over the lab
   readings, cached on the identity of the train rows.  step3
   asks nothing new about the wine, only about how much to trust
   that answer, so it builds no second model: `certify` and
   `accuracy` both go through step2's cache.  500 certify calls
   and 320 accuracy calls on one train/test split therefore pay
   for exactly one bag -- a second or two -- and after that each
   call is a few walks down short trees.  Well inside 90s.

2. WHAT "NOISE" MEANS HERE.  A panel score is not a measurement
   of the lab sheet; two batches with near-identical readings
   still come back a point apart, because tasting is noisy.  The
   bag already holds a picture of that scatter: the leaf a batch
   falls into is the set of past batches its lab sheet says it
   resembles, and those batches' actual scores are a SAMPLE of
   what a panel does to wine that looks like this.  Pool that
   sample across the trees in the bag and we have, for each of A
   and B, a distribution rather than a number.

   So a winner is only named when two gates both open:

     * the headline gap -- the very numbers `guess` reports --
       must exceed GRAIN, half a panel point.  Below that the
       two batches round to the same score, so claiming a winner
       would contradict the answer accuracy is scored on.
     * the two samples must look genuinely far apart, by ezr's
       effect-size tests: cliff's delta (is one sample's rank
       advantage over the other big?) and Cohen's d (is the mean
       gap big next to the within-lookalike scatter?).

   Fail either gate and the honest answer is 'same'.  Direction
   comes from the headline guesses, never from the pooled means,
   so certify and accuracy can never tell opposite stories.

3. WHY NOT ks.  ezr.same chains cliffs, ks and cohen.  cliffs
   and cohen ask "how big is the gap" -- answers that do not
   move with sample size.  ks asks "could these two samples come
   from one distribution", and it sharpens as n grows.  Our n is
   partly fake: bagging resamples, so the same past batch can
   appear in many leaves and be counted many times over.  ks on
   that pooled pile would call almost every pair different.  The
   winemaker asked whether a difference is REAL, not whether it
   is detectable given unlimited batches, so we keep the two
   effect-size tests and drop the significance test.

Cost: per pair, 2 bag walks plus two sorts of a few dozen
scores.  Leaf score lists are cached on the leaf the first time
they are needed, so 500 pairs is milliseconds.
"""
# pylint: disable=bad-indentation,invalid-name
# pylint: disable=multiple-statements,protected-access

import random
import sys
import time

import ezr
import step2
from ezr import adds, cliffs, cohen, leaf, say
from step2 import guess

#-- knobs --------------------------------------------------
GRAIN  = 0.5     # half a panel point: below this, one score
CLIFF  = 0.197   # cliff's delta: rank gap this small = noise
EFFECT = 0.35    # cohen's d: mean gap this small = noise
PAIRS  = 500     # demo only: how many pairs to certify


#-- plumbing -----------------------------------------------
def _model(train: list[list]) -> step2.Model:
  "step2's cached model: one build per train/test split."
  return step2._model(train)


def _data(rows: list[list]) -> list[list]:
  "Drop a header row, if TEST brought one along."
  if rows and all(isinstance(v, str) for v in rows[0]):
    return rows[1:]
  return rows


def _round(x: float) -> int:
  "Nearest whole score, halves up (round() would bank them)."
  return int(x + 0.5) if x >= 0 else -int(-x + 0.5)


def _sample(m: step2.Model, row: list) -> list:
  """Scores earned by ROW's lookalikes, pooled over the bag.

  One tree sends ROW to one leaf; that leaf's past batches are
  the lookalikes, and their panel scores are the sample.  Cached
  on the leaf, since 500 pairs revisit the same few leaves."""
  out = []
  for t in m.trees:
    z = leaf(t, row)
    if "ys" not in z:
      z.ys = [r[m.at] for r in z.rows if r[m.at] != "?"]
    out += z.ys
  return out


#-- the two answers ----------------------------------------
def certify(train: list[list], a: list, b: list) -> str:
  """'A', 'B', or 'same' if the gap is just tasting noise.

  Reads only the lab readings of A and B; whatever scores they
  happen to be carrying are ignored, so this is a fair verdict
  on batches the panel has not sat for yet."""
  if not train or len(train) < 2: return "same"
  m = _model(train)
  ga, gb = guess(train, a), guess(train, b)
  # gate 1: anything under half a point rounds to one score
  if abs(ga - gb) <= GRAIN: return "same"
  # gate 2: do the lookalikes really score that far apart?
  xs, ys = sorted(_sample(m, a)), sorted(_sample(m, b))
  if xs and ys:
    if (cliffs(xs, ys, d=CLIFF)
        and cohen(xs, ys, d=EFFECT, eps=GRAIN)): return "same"
  else:
    return "same"            # no bag, no evidence, no claim
  return "A" if ga > gb else "B" if gb > ga else "same"


def accuracy(train: list[list], test: list[list]) -> float:
  """Share of TEST batches whose guessed score rounds to the
  true Quality+.  0..1; 0.0 if nothing in TEST is scored.

  TEST rows may carry a header; unscored rows ("?") are skipped,
  since they cannot be right or wrong."""
  if not train or len(train) < 2 or not test: return 0.0
  m   = _model(train)
  at  = m.at
  hit = n = 0
  for r in _data(test):
    if at >= len(r) or r[at] == "?": continue
    n  += 1
    hit += _round(guess(train, r)) == _round(r[at])
  return hit / n if n else 0.0


#-- demo ---------------------------------------------------
def report(rows: list[list]) -> None:
  "Train on half; score the guesses, then certify PAIRS pairs."
  names = rows[0]
  data  = random.sample(rows[1:], len(rows) - 1)
  n     = len(data) // 2
  train, test = [names] + data[:n], data[n:]
  t0    = time.perf_counter()
  at    = _model(train).at

  print(f"\n# how often a guess is right ({len(test)} unseen "
        f"batches, {len(train)-1} train)")
  acc  = accuracy(train, test)
  mu   = adds(r[at] for r in train[1:] if r[at] != "?").mu
  dumb = adds(float(_round(mu) == _round(r[at])) for r in test
              if r[at] != "?").mu
  print(f"  rounds to the true {names[at]}   "
        f"{100*acc:.1f}%")
  print(f"  always say {say(_round(mu))}            "
        f"       {100*dumb:.1f}%   (the straw man)")

  print(f"\n# certifying {PAIRS} pairs of unseen batches")
  scored = [r for r in test if r[at] != "?"]
  tally  = dict(right=0, hedged=0, cried=0, flipped=0)
  for _ in range(PAIRS):
    a, b = random.choice(scored), random.choice(scored)
    qa, qb = a[at], b[at]
    # the panel's own verdict, read at the panel's own grain
    truth = ("same" if abs(qa - qb) < 1 else
             "A" if qa > qb else "B")
    said  = certify(train, a, b)
    if   said == truth : tally["right"]   += 1
    elif said == "same": tally["hedged"]  += 1
    elif truth == "same": tally["cried"]  += 1
    else                : tally["flipped"] += 1
  print(f"  agreed with the panel        "
        f"{tally['right']:>4}")
  print(f"  called a real gap noise      "
        f"{tally['hedged']:>4}   (cautious)")
  print(f"  called noise a real gap      "
        f"{tally['cried']:>4}   (overclaimed)")
  print(f"  named the wrong winner       "
        f"{tally['flipped']:>4}   (the costly one)")
  print(f"\n  all of the above took {time.perf_counter()-t0:.1f}s "
        f"(budget: 90s)")


def main(args: list[str]) -> None:
  "step3.py [csvfile]"
  file = args[0] if args else ezr.the.File
  random.seed(ezr.the.Seed)
  report(list(ezr.csv(file)))


if __name__ == "__main__":
  main(sys.argv[1:])
