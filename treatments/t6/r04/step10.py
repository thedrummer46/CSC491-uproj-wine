#!/usr/bin/env python3 -B
"""
step10.py: two fair comparisons for the winemaker, built on
ezr.py and steps 1-9.

  "Are your picks for the panel any better than just tasting
   batches at random?"
      -> vs_random(rows, label, budget=20)

  "How does your scoring stack up against a standard
   off-the-shelf model?"
      -> vs_baseline(train, test)

Rows arrive as a list of lists: row[0] is the header of column
names (a name ending in `+` is a goal to maximize, `-` a goal to
minimize, anything else is a lab reading), and the rest are
numbers.  For `vs_random` the goal cells start as '?' and `label`
is the panel, exactly as in step5.  For `vs_baseline` TRAIN's
goals are filled in, as in steps 2-3.

Both answers are the same shape: run the thing we built and the
thing we are claiming to beat under identical conditions, collect
a *sample* of outcomes from each, and let step3's honesty check
decide.  Neither returns a number the winemaker has to interpret;
each returns 'better', 'same' or 'worse', where 'same' is a real
answer and not a failure -- it means our method has not earned
the claim on this cellar.

Why a sample, and not one comparison
------------------------------------
step5's `choose` opens with a random warm-up (ezr.acquire spends
`Start` labels before it can steer), so one run is one draw from
a distribution.  A single head-to-head between one `choose` run
and one random grab would be mostly luck: we could win by 30
percentile points on a good seed and lose on a bad one, and the
winemaker would be told whichever we happened to see.  So both
sides are run REPEATS times on different seeds, and the two sets
of outcomes are compared as distributions.

`vs_random` -- the picks
------------------------
The two methods are matched exactly: both get `budget` tastings
on the same rows, and both are scored the same way.  The
challenger is step5.choose (ezr.acquire plus "return the best of
what came back"); the straw man is ezr.grabs, which is ezr's own
random baseline, with `budget` labels taken at random -- the same
comparison step5's demo prints, done enough times to mean
something.

Scoring one run: ezr.ydist of the batch the run picked, over
*both* goals (Quality+ up, Alcohol- down), which is what step5
was asked to optimize.  Two wrinkles make that honest:

  The yardstick is built once, from the fully-labelled rows, and
  both sides are scored against it.  ydist normalizes against a
  table's own columns, so scoring each run against only its own
  20 tasted rows would measure each method against a different
  ruler -- a method whose 20 picks happen to be tightly clustered
  would look good for that alone.  One shared ruler, used only
  for scoring and never shown to either method, removes that.

  The ruler is built from TRAIN's goal cells, which the methods
  see only through `label`.  That is scoring, not leakage: it is
  the winemaker checking afterwards who did better, the same way
  step9's demo scores a prediction after the fact.

Lower ydist is better, so 'better' means our sample of ydists is
*lower* than random's.

`vs_baseline` -- the scoring
----------------------------
The standard off-the-shelf model for "predict a number" is the
mean: predict TRAIN's average Quality+ for every batch, forever.
It is the null model every regression is measured against (an
R-squared of 0 is exactly this model), it needs no fitting beyond
one average, and beating it is the minimum claim step2's tree has
to make.  So that is the baseline.

The sample here is not over seeds -- step2's tree is
deterministic given TRAIN, and so is the mean -- it is over
batches: one paired error per TEST batch, |guess - truth| against
|mean - truth|.  Paired on the same batch, so a batch that is
hard for everybody does not favour either side, and the test is
run on the errors themselves, which is what "more accurate"
means.

Absolute error, not step3's rounded hit rate: a hit rate throws
away how wrong a miss was, and over ~320 batches it is a coarse
statistic to run a test on.  `accuracy` is still the number to
quote a winemaker; error is the number to test with.

Batches whose true score is '?' are dropped -- no truth to be
wrong about, as in step3.accuracy.

The test
--------
ezr.same, the same gate step3 used to call a tasting difference
noise and step6 used to call a reading ordinary: cliff's delta
(is the rank imbalance small?), Kolmogorov-Smirnov (do the two
distributions look alike?), and a Cohen effect size of
step3.NOISE.  All three must call the two samples alike for the
answer to be 'same'.  If they can be told apart, the direction
comes from the means, and in both comparisons lower is better
(a smaller ydist, a smaller error).

Using one gate for both questions matters: the winemaker gets
'better' on the same standard of evidence in both answers.

Cost
----
vs_random is the expensive one.  Each repeat is one ezr.acquire
over the whole cellar plus one ezr.grabs, and step5 widens
acquire's candidate pool to every row, so a repeat on 1279 rows
is ~16 sorts of 1279 rows by a 9-column distance.  REPEATS of
those, twice, is a few million cell comparisons -- a handful of
seconds.  REPEATS is kept at 20 (ezr's own default for this) so
the budget holds with room to spare; on a cellar large enough to
threaten the 90 seconds the pool is the thing that grows, not the
repeat count, and step5 already owns that choice.

vs_baseline is one step2 tree build (cached, so the 320 guesses
share it) plus two passes over TEST: milliseconds.

Both functions put ezr.the back the way they found it (step5's
`_acquire` does the same), and both restore the random state they
were called with, so running a comparison does not shift the
answers a later step would have given.
"""
from typing import Any, Callable

import random

import ezr
import step1
import step2
import step3
import step4  # noqa: F401  (imported for the winemaker's step 4)
import step5
import step6  # noqa: F401  (imported for the winemaker's step 6)
import step7  # noqa: F401  (imported for the winemaker's step 7)
import step8  # noqa: F401  (imported for the winemaker's step 8)
import step9  # noqa: F401  (imported for the winemaker's step 9)
from ezr import NUMS, ORACLE, ROW, ROWS, TBL, Tbl

# How many times is "several"?  Each repeat is one full month of
# tastings for each side, so this is the whole cost of vs_random.
# 20 is ezr's own default for how many train/test splits to run.
REPEATS = ezr.the._defaults.Repeats

# The effect size the comparison has to clear, on top of the rank
# tests ezr.same always runs.  step3's: the same bar we used to
# call two batches indistinguishable.
NOISE = step3.NOISE

# The month, as step5 sets it.
BUDGET = step5.BUDGET


def vs_random(rows: ROWS, label: ORACLE,
              budget: int = BUDGET) -> str:
  """'better', 'same' or 'worse': are our picks better than the
  same number of random tastings?

  Runs step5.choose and ezr.grabs REPEATS times each, scores
  every run by ezr.ydist over both goals, and compares the two
  samples with ezr.same.  Calls LABEL about 2 * REPEATS * BUDGET
  times -- this is the audit, not the month."""
  head, data = step1._split(rows)
  if not data or budget < 1:
    return "same"
  ruler = _ruler(head, data, label)
  if ruler is None:
    return "same"
  ours = _trials(lambda seed: _ourPick(rows, label, budget, seed),
                 ruler)
  theirs = _trials(lambda seed: _randomPick(rows, label, budget,
                                            seed), ruler)
  return _verdict(ours, theirs)


def vs_baseline(train: ROWS, test: ROWS) -> str:
  """'better', 'same' or 'worse': is our guess more accurate on
  TEST than always predicting TRAIN's mean Quality+?

  One paired absolute error per TEST batch for each side, then
  ezr.same on the two sets of errors."""
  model = step2._model(train)
  if model is None:
    return "same"
  tbl, _ = model
  if not tbl.y:
    return "same"
  at = tbl.y[0].at
  flat = _mean(tbl, at)
  if flat is None:
    return "same"
  ours: NUMS = []
  theirs: NUMS = []
  for row in test:
    if row[at] == "?":
      continue              # no truth to be wrong about
    truth = row[at]
    ours.append(abs(step2.guess(train, row) - truth))
    theirs.append(abs(flat - truth))
  if not ours:
    return "same"
  return _verdict(ours, theirs)


#-- the shared verdict -------------------------------------
def _verdict(ours: NUMS, theirs: NUMS) -> str:
  """Our sample against theirs, lower being better in both
  comparisons (a smaller ydist, a smaller error).

  ezr.same is the gate -- cliff's delta, Kolmogorov-Smirnov and
  a Cohen effect size of NOISE -- so 'same' means all three
  tests called the two samples alike.  Only once they can be
  told apart do we read the direction off the means."""
  if len(ours) < 2 or len(theirs) < 2:
    return "same"           # too little evidence for any claim
  if ezr.same(ours, theirs, eps=NOISE):
    return "same"
  a, b = ezr.adds(ours), ezr.adds(theirs)
  if a.mu == b.mu:
    return "same"
  return "better" if a.mu < b.mu else "worse"


#-- the picks, and the ruler they are scored by ------------
def _ruler(head: list[str], data: ROWS,
           label: ORACLE) -> TBL | None:
  """One table, fully labelled, for scoring both sides.

  ezr.ydist reads a row against a table's own column spreads, so
  both methods must be scored against the same table or they are
  measured by different rulers.  The goals come from LABEL -- the
  panel's own scores, read after the fact, the way the winemaker
  would check who did better.  Neither method ever sees this
  table."""
  rows = [label(list(r)) for r in data]
  tbl = Tbl([head] + rows)
  if not tbl.y:
    return None
  # Every goal still '?' means LABEL told us nothing, so there is
  # nothing to score with.
  for col in tbl.y:
    if col.n < 2:
      return None
  return tbl


def _trials(run: Callable[[int], ROW | None], ruler: TBL) -> NUMS:
  """REPEATS runs of one method, scored by the shared ruler.

  Each run gets its own seed, so the two methods see the same
  REPEATS seeds and neither is handed a luckier set.  The random
  state is put back afterwards: an audit should not move the
  answers a later step would give."""
  state = random.getstate()
  out: NUMS = []
  try:
    for i in range(REPEATS):
      row = run(ezr.the.Seed + i)
      if row is not None:
        out.append(ezr.ydist(ruler, row))
  finally:
    random.setstate(state)
  return out


def _ourPick(rows: ROWS, label: ORACLE, budget: int,
             seed: int) -> ROW | None:
  "One month spent our way: step5.choose, on a blinded cellar."
  random.seed(seed)
  blind, oracle = _blind(rows, label)
  return step5.choose(blind, oracle, budget)


def _randomPick(rows: ROWS, label: ORACLE, budget: int,
                seed: int) -> ROW | None:
  """One month spent at random: ezr.grabs, ezr's own straw man.

  Same budget, same rows, and the same "return the best of what
  came back" that step5.choose does -- scored, as there, against
  a table of only the rows this run actually tasted, since the
  untasted '?' goals would tell ezr.norm nothing."""
  random.seed(seed)
  blind, oracle = _blind(rows, label)
  head, data = step1._split(blind)
  if not data:
    return None
  tbl = Tbl([head] + data)
  keep = ezr.the.Stop
  ezr.the.Stop = budget
  try:
    tasted = ezr.grabs(tbl, budget, oracle)
  finally:
    ezr.the.Stop = keep
  if not tasted:
    return None
  lab = ezr.clone(tbl, tasted)
  return min(tasted, key=lambda r: ezr.ydist(lab, r))


def _blind(rows: ROWS, label: ORACLE) -> tuple[ROWS, ORACLE]:
  """Fresh copies of the rows, plus an oracle that labels them.

  Each repeat needs its own rows: LABEL fills a row's goal cells
  in place (that is how step5's world works), so a second run
  over the same row objects would find the first run's tastings
  already done and would be comparing a different, easier
  problem.  Copying is the only way to give both methods the
  same blank month, REPEATS times over."""
  head, data = step1._split(rows)
  fresh = [list(r) for r in data]
  return [head] + fresh, label


#-- the off-the-shelf model --------------------------------
def _mean(tbl: TBL, at: int) -> float | None:
  """TRAIN's mean Quality+: the standard model to beat.

  Already kept by ezr.add as the table was built, so it costs
  nothing to read -- but only if the column saw real numbers."""
  col = tbl.cols.get(at)
  if col is None or col.n < 1:
    return None
  mu = ezr.mid(col)
  return None if mu == "?" else float(mu)


#-- demo ---------------------------------------------------
def _demo(file: str) -> None:
  "Read FILE, then audit both claims against it."
  import time
  rows = list(ezr.csv(file))
  head, data = step1._split(rows)

  print("\n# are our picks better than random?")
  blind, label, spent = step5._blinded(rows)
  t0 = time.time()
  said = vs_random(blind, label, BUDGET)
  print(f"  {said} ({REPEATS} runs each, {spent()} tastings, "
        f"{ezr.say(time.time()-t0)} secs)")
  # The same two samples again, to show what the test saw.
  ruler = Tbl([head] + data)
  ours = _trials(lambda s: _ourPick(blind, label, BUDGET, s), ruler)
  theirs = _trials(lambda s: _randomPick(blind, label, BUDGET, s),
                   ruler)
  a, b = ezr.adds(ours), ezr.adds(theirs)
  print(f"  {'ydist (lower is better)':<26} {'mean':>7} {'sd':>7}")
  print(f"  {'ours':<26} {ezr.say(a.mu):>7} {ezr.say(ezr.div(a)):>7}")
  print(f"  {'random':<26} {ezr.say(b.mu):>7} {ezr.say(ezr.div(b)):>7}")

  print("\n# does our scoring beat predicting the mean?")
  random.seed(ezr.the.Seed)
  shuffled = random.sample(data, len(data))
  n = len(shuffled) // 2
  train, test = [head] + shuffled[:n], shuffled[n:]
  t0 = time.time()
  said = vs_baseline(train, test)
  print(f"  {said} ({len(test)} unseen batches, "
        f"{ezr.say(time.time()-t0)} secs)")
  tbl = Tbl(train)
  at = tbl.y[0].at
  flat = _mean(tbl, at)
  err: Any = ezr.Num()
  base: Any = ezr.Num()
  for row in test:
    if row[at] == "?":
      continue
    ezr.add(err, abs(step2.guess(train, row) - row[at]))
    ezr.add(base, abs(flat - row[at]))
  print(f"  {'mean error':<26} {'ours':>7} {'theirs':>7}")
  print(f"  {'':<26} {ezr.say(err.mu):>7} {ezr.say(base.mu):>7}")
  print(f"  predicting the mean would say {ezr.say(flat)} every time")
  print(f"  our accuracy at the panel's grain: "
        f"{ezr.say(100*step3.accuracy(train, test))}%")


if __name__ == "__main__":
  import sys
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
