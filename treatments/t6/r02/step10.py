#!/usr/bin/env python3 -B
"""
step10.py: the winemaker asks for the receipts.

  vs_random(rows, label, budget=20)
      -> 'better', 'same' or 'worse': are step5.choose's picks for the
         panel better than the same number of batches taken at random?
  vs_baseline(train, test)
      -> 'better', 'same' or 'worse': is step3.guess more accurate on
         TEST than always predicting the mean Quality+ of TRAIN?

Shapes are the earlier steps'.  `rows` is step5's: [header, *numeric_rows]
with every goal cell blank until the panel tastes that batch, and `label`
is the panel (one call, one tasting).  `train` and `test` are step3's:
[header, *numeric_rows] with the goals filled in.

Both questions are the same question -- "is this thing actually working?"
-- and both have the same wrong answer: run it once, run the straw man
once, and announce whichever number came out ahead.  One run of each
tells you nothing.  ezr already knows the right way to settle it, so
this step is mostly careful bookkeeping around `ezr.same`.

How vs_random works, and why:

* The straw man is ezr's own: `grabs` spends the identical budget on
  `random.sample`.  We do not write a rival to it; it is already there,
  one line, and using it keeps the comparison honest.

* REPEATS times, we hand `budget` tastings to step5.choose and `budget`
  tastings to ezr.grabs, each on its own seed, and keep what each arm
  sent to the panel.  A trial's score is the best `ydist` among the
  batches that arm tasted -- the thing the winemaker actually gets to
  bottle, for both arms, measured the same way.

* The yardstick is pooled.  `ydist` normalizes each goal by the spread
  of the table it is given, so scoring each trial against its own
  labels would put every trial on a different scale.  Instead every
  labelled batch from every trial goes into one reference table, built
  once at the end, and all trials are read off that.  Nothing but
  tasted batches is ever used: the panel's scores are the only scale
  for "high Quality, low Alcohol" that we are allowed to know.

* Between arms, and between repeats, the goal cells are put back the
  way we found them (`_blinder`).  A panel that fills cells in place --
  step5._hide's does -- would otherwise leave repeat 2 looking at
  repeat 1's answers, and the second arm hunting with the first arm's
  knowledge.  We snapshot what each arm tasted before restoring, so no
  evidence is lost.

* The verdict is `ezr.same`: cliff's delta, Kolmogorov-Smirnov and a
  cohen effect size.  If those three cannot tell the two samples of
  trial scores apart, the gap is luck and the answer is 'same'.  Only
  then does the direction of the means decide 'better' or 'worse'
  (lower ydist is better: it is distance from the ideal corner).

How vs_baseline works, and why:

* The off-the-shelf model to beat is the one every statistician starts
  with: predict the mean of the train scores, every time.  It is the
  straw man step2 and step4 already print, and on a tight column like
  Quality+ it is a genuinely hard target to beat.

* The errors here are *paired* -- both models are marked on the same
  held-out batch -- so the test is a paired one: bootstrap the mean of
  the per-batch error differences and look at the 95% interval.  If it
  straddles zero, the two models are indistinguishable.  This is the
  right test for this data; `ezr.same`'s three are built for
  independent samples (which is exactly what vs_random has) and would
  throw away the pairing.

* A winner also has to be worth having, so `ezr.cohen` is used as a
  floor: a difference under EFFECT pooled standard deviations of the
  errors is reported as 'same' however consistent it is.  Being
  reliably 0.01 points better is not better.

Cost: vs_baseline is one step3 fit (cached on the identity of `train`,
as in steps 2, 3, 6, 7, 8 and 9), one guess per test batch, and BOOTS
resamples -- a few seconds.  vs_random is REPEATS rounds of step5.choose
(each ~16 sorts of the table by two xdist calls) plus REPEATS cheap
random draws.  It also watches the clock: once MIN_REPEATS trials are in
and SECS have gone, it stops and decides on what it has.  One
train/test split, both answers, lands well inside the 90s budget.
"""
# pylint: disable=invalid-name,protected-access

from typing import Any, Callable
import random
import time

import ezr
from ezr import Tbl, cohen, o, same, say, the, ydist
import step1
import step2
import step3
import step5

type ATOM = ezr.ATOM
type ROW = ezr.ROW
type ROWS = ezr.ROWS
type ORACLE = Callable[[ROW], ROW]

_split = step1._split          # header off the top
_known = step2._known          # is this cell a real number?
_target = step2._target        # which column does the panel fill in?

#-- knobs --------------------------------------------------
BUDGET = step5.BUDGET   # tastings per trial (step5's month: 20)
REPEATS = 20            # trials per arm, if the clock allows
MIN_REPEATS = 5         # ...and never decide on fewer than this
SECS = 40.0             # vs_random: stop starting new trials after this
EPS = 0.35              # cliffs+ks+cohen: the smallest real effect
EFFECT = 0.10           # vs_baseline: errors must differ by this much
BOOTS = 512             # paired bootstrap: resamples
CONF = 0.95             # ...and its interval

LAST = o(rand=None, base=None)   # the evidence, kept for the demo


#-- small helpers ------------------------------------------
def _goals(names: list[Any]) -> list[int]:
  "The columns the panel fills in."
  return [at for at, s in enumerate(names)
          if s and str(s)[-1] in "+-!"]


def _mean(vs: list[float]) -> float:
  "Mean, or 0 for nothing."
  return sum(vs) / len(vs) if vs else 0.0


def _median(vs: list[float]) -> float:
  "The middle score of a trial run."
  return float(step1._median(list(vs))) if vs else 0.0


def _scored(row: ROW, goals: list[int]) -> bool:
  "Has the panel filled in every goal cell of this batch?"
  return all(_known(row, at) for at in goals)


def _blinder(rows: ROWS) -> tuple[list[int], Callable[[], None]]:
  """Remember every goal cell, and hand back a way to put it back.

  A panel that writes into the row we gave it (step5._hide's does)
  would leave the next trial reading the last trial's answers.  We
  snapshot what each arm tasted before calling this, so restoring
  costs us no evidence.
  """
  names, data = _split(rows)
  goals = _goals(names)
  kept = [(r, [r[at] if at < len(r) else "?" for at in goals])
          for r in data]

  def restore() -> None:
    for r, vs in kept:
      for at, v in zip(goals, vs):
        if at < len(r): r[at] = v

  return goals, restore


#-- the two tests ------------------------------------------
def _call(xs: list[float], ys: list[float],
          eps: float = EPS) -> str:
  """Lower is better.  'same' when the three tests cannot tell XS from YS.

  cliff's delta, Kolmogorov-Smirnov and a cohen effect size, straight
  from ezr.  Only once they agree the samples differ does the
  direction of the means get to speak.
  """
  if len(xs) < 2 or len(ys) < 2: return "same"
  if same(xs, ys, eps=eps): return "same"
  return "better" if _mean(xs) < _mean(ys) else "worse"


def _paired(xs: list[float], ys: list[float],
            boots: int = BOOTS) -> tuple[float, float, float]:
  """Bootstrap the mean of the per-batch differences XS-YS.

  Returns (the mean, the low end of the CONF interval, the high end).
  Paired, because both models were marked on the same batches.
  """
  d = [a - b for a, b in zip(xs, ys)]
  n = len(d)
  if n < 2: return 0.0, 0.0, 0.0
  rnd = random.Random(the.Seed)     # our own stream: leave `random` be
  mus = []
  for _ in range(boots):
    mus.append(sum(d[rnd.randrange(n)] for _ in range(n)) / n)
  mus.sort()
  lo = mus[int((1 - CONF) / 2 * (boots - 1))]
  hi = mus[min(boots - 1, int((1 + CONF) / 2 * (boots - 1)))]
  return sum(d) / n, lo, hi


#-- request 1: better than tasting at random? --------------
def _marks(names: list[Any], goals: list[int],
           mine: list[ROWS], theirs: list[ROWS]) -> tuple[list, list]:
  """Score every trial's picks on one pooled yardstick.

  `ydist` scales each goal by the table it is handed, so all the
  trials of both arms are read off one reference table built from
  every batch either arm had tasted -- and from nothing else.
  """
  pool = [r for trial in mine + theirs for r in trial
          if _scored(r, goals)]
  if len(pool) < 2: return [], []
  ref = Tbl([names] + pool)

  def best(trial: ROWS) -> Any:
    vs = [ydist(ref, r) for r in trial if _scored(r, goals)]
    return min(vs) if vs else None

  xs = [v for v in map(best, mine) if v is not None]
  ys = [v for v in map(best, theirs) if v is not None]
  return xs, ys


def vs_random(rows: ROWS, label: ORACLE = step5.label,
              budget: int = BUDGET) -> str:
  """Are step5.choose's picks better than BUDGET random tastings?

  Both arms are run REPEATS times on BUDGET tastings each, scored on
  one pooled yardstick (the best `ydist` among the batches that arm
  sent to the panel), and compared with ezr.same.  'same' means the
  gap between the two is inside the luck of the draw.
  """
  names, data = _split(rows)
  if not names or not data or budget < 1: return "same"
  goals, restore = _blinder(rows)
  if not goals: return "same"
  tbl = Tbl(rows)                     # grabs only wants tbl.rows
  mine: list[ROWS] = []
  theirs: list[ROWS] = []
  t0 = time.time()
  for i in range(REPEATS):
    random.seed(the.Seed + i)         # our arm: a fresh hunt
    tell, got = step5._counter(label, budget)
    try: step5.choose(rows, tell, budget)
    except step5._Spent: pass         # the diary already has the rows
    mine.append([list(r) for r in got.order])
    restore()

    random.seed(the.Seed + 7919 * (i + 1))   # their arm: a fresh draw
    tell, got = step5._counter(label, budget)
    try: ezr.grabs(tbl, budget, tell)
    except step5._Spent: pass
    theirs.append([list(r) for r in got.order])
    restore()

    if i + 1 >= MIN_REPEATS and time.time() - t0 > SECS: break
  xs, ys = _marks(names, goals, mine, theirs)
  LAST.rand = o(xs=xs, ys=ys, trials=len(xs), budget=budget,
                secs=time.time() - t0)
  return _call(xs, ys)


#-- request 2: better than the off-the-shelf model? --------
def vs_baseline(train: ROWS, test: ROWS) -> str:
  """Is step3.guess more accurate on TEST than always-the-mean?

  The baseline predicts the mean Quality+ of TRAIN for every batch.
  We mark both on the same held-out batches, then test the paired
  per-batch error differences: if the bootstrap interval straddles
  zero, or the gap is under EFFECT pooled sds, the answer is 'same'.
  """
  names, data = _split(train)
  if not names: return "same"
  at = _target(names)
  tr = [r for r in data if _known(r, at)]
  te = [r for r in step3._data(test) if _known(r, at)]
  if not tr or len(te) < 2: return "same"
  mu = _mean([r[at] for r in tr])
  errs = [abs(step3.guess(train, r) - r[at]) for r in te]
  flat = [abs(mu - r[at]) for r in te]
  d, lo, hi = _paired(errs, flat)
  small = cohen(errs, flat, d=EFFECT)
  LAST.base = o(n=len(te), mu=mu, mae=_mean(errs), flat=_mean(flat),
                d=d, lo=lo, hi=hi, small=small,
                wins=sum(a < b for a, b in zip(errs, flat)),
                ties=sum(a == b for a, b in zip(errs, flat)))
  if lo <= 0 <= hi: return "same"     # the interval includes "no gap"
  if small: return "same"             # real, but too small to matter
  return "better" if d < 0 else "worse"


#-- demo ---------------------------------------------------
def _place(ys: list[float], d: float) -> float:
  "Percent of the cellar that beats a ydist of D.  0 is the best wine."
  return 100.0 * sum(1 for y in ys if y < d) / len(ys) if ys else 0.0


def _show_random(rows: ROWS, budget: int) -> None:
  "Question 1, out loud."
  names, data = _split(rows)
  blind, panel = step5._hide(rows)
  t0 = time.time()
  verdict = vs_random(blind, panel, budget)
  t1 = time.time()
  got = LAST.rand
  print(f"\n# are our picks better than {budget} random tastings?")
  if not got or got.trials < 2:
    return print("  not enough trials to say")
  full = Tbl(rows)                    # truth, for reporting only
  ys = sorted(ydist(full, r) for r in data)
  print(f"  {got.trials} trials each, {budget} tastings per trial, "
        f"{say(t1 - t0)}s")
  print("  ydist of each trial's best batch (0 = the ideal corner)")
  for tag, vs in (("choose (ours)", got.xs), ("random", got.ys)):
    print(f"    {tag:<14} mean {say(_mean(vs),3)}  "
          f"median {say(_median(vs),3)}  "
          f"best {say(min(vs),3)}  worst {say(max(vs),3)}")
  wins = sum(a < b for a, b in zip(got.xs, got.ys))
  print(f"  trials where ours won : {wins} of "
        f"{min(len(got.xs), len(got.ys))}")
  print(f"  cliffs+ks+cohen       : {verdict}")
  print(f"  for scale, the whole cellar: best ydist {say(ys[0],3)}, "
        f"median {say(ys[len(ys)//2],3)}")
  print(f"\n  vs_random(...) -> '{verdict}'")


def _show_baseline(rows: ROWS) -> None:
  "Question 2, out loud."
  names, data = _split(rows)
  at = _target(names)
  shuffled = random.sample(data, len(data))
  n = len(shuffled) // 2
  train = [names] + shuffled[:n]
  test = [r for r in shuffled[n:] if _known(r, at)]
  if not test: return print("\n# not enough batches")
  t0 = time.time()
  verdict = vs_baseline(train, test)
  t1 = time.time()
  got = LAST.base
  print(f"\n# is our scoring better than always-the-mean?")
  print(f"  {got.n} held-out batches, {say(t1 - t0)}s")
  print(f"  guess mae           : {say(got.mae,3)}")
  print(f"  always-{say(got.mu,2)} mae      : {say(got.flat,3)}")
  print(f"  mean paired gap     : {say(got.d,3)} "
        f"({say(CONF*100,0)}% CI {say(got.lo,3)} .. {say(got.hi,3)})")
  print(f"  batches we beat it on: {got.wins} "
        f"(ties {got.ties}) of {got.n}")
  print(f"  gap under {say(EFFECT,2)} sds  : {got.small}")
  print(f"\n  vs_baseline(...) -> '{verdict}'")


def _report(rows: ROWS, budget: int = BUDGET) -> None:
  "Both receipts, one train/test split."
  names, data = _split(rows)
  print(f"\n# {len(data)} batches, goals: "
        f"{', '.join(str(s) for s in names if str(s)[-1] in '+-!')}")
  t0 = time.time()
  _show_random(rows, budget)
  _show_baseline(rows)
  print(f"\n  (both answers, start to finish: {say(time.time()-t0)}s)")


def main(args: list[str]) -> None:
  "Read a CSV (default: ezr's -File) and answer both requests."
  rows = list(ezr.csv(args[0] if args else the.File))
  random.seed(the.Seed)
  _report(rows)


if __name__ == "__main__":
  import sys
  main(sys.argv[1:])
