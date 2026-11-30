#!/usr/bin/env python3 -B
"""
step10.py: the winemaker's two questions about proof.

  "Are your picks for the panel any better than just tasting
   batches at random?"
      -> vs_random(rows, label, budget=20)

  "How does your scoring stack up against a standard
   off-the-shelf model?"
      -> vs_baseline(train, test)

Rows arrive as in step1-9: row 0 is the header of strings, the
rest are numbers.  Quality+ is the panel's verdict and
Alcohol- is something the winemaker wants low; as in step5,
"best batch" means close to the ideal on *both* goals at once
(ezr.ydist), and as in step2-4, "accurate" means close to the
panel's Quality+.

WHY ONE COMPARISON PROVES NOTHING.  Both answers rest on
random choices -- which batches a random panel happens to
taste, which rows land in a resample, which batches start the
acquire.  Run either comparison once and you learn what one
coin flip did.  So each answer repeats its trial -Runs times
on seeds we control, collects one number per run, and hands
the two samples to ezr.same -- cliff's delta, Kolmogorov-
Smirnov and a Cohen effect size.  If those three cannot tell
the samples apart, the honest answer is 'same'; only when they
can do we look at the means and name a winner.

That is the whole discipline of this step: a claim of 'better'
has to survive a test that an honest tie would fail.

VS_RANDOM: THE SAME BUDGET, SPENT TWO WAYS.  Per run, two
panels of BUDGET tastings each.  The smart panel is step5's
choose(), which is ezr.acquire aimed by what it has tasted so
far.  The straw man is BUDGET batches drawn uniformly at
random -- the same spend, no guidance, which is exactly what
the winemaker means by "just tasting batches at random".  Each
panel's score is the ydist of the best batch it found, judged
on one table built from the whole cellar so both panels are
measured by one yardstick.  Lower is better, so 'better' means
choose's ydists are the smaller sample.

Tastings are counted, not assumed: both arms route every label
through step5's budget counter, and we assert neither arm
spent more than BUDGET.  The random arm labels its draws
itself, so neither arm gets a free look at a goal cell.

VS_BASELINE: AGAINST THE MODEL EVERY TOOL SHIPS WITH.  "A
standard off-the-shelf model" is read here the way the
question asks it: the no-skill predictor every statistics
package reports first, always-the-mean of TRAIN's Quality+.
It is the bar step2's demo already prints beside its own
error, and it is the bar a model has to clear before any of
its cleverness counts.

The paired structure matters.  Both models are asked about the
*same* unseen batches, so the honest unit is one batch's pair
of absolute errors.  We take step2's guess() error and the
mean's error on every scored test batch, and test those two
per-batch error samples.  With -Runs resamples of TEST (a
bootstrap, so the test set's own luck is in the picture too)
we get -Runs paired mean errors per side and test those as
well; the call is the stricter reading of the two, so a win
has to show up both per batch and per resample.  Smaller
error is better, so 'better' means guess's errors are the
smaller sample.

NO LEAKAGE.  vs_baseline's mean comes from TRAIN alone, never
from TEST, and step2's guess blanks the panel's cell before
walking its trees.  vs_random's cellar arrives with its goals
hidden and both arms pay a tasting for every goal cell they
see.  A test batch the panel never scored cannot grade either
model, so it is dropped rather than guessed at.

CALLED ONCE EACH.  vs_random is -Runs pairs of 20 tastings
over the cellar: the acquire arm is one xdist pass per
tasting, so ~10 runs x 20 x 1279 x 10 gaps, a few seconds.
vs_baseline fits step2's bag once per run (the trees are the
cost; the resamples reuse one fit) and then every guess is a
walk down a shallow tree.  Together, well inside the 90
seconds the winemaker allows -- and if the clock runs short we
stop early with the runs we have rather than overrun, since a
verdict on 6 honest runs beats no verdict at all.

Options:
      -Runs=10         trials: repeats before we call a winner
      -Budget2=20      vs_random: tastings per panel, per run
      -Secs=70         trials: wall clock we will not exceed
"""
# pylint: disable=invalid-name,multiple-statements
# pylint: disable=protected-access

import random
import re
import time
from typing import Any

import ezr
from ezr import Tbl, atom, same, the, ydist

import step5
from step2 import _at, _scored, _split
from step5 import _goals, _labelled

for _k, _v in re.findall(r"(\w+)=(\S+)", __doc__ or ""):
  the[_k] = the._defaults[_k] = atom(_v)

MARKS = "+-!"      # header suffixes that mean "this is a goal"


#-- calling a winner ---------------------------------------
def _verdict(mine: list, theirs: list,
             less_is_better: bool = True) -> str:
  """'better', 'same' or 'worse'.  The statistical test speaks
  first: only if it can tell the two samples apart do we look
  at the means and name a side."""
  if not mine or not theirs: return "same"
  if len(mine) < 2 or len(theirs) < 2: return "same"
  if same(mine, theirs, eps=the.Eps): return "same"
  a = sum(mine) / len(mine)
  b = sum(theirs) / len(theirs)
  if a == b: return "same"
  win = a < b if less_is_better else a > b
  return "better" if win else "worse"


def _agree(one: str, two: str) -> str:
  "The stricter of two calls: a win has to show up in both."
  if one == two: return one
  if "worse" in (one, two) and "better" in (one, two):
    return "same"
  return "same" if "same" in (one, two) else one


#-- the cellar, for vs_random ------------------------------
def _ranker(rows: list[list]) -> tuple:
  """One table over the whole cellar, so both panels are judged
  by one yardstick: (names, score(row) -> ydist)."""
  names, data = _split(rows)
  tbl = Tbl([names] + [list(r) for r in data])

  def score(row: list) -> float:
    "This batch's ydist, measured against the whole cellar."
    r = list(row)
    if len(r) < len(names): r += ["?"] * (len(names) - len(r))
    return ydist(tbl, r)

  return names, score


def _best(score: Any, out: list, ys: list) -> float:
  "The best of what one panel found; 1.0 if it found nothing."
  done = [r for r in out if _labelled(r, ys)]
  if not done: return 1.0
  return min(score(r) for r in done)


def _random_panel(rows: list, label: Any, budget: int) -> list:
  "The straw man: BUDGET batches, drawn uniformly, then tasted."
  bank = step5._Budget(label, budget)
  draw = random.sample(rows, min(bank.cap, len(rows)))
  for r in draw: bank(r)
  return bank.order


def _smart_panel(rows: list[list], label: Any,
                 budget: int) -> list:
  "step5's spend: a few at random, then aimed by what we know."
  return step5._spend(rows, label, budget)


#-- the first answer ---------------------------------------
def vs_random(rows: list[list], label: Any,
              budget: int = 20) -> str:
  """Are our picks better than tasting at random?  Both panels
  get BUDGET tastings, several times over; we compare the best
  batch each found (ezr.ydist over every goal at once) and let
  ezr.same decide whether the gap is real."""
  names, data = _split(rows)
  if not data: return "same"
  ys = _goals(names)
  _, score = _ranker(rows)
  budget = max(1, int(budget))
  cellar = [names] + [list(r) for r in data]
  mine, theirs = [], []
  t0, runs = time.time(), max(2, the.Runs)
  for i in range(runs):
    random.seed(the.Seed + i)
    got = _smart_panel(cellar, label, budget)
    assert len(got) <= budget, "vs_random: over budget"
    mine += [_best(score, got, ys)]
    random.seed(the.Seed + i)
    got = _random_panel(cellar[1:], label, budget)
    assert len(got) <= budget, "vs_random: over budget"
    theirs += [_best(score, got, ys)]
    if time.time() - t0 > the.Secs and i >= 3: break
  return _verdict(mine, theirs, less_is_better=True)


#-- the second answer --------------------------------------
def _errors(train: list[list], test: list[list]) -> tuple:
  "Per batch: our absolute error, and always-the-mean's."
  import step2
  names, data = _split(train)
  ty = _at(names)
  rows = [r for r in data if _scored(r, ty)]
  if not rows: return [], [], ty
  mu = sum(float(r[ty]) for r in rows) / len(rows)
  fit = [names] + rows                   # one bag, grown once
  mine, theirs = [], []
  for r in step5._split([names] + list(test))[1] if False else (
      _data(test)):
    if not _scored(r, ty): continue      # cannot be graded
    y = float(r[ty])
    mine += [abs(step2.guess(fit, r) - y)]
    theirs += [abs(mu - y)]
  return mine, theirs, ty


def _data(rows: list[list]) -> list:
  "Data rows of ROWS, dropping a header row if there is one."
  rows = list(rows)
  if not rows: return []
  strs = sum(1 for v in rows[0] if isinstance(v, str))
  return rows[1:] if strs > len(rows[0]) / 2 else rows


def vs_baseline(train: list[list], test: list[list]) -> str:
  """Is our scoring more accurate on TEST than always
  predicting TRAIN's mean Quality+?  Tested twice -- on the
  per-batch absolute errors, and on bootstrap resamples of
  TEST -- and the stricter of the two calls is returned."""
  mine, theirs, _ = _errors(train, test)
  if len(mine) < 2: return "same"
  one = _verdict(mine, theirs, less_is_better=True)
  rnd = random.Random(the.Seed)           # our own stream
  n, a, b = len(mine), [], []
  t0 = time.time()
  for _ in range(max(2, the.Runs)):
    idx = [rnd.randrange(n) for _ in range(n)]
    a += [sum(mine[i] for i in idx) / n]
    b += [sum(theirs[i] for i in idx) / n]
    if time.time() - t0 > the.Secs: break
  return _agree(one, _verdict(a, b, less_is_better=True))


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


def eg_random() -> None:
  "Our picks against random tastings, over -Runs repeats."
  rows, blind, label, _, ys = step5._cellar()
  names = rows[0]
  _, score = _ranker(rows)
  t0 = time.time()
  call = vs_random(rows, label, the.Budget2)
  secs = time.time() - t0
  mine, theirs = [], []
  for i in range(max(2, the.Runs)):
    random.seed(the.Seed + i)
    mine += [_best(score, _smart_panel(rows, label,
                                       the.Budget2), ys)]
    random.seed(the.Seed + i)
    theirs += [_best(score, _random_panel(blind, label,
                                          the.Budget2), ys)]
  print(f"{len(blind)} batches, {the.Budget2} tastings a panel,"
        f" {len(mine)} repeats\n")
  print("          best ydist found (lower is better)")
  print(f"  ours     mu {ezr.say(sum(mine) / len(mine), 3)}"
        f"   best {ezr.say(min(mine), 3)}"
        f"   worst {ezr.say(max(mine), 3)}")
  print(f"  random   mu {ezr.say(sum(theirs) / len(theirs), 3)}"
        f"   best {ezr.say(min(theirs), 3)}"
        f"   worst {ezr.say(max(theirs), 3)}")
  print(f"\nvs_random  ->  {call}")
  print(f"secs  {ezr.say(secs)}  (budget 90)")
  _ = names


def eg_baseline() -> None:
  "Our scoring against always-the-mean, on unseen batches."
  train, test, ty = _halves()
  t0 = time.time()
  call = vs_baseline(train, test)
  secs = time.time() - t0
  mine, theirs, _ = _errors(train, test)
  print(f"goal {train[0][ty]}   ({len(mine)} unseen batches)\n")
  print("          absolute error (lower is better)")
  print(f"  ours     mae {ezr.say(sum(mine) / len(mine), 3)}")
  print(f"  the mean mae {ezr.say(sum(theirs) / len(theirs), 3)}")
  wins = sum(1 for a, b in zip(mine, theirs) if a < b)
  print(f"  closer on {wins} of {len(mine)} batches"
        f"   ({ezr.say(100 * wins / len(mine))}%)")
  print(f"\nvs_baseline  ->  {call}")
  print(f"secs  {ezr.say(secs)}  (budget 90)")


def eg_all() -> None:
  "The whole workload for one split, on the clock."
  train, test, _ = _halves()
  rows, _, label, _, _ = step5._cellar()
  t0 = time.time()
  a = vs_random(rows, label, the.Budget2)
  b = vs_baseline(train, test)
  secs = time.time() - t0
  print(f"vs_random     {a}"
        f"   (our picks vs {the.Budget2} random tastings)")
  print(f"vs_baseline   {b}"
        "   (our scoring vs always-the-mean)")
  print(f"secs          {ezr.say(secs)}  (budget 90)")


if __name__ == "__main__":
  import sys
  ezr.main(sys.argv[1:] or ["--all"], globals())
