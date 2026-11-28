#!/usr/bin/env python3 -B
"""
step10.py: a winemaker's assistant, built on ezr.py, step1..step9.

Two questions the winemaker should have asked first:

  "Are your picks for the panel any better than just tasting
   batches at random?"
      -> vs_random(rows, label, budget=20)

  "How does your scoring stack up against a standard
   off-the-shelf model?"
      -> vs_baseline(train, test)

  judge(xs, ys, paired=False) -> the one test both answers use
  flights(rows, label, budget) -> the trials behind vs_random
  errors(train, test)          -> the errors behind vs_baseline

ROWS, TRAIN and TEST are [header, *data], as in step1..step9:
the header names the columns (trailing "+" = maximize, "-" =
minimize, the rest are lab readings).  As in step5, the goal
cells of ROWS arrive as "?" and `label(row)` is the only way to
fill them: one call, one tasting.

Nothing new is modelled here.  step5 already picks the batches
to taste and step2 already scores them; this step only asks
whether either is worth the trouble.  That makes the whole file
one idea: a claim is worth making when the gap behind it
survives a test, so both answers end in the same `judge`.

What does `judge` do?  It is handed two spreads of numbers
where *lower is better* -- distances to the ideal corner, or
errors per batch -- and it asks two things of the gap between
them.  First, is the gap reliable?  Resample both spreads
BOOT times and take the middle CONF of the gaps in their means:
if that interval holds zero, the gap is noise.  Second, is the
gap visible?  ezr's `same` must agree the two spreads differ by
rank (cliffs) and by curve (ks).  A gap has to pass both to be
reported, so 'same' is a real answer here and not a shrug.

`vs_random` compares like with like.  One trial of `choose` and
one trial of the straw man each spend the same BUDGET of
tastings and each hand back the best batch they tasted; the
trial's score is that batch's `ydist`, which folds Quality+ and
Alcohol- into one number.  A single trial proves nothing -- both
arms start from a random sample -- so we run TRIALS of `choose`
and STRAWS of the straw man (random tastings are cheap, and more
of them sharpens the test), then judge the two spreads.  Every
winner is scored on one common yardstick: a table of every batch
either arm ever tasted, deduped.  That is the only scale in
existence, since no other batch in the cellar has a score.

`vs_baseline` compares against the baseline every regression
paper reports: always predict the mean Quality+ of TRAIN.  Each
unseen batch gives a pair of absolute errors, ours and the
mean's, so here the test is *paired* -- the same batch, scored
two ways -- and the resampling keeps the pairs together.

Two honest limits.  vs_random spends BUDGET x (TRIALS + STRAWS)
tastings, which is a research bill, not a month's drinking: it
answers "is this method better", once, and then the cellar goes
back to one budget per month.  And both verdicts are about this
one cellar and this one budget; a different file or a different
BUDGET is a different experiment.

Costs: TRIALS runs of `choose` dominate -- each is BUDGET labels
plus a sort of the cellar per label -- and the loop watches the
clock, stopping early (never under MINREP trials) if it runs
long.  One train/test split, both answers, runs in a few
seconds on ordinary data and is capped well inside 90.
"""
# pylint: disable=invalid-name

import sys
import time
from random import Random
from typing import Any

import ezr
from ezr import Tbl, grabs, ydist, same, adds, o, the, say
import step1
from step1 import names, data
import step2
from step2 import goalAt, model, guess, score
import step3
from step3 import body
import step5
from step5 import prep, goals, done, budgeted, best, choose, Spent

#-- types --------------------------------------------------
type ROW    = list[Any]
type ROWS   = list[ROW]
type ORACLE = Any        # Callable[[ROW], ROW]

#-- dials --------------------------------------------------
TRIALS  = 16     # runs of `choose`, the expensive arm
STRAWS  = 40     # runs of the straw man, which is nearly free
MINREP  = 6      # fewest trials we will decide on
MINN    = 8      # fewest test batches worth judging
BOOT    = 256    # resamples behind one interval
CONF    = 0.95   # width of that interval
SECONDS = 50.0   # clock budget for the trials loop

#-- the test both answers end in ---------------------------
def mean(zs: list[float]) -> float:
  "The middle of a list of numbers."
  return adds(zs).mu if zs else 0.0

def resample(xs: list[float], ys: list[float],
             paired: bool, rnd: Random,
             b: int = BOOT) -> list[float]:
  """Gaps between the two means, over B resamples.  Sorted.

  A positive gap means XS sits lower, which here means better.
  PAIRED keeps the two lists in step: the same batch scored two
  ways is one draw, not two.
  """
  n, m, out = len(xs), len(ys), []
  for _ in range(b):
    if paired:
      idx = [rnd.randrange(n) for _ in range(n)]
      a   = sum(xs[i] for i in idx) / n
      c   = sum(ys[i] for i in idx) / n
    else:
      a = sum(xs[rnd.randrange(n)] for _ in range(n)) / n
      c = sum(ys[rnd.randrange(m)] for _ in range(m)) / m
    out += [c - a]
  return sorted(out)

def interval(zs: list[float], conf: float = CONF
             ) -> tuple[float, float]:
  "The middle CONF of a sorted list."
  n, a = len(zs), (1 - conf) / 2
  lo = zs[max(0, min(n - 1, int(a * (n - 1))))]
  hi = zs[max(0, min(n - 1, int(round((1 - a) * (n - 1)))))]
  return lo, hi

def judge(xs: list[float], ys: list[float],
          paired: bool = False) -> str:
  """'better' if XS beats YS.  Lower is better in both lists.

  Two hurdles, and the gap must clear both: a CONF interval on
  the gap between the means has to miss zero (so the gap is
  reliable) and ezr's cliffs and ks have to call the two
  spreads different (so the gap is visible).  Otherwise the
  answer is 'same'.
  """
  if len(xs) < 2 or len(ys) < 2: return "same"
  lo, hi = interval(resample(xs, ys, paired, Random(the.Seed)))
  if lo <= 0 <= hi: return "same"      # could be noise
  if same(xs, ys): return "same"       # reliable, but tiny
  return "better" if lo > 0 else "worse"

#-- request 1: better than tasting at random? --------------
def spy(label: ORACLE, log: ROWS) -> ORACLE:
  "LABEL, but it keeps a copy of every answer it gives."
  def fn(row: ROW) -> ROW:
    out = label(row)
    log.append(row if out is None else out)
    return log[-1]
  return fn

def ourArm(ns: list[str], d: ROWS, label: ORACLE,
           budget: int) -> tuple[ROW | None, ROWS]:
  "One trial of step5.choose: its pick, and all it tasted."
  seen: ROWS = []
  pick = choose([ns] + d, spy(label, seen), budget)
  return pick, seen

def strawArm(tbl: Any, ns: list[str], label: ORACLE,
             budget: int) -> tuple[ROW | None, ROWS]:
  "One trial of the straw man: BUDGET tastings, taken at random."
  log: ROWS = []
  try: grabs(tbl, budget, budgeted(label, budget, log))
  except Spent: pass
  return best(tbl, ns, log), log

def flights(rows: ROWS, label: ORACLE,
            budget: int = 20) -> o | None:
  """Both arms, several times over, on one common yardstick.

  Returns o(ours, theirs, ref, labels): the winners' distances
  to the ideal corner from each arm, the table those distances
  were measured against, and how many tastings all of this
  cost.
  """
  ns, d = prep(rows)
  if not ns or not d or budget < 1: return None
  ats = goals(ns)
  if not ats: return None
  budget = min(budget, len(d))
  t0, pool = time.time(), {}
  ours, theirs = [], []
  def keep(pick: ROW | None, seen: ROWS, into: list) -> None:
    for r in seen:
      if done(r, ats): pool[tuple(r)] = r   # dedupe: one scale
    if pick is not None and done(pick, ats): into += [pick]
  for i in range(TRIALS):
    keep(*ourArm(ns, d, label, budget), ours)
    if i + 1 >= MINREP and time.time() - t0 > SECONDS: break
  tbl = Tbl([ns] + d)                  # built once, reused
  for _ in range(max(STRAWS, len(ours))):
    keep(*strawArm(tbl, ns, label, budget), theirs)
  if not pool: return None
  ref = Tbl([ns] + list(pool.values()))  # the scores we paid for
  return o(ref=ref, labels=len(pool),
           ours=[ydist(ref, r) for r in ours],
           theirs=[ydist(ref, r) for r in theirs])

def vs_random(rows: ROWS, label: ORACLE,
              budget: int = 20) -> str:
  """Are our picks better than BUDGET tastings taken at random?

  'better', 'same' or 'worse', from TRIALS runs of step5.choose
  against STRAWS runs of the straw man, every winner scored by
  its distance to the ideal corner (Quality high, Alcohol low)
  and the two spreads put to `judge`.  'same' means this many
  trials could not tell the two apart -- not that they are
  equal.
  """
  f = flights(rows, label, budget)
  return "same" if f is None else judge(f.ours, f.theirs)

#-- request 2: better than the off-the-shelf baseline? -----
def baseline(train: ROWS) -> float | None:
  "The standard model: always say the mean Quality+ of TRAIN."
  ns = names(train or [])
  if not ns: return None
  ys = [y for y in (score(r, goalAt(ns)) for r in data(train))
        if y is not None]
  return sum(ys) / len(ys) if ys else None

def errors(train: ROWS, test: ROWS) -> list[tuple[float, float]]:
  """Per-batch absolute errors on TEST: ours, then the mean's.

  One pair per scored batch, in TEST order.  Batches with no
  score of their own are skipped: there is nothing there to be
  wrong about.
  """
  mu = baseline(train)
  if mu is None or model(train) is None: return []
  at, out = goalAt(names(train)), []
  for r in body(test):
    y = score(r, at)
    if y is None: continue
    out += [(abs(y - guess(train, r)), abs(y - mu))]
  return out

def vs_baseline(train: ROWS, test: ROWS) -> str:
  """Is our scoring more accurate than always saying the mean?

  'better', 'same' or 'worse', from the per-batch errors of the
  two models on TEST.  The test is paired -- each batch is
  scored both ways, so the pairs stay together when we resample
  -- and too few scored batches to judge returns 'same'.
  """
  es = errors(train, test)
  if len(es) < MINN: return "same"
  return judge([a for a, _ in es], [b for _, b in es],
               paired=True)

#-- show me ------------------------------------------------
def eg_h() -> None:
  "Print help."
  print(__doc__)

def eg_all() -> None:
  "Load ezr's -File and put both of our answers on trial."
  t0    = time.time()
  rows  = list(ezr.csv(ezr.the.File))
  ns, d = names(rows), data(rows)
  rnd   = Random(the.Seed)
  d     = rnd.sample(d, len(d))
  n     = len(d) // 2
  at    = goalAt(ns)
  train = [ns] + d[:n]
  test  = [ns] + [r for r in d[n:] if score(r, at) is not None]
  got   = body(test)

  es = errors(train, test)
  print(f"\n-- scoring {ns[at]}: us vs the mean "
        f"({n} train, {len(got)} test) ----")
  if es:
    print(f"  our mean abs error   : "
          f"{say(mean([a for a, _ in es]),3)}")
    print(f"  always say {say(baseline(train),2):>5}     : "
          f"{say(mean([b for _, b in es]),3)}")
    lo, hi = interval(resample([a for a, _ in es],
                               [b for _, b in es], True,
                               Random(the.Seed)))
    print(f"  the gap, 95% of the time : "
          f"{say(lo,3)} .. {say(hi,3)} points")
  print(f"  verdict              : {vs_baseline(train, test)}")

  blind, label, tally = step5.Cellar(ns, d)
  print(f"\n-- picking batches: us vs 20 at random ----------")
  f = flights([ns] + blind, label, 20)
  if f is None: return print("  nothing to taste")
  print(f"  trials               : {len(f.ours)} of ours, "
        f"{len(f.theirs)} at random")
  print(f"  tastings spent       : {tally.n} "
        f"({f.labels} distinct batches, our only yardstick)")
  print(f"  our best, per trial  : {say(mean(f.ours),3)} ydist "
        f"(best seen {say(min(f.ours),3)})")
  print(f"  random, per trial    : {say(mean(f.theirs),3)} ydist "
        f"(best seen {say(min(f.theirs),3)})")
  lo, hi = interval(resample(f.ours, f.theirs, False,
                             Random(the.Seed)))
  print(f"  the gap, 95% of the time : "
        f"{say(lo,3)} .. {say(hi,3)} ydist")
  print(f"  verdict              : "
        f"{judge(f.ours, f.theirs)}")

  print(f"\n-- sanity checks -------------------------------")
  print(f"  ours against itself  : {judge(f.ours, f.ours)}")
  print(f"  random against ours  : {judge(f.theirs, f.ours)}")

  print(f"\n  all of that in {say(time.time()-t0,1)} seconds")

if __name__ == "__main__":
  ezr.main(sys.argv[1:], globals())
