#!/usr/bin/env python3 -B
"""
step10.py: checks this assistant against the two fair comparisons.

  "Are your picks for the panel any better than just tasting
   batches at random?"      -> vs_random(rows, label, budget=20)

  "How does your scoring stack up against a standard
   off-the-shelf model?"    -> vs_baseline(train, test)

Rows arrive as a list of lists: row[0] is the header of
strings, the rest are batches.  In the header a name ending in
"+" is a goal to maximize, "-" one to minimize, and everything
else a lab reading.  The score under discussion is Quality+,
found the way step2 finds it.

Both answers are one of 'better', 'same' or 'worse', and both
are decided by a test, never by one lucky run.  'same' means
"we cannot tell these apart on the evidence we have", which is
the honest thing to tell a winemaker who is deciding whether
to trust this assistant.

vs_random.  Here every goal cell is hidden until label(row)
pours a batch, exactly as in step5.  One trial spends BUDGET
pours through step5.choose, which looks widely and then walks
towards whatever the panel liked; the other spends the same
BUDGET on batches drawn at random.  Each arm is then judged on
the best batch it can point to afterwards (lowest ezr.ydist
over the goal columns, so Quality+ and Alcohol- weigh alike) --
"best of what you poured", the same yardstick for both.  That
pair of trials is repeated several times, and the two sets of
results go to ezr.same (Cliff's delta, then Kolmogorov-
Smirnov): only when that test says the two sets are
distinguishable is a winner named, and then it is named by the
mean.  One yardstick is used for every trial: it is built at
the end, from every goal cell any pour ever revealed, so a
result from the first trial and one from the last are scored
on the same scale.

  Side effects.  Pouring fills a row's goal cells in place, so
  each trial starts by putting every goal cell back the way it
  arrived, and vs_random leaves ROWS exactly as it found them.
  It does spend label() about 2 * REPS * BUDGET times -- that
  is the price of a comparison that is more than anecdote.

vs_baseline.  The off-the-shelf model to beat is the one every
statistician reaches for first: always predict the mean
Quality+ of the training batches.  step2.guess and that mean
both predict every TEST batch, giving two absolute errors per
batch.  Those errors are paired -- same batch, same panel
score -- so the test respects the pairing: the per-batch
differences have their signs randomly flipped FLIPS times, and
if the real mean difference beats almost all of that null
(p <= ALPHA), a winner is named.  A paired test is the right
one here and much the sharper: a small, consistent improvement
on every batch is real, even though the two error
distributions overlap heavily.

Costs.  vs_random is REPS trials of step5's search, which fits
no model at all, under a VS_SECS ceiling that trims the number
of trials rather than overrunning.  vs_baseline shares step2's
one cached fit, held to FIT_SECS, then 320 guesses and a
sign-flip test over 320 numbers.  So one train/test split --
both answers, once each -- runs in well under 90 seconds.
"""
import random
import sys
import time

import ezr
import step2
import step5

REPS      = 15    # paired trials, for vs_random
MIN_REPS  = 6     # ... never fewer than this, time or not
VS_SECS   = 32    # seconds of pouring, for vs_random
FIT_SECS  = 22    # cap on step2's fitting, for vs_baseline
TUNE_SECS = 6     # ... of which this much may go to tuning
FLIPS     = 1000  # sign flips, for the paired null
ALPHA     = .05   # a winner is named only below this p


#-- misc ---------------------------------------------------
def _num(v):
  "Is V a number we can do arithmetic on?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _goals(names):
  "Which columns the header marks as goals?"
  return [i for i, s in enumerate(names)
          if str(s).strip() and str(s).strip()[-1] in "+-!"]


def _data(rows):
  "The batches: everything under the header row."
  return [r for r in rows[1:] if isinstance(r, (list, tuple))]


def _mean(vs):
  "Mean of VS; 0 when there is nothing to average."
  return sum(vs) / len(vs) if vs else 0.0


_LAST = ezr.o(random=None, baseline=None)   # for the demo


#-- hiding, and putting back, the goal cells ---------------
def _hide(data, ats):
  "Remember every goal cell, so each trial can start blind."
  return [[r[a] if len(r) > a else "?" for a in ats]
          for r in data]


def _put(data, ats, snap):
  "Put the goal cells back the way they arrived."
  for r, vs in zip(data, snap):
    if isinstance(r, list):
      for a, v in zip(ats, vs):
        if len(r) > a: r[a] = v


#-- one trial of each arm ----------------------------------
def _watch(label, bag, ats):
  "LABEL, plus a note of the goals every pour revealed."
  def f(row):
    try:              out = label(row)
    except Exception: out = None
    r  = out if isinstance(out, (list, tuple)) and out else row
    vs = [r[a] if len(r) > a else "?" for a in ats]
    if all(_num(v) for v in vs): bag += [list(vs)]
    return out
  return f


def _ours(rows, label, budget, ats, seen):
  "One run of step5.choose; returns what it poured."
  bag = []
  try:              step5.choose(rows, _watch(label,bag,ats), budget)
  except Exception: pass
  seen += bag
  return bag


def _rand(data, label, budget, ats, seen):
  "The straw man: the same budget, poured at random."
  bag  = []
  pour = _watch(label, bag, ats)
  for r in random.sample(data, min(budget, len(data))):
    pour(r)
  seen += bag
  return bag


#-- one yardstick, built at the end ------------------------
def _yard(names, ats, seen):
  """A table over every goal cell any pour revealed.

  Only the goal columns carry values here, which is all
  ezr.ydist ever reads, so every trial is scored on one
  scale."""
  hdr, rows = [str(s) for s in names], []
  for vs in seen:
    q = ["?"] * len(hdr)
    for a, v in zip(ats, vs): q[a] = v
    rows += [q]
  try:              tbl = ezr.Tbl([hdr] + rows)
  except Exception: return None
  return tbl if tbl.y and tbl.rows else None


def _ydist(tbl, names, ats, vs):
  "How far one pour's goals sit from the best they could be."
  q = ["?"] * len(names)
  for a, v in zip(ats, vs): q[a] = v
  try:              return ezr.ydist(tbl, q)
  except Exception: return None


def _best(tbl, names, ats, bag):
  "The best batch this trial can point to; None if it poured none."
  ys = [y for vs in bag
        if (y := _ydist(tbl, names, ats, vs)) is not None]
  return min(ys) if ys else None


#-- the paired test, for vs_baseline -----------------------
def _flip(d, reps=FLIPS):
  """p for "the mean of D is only chance", by flipping signs.

  D holds one difference per batch, so flipping signs is the
  null that the two models are interchangeable on each batch.
  Returns 1.0 when there is nothing to test."""
  n = len(d)
  if n < 2: return 1.0
  obs = abs(sum(d)) / n
  if obs <= 1e-12: return 1.0
  rng, hits = random.Random(ezr.the.Seed), 0
  for _ in range(reps):
    s = 0.0
    for v in d: s += v if rng.random() < .5 else -v
    if abs(s) / n >= obs - 1e-12: hits += 1
  return (hits + 1) / (reps + 1)


#-- the two answers ----------------------------------------
def vs_random(rows, label, budget=20):
  """Are our picks for the panel better than random tastings?

  'better', 'worse', or 'same' when the two cannot be told
  apart.  Pours BUDGET batches through step5.choose, pours
  BUDGET at random, and repeats that pair several times; each
  trial scores as the best batch it poured (ezr.ydist over
  the goal columns), and ezr.same decides whether the two
  sets of scores really sit apart.

  Spends label() about 2 * REPS * BUDGET times, and leaves
  ROWS with its goal cells exactly as they arrived."""
  if not rows or len(rows) < 2 or label is None: return "same"
  names  = [str(s) for s in rows[0]]
  ats    = _goals(names)
  data   = _data(rows)
  budget = max(0, int(budget or 0))
  if not ats or not data or budget <= 0: return "same"
  snap = _hide(data, ats)
  seen, ours, rand = [], [], []
  dl = time.time() + VS_SECS
  try:
    for i in range(REPS):
      if i >= MIN_REPS and time.time() > dl: break
      _put(data, ats, snap)
      ours += [_ours(rows, label, budget, ats, seen)]
      _put(data, ats, snap)
      rand += [_rand(data, label, budget, ats, seen)]
  finally:
    _put(data, ats, snap)           # as we found it
  tbl = _yard(names, ats, seen)
  if tbl is None: return "same"
  xs = [y for bag in ours
        if (y := _best(tbl, names, ats, bag)) is not None]
  ys = [y for bag in rand
        if (y := _best(tbl, names, ats, bag)) is not None]
  said, mx, my = "same", _mean(xs), _mean(ys)
  if len(xs) >= 2 and len(ys) >= 2:
    try:              alike = ezr.same(xs, ys)
    except Exception: alike = True
    if not alike and mx != my:          # lower ydist is better
      said = "better" if mx < my else "worse"
  _LAST.random = ezr.o(ours=xs, rand=ys, trials=len(xs),
                       mu_ours=mx, mu_rand=my, said=said)
  return said


def _errs(train, test):
  "Per batch: our absolute error, and the always-mean one."
  names = [str(s) for s in train[0]]
  at    = step2._target(names)
  if not 0 <= at < len(names): at = len(names) - 1
  rows = [r for r in train[1:]
          if isinstance(r, (list, tuple)) and len(r) > at
          and _num(r[at])]
  if not rows: return None
  mu = _mean([r[at] for r in rows])
  ts = list(test or [])
  if ts and isinstance(ts[0], (list, tuple)) and \
     any(isinstance(v, str) for v in ts[0]):
    ts = ts[1:]                        # a repeated header row
  ours, dull = [], []
  for r in ts:
    if not isinstance(r, (list, tuple)): continue
    if len(r) <= at or not _num(r[at]): continue
    try:              y = float(step2.guess(train, r))
    except Exception: continue
    ours += [abs(y - r[at])]
    dull += [abs(mu - r[at])]
  return ezr.o(at=at, mu=mu, ours=ours, dull=dull)


def vs_baseline(train, test):
  """Is our scoring more accurate than always guessing the mean?

  'better', 'worse', or 'same' when the two cannot be told
  apart.  step2.guess and the mean Quality+ of TRAIN both
  predict every TEST batch; the two absolute errors per batch
  are paired, and their differences go through a sign-flip
  test, so a winner is named only at p <= ALPHA.

  TEST may be bare data rows, or may repeat the header as its
  first row (that row is skipped).  Batches with no readable
  score are skipped too."""
  if not train or len(train) < 2 or not test: return "same"
  old = (step2.FIT_SECS, step2.TUNE_SECS)
  step2.FIT_SECS  = min(step2.FIT_SECS,  FIT_SECS)
  step2.TUNE_SECS = min(step2.TUNE_SECS, TUNE_SECS)
  try:              got = _errs(train, test)
  except Exception: got = None
  finally: step2.FIT_SECS, step2.TUNE_SECS = old
  if got is None or len(got.ours) < 2: return "same"
  d    = [b - a for a, b in zip(got.ours, got.dull)]
  p    = _flip(d)
  m    = _mean(d)                   # positive: we beat the mean
  said = "same"
  if p <= ALPHA and m != 0:
    said = "better" if m > 0 else "worse"
  _LAST.baseline = ezr.o(n=len(d), mae=_mean(got.ours),
                         dull=_mean(got.dull), gap=m, p=p,
                         said=said)
  return said


#-- demo ---------------------------------------------------
def _demo(file):
  "One split: both comparisons, once each, on the clock."
  rows = list(ezr.csv(file))
  hdr, data = rows[0], rows[1:]
  random.seed(ezr.the.Seed)
  shuf = random.sample(data, len(data))
  n    = min(320, max(1, len(shuf) // 5))
  test, train = shuf[:n], [hdr] + shuf[n:]
  t0   = time.time()

  said = vs_baseline(train, test)
  got  = _LAST.baseline
  print(f"\n-- our scoring vs always-the-mean, on {n} held "
        f"out batches --")
  if got:
    print(f"  our mean error   : {ezr.say(got.mae, 3)}")
    print(f"  always-mean      : {ezr.say(got.dull, 3)}")
    print(f"  gap, per batch   : {ezr.say(got.gap, 3)}")
    print(f"  p (sign flips)   : {ezr.say(got.p, 3)}")
  print(f"  vs_baseline      : {said}")
  print(f"  seconds          : {ezr.say(time.time() - t0, 1)}")

  blind, truth, ats = step5._blank(rows)
  tally = [0]
  t1    = time.time()
  verd  = vs_random(blind, step5._taster(truth, ats, tally), 20)
  got   = _LAST.random
  print("\n-- our 20 pours vs 20 random pours ---------------")
  if got:
    print(f"  trials each arm  : {got.trials}")
    print(f"  our best, mean   : {ezr.say(got.mu_ours, 3)} ydist")
    print(f"  random, mean     : {ezr.say(got.mu_rand, 3)} ydist")
    print("  (lower is closer to the best batch possible)")
  print(f"  pours spent      : {tally[0]}")
  print(f"  vs_random        : {verd}")
  print(f"  seconds          : {ezr.say(time.time() - t1, 1)}")
  print(f"\n  seconds, both answers : "
        f"{ezr.say(time.time() - t0, 1)}")


if __name__ == "__main__":
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
