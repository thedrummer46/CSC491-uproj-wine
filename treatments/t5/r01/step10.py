#!/usr/bin/env python3 -B
"""
step10.py: two more answers for the winemaker, built on ezr,
step2 and step5.

  vs_random(rows, label, budget=20) -> 'better', 'same' or
                                       'worse'
  vs_baseline(train, test)          -> 'better', 'same' or
                                       'worse'

Both questions are the same question: is what we do worth more
than the obvious thing it replaces?  And both have the same
trap -- one run of anything can look good by luck -- so neither
answer is allowed to rest on a single comparison.

vs_random.  "Are your picks for the panel any better than just
tasting batches at random?"  The honest test is to run both
arms, over and over, on the same cellar and the same oracle.

  ours:   step5.choose(rows, label, budget) -- the aimed hunt,
          which may stop early when it goes quiet.
  theirs: BUDGET batches drawn at random, and the best of them.

The winemaker said BUDGET random tastings, so the random arm
always spends all BUDGET even when ours spends fewer; if that
is unfair, it is unfair to us.  Quality is ezr's own `ydist`:
how far a tasted batch's goals sit from the best they could be,
over Quality+ and Alcohol- at once, so small is good and we
need no weights of our own.  Every run is scored on one shared
table, built from every batch either arm ever tasted, so the
numbers from run 3 and run 30 are on the same scale.

vs_baseline.  "How does your scoring stack up against a
standard off-the-shelf model?"  The standard thing -- the one
every book starts with, and the one step2's own demo prints --
is to ignore the lab sheet and quote the mean Quality+ of the
training batches.  We score each unseen batch both ways and
keep the absolute error of each.  Those errors are paired: the
same batch, the same panel score, two guesses.

The test.  ezr already knows how to ask whether two samples are
distinguishable: `same`, i.e. Cliff's delta *and*
Kolmogorov-Smirnov, so a difference has to clear only one of
the two before `same` stops believing in it -- rank based, no
units and no bell curve assumed.  For vs_random the two arms
are independent samples, so we hand them to `same` as they are.
For vs_baseline the errors are paired, and the paired question
is "are the per-batch differences centred on zero?", so we ask
`same` whether the differences are distinguishable from their
own mirror image: perfectly balanced around zero and the two
look alike; shifted off zero and they do not.

Then, because a rank test says nothing about size, we also
bootstrap a 95% interval for the gap between the two arms and
require it to miss zero.  Only when both tests agree do we say
'better' or 'worse'; otherwise 'same'.  Two cautious tests
instead of one means a verdict here is a claim we can stand
behind, and 'same' honestly means "we cannot tell", not "they
are equal".

Direction, when there is one, comes from the means -- less
ydist is better in vs_random, less error is better in
vs_baseline -- so the verdict always agrees with the numbers
the demo prints beside it.

Speed.  One hunt is one scan of the untasted batches per
tasting, well under a second on 1279 rows, so REPEATS of both
arms costs tens of seconds and carries its own clock: we stop
starting new runs once CLOCK seconds are gone and test with the
pairs we have.  vs_baseline grows step2's forest at most once
(capped at SHARE seconds) and then every guess is eight tree
walks.  Both answers for one split finish in well under the 90
seconds the winemaker allows.

Each call also leaves its working behind in `LAST`, so the demo
can print the numbers without paying for the run twice.
"""
import sys, time, random
import ezr, step2, step5

REPEATS = 30     # vs_random: runs of each arm
CLOCK   = 40.0   # vs_random: seconds to spend running them
LEAST   = 6      # fewer samples than this: we will not call it
BOOTS   = 512    # resamples in the bootstrap
CONF    = 0.95   # and its confidence
EPS     = 0      # same(): 0 means cliffs and ks, without cohen
SHARE   = 20.0   # seconds any one forest may spend growing

LAST = ezr.o()   # the working of the most recent call

#-- small things -------------------------------------------
def _num(v: ezr.ATOM) -> bool:
  "Is this cell a usable number?"
  return not isinstance(v, bool) and isinstance(v, (int, float))

def _mean(vs: list) -> float:
  "Mean of what we have, 0 if we have nothing."
  return sum(vs)/len(vs) if vs else 0.0

def _mid(vs: list) -> float:
  "Middle of what we have."
  return sorted(vs)[len(vs)//2] if vs else 0.0

def _data(rows: ezr.ROWS) -> ezr.ROWS:
  "ROWS without their header, if they came with one."
  if not rows: return []
  return (rows[1:] if all(isinstance(v, str) for v in rows[0])
          else rows)

def _capped(fn, *args):
  "Run FN with a cap on how long a new forest may grow."
  old = step2.BUDGET
  try:
    step2.BUDGET = min(old, SHARE)
    return fn(*args)
  finally:
    step2.BUDGET = old

#-- the tests ----------------------------------------------
def _ci(vs: list, conf: float = CONF) -> tuple:
  "The middle CONF of a sorted list of resampled statistics."
  n = len(vs)
  return (vs[max(0, int((1-conf)/2 * n))],
          vs[min(n-1, int((1+conf)/2 * n))])

def _gap(xs: list, ys: list, rng: random.Random) -> tuple:
  "Bootstrap interval for mean(XS) - mean(YS), unpaired."
  a, b, out = len(xs), len(ys), []
  for _ in range(BOOTS):
    sx = sum(xs[rng.randrange(a)] for _ in range(a))
    sy = sum(ys[rng.randrange(b)] for _ in range(b))
    out += [sx/a - sy/b]
  out.sort()
  return _ci(out)

def _shift(ds: list, rng: random.Random) -> tuple:
  "Bootstrap interval for the mean of paired differences."
  n, out = len(ds), []
  for _ in range(BOOTS):
    out += [sum(ds[rng.randrange(n)] for _ in range(n))/n]
  out.sort()
  return _ci(out)

def _free(xs: list, ys: list, rng: random.Random) -> str:
  """Two independent samples.  'less' if XS sits below YS,
  'more' if above, 'tied' when we cannot tell."""
  if len(xs) < LEAST or len(ys) < LEAST:  return "tied"
  if ezr.same(xs, ys, EPS):               return "tied"
  lo, hi = _gap(xs, ys, rng)
  if lo <= 0 <= hi:                       return "tied"
  return "less" if _mean(xs) < _mean(ys) else "more"

def _paired(xs: list, ys: list, rng: random.Random) -> str:
  """Two readings of the same batches.  Is XS below YS?  We ask
  whether the differences are distinguishable from their own
  mirror image, and whether their mean misses zero."""
  ds = [y - x for x, y in zip(xs, ys)]   # positive: XS is less
  if len(ds) < LEAST:                     return "tied"
  if ezr.same(ds, [-v for v in ds], EPS): return "tied"
  lo, hi = _shift(ds, rng)
  if lo <= 0 <= hi:                       return "tied"
  return "less" if _mean(ds) > 0 else "more"

def _verdict(side: str) -> str:
  "Our arm sitting lower on these scales is the better arm."
  return {"less": "better", "more": "worse"}.get(side, "same")

#-- the batches, and the tastings --------------------------
def _goals(names: list) -> list:
  "Which columns the panel fills in."
  return [i for i, s in enumerate(names) if s[-1] in "+-!"]

def _ask(label: ezr.ORACLE, row: ezr.ROW) -> ezr.ROW:
  "One tasting.  Keep whatever the oracle hands back."
  out = label(row)
  return row if out is None else out

def _full(ys: list, row: ezr.ROW) -> bool:
  "Did the panel fill in every goal of this batch?"
  return all(i < len(row) and _num(row[i]) for i in ys)

#-- vs_random ----------------------------------------------
def _trials(rows: ezr.ROWS, label: ezr.ORACLE,
            budget: int) -> ezr.o:
  "Run both arms, REPEATS times or until the clock runs out."
  names = step5._header(rows)
  data  = list(rows[1:])
  ys    = _goals(names)
  calls, runs, pool = [0], [], []
  def oracle(row: ezr.ROW) -> ezr.ROW:
    calls[0] += 1
    return _ask(label, row)
  rng   = random.Random(ezr.the.Seed)
  t0    = time.time()
  state = random.getstate()      # step5 draws on the global rng
  try:
    for i in range(max(1, REPEATS)):
      if i and time.time() - t0 > CLOCK: break
      random.seed(ezr.the.Seed + 7919*(i+1))
      spent = calls[0]
      pick  = step5.choose(rows, oracle, budget)
      mine  = calls[0] - spent
      got   = [oracle(r) for r in
               rng.sample(data, min(budget, len(data)))]
      runs += [(pick, got, mine)]
      pool += [pick] + got
  finally:
    random.setstate(state)
  return ezr.o(names=names, ys=ys, runs=runs, pool=pool,
               calls=calls[0], secs=time.time()-t0)

def vs_random(rows: ezr.ROWS, label: ezr.ORACLE,
              budget: int = 20) -> str:
  """Are our picks for the panel better than BUDGET tastings
  taken at random?  We run both arms many times, score every
  pick by ezr's ydist (high Quality+, low Alcohol-, as one
  number), and decide with a rank test plus a bootstrap.
  'same' means the two arms are not distinguishable."""
  names  = step5._header(rows)
  budget = max(0, int(budget))
  ys     = _goals(names)
  if not rows[1:] or budget <= 0 or not ys:
    LAST.clear(); LAST.update(what="vs_random", verdict="same",
                              mine=[], theirs=[], calls=0,
                              secs=0.0, spent=[])
    return "same"
  c    = _trials(rows, label, budget)
  kept = [r for r in c.pool if _full(ys, r)]
  mine, theirs, spent = [], [], []
  if kept:
    tbl = ezr.Tbl([names] + kept)
    for pick, got, used in c.runs:
      gs = [ezr.ydist(tbl, r) for r in got if _full(ys, r)]
      if not gs or not _full(ys, pick): continue
      mine   += [ezr.ydist(tbl, pick)]
      theirs += [min(gs)]
      spent  += [used]
  rng = random.Random(ezr.the.Seed)
  out = _verdict(_free(mine, theirs, rng))
  LAST.clear()
  LAST.update(what="vs_random", verdict=out, mine=mine,
              theirs=theirs, calls=c.calls, secs=c.secs,
              spent=spent)
  return out

#-- vs_baseline --------------------------------------------
def vs_baseline(train: ezr.ROWS, test: ezr.ROWS) -> str:
  """Is our scoring more accurate on unseen batches than the
  standard first model -- always quoting the mean Quality+ of
  TRAIN?  We take both absolute errors on every scored TEST
  batch and test the paired differences.  Train rows are only
  ever read."""
  t0 = time.time()
  if not train or not train[0]:
    raise ValueError("step10: no train rows given")
  if not all(isinstance(s, str) for s in train[0]):
    raise ValueError("step10: train[0] must be the header")
  m  = _capped(step2._model, train)
  at = m.at
  mine, theirs = [], []
  for row in _data(test):
    y = row[at] if at < len(row) else "?"
    if not _num(y): continue
    y       = float(y)
    mine   += [abs(_capped(step2.guess, train, row) - y)]
    theirs += [abs(float(m.mu) - y)]
  rng = random.Random(ezr.the.Seed)
  out = _verdict(_paired(mine, theirs, rng))
  LAST.clear()
  LAST.update(what="vs_baseline", verdict=out, mine=mine,
              theirs=theirs, mu=float(m.mu),
              secs=time.time()-t0)
  return out

#-- demo ---------------------------------------------------
def main(args: list[str]) -> None:
  "step10.py [file.csv] -- are we worth more than the obvious?"
  rows = list(ezr.csv(args[0] if args else ezr.the.File))
  random.seed(ezr.the.Seed)
  data = rows[1:]
  random.shuffle(data)
  n     = max(1, len(data)//5)
  test  = data[:n]
  train = [rows[0]] + data[n:]
  t0    = time.time()

  blind, label, _ = step5._hide(rows)
  out  = vs_random(blind, label)
  r    = ezr.o(LAST)
  print(f"# vs_random: {len(r.mine)} runs of each arm,"
        f" {r.calls} tastings, in {r.secs:.1f}s")
  print(f"  our picks        ydist mean"
        f" {ezr.say(_mean(r.mine),3)},"
        f" middle {ezr.say(_mid(r.mine),3)}")
  print(f"  20 at random     ydist mean"
        f" {ezr.say(_mean(r.theirs),3)},"
        f" middle {ezr.say(_mid(r.theirs),3)}")
  if r.spent:
    print(f"  tastings we spent, mean"
          f" {ezr.say(_mean(r.spent),1)} of 20")
  wins = sum(1 for a, b in zip(r.mine, r.theirs) if a < b)
  print(f"  runs we won      {wins}/{len(r.mine)}")
  print(f"  verdict          {out}")

  t1  = time.time()
  out = vs_baseline(train, test)
  b   = ezr.o(LAST)
  print(f"# vs_baseline: {len(b.mine)} unseen batches"
        f" in {time.time()-t1:.1f}s")
  print(f"  our guess        mae {ezr.say(_mean(b.mine),3)}")
  print(f"  the train mean   mae {ezr.say(_mean(b.theirs),3)}"
        f"   (mean {ezr.say(b.mu,2)})")
  wins = sum(1 for a, c in zip(b.mine, b.theirs) if a < c)
  print(f"  batches we won   {wins}/{len(b.mine)}")
  print(f"  verdict          {out}")
  print(f"# the whole split, start to finish:"
        f" {time.time()-t0:.1f}s")

if __name__ == "__main__": main(sys.argv[1:])
