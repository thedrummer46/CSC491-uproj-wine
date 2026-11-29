#!/usr/bin/env python3 -B
"""
step4.py: two more answers for the winemaker, built on ezr.py
and step2.py.

  "As each new batch comes off the line, tell me right away
   whether it's worth sending to the panel."
      -> worth(model, row)    -> True / False

  "Keep sharpening your sense of what makes a good batch as
   this season's scores come in, without starting over."
      -> start(names)         -> an empty model
         learn(model, row)    -> the model, one batch wiser
         predict(model, row)  -> expected Quality+

Rows arrive as lists.  `start` sees only the header row of
strings; `learn` sees one scored batch at a time (goals
included); `predict` and `worth` see one batch and read only its
lab readings, so they are honest about batches the panel has not
sat for yet.

Four decisions shape this file.

1. ONE GOAL, THE SAME ONE AS STEP2.  The winemaker again asks
   for one number, the panel's score, so we reuse step2's rule
   for finding it (Quality+, else the last goal) and step2's
   trick of demoting the other goal columns (here Alcohol-) back
   to plain lab readings -- alcohol is on the lab sheet, so it
   is fair game as a predictor.  Sharing that rule keeps step2's
   answers and step4's answers about the same column.

2. SUFFICIENT STATISTICS, NOT STORED ROWS.  "Without starting
   over" rules out step2's trees here: a tree is grown from a
   pile of rows, and every new batch would mean growing it
   again.  So this model keeps no rows at all.  It keeps sums --
   the count, the sum of each reading, the sum of each pair of
   readings, and the sum of each reading times the score -- and
   `learn` just adds one row's contribution to them.  That is
   O(d*d) cheap adds per batch and never touches earlier
   batches: nothing is refit, because nothing is stored to refit
   from.

   Those sums are exactly what a least-squares fit needs, and
   the fit is closed form, so the weights can be read off
   whenever someone asks.  `predict` does that read lazily and
   caches it, marking it stale on the next `learn`.  In the
   stated workload -- 1279 learns, with 320 predicts after every
   100 -- that is 13 solves of a 22x22 system and 4,000 dot
   products.  Milliseconds, not the 90s budget.

   The columns also go into an ezr Tbl built from the header
   alone, updated row by row with ezr.addCols (which summarizes
   without keeping), so the running means are there to fill in
   any "?" reading, and the running best and worst score are
   there to keep a prediction inside the range a panel has
   actually ever given.

3. STRAIGHT LINES, PLUS A BEND.  A panel score is mostly
   monotone in the readings, but not quite -- more alcohol helps
   until it doesn't.  So each reading enters twice, as x and as
   x*x: still one linear solve, still closed form, but now able
   to bend.  Two cheap guards keep that from going wrong on
   collinear features (x and x*x are nearly the same column):
   the system is rescaled to correlations before it is solved,
   which makes partial pivoting well behaved whatever units the
   readings came in, and a ridge term is added on that scale.
   The ridge shrinks as evidence arrives (LAM + d/n), so early
   in the season the model stays close to "everything scores
   about average" and only commits as the batches pile up.
   Below MIN_N rows it does not pretend to have a model at all:
   it answers with the running mean score.

4. ONE ANSWER, TWO SHAPES.  `worth` is `predict` compared with
   GOOD, so the two can never disagree -- if the model says a
   batch will score 6.2 it will also say to send it.  Symbolic
   lab readings would need an encoding to join a linear fit, and
   guessing one would be worse than leaving them out, so they
   are left out; this header has none.
"""
# pylint: disable=bad-indentation,invalid-name
# pylint: disable=multiple-statements,protected-access

import random
import sys
import time
from math import sqrt

import ezr
import step2
from ezr import Num, Tbl, adds, say

#-- knobs --------------------------------------------------
GOOD    = 6      # a score worth a panel's time
SQUARES = True   # each reading enters as x and as x*x
LAM     = 0.02   # ridge, read on the correlation scale
MIN_N   = 25     # below this, answer with the running mean
EVERY   = 100    # demo only: predict after this many learns


#-- plumbing -----------------------------------------------
def _pad(model: ezr.o, row: list) -> list:
  "A row long enough to index; short rows get '?' cells."
  k = len(model.names)
  return row if len(row) >= k else list(row) + ["?"]*(k-len(row))


def _feats(model: ezr.o, row: list) -> list:
  """ROW's numeric readings, then their squares.

  A "?" reading becomes the mean of the readings seen so far --
  the least committal stand-in we have."""
  out = [(c.mu if row[c.at] == "?" else row[c.at])
         for c in model.num]
  if SQUARES: out += [v*v for v in out]
  return out


def _solve(R: list, rhs: list) -> list | None:
  "Gaussian elimination, partial pivoting.  None if singular."
  d = len(rhs)
  A = [R[i][:] + [rhs[i]] for i in range(d)]
  for i in range(d):
    p = max(range(i, d), key=lambda r: abs(A[r][i]))
    if abs(A[p][i]) < 1e-12: return None
    A[i], A[p] = A[p], A[i]
    Ai, piv = A[i], A[i][i]
    for r in range(i+1, d):
      Ar = A[r]
      f  = Ar[i] / piv
      if f:
        for k in range(i, d+1): Ar[k] -= f * Ai[k]
  w = [0.0]*d
  for i in range(d-1, -1, -1):
    s = A[i][d] - sum(A[i][j]*w[j] for j in range(i+1, d))
    w[i] = s / A[i][i]
  return w


def _fit(model: ezr.o) -> None:
  """Read the weights off the sums.  Closed form, so this needs
  no rows -- and it is cached, so 4,000 predicts pay for it
  about a dozen times."""
  m = model
  m.fresh, m.w = True, None            # no fit = use the mean
  n, d = m.n, m.d
  if not d or n < max(MIN_N, d + 2): return
  mux = [s/n for s in m.sx]
  muy = m.sy/n
  C   = [[0.0]*d for _ in range(d)]    # covariance, from sums
  for i in range(d):
    for j in range(i, d):
      C[i][j] = C[j][i] = m.sxx[i][j]/n - mux[i]*mux[j]
  # rescale to correlations: units stop mattering, and so the
  # ridge below means the same thing for every reading
  sd  = [sqrt(C[i][i]) if C[i][i] > 1e-32 else 0 for i in range(d)]
  R   = [[0.0]*d for _ in range(d)]
  rhs = [0.0]*d
  lam = LAM + d/n                      # thin evidence, firm hand
  for i in range(d):
    if not sd[i]: R[i][i] = 1; continue     # constant reading
    rhs[i] = (m.sxy[i]/n - mux[i]*muy) / sd[i]
    for j in range(d):
      R[i][j] = C[i][j]/(sd[i]*sd[j]) if sd[j] else 0.0
    R[i][i] += lam
  w = _solve(R, rhs)
  if w is None: return                 # still collinear: no fit
  m.w = [(w[i]/sd[i] if sd[i] else 0.0) for i in range(d)]
  m.b = muy - sum(wi*mu for wi, mu in zip(m.w, mux))


#-- the four answers ---------------------------------------
def start(names: list[str]) -> ezr.o:
  """An empty model that knows only the header.

  It knows which column is the score (step2's rule), which
  columns are readings, and nothing else yet."""
  at  = step2._target(names)
  tbl = Tbl([step2._names(names, at)])   # header only, no rows
  num = [c for c in tbl.x if type(c) is Num]
  d   = len(num) * (2 if SQUARES else 1)
  return ezr.o(names=list(names), at=at, tbl=tbl, num=num, d=d,
               n=0, sy=0.0, lo=None, hi=None,
               sx=[0.0]*d, sxy=[0.0]*d,
               sxx=[[0.0]*d for _ in range(d)],
               w=None, b=0.0, fresh=False)


def learn(model: ezr.o, row: list) -> ezr.o:
  """The model after one more scored batch.

  Adds this batch's contribution to the running sums and
  returns the same model object.  Nothing is refit and no
  earlier row is re-read; an unscored batch teaches nothing
  about scores, so it is skipped."""
  m   = model
  row = _pad(m, row)
  y   = row[m.at]
  if not isinstance(y, (int, float)) or isinstance(y, bool):
    return m
  xs = _feats(m, row)        # imputed from the batches so far
  ezr.addCols(m.tbl, row)    # summaries move on; row not kept
  m.n  += 1
  m.sy += y
  m.lo  = y if m.lo is None else min(m.lo, y)
  m.hi  = y if m.hi is None else max(m.hi, y)
  for i, xi in enumerate(xs):
    m.sx[i]  += xi
    m.sxy[i] += xi * y
    r = m.sxx[i]
    for j in range(i, m.d): r[j] += xi * xs[j]   # upper half
  m.fresh = False                               # weights stale
  return m


def predict(model: ezr.o, row: list) -> float:
  """Expected Quality+ for ROW, from what has been seen so far.

  Reads only ROW's lab readings.  Before there is enough to fit,
  this is the running mean score; with nothing seen at all, it
  is 0.0 -- no batches, no opinion.  The answer is held inside
  the range of scores a panel has actually given."""
  m = model
  if not m.fresh: _fit(m)
  if not m.n: return 0.0
  if m.w is None: return float(m.sy / m.n)
  row = _pad(m, row)
  y   = m.b + sum(w*x for w, x in zip(m.w, _feats(m, row)))
  return float(min(m.hi, max(m.lo, y)))


def worth(model: ezr.o, row: list) -> bool:
  """True if this batch looks worth the panel's time: a
  predicted Quality+ of GOOD or more.  Same number `predict`
  reports, so the two answers always agree."""
  return predict(model, row) >= GOOD - 1e-9


#-- demo ---------------------------------------------------
def _r(x: float) -> int:
  "Nearest whole score, halves up (round() would bank them)."
  return int(x + 0.5) if x >= 0 else -int(-x + 0.5)


def report(rows: list[list]) -> None:
  "Stream 80% past the model; test on the other 20% as we go."
  names = rows[0]
  data  = random.sample(rows[1:], len(rows) - 1)
  n     = int(0.8 * len(data))
  train, test = data[:n], data[n:]
  model = start(names)
  at    = model.at
  t0    = time.perf_counter()

  print(f"\n# learning {names[at]} one batch at a time "
        f"({len(train)} train, {len(test)} test)")
  print(f"  {'seen':>6} {'mean err':>10} {'rounds right':>14} "
        f"{'panel call right':>18}")

  def check(seen: int) -> None:
    "Predict every test batch; score it two ways."
    scored = [r for r in test if r[at] != "?"]
    err  = adds(abs(predict(model, r) - r[at]) for r in scored)
    hit  = adds(float(_r(predict(model, r)) == _r(r[at]))
                for r in scored)
    call = adds(float(worth(model, r) == (r[at] >= GOOD))
                for r in scored)
    print(f"  {seen:>6} {say(err.mu,3):>10} "
          f"{100*hit.mu:>13.1f}% {100*call.mu:>17.1f}%")

  for i, row in enumerate(train, 1):
    learn(model, row)                   # no refit, ever
    if i % EVERY == 0: check(i)
  if len(train) % EVERY: check(len(train))

  scored = [r for r in test if r[at] != "?"]
  mu     = model.sy / max(1, model.n)
  dumb   = adds(abs(mu - r[at]) for r in scored)
  dumbh  = adds(float(_r(mu) == _r(r[at])) for r in scored)
  dumbc  = adds(float((mu >= GOOD) == (r[at] >= GOOD))
                for r in scored)
  print(f"  {'always '+say(mu,2):>6} {say(dumb.mu,3):>10} "
        f"{100*dumbh.mu:>13.1f}% {100*dumbc.mu:>17.1f}%"
        "   (the straw man)")

  worthy = [r for r in scored if worth(model, r)]
  if worthy:
    got = adds(r[at] for r in worthy)
    print(f"\n# of {len(scored)} unseen batches, "
          f"{len(worthy)} were sent to the panel")
    print(f"  their actual {names[at]}, on average   "
          f"{say(got.mu,2)}")
    print(f"  everyone's actual {names[at]}           "
          f"{say(adds(r[at] for r in scored).mu,2)}")
  else:
    print(f"\n# nothing in the test batches reached "
          f"{names[at]} >= {GOOD}")

  print(f"\n  all of the above took "
        f"{time.perf_counter()-t0:.1f}s (budget: 90s)")


def main(args: list[str]) -> None:
  "step4.py [csvfile]"
  file = args[0] if args else ezr.the.File
  random.seed(ezr.the.Seed)
  report(list(ezr.csv(file)))


if __name__ == "__main__":
  main(sys.argv[1:])
