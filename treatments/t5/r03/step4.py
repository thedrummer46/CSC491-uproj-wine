#!/usr/bin/env python3 -B
"""
step4.py: scores batches as they come off the line, and keeps learning.

  "As each new batch comes off the line, tell me right away
   whether it's worth sending to the panel."
                                  -> worth(model, row)

  "Keep sharpening your sense of what makes a good batch as
   this season's scores come in, without starting over."
                                  -> learn(model, row)

  start(names)         an empty model, told only the header
  learn(model, row)    one more scored batch, folded in
  predict(model, row)  expected Quality+ for one batch
  worth(model, row)    True if that prediction is >= 6

Rows arrive as a list of lists.  In the header, a name ending
in "+" is a goal to maximize, "-" one to minimize, everything
else a lab reading.  The score predicted here is Quality+,
found the way step2 finds it.  Every other cell -- including
Alcohol-, which the lab knows long before the panel sits --
is fair game as an input.

Nothing is refit from scratch, and no batch is ever stored.
This model keeps only sums:

  * n, and the sums of x, x*x', x*y, y, y*y over the readings
    (each reading used twice: as itself and as its square, so
    the fit can bend).  One batch costs one pass over those
    sums; past batches are never revisited.
  * from those sums, a ridge regression is read off by solving
    one small system (22 unknowns here).  That solve touches
    the sums only, never the data, and is redone every
    REFRESH batches -- and once more on the first predict
    after new learning, so an answer is never stale.
  * per reading, a few bins holding a slowly moving mean of
    what the regression got wrong there.  That is the
    nonlinear nudge: it says "batches with this much volatile
    acidity run a little under what the line predicts".

Two choices are made by the data, not by hand.  The ridge
strength, and how hard to lean on the bins, are both picked
from a small grid by prequential error: before each new batch
is folded in, every candidate predicts it, and its error is
added to that candidate's running tally.  So the score each
candidate earns is always its score on batches it had not yet
seen, and the pick sharpens as the season goes on.

Costs.  learn is O(d*d) with d=22: about 1300 batches cost a
second or so, and 4000 predicts are 4000 dot products.  One
train/test split runs in a few seconds, not ninety.
"""
import random
import sys
import time

import ezr
import step2

GOOD     = 6.0            # worth the panel's time, at or above
LAMS     = (1e-4, 1e-3, 1e-2, 1e-1, 1.0)   # ridge, to try
GS       = (0, .5, 1, 1.5)   # lean on the bins, to try
MIN_FIT  = 12             # batches needed before a regression
REFRESH  = 16             # re-solve after this many batches
BINS     = 8              # bins per reading, over z = -2..2
BIN_MIN  = 20             # batches needed before a reading bins
BIN_M    = 10             # shrink a thin bin towards no nudge
BIN_A    = .05            # a bin's slowest forgetting rate
PRIOR    = 5              # shrink a thin symbol towards the mean


#-- misc ---------------------------------------------------
def _num(v):
  "Is V a number we can do arithmetic on?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _better(names, at):
  "+1 if a bigger score is the better score, -1 if smaller."
  s = str(names[at]).strip()
  return -1 if s and s[-1] == "-" else 1


#-- the model ----------------------------------------------
def start(names):
  """An empty model that knows only the header row NAMES.

  It has seen no batches, so predict() says 0 and worth()
  says False: with no evidence, we do not take up the
  panel's time."""
  names = [str(s) for s in names] or ["Quality+"]
  at    = step2._target(names)
  at    = at if 0 <= at < len(names) else len(names) - 1
  cols  = [j for j in range(len(names)) if j != at]
  d     = 2 * len(cols)
  return ezr.o(
    names=names, at=at, better=_better(names, at),
    cols=cols, d=d, off=[0.0] * len(cols),
    n=0, sy=0.0, syy=0.0, lo=None, hi=None,
    sx=[0.0] * d, sxy=[0.0] * d,
    sxx=[[0.0] * d for _ in range(d)],
    f=[0.0] * d,                       # one scratch feature row
    xs=[ezr.Num(" ", i) for i in range(len(cols))],
    enc=[{} for _ in cols],            # symbols -> score, so far
    bins=[[[0, 0.0] for _ in range(BINS)] for _ in cols],
    w=None, mu=None, muy=0.0, fit_n=-1,
    err=[[0.0] * len(GS) for _ in LAMS], best=(len(LAMS)//2, 1))


#-- features -----------------------------------------------
def _offsets(m, row):
  "Center the readings at the first batch, for precision."
  for i, j in enumerate(m.cols):
    v = row[j] if len(row) > j else "?"
    if _num(v): m.off[i] = float(v)


def _impute(m, i):
  "An unknown reading sits at the middle of what we have seen."
  return m.xs[i].mu if m.xs[i].n else 0.0


def _encode(m, i, v):
  "A symbol stands for how its batches scored, above average."
  muy = m.sy / m.n if m.n else 0.0
  e   = m.enc[i].get(v)
  if not e: return 0.0
  return (e[1] + PRIOR * muy) / (e[0] + PRIOR) - muy


def _feats(m, row):
  "ROW -> this model's features: each reading, and its square."
  f = m.f
  for i, j in enumerate(m.cols):
    v = row[j] if len(row) > j else "?"
    if   _num(v):                 x = v - m.off[i]
    elif v == "?" or v is None:   x = _impute(m, i)
    else:                         x = _encode(m, i, v)
    f[2*i], f[2*i+1] = x, x * x
  return f


#-- the ridge, read off the sums ---------------------------
def _cov(m):
  "The covariances of the features, and with the score."
  n, d, mu, muy = m.n, m.d, m.mu, m.muy
  out = []
  for j in range(d):
    sj, muj, rj = m.sxx[j], mu[j], [0.0] * (d + 1)
    for k in range(d):
      rj[k] = (sj[k] if k >= j else m.sxx[k][j])/n - muj*mu[k]
    rj[d] = m.sxy[j]/n - muj*muy
    out += [rj]
  return out


def _gauss(a, d):
  "Solve A w = b, in place, with partial pivoting."
  for i in range(d):
    p = max(range(i, d), key=lambda r: abs(a[r][i]))
    if abs(a[p][i]) < 1e-18: return None
    a[i], a[p] = a[p], a[i]
    piv, inv  = a[i], 1.0 / a[i][i]
    for r in range(i + 1, d):
      ar = a[r]
      g  = ar[i] * inv
      if g:
        for c in range(i, d + 1): ar[c] -= g * piv[c]
  w = [0.0] * d
  for i in range(d - 1, -1, -1):
    ai = a[i]
    s  = ai[d] - sum(ai[c] * w[c] for c in range(i + 1, d))
    w[i] = s / ai[i]
  return w


def _ridge(cov, d, lam):
  "Weights, with each reading held back in its own scale."
  a = [list(r) for r in cov]
  for j in range(d):
    dj = a[j][j]
    a[j][j] = dj*(1+lam) + (1e-9 if dj > 1e-12 else 1.0)
  return _gauss(a, d)


def _refit(m):
  "Re-solve every candidate, from the sums alone."
  m.fit_n = m.n
  if m.d == 0 or m.n < MIN_FIT:
    m.w, m.mu = None, None
    return
  m.mu  = [s / m.n for s in m.sx]
  m.muy = m.sy / m.n
  cov   = _cov(m)
  m.w   = [_ridge(cov, m.d, lam) for lam in LAMS]


def _fresh(m):
  "Never answer from a solve that predates the last batch."
  if m.n != m.fit_n and (m.n >= MIN_FIT or m.w is not None):
    _refit(m)


def _clip(m, y):
  "Stay inside the scores the panel has actually given."
  return y if m.lo is None else min(m.hi, max(m.lo, y))


def _lins(m, f):
  "What each candidate ridge says; the mean, while too soon."
  base = m.sy / m.n if m.n else 0.0
  if m.w is None: return [base] * len(LAMS)
  mu, muy, out = m.mu, m.muy, []
  for w in m.w:
    out += [base if w is None else
            muy + sum(wj*(fj-mj) for wj,fj,mj in zip(w,f,mu))]
  return out


#-- the bins: what the ridge keeps getting wrong -----------
def _bins_at(m, f):
  "Which bin each reading falls in; None where we cannot tell."
  out = []
  for i in range(len(m.cols)):
    col = m.xs[i]
    sd  = ezr.div(col)
    if col.n < BIN_MIN or sd <= 0: out += [None]; continue
    z = (f[2*i] - col.mu) / sd
    out += [min(BINS - 1, max(0, int((z + 2) * 2)))]
  return out


def _dev(m, bs):
  "The bins' nudge: the average correction they ask for."
  tot = k = 0
  for i, b in enumerate(bs):
    if b is None: continue
    cell = m.bins[i][b]
    if cell[0] < 1: continue
    tot += cell[1] * cell[0] / (cell[0] + BIN_M)
    k   += 1
  return tot / k if k else 0.0


def _learn_bins(m, bs, resid):
  "Each bin remembers, and slowly forgets, its own error."
  for i, b in enumerate(bs):
    if b is None: continue
    cell     = m.bins[i][b]
    cell[0] += 1
    a        = max(1.0 / cell[0], BIN_A)
    cell[1] += a * (resid - cell[1])


#-- scoring the candidates, before they see the batch ------
def _score(m, lins, dev, y):
  "Prequential error: how wrong was each candidate, just now?"
  best, pick = None, m.best
  for li, lin in enumerate(lins):
    errs = m.err[li]
    for gi, g in enumerate(GS):
      errs[gi] += abs(_clip(m, lin + g * dev) - y)
      if best is None or errs[gi] < best:
        best, pick = errs[gi], (li, gi)
  m.best = pick


#-- folding one batch in ------------------------------------
def _learn_cols(m, f, row, y):
  "The sums, the per-reading spreads, and the symbol tallies."
  d = m.d
  for j in range(d):
    fj = f[j]
    m.sx[j]  += fj
    m.sxy[j] += fj * y
    if fj:
      sj = m.sxx[j]
      for k in range(j, d): sj[k] += fj * f[k]
  m.n   += 1
  m.sy  += y
  m.syy += y * y
  m.lo  = y if m.lo is None else min(m.lo, y)
  m.hi  = y if m.hi is None else max(m.hi, y)
  for i, j in enumerate(m.cols):
    ezr.add(m.xs[i], f[2*i])
    v = row[j] if len(row) > j else "?"
    if not _num(v) and v != "?" and v is not None:
      e = m.enc[i].setdefault(v, [0, 0.0])
      e[0] += 1
      e[1] += y


def learn(model, row):
  """MODEL, after one more scored batch.

  Updates the sums in place and returns the same model.  No
  earlier batch is looked at again: the regression is re-read
  from the sums, not refit from the data (and the data is not
  even kept).  A row with no readable score is ignored."""
  m = model
  y = row[m.at] if len(row) > m.at else "?"
  if not _num(y): return m
  y = float(y)
  if m.n == 0: _offsets(m, row)
  f    = _feats(m, row)
  bs   = _bins_at(m, f)
  lins = _lins(m, f)
  dev  = _dev(m, bs)
  _score(m, lins, dev, y)                 # score, then learn
  if m.w is not None:
    _learn_bins(m, bs, y - _clip(m, lins[m.best[0]]))
  _learn_cols(m, f, row, y)
  if m.n - m.fit_n >= REFRESH: _refit(m)
  return m


#-- the two answers ----------------------------------------
def predict(model, row):
  """Expected Quality+ for one batch, from what we have seen.

  Uses ROW's readings only; the row's own score, if it
  carries one, is never read.  Left as a float (no rounding),
  and held inside the range of scores the panel has given so
  far.  0.0 before anything has been learned."""
  m = model
  if m.n == 0: return 0.0
  _fresh(m)
  f      = _feats(m, row)
  li, gi = m.best
  lin    = _lins(m, f)[li]
  dev    = _dev(m, f and _bins_at(m, f)) if m.w is not None else 0
  return float(_clip(m, lin + GS[gi] * dev))


def worth(model, row):
  """Is this batch worth sending to the panel?

  True when the predicted score reaches GOOD (6), in the
  direction the header asks for.  With nothing learned yet
  the answer is False: we do not spend the panel's time on a
  guess we cannot make."""
  if model.n == 0: return False
  y = predict(model, row)
  return bool(y >= GOOD) if model.better > 0 else bool(y <= GOOD)


#-- demo ---------------------------------------------------
def _demo(file):
  "Stream the train rows in one at a time, checking as we go."
  rows = list(ezr.csv(file))
  hdr, data = rows[0], rows[1:]
  random.seed(ezr.the.Seed)
  data = random.sample(data, len(data))
  n    = min(320, max(1, len(data) // 5))
  test, train = data[:n], data[n:]
  m    = start(hdr)
  at   = m.at
  t0   = time.time()
  print(f"\n-- learning {hdr[at]} one batch at a time "
        f"({len(train)} batches, {len(test)} held out) --")
  print("  seen    mae    acc   worth: prec   rec")
  seen = 0
  for row in train:
    learn(m, row)
    seen += 1
    if seen % 100 == 0 or seen == len(train):
      err = hit = tp = fp = fn = 0
      for r in test:
        y   = predict(m, r)
        was = r[at]
        err += abs(y - was)
        hit += round(y) == round(was)
        good = (was >= GOOD) if m.better > 0 else (was <= GOOD)
        if worth(m, r): tp += good; fp += not good
        else:           fn += good
      pre = tp / (tp + fp) if tp + fp else 0
      rec = tp / (tp + fn) if tp + fn else 0
      print(f"  {seen:>4}  {ezr.say(err/len(test), 3):>5}  "
            f"{ezr.say(100*hit/len(test), 1):>5}%  "
            f"       {ezr.say(100*pre, 1):>5}% "
            f"{ezr.say(100*rec, 1):>5}%")
  mu   = m.sy / m.n
  dull = sum(abs(mu - r[at]) for r in test) / len(test)
  print(f"\n  (always-mean mae : {ezr.say(dull, 3)})")
  print(f"  ridge, bin weight: {ezr.say(LAMS[m.best[0]], 4)}, "
        f"{ezr.say(GS[m.best[1]], 2)}")
  print(f"  seconds          : {ezr.say(time.time() - t0, 1)}")


if __name__ == "__main__":
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
