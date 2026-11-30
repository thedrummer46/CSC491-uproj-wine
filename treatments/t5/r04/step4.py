#!/usr/bin/env python3 -B
"""
step4.py: the winemaker's line-side questions.

  "As each new batch comes off the line, tell me right away
   whether it's worth sending to the panel."
      -> worth(model, row)      # True = call the panel

  "Keep sharpening your sense of what makes a good batch as
   this season's scores come in, without starting over."
      -> start(names), learn(model, row), predict(model, row)

Rows arrive as in step1-3: the header names the columns and
Quality+ is the panel's verdict, the one thing we predict.
Alcohol- is something the winemaker wants low, but it is
printed on the lab sheet before the panel sits, so here it is
a clue, never the answer.  start() is handed that header and
nothing else; everything the model knows, it learned one
batch at a time.

WHY NOT A TREE.  step2 bags regression trees and they read
this data better than anything below.  But a tree earns each
split by sorting every row it owns, so folding in one new
batch means re-sorting -- keeping the whole cellar in memory
and growing the trees again.  That is starting over, the one
thing this question rules out.  So step4 trades some accuracy
for a model that can move one row at a time.

WHAT WE KEEP INSTEAD.  Only sufficient statistics.  For each
lab reading (and its square, so the surface can bend) we hold
a running mean and spread, its running covariance with every
other feature, and its covariance with the panel's score.
One batch updates those in O(features^2) -- a few hundred
multiplies, in the same Welford style ezr.add uses for a Num.
No rows are stored and none are revisited, so learn costs the
same on batch 1279 as on batch 1.

WHEN THE FIT HAPPENS.  Those statistics are not yet a model;
one small solve turns them into weights.  learn only marks
the weights stale, and the next predict rebuilds them, so a
burst of 100 arrivals followed by 320 predictions pays for
one solve, not 100 and not 320.  The solve works on the
correlation scale, so total SO2 and density are comparable,
and it adds a shrink of -Ridge plus features/rows: heavy when
the season is young and only a handful of batches have been
scored, fading as the evidence piles up.  Predictions are
then held inside the range of scores the panel has actually
written down.

WHAT THAT MEANS FOR WORTH.  Shrink pulls early guesses toward
the cellar's average, so in the first weeks few batches clear
6 and worth says no to almost everything.  That is the model
being honest about thin evidence, not a bug; the calls open
up as scores come in.  worth is the plain reading of the
request -- predicted Quality+ of -Worth or more -- not the
kinder "would round to 6".

NO LEAKAGE.  The score column is never a feature, so predict
cannot see it even when the row it is handed still carries
it, and learn only reads it as the thing to be explained.

COST.  learn is ~250 multiplies; predict is ~22 and a cached
solve of a 22x22 system every 100 arrivals.  The whole
workload -- 1279 arrivals and ~4,000 predictions -- lands in
well under a second, far inside the 90 the winemaker allows.

Options:
      -Ridge=0.05      learn: shrink, in correlation units
      -Worth=6         worth: the score worth a panel's time
"""
# pylint: disable=invalid-name,multiple-statements
# pylint: disable=protected-access

import random
import re
import time
from math import floor
from typing import Any

import ezr
from ezr import Num, add, atom, div, o, the

from step2 import _at, _scored, _split

for _k, _v in re.findall(r"(\w+)=(\S+)", __doc__ or ""):
  the[_k] = the._defaults[_k] = atom(_v)


#-- the model ----------------------------------------------
def start(names: list) -> Any:
  """An empty model that knows only the header: which column
  the panel fills in, and which readings are clues."""
  names = [str(s).strip() for s in names]
  ty = _at(names)
  xs = [at for at, s in enumerate(names)
        if at != ty and (s or " ")[-1] != "X"]
  cols = []
  for at in xs:                     # a reading, then its bend
    cols += [Num(names[at], len(cols))]
    cols += [Num(names[at] + "^2", len(cols))]
  d = len(cols)
  return o(names=names, ty=ty, xs=xs, d=d, n=0, cols=cols,
           c=[[0.0] * d for _ in range(d)], cy=[0.0] * d,
           y=Num(names[ty] if ty < len(names) else "Y+", ty),
           lo=None, hi=None, w=None)


def _feats(m: Any, row: list) -> list:
  "This batch as features.  An unmeasured cell sits at the mean."
  out = []
  for i, at in enumerate(m.xs):
    v = row[at] if at < len(row) else "?"
    if isinstance(v, (int, float)) and not isinstance(v, bool):
      v = float(v)
      out += [v, v * v]
    else:
      out += [m.cols[2 * i].mu, m.cols[2 * i + 1].mu]
  return out


#-- one more batch -----------------------------------------
def learn(model: Any, row: list) -> Any:
  """Fold one scored batch into the running statistics.  O(d^2),
  keeps no rows, and never refits: it just marks the weights
  stale for the next predict.  Returns the same model."""
  m = model
  if not _scored(row, m.ty): return m    # unscored: nothing yet
  y = float(row[m.ty])
  x = _feats(m, row)                     # before the means move
  cols = m.cols
  dxo = [v - col.mu for v, col in zip(x, cols)]
  for v, col in zip(x, cols): add(col, v)
  dxn = [v - col.mu for v, col in zip(x, cols)]
  mu0 = m.y.mu
  add(m.y, y)                            # ezr keeps mu and sd
  dyn = y - m.y.mu
  m.n += 1
  if m.n > 1:                            # online covariance
    cy, c = m.cy, m.c
    for j in range(m.d):
      a = dxo[j]
      if a:
        cj = c[j]
        for k in range(j, m.d): cj[k] += a * dxn[k]
        cy[j] += a * dyn
  m.lo = y if m.lo is None else min(m.lo, y)
  m.hi = y if m.hi is None else max(m.hi, y)
  m.w = None                             # the fit is now stale
  _ = mu0                                # (kept for clarity)
  return m


#-- turning statistics into weights ------------------------
def _solve(a: list, k: int) -> list | None:
  "Gauss-Jordan on a K x (K+1) augmented matrix; None if flat."
  for i in range(k):
    p = max(range(i, k), key=lambda r: abs(a[r][i]))
    if abs(a[p][i]) < 1e-12: return None
    a[i], a[p] = a[p], a[i]
    piv, rw = a[i][i], a[i]
    for j in range(i, k + 1): rw[j] /= piv
    for r in range(k):
      f = a[r][i]
      if r != i and f:
        ar = a[r]
        for j in range(i, k + 1): ar[j] -= f * rw[j]
  return [a[i][k] for i in range(k)]


def _fit(m: Any) -> None:
  "Least squares on what we have seen.  One solve per burst."
  m.w = [0.0] * m.d
  if m.n < 3: return                  # too thin: use the mean
  sy = div(m.y)
  sd = [div(col) for col in m.cols]
  use = [j for j in range(m.d) if sd[j] > 1e-12]
  if not use or sy <= 1e-12: return   # no spread to explain
  lam = the.Ridge + m.d / m.n         # shrink, fading with rows
  k, dn = len(use), m.n - 1
  a = [[0.0] * (k + 1) for _ in range(k)]
  for i, j in enumerate(use):
    ai = a[i]
    for b, l in enumerate(use):
      lo, hi = (j, l) if j <= l else (l, j)
      ai[b] = m.c[lo][hi] / (dn * sd[j] * sd[l])
    ai[i] += lam
    ai[k] = m.cy[j] / (dn * sd[j] * sy)
  ws = _solve(a, k)
  if ws is None: return
  for i, j in enumerate(use): m.w[j] = ws[i] * sy / sd[j]


#-- the two answers ----------------------------------------
def predict(model: Any, row: list) -> float:
  """The score the panel will give this batch, from everything
  the model has been shown so far, held inside the range of
  scores the panel has actually written down."""
  m = model
  if m.w is None: _fit(m)
  if m.lo is None: return 0.0         # nothing learned yet
  x = _feats(m, row)
  y = m.y.mu
  for j, w in enumerate(m.w):
    if w: y += w * (x[j] - m.cols[j].mu)
  return float(min(m.hi, max(m.lo, y)))


def worth(model: Any, row: list) -> bool:
  "Is this batch worth the panel's time?  Predicted score >= 6."
  return predict(model, row) >= the.Worth


#-- demos --------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)


def _halves() -> tuple:
  "Split -File into arriving batches and held-back ones."
  names, data = _split(list(ezr.csv(the.File)))
  ty = _at(names)
  data = [r for r in data if _scored(r, ty)]
  random.shuffle(data)
  n = len(data) // 2
  return names, data[:n], data[n:], ty


def _report(m: Any, test: list, seen: int, ty: int) -> None:
  "One line: where the model stands after SEEN batches."
  err = hit = near = yes = 0
  for r in test:
    y = predict(m, r)
    err += abs(y - r[ty])
    hit += int(floor(y + 0.5)) == int(floor(r[ty] + 0.5))
    near += abs(y - r[ty]) <= 1
    yes += worth(m, r)
  n = len(test)
  print(f"{seen:>5}  {ezr.say(err / n, 3):>6}"
        f"  {ezr.say(100 * hit / n):>6}%"
        f"  {ezr.say(100 * near / n):>7}%  {yes:>6}")


def eg_online() -> None:
  "Stream half of -File through learn; grade as it arrives."
  names, train, test, ty = _halves()
  m = start(names)
  t0 = time.time()
  print(f"goal {names[ty]}   {len(train)} batches arrive,"
        f" {len(test)} held back\n")
  print(" seen     mae   exact  within1   worth")
  for i, r in enumerate(train, 1):
    learn(m, r)
    if i % 100 == 0 or i == len(train): _report(m, test, i, ty)
  print(f"\nsecs  {ezr.say(time.time() - t0)}  (budget 90)")


def eg_worth() -> None:
  "Learn on half of -File; audit the worth calls on the rest."
  names, train, test, ty = _halves()
  m = start(names)
  for r in train: learn(m, r)
  tp = fp = fn = tn = 0
  for r in test:
    call, good = worth(m, r), r[ty] >= the.Worth
    if call and good: tp += 1
    elif call: fp += 1
    elif good: fn += 1
    else: tn += 1
  sent, good = tp + fp, tp + fn
  print(f"worth = predicted {names[ty]} >= {the.Worth}"
        f"   ({len(test)} unseen batches)")
  print(f"sent to the panel   {sent}"
        f"   of {good} that would have scored well")
  if sent:
    print(f"of those sent       {ezr.say(100 * tp / sent)}%"
          " scored well")
  if good:
    print(f"of the good ones    {ezr.say(100 * tp / good)}%"
          " were sent")
  print(f"held back           {tn + fn}"
        f"   ({tn} rightly, {fn} missed)")


def eg_all() -> None:
  "The whole workload for one split, on the clock."
  names, train, test, ty = _halves()
  m = start(names)
  t0 = time.time()
  preds = 0
  for i, r in enumerate(train, 1):
    learn(m, r)
    if i % 100 == 0:
      for t in test: predict(m, t)
      preds += len(test)
  err = sum(abs(predict(m, r) - r[ty]) for r in test)
  hit = sum(int(floor(predict(m, r) + 0.5))
            == int(floor(r[ty] + 0.5)) for r in test)
  yes = sum(worth(m, r) for r in test)
  secs = time.time() - t0
  print(f"learn     {len(train)} batches, one at a time")
  print(f"predict   {preds + 2 * len(test)} calls")
  print(f"mae       {ezr.say(err / len(test), 3)}"
        f"   exact {ezr.say(100 * hit / len(test))}%")
  print(f"worth     {yes} of {len(test)} sent to the panel")
  print(f"secs      {ezr.say(secs)}  (budget 90)")


if __name__ == "__main__":
  import sys
  ezr.main(sys.argv[1:] or ["--online"], globals())
