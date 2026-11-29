#!/usr/bin/env python3 -B
"""
step4.py: the winemaker's assistant, now working the line.

  start(names)        -> an empty model that knows only the header
  learn(model, row)   -> that model, after one more scored batch
  predict(model, row) -> the panel score to expect for one batch
  worth(model, row)   -> True if it is worth sending to the panel

Shapes are step1's: NAMES is the header row (a trailing "+" is a goal
to maximize, "-" one to minimize, everything else a lab reading), and
every ROW is one list of numbers.  A row handed to `learn` carries its
goals; a row handed to `predict` or `worth` need not -- its goal cells
are never read.

How this works, and why:

* The header work is already done upstream.  step2._target picks the
  column the panel fills in ("Quality+").  Every *other* column --
  including a second goal like "Alcohol-" -- comes off the same lab
  sheet, so it is an input, exactly as in step2 and step3.

* The earlier steps grew trees.  A tree cannot be nudged by one new
  row: you re-cut it, which is "starting over", and the workload here
  rules that out (1279 learns in a row).  So this step keeps the one
  model that *is* additive -- a ridge-regularized linear fit, over
  each reading and its square, so a reading can still have a sweet
  spot rather than only a direction.

  All the fit needs from the season is a pile of sums: n, sum y,
  sum y^2, sum x_j, sum x_j*y, and sum x_j*x_k.  `learn` adds one
  row's worth of those (253 multiply-adds at 22 features) and marks
  the coefficients stale.  Nothing is re-read, nothing is re-cut.

* `predict` solves for the coefficients only when they are stale --
  so the workload's 4,000 predicts across 13 blocks of learning pay
  for 13 solves of a 22x22 system, which is microseconds each.  The
  whole split runs in well under a second, far inside the 90s budget.

* The solve is done on *standardized* features, recovered from those
  same sums, with RIDGE added to the diagonal.  That does two useful
  jobs at once: it keeps a reading and its square (which are joined
  at the hip) from fighting each other, and early in the season, when
  n is small, it pulls every prediction gently back to the mean score
  seen so far.  Day one guesses "average", not "nonsense".

* Unknown or non-numeric cells are filled with that column's running
  mean (an ezr.Num per column, as usual), and predictions are clipped
  to the range of scores the panel has actually awarded.

`worth` is the line-side question: predicted score of WORTH (6) or
better means "send it".  Nothing about it is retrospective -- it asks
only what the model knows right now.
"""
# pylint: disable=invalid-name,protected-access

from typing import Any
import random
import time
from math import sqrt

import ezr
from ezr import Num, add, o, say, the
import step1
import step2
import step3

type ATOM = ezr.ATOM
type ROW = ezr.ROW
type ROWS = ezr.ROWS

_split = step1._split          # header off the top
_known = step2._known          # is this cell a real number?
_target = step2._target        # which column does the panel fill in?
_round = step3._round          # round half up, like a tasting sheet

#-- knobs --------------------------------------------------
RIDGE = 10.0            # shrink toward the mean; see the docstring
WORTH = 6.0             # "worth sending to the panel" starts here
POWERS = (1, 2)         # each reading, and its square


#-- small helpers ------------------------------------------
def _num(v: ATOM) -> bool:
  "A real number, not a bool and not '?'."
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _cell(model: Any, row: ROW, at: int) -> float:
  "ROW's reading in column AT; its running mean when we cannot read it."
  v = row[at] if at < len(row) else "?"
  if _num(v): return float(v)
  col = model.cols[at]
  return float(col.mu) if col.n else 0.0      # nothing known yet


def _x(model: Any, row: ROW) -> list[float]:
  "ROW as the feature vector the fit works in."
  out = []
  for at, power in model.spec:
    v = _cell(model, row, at)
    out.append(v if power == 1 else v * v)
  return out


def _gram(model: Any, i: int, j: int) -> float:
  "sum x_i*x_j.  Only the upper triangle is kept; it is symmetric."
  return model.g[i][j] if i <= j else model.g[j][i]


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
  "Gauss with partial pivoting.  A hopeless column just gets a 0."
  p = len(b)
  for i in range(p):
    big, who = abs(a[i][i]), i
    for r in range(i + 1, p):
      if abs(a[r][i]) > big: big, who = abs(a[r][i]), r
    if big < 1e-12:
      a[i][i], b[i] = 1.0, 0.0
      continue
    if who != i:
      a[i], a[who] = a[who], a[i]
      b[i], b[who] = b[who], b[i]
    ai, piv = a[i], a[i][i]
    for r in range(i + 1, p):
      f = a[r][i] / piv
      if f:
        ar = a[r]
        for c in range(i, p): ar[c] -= f * ai[c]
        b[r] -= f * b[i]
  x = [0.0] * p
  for i in range(p - 1, -1, -1):
    s = b[i] - sum(a[i][c] * x[c] for c in range(i + 1, p))
    x[i] = s / a[i][i] if abs(a[i][i]) > 1e-12 else 0.0
  return x


#-- the model ----------------------------------------------
def start(names: list[ATOM]) -> Any:
  """An empty model: it knows the header, and nothing else.

  SPEC lists the features (one per reading, plus its square); COLS
  keeps each reading's running mean for filling in blanks; the sums
  S, G, GY, SY and SYY are everything the fit will ever need.
  """
  names = [str(s) for s in (names or [])]
  at = _target(names) if names else 0
  tag = names[at] if names and at < len(names) else "+"
  spec, cols = [], {}
  for i, s in enumerate(names):
    if i == at or (s and s[-1] == "X"): continue   # target, or skipped
    cols[i] = Num(s if s and s[0].isupper() else "X" + s, i)
    for power in POWERS: spec.append((i, power))
  p = len(spec)
  return o(names=names, at=at, goal=-1 if tag[-1:] == "-" else 1,
           spec=spec, cols=cols, p=p,
           n=0, sy=0.0, syy=0.0, ylo=None, yhi=None,
           s=[0.0] * p, gy=[0.0] * p,
           g=[[0.0] * p for _ in range(p)],
           stale=True, w=None, b0=0.0)


def learn(model: Any, row: ROW) -> Any:
  """Fold one more scored batch into the sums.  No refit, no re-read.

  A row with no panel score still teaches us what the readings
  usually look like, so its lab cells update the column means; it
  just cannot join the fit.
  """
  for at, col in model.cols.items():
    if _known(row, at): add(col, row[at])
  if not _known(row, model.at): return model     # unjudged: no score
  y = float(row[model.at])
  x = _x(model, row)
  model.n += 1
  model.sy += y
  model.syy += y * y
  model.ylo = y if model.ylo is None else min(model.ylo, y)
  model.yhi = y if model.yhi is None else max(model.yhi, y)
  s, gy, g = model.s, model.gy, model.g
  for i in range(model.p):
    xi = x[i]
    s[i] += xi
    gy[i] += xi * y
    gi = g[i]
    for j in range(i, model.p): gi[j] += xi * x[j]
  model.stale = True              # the coefficients are now out of date
  return model


def _fit(model: Any) -> None:
  """Recover standardized normal equations from the sums, then solve.

  Z is the feature matrix, centered and scaled by the moments we
  already hold: Z'Z[j][k] = (G[j][k] - s[j]*s[k]/n)/(sd_j*sd_k) and
  Z'(y-ybar)[j] = (GY[j] - s[j]*SY/n)/sd_j.  RIDGE on the diagonal
  does the shrinking.  A flat column (sd 0) is dropped.
  """
  model.stale = False
  p, n = model.p, model.n
  model.w, model.b0 = None, model.sy / n if n else 0.0
  if n < 2 or not p: return
  ybar = model.sy / n
  mu = [model.s[j] / n for j in range(p)]
  sd = []
  for j in range(p):
    var = _gram(model, j, j) / n - mu[j] * mu[j]
    sd.append(sqrt(var) if var > 1e-18 else 0.0)
  a = [[0.0] * p for _ in range(p)]
  b = [0.0] * p
  for j in range(p):
    if not sd[j]:
      a[j][j] = 1.0               # flat: this feature says nothing
      continue
    b[j] = (model.gy[j] - model.s[j] * model.sy / n) / sd[j]
    for k in range(p):
      if not sd[k]: continue
      a[j][k] = ((_gram(model, j, k) - model.s[j] * model.s[k] / n)
                 / (sd[j] * sd[k]))
    a[j][j] += RIDGE
  w = _solve(a, b)
  beta = [w[j] / sd[j] if sd[j] else 0.0 for j in range(p)]
  model.w = beta
  model.b0 = ybar - sum(beta[j] * mu[j] for j in range(p))


def predict(model: Any, row: ROW) -> float:
  """The score to expect for ROW, from what the model has seen so far.

  Solves for the coefficients only if a `learn` has happened since
  the last solve, so a block of predicts costs one solve, not many.
  ROW's own goal cells are never read.
  """
  if model.stale: _fit(model)
  if not model.n: return 0.0              # nothing learned yet
  if model.w is None: return float(model.b0)
  x = _x(model, row)
  y = model.b0 + sum(wi * xi for wi, xi in zip(model.w, x))
  return float(min(model.yhi, max(model.ylo, y)))   # panel's own range


def worth(model: Any, row: ROW) -> bool:
  """Send this batch to the panel?

  True when the predicted score reaches WORTH (6).  For a minimized
  target, "reaches" of course means the other way round.
  """
  y = predict(model, row)
  return y >= WORTH if model.goal > 0 else y <= WORTH


#-- demo ---------------------------------------------------
def _marks(model: Any, test: ROWS, at: int) -> o:
  "Mark one block of predictions: mae, rounds-to-truth, worth calls."
  errs, hits = [], 0
  tp = fp = fn = 0
  for row in test:
    y, t = predict(model, row), row[at]
    errs.append(abs(y - t))
    hits += _round(y) == _round(t)
    sent, good = worth(model, row), t >= WORTH
    tp += sent and good
    fp += sent and not good
    fn += good and not sent
  n = len(test)
  return o(mae=sum(errs) / n, acc=hits / n,
           prec=tp / (tp + fp) if tp + fp else 0.0,
           rec=tp / (tp + fn) if tp + fn else 0.0)


def _report(rows: ROWS, every: int = 100) -> None:
  "Half the season to learn from, half never seen.  Mark as we go."
  names, data = _split(rows)
  at = _target(names)
  shuffled = random.sample(data, len(data))
  n = len(shuffled) // 2
  train = shuffled[:n]
  test = [r for r in shuffled[n:] if _known(r, at)]
  if not train or not test: return print("\n# not enough batches")

  t0 = time.time()
  model = start(names)
  print(f"\n# {names[at]}: learning on {len(train)}, "
        f"marked on {len(test)} unseen batches")
  print("  learned     mae   rounds   worth: prec    rec")
  for i, row in enumerate(train, 1):
    learn(model, row)
    if i % every == 0 or i == len(train):
      m = _marks(model, test, at)
      print(f"  {i:>7}  {say(m.mae,3):>6}  {say(100*m.acc):>5}%"
            f"         {say(100*m.prec):>5}%  {say(100*m.rec):>5}%")

  ys = [r[at] for r in test]
  mu = sum(r[at] for r in train if _known(r, at)) / max(
      1, sum(_known(r, at) for r in train))
  flat = sum(abs(mu - y) for y in ys) / len(ys)
  base = sum(y >= WORTH for y in ys) / len(ys)
  print(f"\n  always-{say(mu,2)} mae : {say(flat,3)} (the straw man)")
  print(f"  batches the panel would like : {say(100*base)}%")
  print(f"\n  (learns + {len(train)//every + 1} prediction sweeps: "
        f"{say(time.time() - t0)}s)")


def main(args: list[str]) -> None:
  "Read a CSV (default: ezr's -File) and work one season."
  rows = list(ezr.csv(args[0] if args else the.File))
  random.seed(the.Seed)
  _report(rows)


if __name__ == "__main__":
  import sys
  main(sys.argv[1:])
