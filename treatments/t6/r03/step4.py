#!/usr/bin/env python3 -B
"""
step4.py: two more answers for the winemaker, built on ezr.py,
step2.py and step3.py.

  "As each new batch comes off the line, tell me right away
   whether it's worth sending to the panel."
      -> worth(model, row)      # True = send it

  "Keep sharpening your sense of what makes a good batch as this
   season's scores come in, without starting over."
      -> start(names), learn(model, row), predict(model, row)

NAMES is the header row (names ending `+` are maximized goals,
`-` minimized, the rest are lab readings).  ROW is one batch: for
`learn` it carries its panel score, for `predict` and `worth` only
its lab readings are ever read, so a batch fresh off the line (no
score yet, or a score we are pretending not to know) is handled
the same way.

Why not step2's trees.  A tree has to see all its rows before it
can choose a split, so每 new score would mean refitting.  Here the
model is a running summary instead: every piece of it is updated
by `add`-ing one row, so `learn` costs the same on row 1279 as on
row 1, and nothing is ever rebuilt.

What the model keeps.  Three things, all incremental:

  * an ezr table of the header alone, fed by `addCols`, so each
    column's running mean and spread (hence `norm`) stay current
    without storing a single row;
  * one bin expert per lab reading: the reading is cut into BINS
    slices by `norm`, and each slice keeps a `Num` of the scores
    seen in it.  A slice's estimate is pulled toward the overall
    mean by SHRINK pseudo-rows, so a thin slice cannot shout;
  * one linear expert over all the readings at once, updated by
    recursive least squares -- a rank-one update of the weights
    and of an inverse covariance matrix, which lands on the same
    answer a batch ridge fit would, one row at a time.

How they are combined.  Before each row is learned from, it is
first used to score the experts we already had (prequential: we
are always graded on a batch we had not yet seen).  Those running
squared errors become inverse-variance weights, per lab reading
and between the two experts, so the model quietly leans on
whatever has actually been predicting well.  Early on, with
nothing to go on, it just reports the running mean score.

`worth` is `predict` against the panel threshold: PANEL (6) or
better goes to the panel.  It is deliberately a plain comparison
on the estimate -- the winemaker asked for a yes/no at the line,
and step3's `certify` is the place for "is this gap real?".

Cost.  Per `learn`: one pass over the readings plus a d-by-d
rank-one update, d = 11 here -- a few hundred arithmetic ops.
Per `predict`: one pass over the readings and one dot product.
The whole workload (1279 learns and ~4,000 predicts) is well
under a second, far inside the 90s budget.
"""
# pylint: disable=bad-indentation,invalid-name,multiple-statements

import sys, random, time
from math import isfinite
import ezr
from ezr import Num, Sym, Tbl, addCols, add, norm, csv, say
import step2
from step2 import _goalAt
import step3
from step3 import _nearest

PANEL  = 6      # send to the panel at this predicted score or better
BINS   = 6      # slices per lab reading
SHRINK = 4.0    # pseudo-rows of the overall mean, added to a slice
WARM   = 10     # scored rows before we start grading our experts
RIDGE  = 1.0    # how firmly the linear expert starts at zero
EPS    = 0.01   # keeps the inverse-variance weights finite

#-- helpers ------------------------------------------------
def _cell(row: list, at: int):
  "ROW's AT-th cell; short rows read as unknown."
  return row[at] if at < len(row) else "?"

def _goal(model: "ezr.o") -> "ezr.COL":
  "The running summary of the score we predict."
  return model.tbl.cols[model.at]

def _bin(col: "ezr.COL", v) -> "int | str | None":
  "Which slice of COL holds V?  None if we cannot tell."
  if v == "?": return None
  if type(col) is Sym: return v
  z = norm(col, v)                       # 0..1, logistic
  return min(BINS - 1, max(0, int(z * BINS)))

def _feats(model: "ezr.o", row: list) -> list:
  "ROW's numeric readings on 0..1, plus a bias term."
  out = []
  for c in model.lin:
    v = _cell(row, c.at)
    out += [0.5 if v == "?" else norm(c, v)]
  return out + [1.0]

#-- the linear expert: recursive least squares -------------
def _dot(w: list, x: list) -> float:
  "Inner product."
  return sum(a * b for a, b in zip(w, x))

def _rls(model: "ezr.o", x: list, y: float) -> None:
  "One rank-one update of the weights and inverse covariance."
  P, w, d = model.P, model.w, len(x)
  Px = [sum(P[i][j] * x[j] for j in range(d)) for i in range(d)]
  denom = 1.0 + _dot(x, Px)
  if denom <= 1e-12 or not isfinite(denom): return
  err = y - _dot(w, x)
  k   = [p / denom for p in Px]
  for i in range(d): w[i] += k[i] * err
  for i in range(d):
    Pi = P[i]
    for j in range(d): Pi[j] -= k[i] * Px[j]

#-- the two experts, asked for an estimate -----------------
def _linGuess(model: "ezr.o", row: list) -> float:
  "The linear expert's score for ROW."
  v = _dot(model.w, _feats(model, row))
  return v if isfinite(v) else _goal(model).mu

def _binsGuess(model: "ezr.o", row: list) -> float:
  "The bin experts, weighted by how well each has been doing."
  gmu, num, den = _goal(model).mu, 0.0, 0.0
  for c in model.tbl.x:
    b = _bin(c, _cell(row, c.at))
    if b is None: continue
    k = model.bins[c.at].get(b)
    if k is None or k.n == 0: continue
    est = (k.mu * k.n + SHRINK * gmu) / (k.n + SHRINK)
    p   = model.perf[c.at]
    mse = p.mu if p.n >= WARM else 1.0
    w   = (k.n / (k.n + SHRINK)) / (mse + EPS)
    num, den = num + w * est, den + w
  return num / den if den else gmu

def _weight(p: "ezr.COL") -> float:
  "Inverse variance: an expert earns its say by being right."
  return 1.0 / ((p.mu if p.n >= WARM else 1.0) + EPS)

#-- the four requests --------------------------------------
def start(names: list) -> "ezr.o":
  """An empty model that knows only the header row NAMES.

  It has seen no batches, so `predict` reports 0.0 until the
  first scored batch arrives via `learn`."""
  if not names: raise ValueError("step4: no header row")
  tbl = Tbl([list(names)])                 # header only: no rows
  at  = _goalAt(tbl)
  lin = [c for c in tbl.x if type(c) is Num]
  d   = len(lin) + 1
  return ezr.o(
    tbl=tbl, at=at, lo=None, hi=None,
    bins={c.at: {} for c in tbl.x},        # reading -> slice -> Num
    perf={c.at: Num() for c in tbl.x},     # reading -> its mse
    lin=lin, w=[0.0] * d,
    P=[[(1.0 / RIDGE if i == j else 0.0) for j in range(d)]
       for i in range(d)],
    perfLin=Num(), perfBin=Num())

def learn(model: "ezr.o", row: list) -> "ezr.o":
  """The model after seeing one more scored batch.

  ROW carries its goals.  Nothing is refitted: the column stats,
  the bin experts and the linear expert are each nudged by this
  one row.  MODEL is updated in place and handed back."""
  y   = _cell(row, model.at)
  col = _goal(model)
  if y != "?" and col.n >= WARM:     # grade ourselves on a row
    add(model.perfBin, (_binsGuess(model, row) - y) ** 2)
    add(model.perfLin, (_linGuess(model, row) - y) ** 2)
    gmu = col.mu                     # ...we have not learned yet
    for c in model.tbl.x:
      b = _bin(c, _cell(row, c.at))
      k = model.bins[c.at].get(b) if b is not None else None
      if k and k.n:
        est = (k.mu * k.n + SHRINK * gmu) / (k.n + SHRINK)
        add(model.perf[c.at], (est - y) ** 2)
  addCols(model.tbl, row)            # running stats, no row kept
  if y == "?": return model           # readings still taught us
  model.lo = y if model.lo is None else min(model.lo, y)
  model.hi = y if model.hi is None else max(model.hi, y)
  for c in model.tbl.x:
    b = _bin(c, _cell(row, c.at))
    if b is not None:
      add(model.bins[c.at].setdefault(b, Num()), y)
  _rls(model, _feats(model, row), y)
  return model

def predict(model: "ezr.o", row: list) -> float:
  """Predicted Quality+ for one batch, from what MODEL has seen.

  Only ROW's lab readings are read, so an unscored batch is fine.
  The answer is held inside the range of scores seen so far."""
  col = _goal(model)
  if col.n == 0: return 0.0
  gmu = col.mu
  pb  = _binsGuess(model, row)
  pl  = _linGuess(model, row) if col.n >= WARM else gmu
  wb, wl = _weight(model.perfBin), _weight(model.perfLin)
  out = (wb * pb + wl * pl) / (wb + wl)
  if not isfinite(out): out = gmu
  if model.lo is not None: out = max(model.lo, min(model.hi, out))
  return float(out)

def worth(model: "ezr.o", row: list) -> bool:
  """True if this batch looks worth sending to the panel, i.e.
  its predicted Quality+ is PANEL (6) or more."""
  return predict(model, row) >= PANEL - 1e-9

#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)

def eg_step4() -> None:
  "Read -File, then stream the train rows past one model."
  rows = list(csv(ezr.the.File))
  head, data = rows[0], rows[1:]
  rng   = random.Random(ezr.the.Seed)
  shuf  = rng.sample(data, len(data))
  n     = len(shuf) * 4 // 5
  train, test = shuf[:n], shuf[n:]
  m, at, t0 = start(head), None, time.time()
  at = m.at
  print(f"\n# streaming {len(train)} scored batches past one "
        f"model, scoring {len(test)} held out")
  print(f"  {'seen':>5} {'right':>7} {'mae':>6} {'sent':>6}")
  def report(seen: int) -> None:
    hits = k = sent = 0
    err  = 0.0
    for r in test:
      sent += worth(m, r)
      y = _cell(r, at)
      if y == "?": continue
      k    += 1
      yhat  = predict(m, r)
      err  += abs(yhat - y)
      hits += _nearest(yhat) == _nearest(y)
    k = max(1, k)
    print(f"  {seen:>5} {say(100*hits/k)+'%':>7} "
          f"{say(err/k):>6} {sent:>6}")
  for i, row in enumerate(train, 1):
    learn(m, row)
    if i % 100 == 0 or i == len(train): report(i)
  print(f"\n  mean {head[at]} so far = {say(_goal(m).mu)}")
  print(f"  elapsed = {say(time.time()-t0)}s")

if __name__ == "__main__":
  ezr.main(sys.argv[1:] or ["--step4"], globals())
