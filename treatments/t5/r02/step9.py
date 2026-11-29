#!/usr/bin/env python3 -B
"""
step9.py: two more answers for the winemaker, built on ezr.py,
step2.py and step4.py.

  "Flag any lab sheet that looks wrong: a typo, a broken
   sensor, a reading that doesn't fit."
      -> odd(train, row)    -> True / False

  "Warn me when a batch is unlike anything we've made before,
   so I don't trust a prediction for it."
      -> novel(train, row)  -> True / False

Rows arrive as lists: train[0] is the header of strings, the
rest are numbers.  `row` is one batch.  Both answers read only
the lab sheet, so neither can be helped (or hurt) by whatever
panel score the batch happens to be carrying.

Five decisions shape this file.

1. NEITHER QUESTION IS ABOUT QUALITY.  Every step from 2 to 8
   was finally a statement about the panel's score, so every one
   of them carried a predictor.  These two are statements about
   the LAB SHEET -- are the numbers believable, and have we seen
   their like -- so step9 builds no predictor and reads no y
   value at all.  The panel's score column is dropped from the
   table outright (we append "X" to its name, which tells
   ezr.Cols to skip it), and Alcohol- is demoted to a plain
   reading exactly as in step2, because alcohol IS on the lab
   sheet and so is one of the cells we are being asked to vet.
   What is left is the sheet itself, and nothing else: no
   leakage is possible because there is nothing to leak from.

2. TWO DIFFERENT KINDS OF WRONG, KEPT APART.  `odd` says the
   numbers are not believable -- somebody typed 33 for pH, or a
   sensor is reading zero, or free SO2 came back above total
   SO2.  `novel` says the numbers ARE believable but we have
   never made wine like this, so a model trained on our books is
   extrapolating and its answer should not be trusted.  One is
   about a cell, the other about the batch as a whole, and a
   sheet can be both at once.  They stay separate because the
   cures differ: an odd sheet should be re-measured, a novel
   batch should be tasted rather than predicted.

3. WHAT `odd` CHECKS: THREE CHEAP, ROBUST TESTS.

     * the cell is not a number at all.  A "?" is not wrong --
       a reading nobody took is honest -- but a stray string
       where a number belongs is a typo, full stop.
     * the reading sits far outside where the books put that
       reading: past Tukey's far-out fence, three IQRs beyond
       the quartiles.  Quartiles and not means, because the
       scale a test uses must not be set by the very outliers
       the test is hunting.
     * the reading disagrees with what the other ten readings
       say it should be.  Each reading is predicted from all the
       others by a closed-form ridge fit read straight off sums
       -- the same arithmetic step4 uses, and literally step4's
       `_solve` -- and a residual more than FIT robust scales
       (MAD, again for the reason above) out is a reading that
       does not fit its own sheet.  This is the test that earns
       its keep: a free/total SO2 swap leaves both cells inside
       their own ranges and only the pair gives it away.

   One honest caveat: a single bad cell inflates several
   residuals at once, so the test can point next door to the
   real culprit.  `odd` only has to say the sheet looks wrong,
   which it does; the demo prints the worst-offending reading so
   a human can go look.

4. WHAT `novel` CHECKS: ONE JOINT TEST, IN ezr's OWN CURRENCY.
   "Unlike anything we've made" is a statement about distance,
   and ezr already measures distance between batches over the
   lab readings, each gap normalized by that column's own spread
   before it is root-mean-squared: xdist.  So novelty is the
   xdist to the NEAREST past batch, and the question is only
   whether that distance is bigger than the distances past
   batches keep from each other.  We answer it by calibration,
   not by a number we invent: take the nearest-neighbour
   distance of every batch in a reference cloud (leave-one-out,
   so the gauge and the test see the same cloud at the same
   density) and warn past the far-out fence of THAT
   distribution.  A reference cloud of REF rows keeps this fast
   and, more importantly, keeps the gauge and the test
   comparable -- a bigger cloud would make past batches look
   closer together than a new batch can ever be.

   One side effect is a feature: xdist treats an unknown reading
   as maximally far, so a sheet with cells missing drifts toward
   "novel".  That is the right warning -- we cannot vouch for a
   prediction about a batch we only half measured.

5. A WARNING NOBODY READS IS NO WARNING.  Both thresholds are
   set where real wine is rare rather than where it is merely
   uncommon, and the demo prints the false-alarm rate on clean
   unseen sheets next to the catch rate on sheets we broke on
   purpose, against a straw man that only knows each column's
   min and max.  The straw man catches a decimal slip and misses
   everything subtle -- notably a sheet whose readings each came
   from a different real batch, which it cannot flag even in
   principle.  With too few past batches to calibrate either
   test, both answers are False: no gauge, no claim.

Cost.  One table pass, 11 sorts of the train column values, one
d*d covariance and d small solves, and one O(REF^2) sweep for
the gauge (~33,000 xdists).  After that, per sheet, `odd` is 11
dot products over 11 weights and `novel` is REF xdists -- a few
milliseconds.  320 of each is a couple of seconds all in, and
the demo, which breaks every test sheet five different ways and
so does several times the stated workload, still prints a figure
far inside the 90s budget.
"""
# pylint: disable=bad-indentation,invalid-name
# pylint: disable=multiple-statements,protected-access
# pylint: disable=too-few-public-methods

import random
import sys
import time
from math import sqrt

import ezr
import step2
import step7
from ezr import Num, Tbl, adds, say, xdist
from step4 import _solve

#-- knobs --------------------------------------------------
FENCE = 3.0    # out of range: this many IQRs past the quartiles
FIT    = 5.0   # doesn't fit: this many robust scales of residual
NEAR   = 3.0   # novel: this many IQRs past the usual neighbour
LAM    = 0.05  # ridge, read on the correlation scale
MIN_N  = 20    # below this many batches, no gauge and no claim
REF    = 256   # past batches novelty is measured against
CASES  = 200   # demo only: sheets tried per kind of fault


#-- plumbing -----------------------------------------------
def _num(v) -> bool:
  "Is this cell a real number?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _pad(names: list[str], row: list) -> list:
  "A row long enough to index; short rows get '?' cells."
  k = len(names)
  return row if len(row) >= k else list(row) + ["?"]*(k-len(row))


def _target(names: list[str]):
  "The panel's score column (step2's rule), or None."
  try: return step2._target(names)
  except ValueError: return None


def _names(names: list[str], at) -> list[str]:
  """The score column gets an X, which tells ezr.Cols to drop it
  entirely -- these questions never read it.  The other goals
  lose their sign and become plain lab readings (decision 1)."""
  return [(s + "X" if i == at else
           s[:-1] if s[-1] in "+-!" else s)
          for i, s in enumerate(names)]


def _quantile(xs: list, p: float):
  "Nearest-rank quantile of a sorted list."
  if not xs: return None
  i = int(p * (len(xs) - 1) + 0.5)
  return xs[min(len(xs) - 1, max(0, i))]


def _mad(vs: list) -> tuple:
  """Middle and robust scale of VS: the median, and the median
  absolute deviation put on the same footing as a standard
  deviation.  Falls back to the sd if every value is identical
  but for a few."""
  if len(vs) < 4: return 0.0, 0.0
  xs = sorted(vs)
  m  = _quantile(xs, 0.5)
  s  = 1.4826 * _quantile(sorted(abs(v - m) for v in xs), 0.5)
  if s > 1e-12: return m, s
  c = adds(vs)
  return m, (c.sd if c.sd > 1e-12 else 0.0)


#-- the model ----------------------------------------------
class Model:
  """What the books say a lab sheet looks like.

  Three things, all read once: where each reading has been, what
  each reading should be given the others, and how far apart
  past batches sit."""

  def __init__(self, train: list[list]) -> None:
    self.names = list(train[0])
    self.at    = _target(self.names)      # never read, only hid
    rows       = [_pad(self.names, r) for r in train[1:]]
    self.tbl   = Tbl([_names(self.names, self.at)] + rows)
    self.cols  = [c for c in self.tbl.x if type(c) is Num]
    self.mu    = [c.mu for c in self.cols]
    rows       = self.tbl.rows
    self._fences(rows)
    self._fit(rows)
    self._cloud(rows)

  #-- where each reading has actually been
  def _fences(self, rows: list[list]) -> None:
    "Books' min and max, and Tukey's far-out fence (decision 3)."
    self.books, self.fence = {}, {}
    for c in self.cols:
      xs = sorted(r[c.at] for r in rows if _num(r[c.at]))
      if len(xs) < 4: continue
      lo, hi = xs[0], xs[-1]
      self.books[c.at] = (lo, hi)
      q1, q3 = _quantile(xs, 0.25), _quantile(xs, 0.75)
      iqr    = q3 - q1
      if len(xs) < MIN_N or iqr <= 0:    # thin or flat evidence:
        self.fence[c.at] = (lo, hi, max(1e-9, hi - lo))
      else:                              # ... fall back to range
        self.fence[c.at] = (q1 - FENCE*iqr, q3 + FENCE*iqr, iqr)

  #-- what each reading should be, given the other readings
  def _fit(self, rows: list[list]) -> None:
    """One ridge fit per reading, read off sums and solved with
    step4's own elimination.  Then the spread of its residuals,
    measured robustly, so the bad sheets in the books cannot set
    the bar they will be judged by."""
    self.w, self.scale = {}, {}
    cols, n = self.cols, len(rows)
    d = len(cols)
    if d < 3 or n < max(MIN_N, 5*d): return
    # one imputed copy of the readings; "?" becomes the mean
    xss = [[(r[c.at] if _num(r[c.at]) else self.mu[i])
            for i, c in enumerate(cols)] for r in rows]
    mu  = [sum(xs[i] for xs in xss)/n for i in range(d)]
    self.mu = mu
    C = [[0.0]*d for _ in range(d)]
    for xs in xss:                       # covariance, one pass
      for i in range(d):
        a, Ci = xs[i] - mu[i], C[i]
        for j in range(i, d): Ci[j] += a * (xs[j] - mu[j])
    for i in range(d):
      for j in range(i, d):
        C[i][j] /= n
        C[j][i]  = C[i][j]
    sd = [sqrt(C[i][i]) if C[i][i] > 1e-32 else 0.0
          for i in range(d)]
    for t in range(d):
      if not sd[t]: continue             # constant reading
      ps  = [i for i in range(d) if i != t]
      k   = len(ps)
      # rescale to correlations: units stop mattering, so the
      # one ridge below means the same for every reading
      R   = [[0.0]*k for _ in range(k)]
      rhs = [0.0]*k
      for a, i in enumerate(ps):
        if not sd[i]: R[a][a] = 1.0; continue
        rhs[a] = C[i][t] / (sd[i]*sd[t])
        for b, j in enumerate(ps):
          R[a][b] = C[i][j]/(sd[i]*sd[j]) if sd[j] else 0.0
        R[a][a] += LAM
      ws = _solve(R, rhs)
      if ws is None: continue            # collinear: no fit
      w = [0.0]*d
      for a, i in enumerate(ps):
        if sd[i]: w[i] = ws[a] * sd[t] / sd[i]
      self.w[t] = (w, mu[t] - sum(w[i]*mu[i] for i in range(d)))
    for t, (w, b) in self.w.items():
      at  = cols[t].at
      res = [xs[t] - (b + sum(w[i]*xs[i] for i in range(d)))
             for xs, r in zip(xss, rows) if _num(r[at])]
      m, s = _mad(res)
      if s: self.scale[t] = (m, s)

  #-- how far past batches sit from each other
  def _cloud(self, rows: list[list]) -> None:
    """A reference cloud, and the gauge: every member's distance
    to its nearest neighbour inside that same cloud (decision
    4).  We warn past the far-out fence of those distances."""
    rnd = random.Random(ezr.the.Seed)    # repeatable cloud
    self.ref = (rows if len(rows) <= REF
                else rnd.sample(rows, REF))
    self.cut, self.gauge = None, None
    k = len(self.ref)
    if k < MIN_N: return                 # no gauge, no claim
    best = [None]*k
    for i in range(k):                   # each pair, once
      for j in range(i+1, k):
        v = xdist(self.tbl, self.ref[i], self.ref[j])
        if best[i] is None or v < best[i]: best[i] = v
        if best[j] is None or v < best[j]: best[j] = v
    ds = sorted(v for v in best if v is not None)
    q1, q3 = _quantile(ds, 0.25), _quantile(ds, 0.75)
    self.gauge = ezr.o(mid=_quantile(ds, 0.5), q1=q1, q3=q3,
                       hi=ds[-1])
    self.cut = q3 + NEAR * max(q3 - q1, 1e-12)

  #-- does this sheet look wrong, and where?
  def flags(self, row: list) -> list:
    "Every complaint about ROW's readings, worst first."
    row = _pad(self.names, row)
    out, bad = [], set()
    xs = [(row[c.at] if _num(row[c.at]) else None)
          for c in self.cols]
    for i, c in enumerate(self.cols):
      v = row[c.at]
      if xs[i] is None:
        # a reading nobody took is honest; a word is not
        if v != "?":
          out.append(ezr.o(name=self.names[c.at], v=v, z=1e30,
                           why="not a number", want=None))
          bad.add(i)
        continue
      f = self.fence.get(c.at)
      if f:
        lo, hi, iqr = f
        if xs[i] < lo or xs[i] > hi:
          gap = lo - xs[i] if xs[i] < lo else xs[i] - hi
          out.append(ezr.o(name=self.names[c.at], v=xs[i],
                           z=gap/(iqr or 1e-9), want=None,
                           why="out of range"))
          bad.add(i)
    use = [(xs[i] if xs[i] is not None else self.mu[i])
           for i in range(len(self.cols))]
    for i, c in enumerate(self.cols):
      if i in bad or xs[i] is None: continue
      if i not in self.w or i not in self.scale: continue
      w, b   = self.w[i]
      med, s = self.scale[i]
      want   = b + sum(w[j]*use[j] for j in range(len(use)))
      z      = abs(xs[i] - want - med) / s
      if z > FIT:
        out.append(ezr.o(name=self.names[c.at], v=xs[i], z=z,
                         want=want, why="doesn't fit the rest"))
    out.sort(key=lambda f: -f.z)
    return out

  #-- how far is this batch from the nearest thing we have made?
  def near(self, row: list) -> float:
    "xdist to the closest batch in the reference cloud."
    row = _pad(self.names, row)
    if not self.ref: return 0.0
    return min(xdist(self.tbl, row, r) for r in self.ref)


#-- build once, reuse for every sheet ----------------------
_last = ezr.o(key=None, model=None)


def _model(train: list[list]) -> Model:
  "Cache on TRAIN's identity: 320 sheets, one set of gauges."
  key = (id(train), len(train), id(train[0]))
  if _last.key != key:
    _last.key, _last.model = key, Model(train)
  return _last.model


#-- the two answers ----------------------------------------
def odd(train: list[list], row: list) -> bool:
  """True if this lab sheet looks wrong.

  Wrong means one of three things: a cell that is not a number
  where a number belongs, a reading far outside where that
  reading has ever been on the books, or a reading that
  contradicts what the rest of the same sheet says it should be.

  A missing ("?") reading is not wrong, so it is not flagged --
  nobody mistyped a measurement they never took.  Only ROW's lab
  readings are read; the panel's score is never consulted, so
  this is a verdict on the paperwork, not on the wine."""
  if not train or len(train) < 2: return False
  return bool(_model(train).flags(row))


def novel(train: list[list], row: list) -> bool:
  """True if this batch is unlike any batch in TRAIN, so a
  prediction for it is an extrapolation and should not be
  trusted.

  Measured as ezr's xdist to the nearest past batch, compared
  against how far past batches sit from each other: a warning
  only when this batch is further from everything than past
  batches ever are from their own nearest neighbour.  With too
  few past batches to calibrate that comparison, the answer is
  False -- no gauge, no claim.

  Independent of `odd`: a sheet can be perfectly believable and
  still be the first of its kind, and a broken sheet is usually
  both."""
  if not train or len(train) < 2: return False
  m = _model(train)
  return m.cut is not None and m.near(row) > m.cut


#-- demo ---------------------------------------------------
def _said(f: ezr.o) -> str:
  "One complaint, as the cellar would hear it."
  name = step7.pretty(f.name)
  if f.why == "not a number":
    return f"{name} reads {f.v!r}, which is not a number"
  if f.why == "out of range":
    return (f"{name} reads {say(f.v,3)}, outside anything in "
            f"the books")
  return (f"{name} reads {say(f.v,3)} where the other readings "
          f"say about {say(f.want,3)}")


def report(rows: list[list]) -> None:
  "Train on half; vet the other half, clean and broken."
  names = rows[0]
  data  = random.sample(rows[1:], len(rows) - 1)
  n     = len(data) // 2
  train, test = [names] + data[:n], data[n:]
  t0    = time.perf_counter()
  m     = _model(train)
  seen  = test[:CASES]
  ats   = [c.at for c in m.cols]
  rnd   = random.Random(ezr.the.Seed)
  score = names[m.at] if m.at is not None else "none"

  def bend(row: list, how) -> tuple:
    "A copy of ROW with one known fault put in, and its name."
    out = list(_pad(names, row))
    if how is None: return out, ""
    if how == "typo":                      # decimal point slips
      at = rnd.choice(ats)
      out[at] = (out[at]*10 if _num(out[at]) else 10)
      return out, names[at]
    if how == "stuck":                     # sensor reads zero
      at = rnd.choice(ats)
      out[at] = 0
      return out, names[at]
    if how == "swap":                      # two cells exchanged
      a, b = rnd.sample(ats, 2)
      out[a], out[b] = out[b], out[a]
      return out, f"{names[a]}/{names[b]}"
    if how == "mixed":       # every reading from another batch
      for at in ats:
        out[at] = _pad(names, rnd.choice(train[1:]))[at]
      return out, "all"
    for at in ats:                         # past the books
      lo, hi = m.books.get(at, (0, 1))
      out[at] = hi + 0.5*(hi - lo)
    return out, "all"

  def outside(row: list) -> bool:
    "The straw man: any reading past that column's min or max."
    r = _pad(names, row)
    return any(_num(r[at]) and not lo <= r[at] <= hi
               for at, (lo, hi) in m.books.items())

  print(f"\n# {len(seen)} unseen lab sheets, as they came and "
        f"with faults put in")
  print(f"  {len(train)-1} past sheets on the books, "
        f"{len(m.cols)} readings vetted, "
        f"{score} never read")
  print(f"  {'what we sent in':<34} {'odd':>6} {'novel':>7} "
        f"{'min/max':>9}")
  shown = {}
  for tag, how in (("as they came", None),
                   ("one reading x10 (a typo)", "typo"),
                   ("one sensor stuck at zero", "stuck"),
                   ("two readings swapped", "swap"),
                   ("readings from different batches", "mixed"),
                   ("every reading past the books", "beyond")):
    made = [bend(r, how) for r in seen]
    shown[how] = made
    a = adds(float(odd(train, r)) for r, _ in made)
    b = adds(float(novel(train, r)) for r, _ in made)
    c = adds(float(outside(r)) for r, _ in made)
    print(f"  {tag:<34} {100*a.mu:>5.0f}% {100*b.mu:>6.0f}% "
          f"{100*c.mu:>8.0f}%   "
          + ("(false alarms)" if how is None else ""))
  print("  the first row is the false-alarm rate; the rest are "
        "catch rates")
  print("  min/max = any reading outside its column's min or "
        "max   (the straw man)")

  if m.gauge:
    print("\n# the gauge novel is read against")
    print(f"  a past batch's nearest neighbour sits at "
          f"{say(m.gauge.mid,3)} (middling), "
          f"{say(m.gauge.hi,3)} (furthest)")
    print(f"  we warn past {say(m.cut,3)}: further from "
          f"everything than past batches ever are")

  print("\n# what odd actually said")
  for how, label in (("typo", "we multiplied one reading by 10"),
                     ("swap", "we swapped two readings")):
    told = 0
    for row, where in shown[how]:
      fs = m.flags(row)
      if not fs or told >= 2: continue
      told += 1
      print(f"\n  ({label}: {where})")
      print(f"  {_said(fs[0])}")
      for f in fs[1:3]: print(f"  ... and {_said(f)}")
  told = 0
  for row, _ in shown[None]:
    fs = m.flags(row)
    if not fs or told >= 2: continue
    told += 1
    print(f"\n  (a sheet we did not touch at all)")
    print(f"  {_said(fs[0])}")

  print("\n# the two answers are not the same answer")
  both = [r for r, _ in shown["mixed"]
          if novel(train, r) and not odd(train, r)]
  print(f"  of the mixed-up sheets, {len(both)} read as "
        f"believable numbers we have never seen together")
  print(f"  those are the ones to taste, not to predict")

  print(f"\n  all of the above took "
        f"{time.perf_counter()-t0:.1f}s (budget: 90s)")


def main(args: list[str]) -> None:
  "step9.py [csvfile]"
  file = args[0] if args else ezr.the.File
  random.seed(ezr.the.Seed)
  report(list(ezr.csv(file)))


if __name__ == "__main__":
  main(sys.argv[1:])
