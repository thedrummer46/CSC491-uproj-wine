#!/usr/bin/env python3 -B
"""
step9.py: flags a lab sheet that looks wrong, or a batch unlike any other.

  "Flag any lab sheet that looks wrong: a typo, a broken
   sensor, a reading that doesn't fit."   -> odd(train, row)

  "Warn me when a batch is unlike anything we've made
   before, so I don't trust a prediction for it."
                                        -> novel(train, row)

Rows arrive as a list of lists: row[0] of TRAIN is the header
of strings, the rest are numbers.  In the header a name ending
in "+" is a goal to maximize, "-" one to minimize, everything
else a lab reading.

Which columns are read.  Every numeric column except the
panel's own score (Quality+, found the way step2 finds it).
So Alcohol- is read: it is marked as a goal, but it is also a
number the lab measures long before the panel sits, and the
density/alcohol/sugar relations are exactly what catch a bent
sheet.  The panel's score is left out of both answers on
purpose: novel() must be answerable before the panel sits,
and neither answer should lean on the very number the rest of
this assistant is trying to predict.

Nothing here fits a model of Quality+, so nothing here waits
on step2.  Both answers come from three cheap summaries of
the training batches, built once per train rows:

  * per reading, a robust middle and spread (median, and the
    larger of MAD and IQR), plus the range ever seen.  This
    catches the typo and the stuck sensor: a decimal point in
    the wrong place lands many spreads from the middle.
  * per reading, a ridge regression of that reading on all
    the others, read off one covariance matrix, and the
    typical size of its error.  This catches "a reading that
    doesn't fit": each number is checked against what the
    rest of the sheet says it should have been, so a density
    that disagrees with its own alcohol and sugar is caught
    even though, on its own, it looks ordinary.
  * the readings of every past batch, robustly scaled, so a
    new batch can be measured against its nearest
    neighbours.

Where the two lines are drawn is decided by the data, not
typed in here.  A sheet is odd when its worst reading beats
both a fixed floor (Z_WILD robust spreads, or the training
range overrun by Z_OUT) and the ODD_RATE quantile of the same
score over the training batches.  A batch is novel when the
distance to its NEAR-th most similar past batch beats the
NOVEL_RATE quantile of the same distance among the training
batches themselves (leaving each one out of its own
neighbourhood).  So each flag fires on about ODD_RATE /
NOVEL_RATE of ordinary batches, whatever the cellar's
chemistry happens to look like.

Two deliberate asymmetries, when there is too little history
to judge.  odd() says False: calling a sheet wrong with no
baseline is a guess.  novel() says True: with nothing to
compare against, every batch *is* unlike what we have made,
and the point of the warning is to withhold trust.

Costs.  No model fitting.  Building the summaries is one pass
for the covariances, one for the errors, and REF reference
batches scored against the pool; each later call is one scan
of the readings plus one sweep over the pool.  So 320 odds
plus 320 novels, fit included, run in a few seconds, not
ninety.
"""
import heapq
import math
import random
import sys
import time

import ezr
import step2

MIN_ROWS    = 12     # fewer training batches than this: no baseline
MIN_KNOWN   = 8      # fewest readable cells before a reading counts
Z_WILD      = 6.0    # robust spreads from the middle = fully odd
Z_OUT       = 2.0    # ... or this far outside the range ever seen
Z_FIT       = 6.0    # ... or this many of its own errors off-model
ODD_RATE    = .02    # share of training sheets odd() may flag
RARE        = .01    # a blank is odd if blanks are rarer than this
CLIP        = 6.0    # one wild reading cannot swamp a distance
NEAR        = 5      # novelty is distance to the NEARth neighbour
NOVEL_RATE  = .02    # share of training batches novel() may flag
NOVEL_SLACK = 1.15   # ... and a little room, to stay slow to warn
POOL        = 1200   # most past batches held for the search
REF         = 250    # ... and most used to calibrate the line
RIDGE       = 1e-6   # steadies the per-reading regressions


#-- misc ---------------------------------------------------
def _num(v):
  "Is V a number we can do arithmetic on?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _bare(s):
  "A column name, with any goal mark taken off."
  s = str(s).strip()
  return s[:-1].strip() if s and s[-1] in "+-!" else s


def _q(vs, p):
  "The P quantile of the already sorted VS."
  if not vs: return 0.0
  i = int(p * (len(vs) - 1) + .5)
  return vs[min(len(vs) - 1, max(0, i))]


def _cell(row, at):
  "ROW's cell at AT, or '?' when the sheet is short of it."
  return row[at] if len(row) > at else "?"


def _gauss(a, d):
  "Solve A w = b for the augmented rows A|b, in place."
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


#-- one reading, summarized robustly -----------------------
def _col(rows, j, name):
  """What reading J usually looks like; None if it cannot say.

  Middle and spread are robust (median, MAD, IQR), so the
  typos already sitting in the training sheets do not widen
  the very yardstick meant to catch them."""
  vs = sorted(v for r in rows
              if _num(v := _cell(r, j)))
  n = len(vs)
  if n < MIN_KNOWN or vs[0] == vs[-1]: return None
  med = _q(vs, .5)
  mad = _q(sorted(abs(v - med) for v in vs), .5)
  iqr = _q(vs, .75) - _q(vs, .25)
  return ezr.o(
    at=j, name=name, n=n, med=med, lo=vs[0], hi=vs[-1],
    scale=max(1.4826 * mad, iqr / 1.349,
              (vs[-1] - vs[0]) / 20, 1e-12),
    pos=vs[0] >= 0,                  # never negative, so far
    rare=(len(rows) - n) <= RARE * len(rows))


#-- every reading, against all the others ------------------
def _fits(info):
  """Per reading, a ridge fit of it on the other readings.

  One covariance matrix serves every reading, so this is one
  pass over the batches, not one pass per column.  RS holds
  the typical size of each fit's error, measured robustly, so
  a reading that the others predict tightly is held to a
  tight standard."""
  cols = list(info.cols.values())
  d    = len(cols)
  if d < 3: return None
  ok = [r for r in info.rows
        if all(_num(_cell(r, c.at)) for c in cols)]
  if len(ok) < max(40, 4 * d): return None
  xs = [[float(r[c.at]) for c in cols] for r in ok]
  n  = len(xs)
  mu = [sum(col) / n for col in zip(*xs)]
  cov = [[0.0] * d for _ in range(d)]
  for v in xs:
    g = [v[i] - mu[i] for i in range(d)]
    for i in range(d):
      gi = g[i]
      if gi:
        ci = cov[i]
        for j in range(i, d): ci[j] += gi * g[j]
  for i in range(d):
    for j in range(i, d):
      cov[i][j] /= n
      cov[j][i]  = cov[i][j]
  ws, rs = [], []
  for i in range(d):
    idx = [k for k in range(d) if k != i]
    a   = [[cov[p][q] for q in idx] + [cov[p][i]] for p in idx]
    for t, p in enumerate(idx):
      a[t][t] += RIDGE * max(1e-12, cov[p][p]) + 1e-18
    sol = _gauss(a, d - 1)
    if sol is None:
      ws += [None]
      rs += [1.0]
      continue
    w  = list(zip(idx, sol))
    es = sorted(abs(v[i] - (mu[i] +
                 sum(c * (v[k] - mu[k]) for k, c in w)))
                for v in xs)
    ws += [w]
    rs += [max(1.4826 * _q(es, .5),
               .02 * cols[i].scale, 1e-12)]
  return ezr.o(cols=cols, mu=mu, w=ws, rs=rs)


def _resids(info, row):
  "How far each reading sits from what the others predict."
  fit, out = info.fit, {}
  if fit is None: return out
  xs = []
  for c in fit.cols:
    v   = _cell(row, c.at)
    xs += [float(v) if _num(v) else c.med]  # a blank: the usual
  for i, c in enumerate(fit.cols):
    w = fit.w[i]
    if w is None: continue
    yhat = fit.mu[i] + sum(co * (xs[k] - fit.mu[k])
                           for k, co in w)
    out[c.at] = abs(xs[i] - yhat) / fit.rs[i]
  return out


#-- the readings of a batch, as a point --------------------
def _vec(info, row):
  "ROW's readings, robustly scaled; a blank sits at the middle."
  out = []
  for c in info.cols.values():
    v = _cell(row, c.at)
    u = (float(v) - c.med) / c.scale if _num(v) else 0.0
    out += [max(-CLIP, min(CLIP, u))]
  return out


def _far(info, row):
  "Distance to the NEARth most similar past batch."
  q  = _vec(info, row)
  d  = len(q) or 1
  ds = [sum((a - b) * (a - b) for a, b in zip(q, v))
        for v, r in info.pool if r is not row]
  if not ds: return 0.0
  k = min(NEAR, len(ds))
  return math.sqrt(heapq.nsmallest(k, ds)[-1] / d)


#-- scoring one sheet --------------------------------------
def _scan(info, row):
  """ROW's worst reading: how odd it looks, and in what way.

  SCORE is 1.0 at the floor where a reading counts as odd on
  its own (Z_WILD spreads out, Z_OUT past the range, or Z_FIT
  of its own fit error off-model), and BAD marks a reading
  that the cellar's chemistry says cannot happen at all."""
  out = ezr.o(score=0.0, why="nothing stands out", bad=False)

  def note(s, text, bad=False):
    if bad: out.bad = True
    if s > out.score: out.score, out.why = s, text

  rz = _resids(info, row)
  for c in info.cols.values():
    tag = _bare(c.name)
    v   = _cell(row, c.at)
    if not _num(v):
      if c.rare:
        note(1.0, f"{tag} is blank, and never is", bad=True)
      continue
    u = abs(v - c.med) / c.scale
    note(u / Z_WILD,
         f"{tag} = {ezr.say(v, 3)} sits {ezr.say(u, 1)} "
         f"spreads from its usual {ezr.say(c.med, 3)}")
    if c.pos and v < 0:
      note(1.0, f"{tag} = {ezr.say(v, 3)} is negative, and "
                f"never is", bad=True)
    if v > c.hi:
      note((v - c.hi) / c.scale / Z_OUT,
           f"{tag} = {ezr.say(v, 3)} is over the "
           f"{ezr.say(c.hi, 3)} we have ever seen")
    if v < c.lo:
      note((c.lo - v) / c.scale / Z_OUT,
           f"{tag} = {ezr.say(v, 3)} is under the "
           f"{ezr.say(c.lo, 3)} we have ever seen")
    if (z := rz.get(c.at)) is not None:
      note(z / Z_FIT,
           f"{tag} = {ezr.say(v, 3)} does not fit the rest "
           f"of the sheet ({ezr.say(z, 1)} errors off)")
  return out


#-- built once, per train rows -----------------------------
_INFO = ezr.o(key=None, val=None)


def _build(train):
  "Everything both answers need, built one time only."
  if not train or len(train) < 2: return None
  names = [str(s) for s in train[0]]
  at    = step2._target(names)
  rows  = [r for r in train[1:]
           if isinstance(r, (list, tuple))]
  if len(rows) < MIN_ROWS: return None
  cols = {}
  for j, s in enumerate(names):
    if j == at: continue                 # not a lab reading
    if (c := _col(rows, j, s)): cols[j] = c
  if not cols: return None
  info = ezr.o(train=train, names=names, at=at, rows=rows,
               cols=cols)
  info.fit = _fits(info)
  pool = (rows if len(rows) <= POOL
          else random.sample(rows, POOL))
  info.pool = [(_vec(info, r), r) for r in pool]
  # Where the two lines fall, read off the training batches.
  seen = sorted(_scan(info, r).score for r in rows)
  info.odd_at = max(1.0, _q(seen, 1 - ODD_RATE))
  refs = (pool if len(pool) <= REF
          else random.sample(pool, REF))
  gaps = sorted(_far(info, r) for r in refs)
  info.novel_at = max(_q(gaps, 1 - NOVEL_RATE) * NOVEL_SLACK,
                      1e-9)
  return info


def _info(train):
  "Cache on TRAIN: one set of summaries, per split."
  key = (id(train), len(train), id(train[0]) if train else 0)
  if _INFO.key != key: _INFO.key, _INFO.val = key, _build(train)
  return _INFO.val


#-- the two answers ----------------------------------------
def odd(train, row):
  """Does this lab sheet look wrong?

  True when some reading is a typo, a stuck or broken sensor,
  or a number that contradicts the rest of its own sheet --
  judged against the training batches, and against what the
  other readings on this sheet predict.  The line is set so
  about ODD_RATE of ordinary sheets trip it, so a True is
  worth walking over to the bench for.

  False with no usable history: we do not call a sheet wrong
  when we have nothing to call it wrong against."""
  info = _info(train)
  if info is None or not isinstance(row, (list, tuple)):
    return False
  got = _scan(info, row)
  return bool(got.bad or got.score > info.odd_at)


def novel(train, row):
  """Is this batch unlike anything in TRAIN?

  True when the batch's readings sit further from their
  nearest past batches than almost any past batch sits from
  its own -- which is the case where a prediction is an
  extrapolation, and should not be trusted.  Judged on the
  lab readings only, so the answer is available before the
  panel sits.

  True, too, when there is no usable history: with nothing to
  compare against, nothing is familiar, and withholding
  trust is the honest answer."""
  info = _info(train)
  if info is None or not isinstance(row, (list, tuple)):
    return True
  return bool(_far(info, row) > info.novel_at)


#-- demo ---------------------------------------------------
def _bend(info, row, how):
  "A copy of ROW with one reading damaged; None if it cannot be."
  cs = [c for c in info.cols.values()
        if _num(_cell(row, c.at)) and _cell(row, c.at) != 0]
  if not cs: return None
  c = random.choice(cs)
  q = list(row)
  v = float(q[c.at])
  if   how == "typo":   q[c.at] = v * 10          # decimal point
  elif how == "dead":   q[c.at] = -abs(v)         # sensor fault
  else:                 q[c.at] = c.med + 12 * c.scale
  return None if q[c.at] == v else q


def _alien(info, row):
  "A copy of ROW pushed far outside the cellar's chemistry."
  q = list(row)
  for i, c in enumerate(info.cols.values()):
    v = _cell(row, c.at)
    if _num(v):
      q[c.at] = float(v) + (4 if i % 2 else -4) * c.scale
  return q


def _demo(file):
  "One split: judge 320 held out sheets, then some bent ones."
  rows = list(ezr.csv(file))
  hdr, data = rows[0], rows[1:]
  random.seed(ezr.the.Seed)
  data  = random.sample(data, len(data))
  n     = min(320, max(1, len(data) // 5))
  test, train = data[:n], [hdr] + data[n:]
  t0    = time.time()
  info  = _info(train)
  if info is None:
    print("no baseline to judge against"); return
  print(f"\n-- checking {len(test)} held out sheets "
        f"(of {len(data)}) --")
  print(f"  readings watched  : {len(info.cols)} "
        f"(the panel's {_bare(hdr[info.at])} is not one)")
  print(f"  odd line          : {ezr.say(info.odd_at, 2)}")
  print(f"  novel line        : {ezr.say(info.novel_at, 2)}")
  flagged = [r for r in test if odd(train, r)]
  strange = [r for r in test if novel(train, r)]
  print(f"  called odd        : {len(flagged)} "
        f"({ezr.say(100 * len(flagged) / len(test), 1)}%)")
  print(f"  called novel      : {len(strange)} "
        f"({ezr.say(100 * len(strange) / len(test), 1)}%)")
  print(f"  seconds           : {ezr.say(time.time() - t0, 1)}")

  print("\n-- can we catch damage we did ourselves? ---------")
  for how, said in (("typo", "a decimal point moved"),
                    ("dead", "a sensor gone negative"),
                    ("drift", "one reading pushed 12 spreads")):
    tried = hit = 0
    for r in test[:80]:
      if (q := _bend(info, r, how)) is None: continue
      tried += 1
      hit   += odd(train, q)
    if tried:
      print(f"  {said:<32}: {hit} of {tried} caught")
  tried = hit = 0
  for r in test[:80]:
    tried += 1
    hit   += novel(train, _alien(info, r))
  print(f"  {'a batch unlike our cellar':<32}: "
        f"{hit} of {tried} warned about")

  print("\n-- a few of the real sheets we flagged -----------")
  for r in flagged[:4]:
    print(f"  {_scan(info, r).why}")
  if not flagged: print("  none: every held out sheet reads clean")
  print("\n-- a few of the batches we would not trust -------")
  for r in strange[:4]:
    print(f"  a batch {ezr.say(_far(info, r), 2)} from its "
          f"neighbours (we warn past "
          f"{ezr.say(info.novel_at, 2)})")
  if not strange: print("  none: every held out batch looks familiar")
  print(f"\n  seconds, all answers : "
        f"{ezr.say(time.time() - t0, 1)}")


if __name__ == "__main__":
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
