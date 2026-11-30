#!/usr/bin/env python3 -B
"""
step9.py: two more answers for the winemaker, built on ezr.py,
step1.py, step2.py, step4.py and step7.py.

  "Flag any lab sheet that looks wrong: a typo, a broken sensor,
   a reading that doesn't fit."
      -> odd(train, row)        # True = do not trust this sheet

  "Warn me when a batch is unlike anything we've made before, so
   I don't trust a prediction for it."
      -> novel(train, row)      # True = we are off our own map

and, underneath those, the words to go with them:

      complaints(train, row) -> ['pH is 33.1, outside ...', ...]
      review(train, row)     -> one sentence for the cellar floor

TRAIN is ROWS = [header, *data]; the header names the columns
(`+` maximize, `-` minimize, the rest are lab readings).  ROW is
one batch.  Only the lab readings are ever read -- never the goal
cells -- so a sheet that has not been to the panel yet (Quality+
still "?") is checked exactly like any other, and no answer here
can be accused of peeking at the score it is meant to protect.

Two different questions.  `odd` asks "is this sheet believable at
all?"  `novel` asks "is this batch inside the chemistry we have
records for?"  A sheet can be perfectly believable and still be
somewhere we have never been (novel, not odd), and a typo can
land in the middle of the cellar's usual numbers and so be caught
by neither -- which is why both are reported, separately.

How odd works.  Three checks, any one of which complains:

  * the sheet itself: the wrong number of cells, a reading that
    is not a number at all (a stray "7..8" arrives as text), a
    negative reading in a column the cellar has only ever
    recorded as positive, or more than half the readings missing
    -- the signature of a sensor that has stopped reporting;
  * one reading at a time: a value outside the lo..hi the cellar
    has actually recorded, by more than PAD of that range.  A
    value real batches have genuinely had is never called
    impossible, so the decimal slips (8.5 -> 85) and sign flips
    that typos make are caught, while ordinary readings are not;
  * all the readings together: the Mahalanobis distance of the
    scaled readings from the cellar's centre, using the inverse
    covariance of TRAIN.  This is the "doesn't fit" case -- each
    reading plausible on its own, but the combination not (high
    alcohol with high density, say).  The cutoff is JOINT times
    the worst score any TRAIN batch gets, so -- by construction
    -- no batch already in TRAIN is ever flagged as odd, and the
    one reading contributing most to the mismatch is named.

A stuck sensor repeating one plausible number is the known blind
spot of a per-sheet check: nothing in a single sheet gives it
away, and only the joint check has any chance of noticing.

How novel works.  Readings are scaled by `norm` (ezr's logistic,
the same scaling step4 uses) and the distance to the NEAR nearest
TRAIN batches is measured with ezr's `dist`, an unknown reading
counting as far.  That mean distance is compared against the same
quantity measured on TRAIN itself: past the QUANT quantile of
those, times NOVEL, and this batch sits further from the cellar
than the cellar sits from itself.  A reading outside the recorded
range by more than OUT of it, an unseen symbolic reading, or half
the sheet missing also count as novel: all three mean a
prediction would be an extrapolation, which is exactly what the
winemaker asked to be warned about.

Because `norm` squashes extremes, one wild reading alone cannot
always push the distance over the line -- that is why the range
check rides alongside it.

Both are read-only: no input row or list is modified.

Cost.  One index per TRAIN, cached (checked by identity, then by
step2's fingerprint), so the 320 odd calls and 320 novel calls
pay for it once: one table build, one d-by-d inverse (d = 9
readings here), and the TRAIN batches' own nearest-neighbour
distances, taken over a sample of at most POOL rows.  After that
each `odd` is a pass over the readings plus one d-by-d form, and
each `novel` is POOL small distances.  The whole split runs in a
few seconds on 1279 rows, far inside the 90s budget.
"""
# pylint: disable=bad-indentation,invalid-name,multiple-statements

import sys, random, time
from math import sqrt, isfinite
import ezr
from ezr import Num, Sym, dist, norm, csv, say
import step1
from step1 import _table, _tidy
import step2
from step2 import _goalAt, _fingerprint
import step4
from step4 import _cell, _feats
import step7
from step7 import _nice

PAD   = 0.15    # how far past the recorded range is still fine
OUT   = 0.05    # past the range by this much = off the map
HOLES = 0.5     # more missing readings than this = a bad sheet
RIDGE = 1e-3    # steadies the covariance before inverting it
JOINT = 1.10    # joint cutoff, as a multiple of TRAIN's worst
NEAR  = 3       # neighbours averaged when measuring novelty
POOL  = 512     # most TRAIN batches used as neighbours
BASE  = 256     # TRAIN batches measured to calibrate novelty
QUANT = 0.95    # ...and the quantile of those we allow
NOVEL = 1.30    # ...times this
CACHE = 4       # how many indexed train sets to remember

#-- the cellar, column by column ---------------------------
def _nums(col: "ezr.COL", rows: list) -> list:
  "COL's readings in ROWS, sorted, keeping only real numbers."
  return sorted(v for v in (_cell(r, col.at) for r in rows)
                if _isNum(v))

def _isNum(v) -> bool:
  "Is V a number we can do arithmetic with?"
  return (not isinstance(v, (str, bool))
          and isinstance(v, (int, float)) and isfinite(v))

def _q(xs: list, p: float):
  "The P-th quantile of sorted XS."
  return xs[min(len(xs) - 1, max(0, int(p * len(xs))))]

def _Limit(col: "ezr.COL", rows: list) -> "ezr.o | None":
  "What this reading has ever been, and how far past that is ok."
  xs = _nums(col, rows)
  if not xs: return None
  lo, hi = xs[0], xs[-1]
  span   = max(hi - lo, 1e-32)
  return ezr.o(lo=lo, hi=hi, span=span, pos=lo >= 0,
               loPad=lo - PAD*span, hiPad=hi + PAD*span,
               loOut=lo - OUT*span, hiOut=hi + OUT*span)

#-- all the readings at once --------------------------------
def _vecz(R: "ezr.o", row: list) -> list:
  "ROW's readings on 0..1 (step4's scaling); unknowns at 0.5."
  return _feats(R.lin, row)[:-1]        # drop step4's bias term

def _inv(a: list) -> "list | None":
  "Inverse of A by Gauss-Jordan; None if it is singular."
  n = len(a)
  m = [list(r) + [1.0 if i == j else 0.0 for j in range(n)]
       for i, r in enumerate(a)]
  for i in range(n):
    p = max(range(i, n), key=lambda r: abs(m[r][i]))
    if abs(m[p][i]) < 1e-12: return None
    m[i], m[p] = m[p], m[i]
    d    = m[i][i]
    m[i] = [v / d for v in m[i]]
    for r in range(n):
      if r != i and m[r][i]:
        f = m[r][i]
        m[r] = [v - f*w for v, w in zip(m[r], m[i])]
  return [r[n:] for r in m]

def _terms(J: "ezr.o", v: list) -> list:
  "Each reading's share of the joint mismatch."
  e = [a - b for a, b in zip(v, J.mu)]
  return [e[i] * sum(row[j]*e[j] for j in range(len(e)))
          for i, row in enumerate(J.inv)]

def _maha(J: "ezr.o", v: list) -> float:
  "How far these readings sit from the cellar's centre."
  s = sum(_terms(J, v))
  return sqrt(s) if s > 0 and isfinite(s) else 0.0

def _Joint(R: "ezr.o", rows: list) -> "ezr.o | None":
  "Centre and inverse covariance of TRAIN's scaled readings."
  d = len(R.num)
  if d < 2 or len(rows) < d + 2: return None
  xs  = [_vecz(R, r) for r in rows]
  mu  = [sum(v[i] for v in xs)/len(xs) for i in range(d)]
  cov = [[0.0]*d for _ in range(d)]
  for v in xs:
    e = [v[i] - mu[i] for i in range(d)]
    for i in range(d):
      ci, ei = cov[i], e[i]
      if ei:
        for j in range(i, d): ci[j] += ei * e[j]
  n = max(1, len(xs) - 1)
  for i in range(d):
    for j in range(i, d):
      cov[i][j] /= n
      cov[j][i]  = cov[i][j]
    cov[i][i] += RIDGE
  inv = _inv(cov)
  if inv is None: return None
  J  = ezr.o(mu=mu, inv=inv, cut=0.0)
  ds = sorted(_maha(J, v) for v in xs)
  J.cut = (ds[-1] or 1e-32) * JOINT     # no TRAIN row is odd
  return J

#-- how far is this batch from the cellar? -----------------
def _vec(R: "ezr.o", row: list) -> list:
  "ROW's readings on 0..1; None where we have no reading."
  out = []
  for c in R.num:
    v = _cell(row, c.at)
    out += [norm(c, v) if _isNum(v) else None]
  return out

def _far(a: list, b: list) -> float:
  "Distance between two scaled sheets; unknown = far."
  return dist((1.0 if p is None or q is None else p - q
               for p, q in zip(a, b)), len(a))

def _knn(R: "ezr.o", v: list, skip: int = -1) -> float:
  "Mean distance to the NEAR nearest TRAIN batches."
  ds = [_far(v, u) for i, u in enumerate(R.vecs) if i != skip]
  if not ds: return 1.0
  ds.sort()
  k = min(NEAR, len(ds))
  return sum(ds[:k]) / k

#-- the index, built once per train set --------------------
def _Index(train: list[list]) -> "ezr.o":
  "Summarize TRAIN, then calibrate both warnings against it."
  if not train: raise ValueError("step9: no header row")
  tbl  = _table(train)
  rows = tbl.rows
  num  = [c for c in tbl.x if type(c) is Num]
  R    = ezr.o(tbl=tbl, at=_goalAt(tbl), names=list(train[0]),
               rows=rows, x=tbl.x, num=num,
               sym=[c for c in tbl.x if type(c) is Sym],
               lin=ezr.o(lin=num),      # what step4's _feats wants
               lim={}, joint=None, vecs=[], cut=None)
  for c in tbl.x:
    R.lim[c.at] = _Limit(c, rows) if type(c) is Num else None
  if num and rows:
    R.joint = _Joint(R, rows)
    rng     = random.Random(ezr.the.Seed)
    pool    = (rows if len(rows) <= POOL else
               rng.sample(rows, POOL))
    R.vecs  = [_vec(R, r) for r in pool]
    ds      = sorted(_knn(R, v, skip=i)
                     for i, v in enumerate(R.vecs[:BASE]))
    if ds: R.cut = max(_q(ds, QUANT) * NOVEL, 1e-32)
  return R

_CACHE: list = []            # [(train, fingerprint, index)]

def _index(train: list[list]) -> "ezr.o":
  "Index TRAIN once; later calls with the same rows reuse it."
  if not train: raise ValueError("step9: no header row")
  for t, _, R in _CACHE:
    if t is train: return R
  fp = _fingerprint(train)
  for _, f, R in _CACHE:
    if f == fp: return R
  R = _Index(train)
  _CACHE.insert(0, (train, fp, R))
  del _CACHE[CACHE:]
  return R

#-- the requests -------------------------------------------
def complaints(train: list[list], row: list) -> list:
  """Everything that looks wrong with this lab sheet, in plain
  words, worst kind of fault first.  Empty = nothing to report.

  TRAIN is [header, *data]; only ROW's lab readings are read."""
  R, out = _index(train), []
  if len(row) != len(R.names):
    out += [f"the sheet has {len(row)} cells, not "
            f"{len(R.names)}"]
  holes = 0
  for c in R.x:
    v, name = _cell(row, c.at), _nice(R.names[c.at])
    if v == "?": holes += 1; continue
    if type(c) is Sym:
      if c.has and v not in c.has:
        out += [f"{name} reads {say(v)}, which we have never "
                "recorded"]
      continue
    if not _isNum(v):
      out += [f"{name} reads {v!r}, which is not a number"]
      continue
    g = R.lim[c.at]
    if g is None: continue
    if g.pos and v < 0:
      out += [f"{name} is negative ({say(v)})"]
    elif v < g.loPad or v > g.hiPad:
      out += [f"{name} is {say(v)}, outside the "
              f"{say(g.lo)}..{say(g.hi)} the cellar has recorded"]
  if R.x and holes > HOLES * len(R.x):
    out += [f"{holes} of the {len(R.x)} readings are missing"]
  if R.joint:
    v = _vecz(R, row)
    if _maha(R.joint, v) > R.joint.cut:
      ts  = _terms(R.joint, v)
      at  = R.num[max(range(len(ts)),
                      key=lambda i: abs(ts[i]))].at
      out += ["the readings do not fit together, "
              f"{_nice(R.names[at])} least of all"]
  return out

def odd(train: list[list], row: list) -> bool:
  """True if this lab sheet looks wrong: a typo, a broken sensor,
  or a set of readings that cannot sit together.

  TRAIN is [header, *data]; only ROW's lab readings are read, so
  an unscored sheet is checked like any other.  No batch already
  in TRAIN is ever called odd -- `complaints` says why."""
  return bool(complaints(train, row))

def novel(train: list[list], row: list) -> bool:
  """True if this batch is unlike anything in TRAIN, so any
  prediction for it is an extrapolation, not a recollection.

  TRAIN is [header, *data]; only ROW's lab readings are read."""
  R = _index(train)
  if not R.rows or not R.vecs or R.cut is None: return True
  for c in R.sym:
    v = _cell(row, c.at)
    if v != "?" and c.has and v not in c.has: return True
  holes = sum(1 for c in R.x if _cell(row, c.at) == "?")
  if R.x and holes > HOLES * len(R.x): return True
  for c in R.num:
    v, g = _cell(row, c.at), R.lim[c.at]
    if g and _isNum(v) and (v < g.loOut or v > g.hiOut):
      return True
  return _knn(R, _vec(R, row)) > R.cut

def review(train: list[list], row: list) -> str:
  """Both warnings, in one or two sentences for the cellar
  floor."""
  cs, nv = complaints(train, row), novel(train, row)
  out = ""
  if cs:
    out = ("Check this lab sheet before you trust it: "
           + "; ".join(cs) + ".")
  if nv:
    out += (" " if out else "") + (
      "This batch is unlike anything in our records, so treat "
      "any prediction for it as a guess, not a recollection.")
  return out or ("This lab sheet reads cleanly and sits inside "
                 "the chemistry we have records for, so a "
                 "prediction for it is as good as any.")

#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)

def eg_step9() -> None:
  "Read -File, split it in half, then check the held-out half."
  rows = list(csv(ezr.the.File))
  head, data = rows[0], rows[1:]
  rng   = random.Random(ezr.the.Seed)
  shuf  = rng.sample(data, len(data))
  n     = len(shuf) // 2
  train, test = [head] + shuf[:n], shuf[n:]
  t0    = time.time()
  R     = _index(train)

  print(f"\n# trained on {n} sheets, checking {len(test)}")
  print(f"  {len(R.num)} readings, joint check = "
        f"{'on' if R.joint else 'off'}")
  bad  = sum(odd(train, r)   for r in test)
  new  = sum(novel(train, r) for r in test)
  print(f"  odd   = {bad} of {len(test)}")
  print(f"  novel = {new} of {len(test)}")
  print(f"  (on the train rows themselves: "
        f"{sum(odd(train,r) for r in train[1:])} odd, "
        f"{sum(novel(train,r) for r in train[1:])} novel)")

  ats, caught, tried = [c.at for c in R.num], 0, 0
  print("\n# planted faults: a decimal slip, or a sign flip")
  for r in rng.sample(test, min(60, len(test))):
    at = rng.choice(ats)
    v  = _cell(r, at)
    if not _isNum(v) or v == 0: continue
    sheet     = list(r)
    sheet[at] = v * 10 if rng.random() < 0.5 else -abs(v)
    tried    += 1
    caught   += odd(train, sheet)
  print(f"  flagged {caught} of {tried}")

  print("\n# review")
  for r in rng.sample(test, min(3, len(test))):
    print("  - " + review(train, r))
  r = list(rng.choice(test))
  at = R.num[0].at
  if _isNum(_cell(r, at)): r[at] = _tidy(_cell(r, at) * 10)
  print("  - " + review(train, r))
  print(f"\n  elapsed = {say(time.time()-t0)}s")

if __name__ == "__main__":
  ezr.main(sys.argv[1:] or ["--step9"], globals())
