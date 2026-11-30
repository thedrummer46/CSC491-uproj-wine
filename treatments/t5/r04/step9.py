#!/usr/bin/env python3 -B
"""
step9.py: the winemaker's two questions about trust.

  "Flag any lab sheet that looks wrong: a typo, a broken
   sensor, a reading that doesn't fit."
      -> odd(train, row)

  "Warn me when a batch is unlike anything we've made before,
   so I don't trust a prediction for it."
      -> novel(train, row)

Rows arrive as in step1-8: row 0 of TRAIN is the header of
strings, the rest are numbers.  As in step2-4 and step6-8,
Quality+ is the panel's verdict.  Here we never predict it and
never read it: a lab sheet is checked by its readings alone,
Alcohol- included, because that sheet is printed before the
panel sits.  So the panel's cell can be blank on every batch we
are handed and neither answer changes.

TWO DIFFERENT WORRIES.  It is tempting to answer both with one
distance, but they are not the same worry.

  odd says the sheet itself is suspect -- some cell is not a
  real measurement of this batch.  That is a claim about one
  reading being wrong.

  novel says the sheet is probably fine but lands in a corner
  of the cellar we have never worked in.  Every reading is
  believable; the combination is new, so a model trained on our
  history has nothing to go on.

A sheet can be both, or either, and the --both demo prints the
two calls side by side.  Treat odd as "go re-measure" and novel
as "the number may be right but do not lean on it".

HOW ODD WORKS.  Three gates, any one of which is enough.

  1. Impossible.  A reading the cellar has only ever seen
     positive, reported as zero or less, is a stuck or
     unplugged sensor, not a wine.  A reading missing entirely
     from a column every past sheet filled in is the same
     thing.  No statistics needed.

  2. Wild on its own.  Each reading gets a robust z: how far it
     sits from that column's median, in units of the column's
     median absolute deviation (falling back to the inter
     quartile range, then the standard deviation).  Medians and
     MADs are used rather than means and sds precisely because
     one fat typo would inflate a mean and sd enough to hide
     itself.  That catches the decimal-point slip: pH 33.1 for
     3.31 is dozens of robust z away.

  3. Does not fit the others.  Wine chemistry is correlated --
     density follows sugar and alcohol, free SO2 follows total
     SO2 -- so most single cells can be predicted from the rest
     of the sheet.  We hold the correlation matrix of the
     readings and, for each one, the ridge-shrunk weights that
     best guess it from all the others (step4's solve does the
     algebra, on the correlation scale, so every column is
     comparable).  A cell whose residual is many conditional
     sds from what the rest of the sheet implies is a cell that
     does not belong -- two columns swapped, or one reading from
     yesterday's batch copied in.  Each value is perfectly
     normal; only the combination gives it away, so gate 2
     cannot see it and gate 3 can.

HOW NOVEL WORKS.  Distance, in the cellar's own units.  We
normalize every reading once with ezr.norm and measure sheets
against each other with the root mean square of the gaps --
ezr.xdist's yardstick, precomputed so one comparison is a dozen
subtractions.  A batch is unlike our history when its -Near-th
nearest past batch is further away than our past batches are
from each other.  The -Near-th rather than the first, so one
freak twin cannot vouch for a stranger.  Novel also fires on
any reading further than -Edge of a column's span outside the
range we have ever recorded: a value no past batch bracketed is
an extrapolation whatever the neighbours say.

WHERE THE BARS COME FROM.  Not from a textbook constant.  We
run all three odd gates and the novelty distance over TRAIN
itself and put each bar at the -Rate quantile of what our own
clean sheets do -- never below the floors -Wild and -Misfit.
So the gates are tuned to this cellar, the flag rate on
ordinary batches is about -Rate per gate by construction, and
the honest reading of a flag is "beyond what our own records
do", not "beyond what some table says".

NO LEAKAGE.  The score is the one goal column of the table we
build, so it is never in tbl.x; both answers walk the x columns
and nothing else, so neither can see or test the panel's cell.
Nothing is fitted to the batch being judged.

COST.  One fit per TRAIN: a robust summary per reading, one
correlation matrix, one small solve per reading, and a
calibration pass over a sample of -Refs past batches.  After
that, odd is a few hundred multiplies and novel is one sweep of
the cellar, cached per sheet.  640 train rows and 320 test
batches land in a few seconds, far inside the 90 the winemaker
allows.

Options:
      -Wild=4          odd: robust z that is clearly too far
      -Misfit=4        odd: residual z for a cell that clashes
      -Rate=0.02       bars: share of our own sheets we flag
      -Near=5          novel: which neighbour we measure to
      -Refs=200        novel: train rows used to set the bar
      -Shrink=0.05     odd: ridge, in correlation units
      -Edge=0.1        novel: how far past the seen range counts
"""
# pylint: disable=invalid-name,multiple-statements
# pylint: disable=protected-access

import random
import re
import time
from math import sqrt
from typing import Any

import ezr
from ezr import Sym, Tbl, atom, div, norm, o, the

from step1 import _median
from step2 import _at, _names, _scored, _split
from step4 import _solve

for _k, _v in re.findall(r"(\w+)=(\S+)", __doc__ or ""):
  the[_k] = the._defaults[_k] = atom(_v)


#-- small change -------------------------------------------
def _cell(row: list, at: int) -> Any:
  "One cell, or '?' if the row is short."
  return row[at] if at < len(row) else "?"


def _num(v: Any) -> bool:
  "Is this cell a measured number?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _bar(vs: list, floor: float) -> float:
  "Where our own sheets stop: the Rate quantile, never below."
  if not vs: return float(floor)
  i = max(0, len(vs) - 1 - int(the.Rate * len(vs)))
  return max(float(floor), float(vs[i]))


#-- what each reading usually does -------------------------
def _spread(m: Any) -> None:
  "A robust summary per reading: median, MAD, and the range."
  for c in m.tbl.x:
    if type(c) is Sym: continue          # no 'too big' for a word
    vs = sorted(float(v) for v in
                (_cell(r, c.at) for r in m.tbl.rows) if _num(v))
    if len(vs) < 4 or vs[0] == vs[-1]: continue
    med = float(_median(vs))
    mad = float(_median(sorted(abs(v - med) for v in vs)))
    iqr = (vs[int(0.75 * (len(vs) - 1))]
           - vs[int(0.25 * (len(vs) - 1))])
    scale = 1.4826 * mad or iqr / 1.349 or div(c)
    m.stats[c.at] = o(col=c, med=med, lo=vs[0], hi=vs[-1],
                      span=vs[-1] - vs[0], n=len(vs),
                      scale=float(scale or 0))


def _shape(m: Any) -> None:
  """How the readings move together.  For each one, the weights
  that guess it from all the others, on the correlation scale."""
  ats = sorted(at for at in m.stats
               if div(m.stats[at].col) > 1e-12)
  m.ats = ats
  d = len(ats)
  if d < 3: return                       # too few to cross-check
  cols = [m.stats[at].col for at in ats]
  zs = []
  for r in m.tbl.rows:                   # complete sheets only
    row: Any = []
    for c in cols:
      v = _cell(r, c.at)
      if not _num(v): row = None; break
      row += [(float(v) - c.mu) / div(c)]
    if row: zs += [row]
  n = len(zs)
  if n < 4 * d: return                   # too thin to learn it
  C = [[0.0] * d for _ in range(d)]
  for row in zs:
    for j in range(d):
      a, Cj = row[j], C[j]
      if a:
        for k in range(j, d): Cj[k] += a * row[k]
  for j in range(d):
    for k in range(j, d):
      C[j][k] /= (n - 1); C[k][j] = C[j][k]
  lam = the.Shrink + d / n               # shrink, fading with rows
  for j in range(d):
    others = [i for i in range(d) if i != j]
    k = len(others)
    a = [[0.0] * (k + 1) for _ in range(k)]
    for i, oi in enumerate(others):
      ai = a[i]
      for b, ob in enumerate(others): ai[b] = C[oi][ob]
      ai[i] += lam
      ai[k] = C[oi][j]
    ws = _solve(a, k)
    if ws is None: continue              # flat: nothing to say
    var = C[j][j] - sum(w * C[oi][j] for w, oi in zip(ws, others))
    m.beta[ats[j]] = o(sd=sqrt(max(var, 0.01)),
                       others=[(ats[oi], w)
                               for oi, w in zip(others, ws)])


#-- reading one sheet --------------------------------------
def _wilds(m: Any, row: list) -> dict:
  "Each reading's robust z: medians, so a typo cannot hide."
  out = {}
  for at, s in m.stats.items():
    v = _cell(row, at)
    if _num(v) and s.scale > 0:
      out[at] = (float(v) - s.med) / s.scale
  return out


def _misfits(m: Any, row: list) -> dict:
  "Each reading, against what the rest of the sheet implies."
  z = {}
  for at in m.ats:
    v = _cell(row, at)
    if _num(v):
      c = m.stats[at].col
      z[at] = (float(v) - c.mu) / div(c)
  out = {}
  for at, b in m.beta.items():
    if at not in z: continue
    pred = 0.0
    for a2, w in b.others: pred += w * z.get(a2, 0.0)
    out[at] = (z[at] - pred) / b.sd
  return out


def _impossible(m: Any, row: list) -> int | None:
  "A cell no honest sensor could report.  Returns which one."
  for at, s in m.stats.items():
    v = _cell(row, at)
    if _num(v):
      if s.lo > 0 and float(v) <= 0: return at    # stuck at zero
    elif s.n == len(m.tbl.rows): return at        # never missing
  return None


#-- how far a sheet sits from our history ------------------
def _vec(m: Any, row: list) -> list:
  "This sheet with every reading normalized once, by ezr.norm."
  out = []
  for c in m.tbl.x:
    v = _cell(row, c.at)
    if type(c) is Sym: out += [None if v == "?" else v]
    elif _num(v): out += [norm(c, float(v))]
    else: out += [None]                  # unmeasured: far away
  return out


def _dist(m: Any, a: list, b: list) -> float:
  "RMS of the normalized gaps: ezr's yardstick, precomputed."
  tot = 0.0
  for sym, x, y in zip(m.syms, a, b):
    if x is None or y is None: tot += 1.0
    elif sym: tot += x != y
    else: tot += (x - y) * (x - y)
  return sqrt(tot / m.nx)


def _kth(m: Any, q: list, skip: int = -1) -> float:
  "Distance to the Near-th nearest past batch."
  ds = [_dist(m, q, v) for i, v in enumerate(m.vecs) if i != skip]
  if not ds: return 0.0
  ds.sort()
  return ds[min(max(1, the.Near), len(ds)) - 1]


def _beyond(m: Any, row: list) -> int | None:
  "A reading outside anything we have ever recorded."
  for at, s in m.stats.items():
    v = _cell(row, at)
    if not _num(v): continue
    v, pad = float(v), the.Edge * (s.span or abs(s.med) or 1)
    if v < s.lo - pad or v > s.hi + pad: return at
  return None


def _ring(m: Any) -> None:
  "How far our own batches sit from each other."
  m.vecs = [_vec(m, r) for r in m.tbl.rows]
  n = len(m.vecs)
  if n < 3: return
  rnd = random.Random(the.Seed)           # our own stream
  idx = (range(n) if n <= the.Refs else
         rnd.sample(range(n), max(2, the.Refs)))
  m.alien = _bar(sorted(_kth(m, m.vecs[i], i) for i in idx), 0.0)


#-- the model, grown once ----------------------------------
_CACHE: list = []


def _calibrate(m: Any) -> None:
  "Put each odd bar where our own clean sheets stop."
  w, f = [], []
  for r in m.tbl.rows:
    ws, fs = _wilds(m, r), _misfits(m, r)
    if ws: w += [max(abs(v) for v in ws.values())]
    if fs: f += [max(abs(v) for v in fs.values())]
  m.wild = _bar(sorted(w), the.Wild)
  m.misfit = _bar(sorted(f), the.Misfit)


def _fit(train: list[list]) -> Any:
  "Everything both answers need, read off TRAIN once."
  names, data = _split(train)
  ty = _at(names)
  tbl = Tbl([_names(names, ty)] + [list(r) for r in data])
  m = o(names=names, ty=ty, tbl=tbl, ats=[], stats={}, beta={},
        syms=[type(c) is Sym for c in tbl.x],
        nx=max(1, len(tbl.x)), vecs=[], far={},
        wild=float(the.Wild), misfit=float(the.Misfit),
        alien=1e30)
  if tbl.rows:
    _spread(m)
    _shape(m)
    _calibrate(m)
    _ring(m)
  return m


def _stamp(train: list) -> tuple:
  "A cheap stand-in for TRAIN, if it was rewrapped."
  return (len(train), id(train[0]), id(train[-1]))


def _model(train: list[list]) -> Any:
  "The model for TRAIN, grown at most once."
  key = _stamp(train)
  for i, (src, k, m) in enumerate(_CACHE):   # src keeps k valid
    if src is train or k == key:
      if i: _CACHE.insert(0, _CACHE.pop(i))
      return m
  m = _fit(train)
  _CACHE.insert(0, (train, key, m))
  del _CACHE[3:]
  return m


#-- the two answers ----------------------------------------
def odd(train: list[list], row: list) -> bool:
  """Does this lab sheet look wrong?  True when some reading is
  impossible, or far outside what that reading ever does, or
  far from what the rest of this same sheet implies.  Only
  readings are checked: the panel's cell is never looked at."""
  m = _model(train)
  if not m.tbl.rows: return False        # nothing to compare to
  if _impossible(m, row) is not None: return True
  ws = _misfits(m, row), _wilds(m, row)
  if ws[1] and max(abs(v) for v in ws[1].values()) > m.wild:
    return True
  return bool(ws[0]) and max(abs(v) for v in ws[0].values()
                             ) > m.misfit


def novel(train: list[list], row: list) -> bool:
  """Is this batch unlike anything in TRAIN?  True when its
  nearest past batches are further off than our past batches
  are from each other, or when a reading lands outside the
  range we have ever recorded.  Then do not trust a
  prediction for it."""
  m = _model(train)
  if len(m.vecs) < 3: return False
  k = tuple(row)
  if k in m.far: return m.far[k]
  out = bool(_beyond(m, row) is not None
             or _kth(m, _vec(m, row)) > m.alien)
  if len(m.far) > 10000: m.far.clear()
  m.far[k] = out
  return out


#-- which cell drew the flag (for the demos) ---------------
def _blame(m: Any, row: list) -> list:
  "The cells over a bar, worst first: (name, why, how far)."
  out = []
  at = _impossible(m, row)
  if at is not None:
    out += [(m.names[at], "impossible", 1e9)]
  for at, z in _wilds(m, row).items():
    if abs(z) > m.wild: out += [(m.names[at], "wild", abs(z))]
  for at, z in _misfits(m, row).items():
    if abs(z) > m.misfit: out += [(m.names[at], "misfit", abs(z))]
  out.sort(key=lambda t: -t[2])
  return out


#-- demos --------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)


def _halves() -> tuple:
  "Split -File into train (header first) and test."
  names, data = _split(list(ezr.csv(the.File)))
  ty = _at(names)
  data = [r for r in data if _scored(r, ty)]
  random.shuffle(data)
  n = len(data) // 2
  return [names] + data[:n], data[n:], ty


def _typo(m: Any, row: list, rnd: Any) -> list | None:
  "A slipped decimal point in one reading."
  ats = [a for a in m.ats if _num(_cell(row, a))]
  if not ats: return None
  r, at = list(row), rnd.choice(ats)
  r[at] = float(_cell(row, at)) * rnd.choice([10, 100, 0.1])
  return r


def _stuck(m: Any, row: list, rnd: Any) -> list | None:
  "A sensor that stopped reporting and reads zero."
  ats = [a for a in m.ats if _num(_cell(row, a))]
  if not ats: return None
  r = list(row)
  r[rnd.choice(ats)] = 0.0
  return r


def _swap(m: Any, row: list, rnd: Any) -> list | None:
  "Two readings typed into each other's boxes."
  if len(m.ats) < 2: return None
  r = list(row)
  a, b = rnd.sample(m.ats, 2)
  r[a], r[b] = _cell(row, b), _cell(row, a)
  return r


def _drift(m: Any, row: list, rnd: Any) -> list | None:
  "One reading copied in from a different batch."
  ats = [a for a in m.ats if _num(_cell(row, a))]
  if not ats or not m.tbl.rows: return None
  r, at = list(row), rnd.choice(ats)
  r[at] = _cell(rnd.choice(m.tbl.rows), at)
  return r


def _alien(m: Any, row: list, rnd: Any) -> list | None:
  "A wine from outside our history: four readings past the edge."
  if not m.ats: return None
  r = list(row)
  for at in rnd.sample(m.ats, min(4, len(m.ats))):
    s = m.stats[at]
    r[at] = s.hi + (0.3 + rnd.random()) * (s.span or 1)
  return r


def _mixed(m: Any, row: list, rnd: Any) -> list | None:
  "Every reading in range, but taken from four different wines."
  if not m.ats or len(m.tbl.rows) < 4: return None
  r = list(row)
  for at in rnd.sample(m.ats, min(4, len(m.ats))):
    r[at] = _cell(rnd.choice(m.tbl.rows), at)
  return r


KINDS = (("slipped decimal", _typo), ("stuck sensor", _stuck),
         ("swapped cells", _swap), ("copied reading", _drift))


def eg_odd() -> None:
  "Corrupt some unseen lab sheets; see which ones we catch."
  train, test, _ = _halves()
  m = _model(train)
  rnd = random.Random(the.Seed)
  t0 = time.time()
  clean = sum(odd(train, r) for r in test)
  out = []
  for name, fn in KINDS:
    hit = n = 0
    for r in test:
      bad = fn(m, r, rnd)
      if bad is None: continue
      n += 1
      hit += odd(train, bad)
    out += [(name, n, hit)]
  secs = time.time() - t0
  print(f"bars: wild {ezr.say(m.wild)},"
        f" misfit {ezr.say(m.misfit)}"
        f"   ({len(m.tbl.rows)} past sheets,"
        f" {len(m.stats)} readings)\n")
  print(f"clean sheets flagged   {clean} of {len(test)}"
        f"   ({ezr.say(100 * clean / len(test))}%)\n")
  print("corruption          n    caught")
  for name, n, hit in out:
    share = f"{ezr.say(100 * hit / n)}%" if n else "-"
    print(f"{name:>16} {n:>5}     {share}")
  print("\nthree examples (what we blamed)")
  for r in test[:3]:
    bad = _typo(m, r, rnd)
    for name, why, z in _blame(m, bad)[:2]:
      print(f"  {name:>20}  {why:>10}"
            f"  {ezr.say(min(z, 999))}")
  print(f"\nsecs  {ezr.say(secs)}  (budget 90)")


def eg_novel() -> None:
  "Do we warn on wines from outside our history, and not else?"
  train, test, _ = _halves()
  m = _model(train)
  rnd = random.Random(the.Seed)
  t0 = time.time()
  clean = sum(novel(train, r) for r in test)
  far = sum(novel(train, b) for b in
            (_alien(m, r, rnd) for r in test) if b)
  mix = sum(novel(train, b) for b in
            (_mixed(m, r, rnd) for r in test) if b)
  secs = time.time() - t0
  print(f"bar: {ezr.say(m.alien, 3)}  the distance to the"
        f" {the.Near}th nearest past batch\n")
  print(f"unseen batches of ours   {clean} of {len(test)}"
        f" warned   ({ezr.say(100 * clean / len(test))}%)")
  print(f"wines past our range     {far} of {len(test)}"
        f" warned   ({ezr.say(100 * far / len(test))}%)")
  print(f"new mixes of our own     {mix} of {len(test)}"
        f" warned   ({ezr.say(100 * mix / len(test))}%)")
  print(f"\nsecs  {ezr.say(secs)}  (budget 90)")


def eg_both() -> None:
  "The two calls side by side: suspect sheet, or new territory?"
  train, test, ty = _halves()
  m = _model(train)
  rnd = random.Random(the.Seed)
  print("sheet                     odd   novel")
  cases = [("an ordinary batch", list(test[0]))]
  for name, fn in KINDS:
    bad = fn(m, test[1], rnd)
    if bad: cases += [(name, bad)]
  for name, b in (("past our range", _alien(m, test[2], rnd)),
                  ("a new mix of ours", _mixed(m, test[3], rnd))):
    if b: cases += [(name, b)]
  for name, r in cases:
    print(f"{name:>22}   {str(odd(train, r)):>5}"
          f"   {str(novel(train, r)):>5}")
  print("\n(odd: go re-measure.  novel: the sheet may be fine,"
        "\n but do not lean on a prediction for it.)")
  _ = ty


def eg_all() -> None:
  "The whole workload for one split, on the clock."
  train, test, _ = _halves()
  t0 = time.time()
  bad = [odd(train, r) for r in test]
  new = [novel(train, r) for r in test]
  secs = time.time() - t0
  m = _model(train)
  print(f"train     {len(m.tbl.rows)} past sheets,"
        f" {len(m.stats)} readings checked")
  print(f"odd       {sum(bad)} of {len(test)} flagged"
        f"   (bars {ezr.say(m.wild)} wild,"
        f" {ezr.say(m.misfit)} misfit)")
  print(f"novel     {sum(new)} of {len(test)} warned"
        f"   (bar {ezr.say(m.alien, 3)})")
  print(f"both      {sum(a and b for a, b in zip(bad, new))}"
        " flagged and warned")
  print(f"secs      {ezr.say(secs)}  (budget 90)")


if __name__ == "__main__":
  import sys
  ezr.main(sys.argv[1:] or ["--both"], globals())
