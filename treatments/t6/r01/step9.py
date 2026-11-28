#!/usr/bin/env python3 -B
"""
step9.py: a winemaker's assistant, built on ezr.py, step1..step7.

Two questions about trust, asked before any prediction is used:

  "Flag any lab sheet that looks wrong: a typo, a broken
   sensor, a reading that doesn't fit."
      -> odd(train, row)

  "Warn me when a batch is unlike anything we've made before,
   so I don't trust a prediction for it."
      -> novel(train, row)

  odd(train, row)      -> True if the sheet looks wrong
  novel(train, row)    -> True if the batch is unlike our past
  suspects(train, row) -> the cells behind an `odd`, worst first
  check(train, row)    -> both answers, in one plain sentence

TRAIN is [header, *data], as in step1..step8: the header names
the columns (trailing "+" = maximize, "-" = minimize, the rest
are lab readings) and every later row holds numbers.

Which cells are we judging?  The ones the lab hands us.  The
panel owns "Quality+", so that column is left out of both
answers: a sheet is not wrong because the tasting went badly,
and a batch is not strange because it scored well.  Everything
else is in, "Alcohol-" included -- a meter reads it, so a meter
can break on it, and a batch with unheard-of alcohol is exactly
the batch no prediction should be trusted on.

These are two different complaints, so they get two different
tests.

`odd` is about one cell.  A cell is suspect two ways.  It can
sit outside everything the column has ever read (pH 93 for pH
9.3, a dead sensor reporting 0), measured in standard
deviations past the column's own range.  Or it can sit inside
the range and still not fit: for each reading we find the other
reading that best predicts it (density from alcohol, say), fit
one least-squares line through the past batches, and measure
this cell's residual in standard deviations of that line's own
scatter.  A sheet's oddness is its worst cell, and the bar is
read off the past sheets themselves: the ALPHA tail of their
oddness, with a little SLACK, and never below WILD.  So the
flag means "worse than all but about one past sheet in a
hundred", which is a number the cellar can argue with.

`novel` is about the whole sheet at once.  A batch can have
eleven unremarkable readings in a combination we have never
made.  So we take the readings as a point -- ezr's `norm` per
column, ezr's `dist` between points -- and measure the mean
distance to its NEAR nearest past batches.  The bar again comes
from the past batches: each one's distance to its own
neighbours (itself excluded), at the BETA tail.  So `novel`
fires on roughly the strangest one batch in twenty of normal
traffic, and much more often than that when the traffic stops
being normal.

The division of labour is deliberate.  `norm` is a logistic
curve, so it saturates: a wild value and an absurd value land
in the same place, three sds out, and distance alone cannot
tell a typo from a stranger.  Hence `odd` works in raw sds,
where a digit slip is unmissable, and `novel` works in
normalized space, where shape matters and scale does not.  A
sheet can be flagged by both -- an impossible combination often
is -- and that is a louder warning, not a contradiction.

Three honest limits.  The thresholds are calibrated on the
train rows with the same lines fitted to them, so the past
looks slightly tidier than it was and the real false-alarm rate
runs a little above ALPHA.  The fit test is pairwise, so it
catches a cell that disagrees with its best partner, not a
sheet that is subtly wrong everywhere at once.  And `novel`
says a batch is far from what we have made; it cannot say
whether far is good.  Pair it with step7's `explain`: a novel
batch with a confident verdict is a verdict resting on three
past batches.

Costs: no forest and no tree -- one pass for the column
summaries, about fifty correlations for the lines, and REF past
batches held as the yardstick.  Then `odd` is O(columns) per
batch and `novel` is REF distances.  One 640/320 split, both
answers on every test batch, runs in a couple of seconds.
"""
# pylint: disable=invalid-name

import sys
import time
from math import sqrt
from random import Random
from typing import Any

import ezr
from ezr import Num, Sym, add, norm, dist, o, the, say
import step1
from step1 import names, data
import step2
from step2 import goalAt, xname, score
import step3
from step3 import isHeader
import step7
from step7 import num, cell, pretty

#-- types --------------------------------------------------
type ROW   = list[Any]
type ROWS  = list[ROW]
type WATCH = o       # the per-train-set workbench

#-- dials --------------------------------------------------
REF    = 512    # past batches kept as the yardstick
CAL    = 192    # past batches used to calibrate `novel`
NEAR   = 3      # neighbours averaged, measuring "unlike"
MINR   = 0.5    # weakest correlation worth fitting a line to
MINFIT = 12     # fewest pairs behind one line
WILD   = 4.0    # floor: a cell this far out is always odd
ALPHA  = 0.01   # share of past sheets the odd bar lets by
BETA   = 0.05   # share of past batches called unlike
SLACK  = 1.1    # margin over the calibrating tail

#-- which cells are ours to judge? -------------------------
def sheetAts(ns: list[str]) -> list[int]:
  "The cells the lab hands us: all but the panel's score."
  at = goalAt(ns)
  return [i for i, s in enumerate(ns)
          if i != at and str(s).strip()[-1:] != "X"]

def column(ns: list[str], at: int, rows: ROWS) -> Any:
  "A Num or a Sym for column AT, whichever the data wants."
  vs  = [cell(r, at) for r in rows]
  txt = xname(ns[at]) or " "
  col = Num(txt, at) if any(num(v) for v in vs) else Sym(txt, at)
  for v in vs:
    if type(col) is Num and not num(v): continue
    add(col, v)
  return col

#-- one line per reading, from its best partner ------------
def pearson(xs: list, ys: list) -> float:
  "Correlation of two columns, over the rows holding both."
  n = sx = sy = sxx = syy = sxy = 0
  for a, b in zip(xs, ys):
    if a is None or b is None: continue
    n += 1; sx += a; sy += b
    sxx += a*a; syy += b*b; sxy += a*b
  if n < MINFIT: return 0.0
  vx, vy = sxx - sx*sx/n, syy - sy*sy/n
  if vx <= 1e-32 or vy <= 1e-32: return 0.0
  return (sxy - sx*sy/n) / sqrt(vx*vy)

def line(xs: list, ys: list, j: int) -> o | None:
  "Least squares predicting XS from YS, plus its scatter."
  ps = [(a, b) for a, b in zip(xs, ys)
        if a is not None and b is not None]
  n  = len(ps)
  if n < MINFIT: return None
  mx = sum(a for a, _ in ps) / n
  my = sum(b for _, b in ps) / n
  vy = sum((b-my)**2 for _, b in ps)
  if vy <= 1e-32: return None
  m  = sum((a-mx)*(b-my) for a, b in ps) / vy
  c  = mx - m*my
  e  = sqrt(max(0.0, sum((a - (c + m*b))**2 for a, b in ps)
                     / max(1, n-2)))
  return None if e <= 1e-32 else o(j=j, m=m, c=c, sd=e)

def fits(ats: list[int], cols: dict, rows: ROWS) -> dict:
  "For each reading, the line its best partner draws for it."
  vs = {at: [(cell(r, at) if num(cell(r, at)) else None)
             for r in rows]
        for at in ats if type(cols[at]) is Num}
  out = {}
  for at in vs:
    best, r0 = None, MINR
    for j in vs:
      if j == at: continue
      if abs(r := pearson(vs[at], vs[j])) >= r0:
        best, r0 = j, abs(r)
    if best is not None:
      if (f := line(vs[at], vs[best], best)): out[at] = f
  return out

#-- how odd is one cell? -----------------------------------
def off(w: WATCH, at: int, row: ROW) -> float:
  "How odd one cell looks, in sds.  0 means nothing to report."
  v, col = cell(row, at), w.cols[at]
  if type(col) is Sym:
    if v == "?" or v in col.has: return 0.0
    return WILD + 1 if col.n >= 20 else 0.0   # a new word
  if not num(v): return 0.0                   # absent, not wrong
  out = max(0.0, w.lo[at] - v, v - w.hi[at]) / w.sd[at]
  if (f := w.fits.get(at)) is not None:
    u = cell(row, f.j)
    if num(u): out = max(out, abs(v - (f.c + f.m*u)) / f.sd)
  return out

def oddness(w: WATCH, row: ROW) -> float:
  "A sheet is as odd as its worst cell."
  return max((off(w, at, row) for at in w.ats), default=0.0)

def cutoff(w: WATCH, rows: ROWS) -> float:
  "The odd bar: the ALPHA tail of the past sheets, plus slack."
  zs = sorted(oddness(w, r) for r in rows)
  q  = zs[min(len(zs)-1, int(round((1-ALPHA)*(len(zs)-1))))]
  return max(WILD, SLACK * q)

#-- how unlike our past is one sheet? ----------------------
def vec(w: WATCH, row: ROW) -> list:
  "ROW's readings, normalized once.  None where we do not know."
  out = []
  for at in w.ats:
    col, v = w.cols[at], cell(row, at)
    if type(col) is Sym: out += [None if v == "?" else v]
    elif num(v):         out += [norm(col, v)]
    else:                out += [None]
  return out

def gaps(w: WATCH, a: list, b: list):
  "Cell by cell: unknown is far, a symbol is in or out."
  for sym, x, y in zip(w.sym, a, b):
    if x is None or y is None: yield 1.0
    elif sym:                  yield 0.0 if x == y else 1.0
    else:                      yield x - y     # dist squares it

def apart(w: WATCH, a: list, b: list) -> float:
  "Distance between two normalized sheets."
  return dist(gaps(w, a, b), len(w.ats))

def unlike(w: WATCH, v: list, skip: int = -1) -> float:
  "Mean distance to the NEAR nearest past batches."
  ds = sorted(apart(w, v, u)
              for i, u in enumerate(w.ref) if i != skip)
  k  = min(NEAR, len(ds))
  return sum(ds[:k]) / k if k else 1.0

def limit(w: WATCH) -> float:
  "The novel bar: the BETA tail of the past batches' own gaps."
  n   = len(w.ref)
  idx = range(n) if n <= CAL else \
        Random(the.Seed).sample(range(n), CAL)
  zs  = sorted(unlike(w, w.ref[i], i) for i in idx)
  q   = zs[min(len(zs)-1, int(round((1-BETA)*(len(zs)-1))))]
  return max(1e-9, SLACK * q)

#-- the workbench, built once per train set ----------------
def Watch(train: ROWS) -> WATCH | None:
  "Column summaries, one line per reading, and both bars."
  train = train or []
  if len(train) < 2: return None
  ns = names(train)
  if not ns: return None
  rows = [r for r in data(train) if not isHeader(r)]
  ats  = sheetAts(ns)
  if not ats or len(rows) < MINFIT: return None
  cols = {at: column(ns, at, rows) for at in ats}
  nums = [at for at in ats if type(cols[at]) is Num
          and cols[at].n > 1]
  if not nums and not ats: return None
  w = o(ns=ns, at=goalAt(ns), ats=ats, cols=cols, rows=rows,
        sym=[type(cols[at]) is Sym for at in ats],
        lo={}, hi={}, sd={},
        fits=fits(ats, cols, rows), ref=[], cut=WILD, lim=1.0)
  for at in nums:
    xs = [cell(r, at) for r in rows if num(cell(r, at))]
    w.lo[at], w.hi[at] = min(xs), max(xs)
    sd = w.cols[at].sd
    w.sd[at] = sd if sd > 1e-32 else \
               max(1e-32, (w.hi[at] - w.lo[at]) / 4) or 1.0
  for at in ats:            # a flat or wordy column, kept safe
    if at not in w.sd and type(cols[at]) is Num:
      w.lo[at] = w.hi[at] = cols[at].mu
      w.sd[at] = 1.0
  rnd    = Random(the.Seed)
  w.ref  = [vec(w, r) for r in
            (rows if len(rows) <= REF else rnd.sample(rows, REF))]
  w.cut  = cutoff(w, rows)
  w.lim  = limit(w)
  return w

_cache: dict[int, tuple[ROWS, WATCH | None]] = {}

def watch(train: ROWS) -> WATCH | None:
  "Workbench for TRAIN, built once: both answers want the same."
  hit = _cache.get(id(train))
  if hit and hit[0] is train: return hit[1]
  out = Watch(train) if train and len(train) > 1 else None
  if len(_cache) > 2: _cache.clear()   # one split at a time
  _cache[id(train)] = (train, out)     # keep TRAIN alive, so
  return out                           # its id stays its own

#-- request 1: does this sheet look wrong? -----------------
def odd(train: ROWS, row: ROW) -> bool:
  """True if this lab sheet looks wrong.

  Wrong means one cell is either outside everything the column
  has ever read, or inside the range yet at odds with the
  reading that usually predicts it.  The bar is the tail of the
  past sheets, so a flag says "worse than all but about one
  past sheet in a hundred".  Empty cells are not wrong, they
  are absent, and are passed over in silence.
  """
  w = watch(train)
  if w is None or not row or isHeader(row): return False
  return oddness(w, row) >= w.cut

def suspects(train: ROWS, row: ROW) -> list[tuple[str, Any, float]]:
  """The cells behind an `odd`, worst first.

  Each is (column name, the value on the sheet, how many sds
  out it sits).  Only cells over the bar are listed, so an
  empty list is exactly the sheets `odd` lets through.
  """
  w = watch(train)
  if w is None or not row or isHeader(row): return []
  out = [(w.ns[at], cell(row, at), z) for at in w.ats
         if (z := off(w, at, row)) >= w.cut]
  out.sort(key=lambda z: -z[2])
  return out

#-- request 2: have we made anything like this? ------------
def novel(train: ROWS, row: ROW) -> bool:
  """True if this batch is unlike any batch in TRAIN.

  Unlike is measured over the lab readings as a whole: the mean
  distance to its nearest past batches, against the distances
  past batches keep from each other.  So it fires on about the
  strangest one in twenty of normal traffic -- and far more
  often when the traffic is no longer normal, which is the
  warning worth having.
  """
  w = watch(train)
  if w is None or not row or isHeader(row): return False
  return unlike(w, vec(w, row)) >= w.lim

def strangeness(train: ROWS, row: ROW) -> float:
  "How unlike our past this batch is, as a share of the bar."
  w = watch(train)
  if w is None or not row or isHeader(row): return 0.0
  return unlike(w, vec(w, row)) / w.lim

#-- both answers, in words ---------------------------------
def check(train: ROWS, row: ROW) -> str:
  """The sheet and the batch, judged in one plain sentence.

  Safe to read out in the cellar: it names readings off this
  batch's own sheet and counts of past batches, nothing else.
  """
  w = watch(train)
  if w is None: return "No past batches to compare this with."
  bad, new = suspects(train, row), novel(train, row)
  if bad:
    nm, v, z = bad[0]
    head = (f"Check the sheet: {pretty(nm)} reads {say(v,3)}, "
            f"{say(z,1)} sds away from what the other readings "
            f"and our {len(w.rows)} past batches say it should "
            f"be")
    more = ([f"{pretty(n2)} ({say(v2,3)})"
             for n2, v2, _ in bad[1:]])
    if more: head += ", and so does " + " and ".join(more)
    tail = (" Either way, this batch is unlike anything we "
            "have made, so trust no prediction for it."
            if new else
            " Apart from that, the batch reads like ones we "
            "have made before.")
    return head + "." + tail
  if new:
    return (f"The sheet reads cleanly, but this batch is unlike "
            f"anything in our {len(w.rows)} past batches "
            f"({say(strangeness(train,row),2)}x our usual "
            f"distance), so treat any prediction for it as a "
            f"guess.")
  return ("The sheet reads cleanly and the batch looks like "
          "ones we have made before.")

#-- show me ------------------------------------------------
def eg_h() -> None:
  "Print help."
  print(__doc__)

def Spoiled(ns: list[str], rows: ROWS, rnd: Random,
            k: int) -> list[tuple[str, ROW]]:
  "Sheets broken three ways: a digit slip, a dead sensor, a swap."
  ats, out = sheetAts(ns), []
  for i, r in enumerate(rnd.sample(rows, min(k, len(rows)))):
    at, r2 = rnd.choice(ats), list(r)
    if not num(cell(r2, at)): continue
    how = ("slip", "dead", "swap")[i % 3]
    if   how == "slip": r2[at] = cell(r2, at) * 10
    elif how == "dead": r2[at] = 0
    else:
      other = rnd.choice(rows)         # one cell from elsewhere
      if not num(cell(other, at)): continue
      r2[at] = cell(other, at)
    out += [(how, r2)]
  return out

def Strangers(ns: list[str], rows: ROWS, rnd: Random,
              k: int) -> ROWS:
  "Batches from a cellar we never ran: real cells, new mixtures."
  ats, out = sheetAts(ns), []
  for _ in range(k):
    r = list(rnd.choice(rows))
    for at in ats: r[at] = cell(rnd.choice(rows), at)
    out += [r]
  return out

def rate(xs: list[bool]) -> str:
  "A share, said as a percentage of a count."
  return f"{round(100*sum(xs)/len(xs)) if xs else 0}% of {len(xs)}"

def eg_all() -> None:
  "Load ezr's -File, split it in half, and judge the test half."
  t0    = time.time()
  rows  = list(ezr.csv(ezr.the.File))
  ns, d = names(rows), data(rows)
  rnd   = Random(the.Seed)
  d     = rnd.sample(d, len(d))
  n     = len(d) // 2
  train = [ns] + d[:n]
  test  = d[n:]
  w     = watch(train)
  if w is None: return print("not enough past batches")

  print(f"\n-- {len(test)} unseen batches ({n} train) ----")
  print(f"  cells we judge : "
        f"{', '.join(w.ns[at] for at in w.ats)}")
  print(f"  odd above      : {say(w.cut,2)} sds")
  print(f"  novel above    : {say(w.lim,3)} distance")
  print(f"  lines fitted   : " + ", ".join(
        f"{pretty(w.ns[at])}~{pretty(w.ns[f.j])}"
        for at, f in list(w.fits.items())[:4]) + " ...")

  print(f"\n-- false alarms, on clean sheets ---------------")
  print(f"  odd   : {rate([odd(train, r) for r in test])}")
  print(f"  novel : {rate([novel(train, r) for r in test])}")

  bad = Spoiled(ns, test, rnd, 90)
  print(f"\n-- caught, on {len(bad)} broken sheets --------------")
  for how in ("slip", "dead", "swap"):
    got = [odd(train, r) for h, r in bad if h == how]
    print(f"  {how:>5} : {rate(got)}")

  new = Strangers(ns, d[:n], rnd, 60)
  print(f"\n-- caught, on {len(new)} never-made batches ---------")
  print(f"  novel : {rate([novel(train, r) for r in new])}")
  print(f"  odd   : {rate([odd(train, r) for r in new])}"
        f"   (an impossible mixture is often both)")

  print(f"\n-- four sheets, judged -------------------------")
  picks = [("a clean one", test[0]),
           (bad[0][0] + " sheet", bad[0][1]),
           (bad[2][0] + " sheet", bad[2][1]),
           ("a stranger", new[0])]
  for txt, r in picks:
    print(f"\n  {txt}: panel said {say(score(r, w.at),2)}")
    print(f"  odd={odd(train,r)}  novel={novel(train,r)}")
    print(f"  {check(train, r)}")
    for nm, v, z in suspects(train, r):
      print(f"      {nm:>18} : {say(v,3):>10} "
            f"({say(z,1)} sds out)")

  print(f"\n  all of that in {say(time.time()-t0,1)} seconds")

if __name__ == "__main__":
  ezr.main(sys.argv[1:], globals())
