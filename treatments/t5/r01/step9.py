#!/usr/bin/env python3 -B
"""
step9.py: two more answers for the winemaker, built on ezr and
step2.

  odd(train, row)   -> True if this lab sheet looks wrong
                       (a typo, a broken sensor, a reading that
                       does not fit the rest of the sheet)
  novel(train, row) -> True if this batch is unlike anything in
                       TRAIN, so no prediction for it is safe

Rows arrive as before: train[0] is the header (strings) and the
rest are numbers; `+` marks what to maximize, `-` what to
minimize, everything else is a lab reading.

What we look at.  The lab sheet, and only the lab sheet.  The
panel's score (Quality+, found by step2.goalAt) is not on the
sheet -- it arrives weeks later -- so it is never read here, and
both answers are available the moment the sample comes off the
line.  Everything the lab does measure is fair game, including
the alcohol: elsewhere it is a goal we try to hold down, but a
broken alcohol meter is still a broken meter, so here it is a
reading like any other.  (We rewrite the header the way step2
does, with the other goals turned into plain columns, so the
table's own x columns *are* the lab readings, by construction.)

Two different questions.  A sheet can be wrong, or it can be
right and strange, and the winemaker wants to hear about those
separately.

odd: this sheet disagrees with itself, or with physics.  Five
checks, and every threshold is read out of the past batches
rather than assumed, so we only ever complain about something
worse than our own records have ever shown:

  gone     a reading the lab has always filled in is blank.
  sign     a reading that has never once been zero or negative
           is zero or negative -- a sensor that has died.
  range    a reading past the extremes we have ever seen, by
           half an inter-quartile range.  When the value over
           ten, or times ten, lands back in the normal band, we
           say so: that is the shape of a misplaced decimal.
  order    two readings on a shared scale that have kept their
           order in every past batch (free SO2 never exceeds
           total SO2) have swapped it here.
  fit      each reading is predicted from whichever other
           reading best predicts it across past batches; we
           complain when the miss is worse than the worst miss
           in the whole training set.  This is the check that
           catches a reading which is plausible on its own and
           impossible next to the others.

A reading already named by an earlier check is not used by the
later ones, so one bad cell produces one complaint, not five,
and `reasons` hands back that complaint in plain English.

novel: this sheet looks fine, but we have never made anything
like it.  Distance is ezr's own: `norm` each reading, then root
mean square of the gaps -- exactly `xdist`, just with the
readings normalized once up front so 320 questions stay cheap.
We then measure, for a sample of past batches, how far each one
sits from its own nearest neighbour; that is what "close" has
always meant in this cellar.  A batch is novel when its nearest
neighbour is further than the 99th of those gaps (plus a little
slack), or when any single reading sits outside the range we
have ever made -- past the edge of the map, a prediction is an
extrapolation whatever the distances say.  ezr counts an unknown
cell as far, so a half-empty sheet reads as novel too, which is
the honest answer: there is nothing to base a prediction on.

Speed.  No forest is grown here and the panel's score is never
consulted, so the cost is arithmetic.  Setting up costs one pass
per reading for the stats, one pass per pair for the order rules
and the fits; calibrating novelty costs 400 nearest-neighbour
searches, each abandoned early as soon as it cannot win.  After
that, one `odd` is a few dozen comparisons and one `novel` is a
single scan of the cellar.  All 320 of each, plus the setup, run
in well under ten seconds on 1279 past batches.
"""
import sys, time, random
from math import sqrt
import ezr, step2

PAD   = 0.5    # odd: how far past the extremes, in IQRs
SLACK = 1.25   # odd: beat the worst past miss by this much
MINR  = 0.5    # odd: ignore partners correlated less than this
TIGHT = 0.1    # odd: an order rule must be this close to broken
MIN   = 24     # too few batches to learn a rule from
NEAR  = 0.99   # novel: quantile of past nearest-neighbour gaps
GROW  = 1.15   # novel: and this much further still
REFS  = 400    # novel: past batches used to calibrate that gap
KEEP  = 4096   # most batches to cache an answer for

NICE = {"fixedacidity": "fixed acidity",
        "volatileacidity": "volatile acidity",
        "citricacid": "citric acid",
        "residualsugar": "residual sugar",
        "cl": "chloride", "chlorides": "chloride",
        "freeso2": "free SO2", "freesulfurdioxide": "free SO2",
        "totals02": "total SO2", "totalso2": "total SO2",
        "ph": "pH"}

#-- small things -------------------------------------------
def _num(v: ezr.ATOM) -> bool:
  "Is this cell a usable number?"
  return not isinstance(v, bool) and isinstance(v, (int, float))

def _at(row: ezr.ROW, at: int) -> ezr.ATOM:
  "One cell, or '?' if the sheet is short."
  return row[at] if at < len(row) else "?"

def _pretty(name: str) -> str:
  "A column, as the cellar would say it."
  s = name[:-1] if name and name[-1] in "+-!X" else name
  return NICE.get(s.lower(), s.lower())

def _quant(xs: list, p: float) -> float:
  "The P-th of a sorted list."
  return xs[min(len(xs)-1, max(0, int(p*len(xs))))]

#-- the train set ------------------------------------------
def _key(train: ezr.ROWS) -> tuple:
  "A cheap fingerprint for one train set."
  return (len(train), tuple(str(s) for s in train[0]),
          tuple(train[1]) if len(train) > 1 else (),
          tuple(train[-1]))

_SEEN: dict = {}

def _seen(train: ezr.ROWS) -> ezr.o:
  "All we know about one train set, built once."
  if not train or not train[0]:
    raise ValueError("step9: no train rows given")
  if not all(isinstance(s, str) for s in train[0]):
    raise ValueError("step9: train[0] must be the header")
  k = _key(train)
  if k not in _SEEN:
    _SEEN.clear()                   # one train set at a time
    _SEEN[k] = _setup(train)
  return _SEEN[k]

def _setup(train: ezr.ROWS) -> ezr.o:
  "The readings, their habits, and where the cellar has been."
  names = list(train[0])
  at    = step2.goalAt(names)
  data  = [r for r in train[1:] if r]
  if not data: raise ValueError("step9: no train rows given")
  goals = tuple(i for i, s in enumerate(names)
                if i != at and s[-1] in "+-!")
  tbl   = ezr.Tbl([step2.xnames(names, at, goals)] + data)
  cols  = [col for col in tbl.x if type(col) is ezr.Num]
  if not cols: raise ValueError("step9: no lab readings")
  c = ezr.o(train=train, names=names, at=at, data=data, tbl=tbl,
            cols=[], st={}, order=[], lin={}, goals=set(goals),
            vecs=[], tidy=[], thr=None, odds={}, news={})
  for col in cols:                  # a flat reading tells us
    st = _oneStat(c, col)           # nothing, so drop it
    if st is not None: c.cols += [col]; c.st[col.at] = st
  if not c.cols: raise ValueError("step9: no lab readings")
  c.order = _orders(c)
  c.lin   = _lines(c)
  c.vecs  = [_vec(c, r) for r in data]
  c.tidy  = [None not in v for v in c.vecs]
  return c

def _oneStat(c: ezr.o, col: ezr.COL) -> ezr.o | None:
  "How one reading has behaved: its band, its floor, its grain."
  xs = sorted(float(x) for x in
              (_at(r, col.at) for r in c.data) if _num(x))
  if len(xs) < MIN or xs[0] == xs[-1]: return None
  q1, q3 = _quant(xs, .25), _quant(xs, .75)
  return ezr.o(col=col, lo=xs[0], hi=xs[-1],
               iqr=(q3 - q1) or (xs[-1] - xs[0]),
               pos=xs[0] > 0,
               ints=all(float(x).is_integer() for x in xs),
               must=len(xs) == len(c.data)
                    and col.at not in c.goals)

#-- rules the past batches never broke ---------------------
def _orders(c: ezr.o) -> list:
  """Pairs on a shared scale whose order held in every batch,
  and only just: free SO2 under total SO2, and the like."""
  out = []
  for a in c.cols:
    for b in c.cols:
      if a.at == b.at: continue
      sa, sb = c.st[a.at], c.st[b.at]
      if sb.lo > sa.hi or sa.lo > sb.hi: continue  # not one scale
      slack, n, ok = None, 0, True
      for r in c.data:
        x, y = _at(r, a.at), _at(r, b.at)
        if not (_num(x) and _num(y)): continue
        if x > y: ok = False; break
        n += 1
        slack = (y - x) if slack is None else min(slack, y - x)
      span = (sb.hi - sb.lo) or 1
      if ok and n >= MIN and slack is not None \
         and slack <= TIGHT*span:
        out += [(a.at, b.at)]
  return out

def _lines(c: ezr.o) -> dict:
  "Per reading, the partner that best predicts it, and the fit."
  rows = [r for r in c.data
          if all(_num(_at(r, col.at)) for col in c.cols)]
  out: dict = {}
  if len(rows) < MIN: return out
  n  = len(rows)
  xs = {col.at: [float(r[col.at]) for r in rows]
        for col in c.cols}
  mu = {j: sum(v)/n for j, v in xs.items()}
  sd = {j: sqrt(max(0.0, sum((x-mu[j])**2 for x in xs[j])/n))
        for j in xs}
  for j in xs:
    if sd[j] <= 0: continue
    best = None
    for k in xs:
      if k == j or sd[k] <= 0: continue
      cov = sum((x-mu[j])*(y-mu[k])
                for x, y in zip(xs[j], xs[k]))/n
      r   = cov/(sd[j]*sd[k])
      if best is None or abs(r) > abs(best[0]): best = (r, k)
    if best is None or abs(best[0]) < MINR: continue
    r, k  = best
    b     = r*sd[j]/sd[k]
    a     = mu[j] - b*mu[k]
    worst = max(abs(x - (a + b*y))
                for x, y in zip(xs[j], xs[k]))
    out[j] = ezr.o(k=k, a=a, b=b, worst=max(worst, 1e-9))
  return out

#-- odd ----------------------------------------------------
def _slip(st: ezr.o, x: float) -> str:
  "Does this value look like a misplaced decimal point?"
  for v, how in ((x/10.0, "ten times too big"),
                 (x*10.0, "ten times too small")):
    if st.lo <= v <= st.hi:
      return f" -- it looks {how}, a misplaced decimal point"
  return ""

def _flags(c: ezr.o, row: ezr.ROW) -> list:
  "Everything that looks wrong on one lab sheet."
  out, bad = [], set()
  for col in c.cols:                      # one cell at a time
    j, st = col.at, c.st[col.at]
    name  = _pretty(c.names[j])
    x     = _at(row, j)
    if not _num(x):
      if st.must:
        out += [f"the {name} is missing"]
        bad.add(j)
      continue
    x = float(x)
    if st.pos and x <= 0:
      out += [f"the {name} is {ezr.say(x,4)}, and no past batch"
              " has ever read zero or less -- a dead sensor"]
    elif x > st.hi + PAD*st.iqr:
      out += [f"the {name} is {ezr.say(x,4)}, over our highest"
              f" ever ({ezr.say(st.hi,4)}){_slip(st, x)}"]
    elif x < st.lo - PAD*st.iqr:
      out += [f"the {name} is {ezr.say(x,4)}, under our lowest"
              f" ever ({ezr.say(st.lo,4)}){_slip(st, x)}"]
    elif st.ints and not float(x).is_integer():
      out += [f"the {name} is {ezr.say(x,4)}, but the lab has"
              " only ever written whole numbers there"]
    else:
      continue
    bad.add(j)
  for a, b in c.order:                    # two cells together
    if a in bad or b in bad: continue
    x, y = _at(row, a), _at(row, b)
    if _num(x) and _num(y) and x > y:
      out += [f"the {_pretty(c.names[a])} ({ezr.say(x,4)}) is"
              f" over the {_pretty(c.names[b])}"
              f" ({ezr.say(y,4)}), which has never happened"
              " -- the two may be swapped"]
      bad.add(a); bad.add(b)
  for j, fit in c.lin.items():            # the whole sheet
    if j in bad or fit.k in bad: continue
    x, y = _at(row, j), _at(row, fit.k)
    if not (_num(x) and _num(y)): continue
    want = fit.a + fit.b*float(y)
    if abs(float(x) - want) > SLACK*fit.worst:
      out += [f"the {_pretty(c.names[j])} ({ezr.say(x,4)}) does"
              f" not fit the {_pretty(c.names[fit.k])}: past"
              f" batches like this read about"
              f" {ezr.say(want,4)}"]
      bad.add(j)
  return out

def reasons(train: ezr.ROWS, row: ezr.ROW) -> list:
  """Why we flagged this sheet: plain-English complaints, one
  per bad reading.  Empty when nothing looks wrong."""
  return _flags(_seen(train), row)

def odd(train: ezr.ROWS, row: ezr.ROW) -> bool:
  """True if this lab sheet looks wrong -- a reading past
  anything we have ever measured, a sensor reading zero, two
  readings in an impossible order, or one reading that cannot be
  squared with the rest of the sheet.  `reasons` says which."""
  c = _seen(train)
  k = tuple(row)
  if k not in c.odds:
    if len(c.odds) > KEEP: c.odds.clear()
    c.odds[k] = bool(_flags(c, row))
  return c.odds[k]

#-- novel --------------------------------------------------
def _vec(c: ezr.o, row: ezr.ROW) -> list:
  "One sheet on ezr's own scale; None where we were told nothing."
  out = []
  for col in c.cols:
    x = _at(row, col.at)
    out += [ezr.norm(col, float(x)) if _num(x) else None]
  return out

def _near(c: ezr.o, q: list, skip: int = -1) -> float:
  """How far Q sits from its nearest past batch.  Each candidate
  is abandoned as soon as it cannot win."""
  best, tidy = 1e30, None not in q
  for i, v in enumerate(c.vecs):
    if i == skip: continue
    s = 0.0
    if tidy and c.tidy[i]:
      for a, b in zip(q, v):
        d  = a - b
        s += d*d
        if s >= best: break
      else:
        best = s
        if best <= 0: break
      continue
    for a, b in zip(q, v):
      d  = 1.0 if (a is None or b is None) else a - b
      s += d*d
      if s >= best: break
    else:
      best = s
  return sqrt(best/len(c.cols)) if best < 1e30 else 1.0

def _thr(c: ezr.o) -> float:
  "How far apart past batches usually are, at their loneliest."
  if c.thr is None:
    rng = random.Random(ezr.the.Seed)      # same answer always
    idx = list(range(len(c.vecs)))
    if len(idx) > REFS: idx = rng.sample(idx, REFS)
    ds = sorted(_near(c, c.vecs[i], i) for i in idx)
    c.thr = max(_quant(ds, NEAR)*GROW, 1e-9) if ds else 1.0
  return c.thr

def _novel(c: ezr.o, row: ezr.ROW) -> bool:
  "Off the edge of the map, or alone in the middle of it."
  for col in c.cols:
    st, x = c.st[col.at], _at(row, col.at)
    if _num(x) and not st.lo <= float(x) <= st.hi: return True
  return _near(c, _vec(c, row)) > _thr(c)

def novel(train: ezr.ROWS, row: ezr.ROW) -> bool:
  """True if this batch is unlike anything in TRAIN: a reading
  outside the range we have ever made, or a sheet sitting further
  from its nearest past batch than past batches ever sit from
  each other.  When this is True, distrust any prediction."""
  c = _seen(train)
  k = tuple(row)
  if k not in c.news:
    if len(c.news) > KEEP: c.news.clear()
    c.news[k] = _novel(c, row)
  return c.news[k]

#-- demo ---------------------------------------------------
def _spoil(c: ezr.o, row: ezr.ROW, rng: random.Random) -> list:
  "One lab sheet, with one plausible mistake made on it."
  r   = list(row)
  how = rng.choice(["slip", "drop", "dead", "swap", "blank"])
  if how == "swap" and c.order:
    a, b = rng.choice(c.order)
    r[a], r[b] = r[b], r[a]
    return r
  j = rng.choice([col.at for col in c.cols])
  x = _at(row, j)
  if not _num(x): return r
  if   how == "slip":  r[j] = float(x)*10
  elif how == "drop":  r[j] = float(x)/10
  elif how == "blank": r[j] = "?" if c.st[j].must else -abs(x)-1
  else:                r[j] = 0.0 if c.st[j].pos else -abs(x)-1
  return r

def _chimera(c: ezr.o, rng: random.Random) -> ezr.ROW:
  "A sheet whose every reading is real -- but from a different batch."
  r = list(rng.choice(c.data))
  for col in c.cols: r[col.at] = rng.choice(c.data)[col.at]
  return r

def main(args: list[str]) -> None:
  "step9.py [file.csv] -- flag the sheets we should not trust."
  rows = list(ezr.csv(args[0] if args else ezr.the.File))
  random.seed(ezr.the.Seed)
  data = rows[1:]
  random.shuffle(data)
  n     = max(1, len(data)//5)
  test  = data[:n]
  train = [rows[0]] + data[n:]
  t0    = time.time()
  c     = _seen(train)
  print(f"# {len(c.data)} past batches, {len(c.cols)} readings"
        f" checked   in {time.time()-t0:.1f}s")
  print("  order rules  " + (", ".join(
    f"{c.names[a]} <= {c.names[b]}" for a, b in c.order)
    or "(none)"))
  print("  fits         " + ", ".join(
    f"{c.names[j]}~{c.names[f.k]}" for j, f in c.lin.items()))
  t1    = time.time()
  flags = [odd(train, r) for r in test]
  t2    = time.time()
  news  = [novel(train, r) for r in test]
  t3    = time.time()
  print(f"# {len(test)} unseen batches, as they came")
  print(f"  odd      {sum(flags):>4}/{len(test)}"
        f"   in {t2-t1:.1f}s")
  print(f"  novel    {sum(news):>4}/{len(test)}"
        f"   in {t3-t2:.1f}s  (gap over"
        f" {ezr.say(_thr(c),3)})")
  rng  = random.Random(ezr.the.Seed)
  spoil = [_spoil(c, r, rng) for r in test]
  t4   = time.time()
  caught = sum(1 for r in spoil if odd(train, r))
  print(f"# the same batches, with one mistake made on each"
        f"   in {time.time()-t4:.1f}s")
  print(f"  odd      {caught:>4}/{len(spoil)}")
  print("# a few complaints")
  shown = 0
  for r in spoil:
    rs = reasons(train, r)
    if rs and shown < 4:
      shown += 1
      print(f"  - {rs[0]}")
  kids = [_chimera(c, rng) for _ in range(min(150, len(test)))]
  t5   = time.time()
  nn   = sum(1 for r in kids if novel(train, r))
  od   = sum(1 for r in kids if odd(train, r))
  print(f"# sheets whose readings are all real, but never seen"
        f" together   in {time.time()-t5:.1f}s")
  print(f"  novel    {nn:>4}/{len(kids)}")
  print(f"  odd      {od:>4}/{len(kids)}")
  print(f"# the whole split, start to finish:"
        f" {time.time()-t0:.1f}s")

if __name__ == "__main__": main(sys.argv[1:])
