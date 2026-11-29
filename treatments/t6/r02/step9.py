#!/usr/bin/env python3 -B
"""
step9.py: the winemaker asks what not to trust.

  odd(train, row)   -> True if this lab sheet looks wrong: a typo, a
                       broken sensor, a reading that does not fit the
                       rest of the sheet
  novel(train, row) -> True if this batch is unlike anything in TRAIN,
                       so no prediction about it should be trusted

Shapes are step1's: `train` is [header, *numeric_rows] and `row` is one
numeric row.  A trailing "+" in the header is a goal to maximize, "-"
one to minimize, everything else a lab reading.

Both questions are about the lab sheet, so both are answered from the
lab readings alone.  Goal columns are skipped entirely -- with the
header step9._hdr builds, every goal is marked with ezr's own "X"
("skip me entirely", see `Cols`), exactly as step6 does when it refuses
to blame a goal.  Two reasons.  First, "Quality+" is the panel's
opinion, not a measurement, and "Alcohol-" is one of the things being
judged.  Second, and decisively, a brand new batch arrives with those
cells empty: a warning that only works after the panel has sat is a
warning that comes too late.

How `odd` works, and why:

* Three kinds of evidence, because three different things go wrong.

  - Impossible.  A cell that is not a number at all (a typo the parser
    could not read), a negative reading in a column the cellar has
    never reported negative, an exact zero where the cellar has never
    reported zero.  These are called straight away; no statistics are
    needed to know that a pH of "3,4" is a slip of the comma.

  - Out on its own.  Each reading against that column's own history,
    as a robust z: distance from the median over 1.4826 * the median
    absolute deviation.  Median and MAD, not mean and sd, because
    sugar, chlorides and total SO2 are badly skewed and because one
    bad value would inflate a mean-based yardstick enough to hide
    itself.  This is what catches the decimal point that walked.

  - Does not fit.  The reading that is *individually* plausible but
    disagrees with the other ten.  For every reading we fit step4's
    ridge model -- each other reading and its square -- to predict it
    from the rest of the sheet, and measure how far the sheet's own
    opinion sits from what was written down, again scaled robustly.
    step4 is reused unchanged: `start` on a header where that reading
    is the one goal and every real goal is "X", then one `learn` per
    train row.  Its RIDGE keeps a reading and its square from
    fighting, and its clipping keeps the reconstruction inside the
    range the lab has really reported.

* The thresholds are calibrated, not guessed.  For each statistic we
  take, per train row, the worst value over all its readings, and cut
  at the Q (99th) percentile of those, times SLACK -- with a floor, in
  case a train set is so tight that "normal" looks suspicious.  So
  "odd" means "worse than nearly every sheet we have ever filed",
  which is the winemaker's own standard, and a heavy-tailed column
  does not get flagged merely for being heavy-tailed.  Taking the
  worst-over-columns pays the multiple-comparison bill: eleven chances
  to look strange are priced as eleven chances.

* A sheet is also called odd when *two* readings are each over SECOND
  of their cut.  One drifting sensor usually drags more than one
  number with it, and two sheets-worth of near-misses is a pattern.

How `novel` works, and why:

* "Unlike anything we have made" is a question about the whole batch,
  not one cell, so it is answered with distance.  ezr already defines
  the right one: `xdist`, the root-mean-square of per-column `gap`s,
  each `norm`ed to 0..1 by the logistic curve so that chlorides and
  total SO2 count the same.  We precompute each pool row's normed
  vector once (the same numbers `gap` would compute) and compare on
  those -- identical arithmetic, a fraction of the cost.

* The score is the mean distance to the NEAR_K nearest train batches,
  and the cut is calibrated leave-one-out: every pool row's own score
  against the others, cut at the QN percentile times SLACK.  A batch
  in a thin part of the cellar is not novel if the cellar has always
  been thin there.

* Two cheaper warnings sit beside it.  A reading beyond everything the
  cellar has ever produced (by EDGE spreads) is new by definition, and
  the distance test can miss it when all the other readings are
  ordinary.  And a sheet with more than MISS of its readings blank
  cannot be vouched for at all, so it is called novel: "I cannot
  compare this" and "do not trust a prediction for this" are the same
  warning.

* When there is too little history to calibrate against, `novel` says
  True and `odd` says False.  With nothing to compare to we cannot
  accuse a sheet of being wrong, but we certainly cannot vouch for a
  prediction about it.

Cost: one fit per train set, cached on the identity of `train` (as in
steps 2, 3, 6, 7 and 8), so the 320 `odd` calls and 320 `novel` calls
pay for it once.  The fit is eleven ridge models (sums only: a few
hundred multiply-adds per row per model), eleven 20x20 solves, and one
leave-one-out sweep of the POOL-row pool.  Each `odd` is then eleven
dot products; each `novel` is POOL distances over eleven readings.
One split, fit and all 640 answers, is a couple of seconds -- well
inside the 90s budget.
"""
# pylint: disable=invalid-name,protected-access

from typing import Any
from math import sqrt
import random
import time

import ezr
from ezr import Tbl, adds, norm, o, say, the
import step1
import step2
import step3
import step4
import step6
import step7

type ATOM = ezr.ATOM
type ROW = ezr.ROW
type ROWS = ezr.ROWS

_split = step1._split          # header off the top
_median = step1._median        # the middle reading
_known = step2._known          # is this cell a real number?
_target = step2._target        # which column does the panel fill in?
_readings = step6._readings    # the lab readings, goals left out
_pretty = step7._pretty        # a name the cellar staff would say

#-- knobs --------------------------------------------------
MIN_FIT = 10            # fewer scored sheets than this: no opinion
RECON_MIN = 30           # ...and no reconstruction under this many
Q = 0.99                # odd: cut at this percentile of the train worst
QN = 0.98               # novel: and this one, for distance
SLACK = 1.25            # ...both nudged out, so normal stays normal
MARG_FLOOR = 5.0        # never call a robust z under this odd
RES_FLOOR = 4.0         # ...nor a reconstruction error under this
SECOND = 0.6            # two readings this close to the cut is a pattern
NEAR_K = 5              # novel: neighbours that define "like this"
POOL = 300              # ...measured against this many train batches
EDGE = 0.5              # outside the cellar's range by this many spreads
MISS = 0.5              # this much of a sheet blank: cannot vouch for it
BLANK = ("", "?", "na", "nan", "none", "null", "-")


#-- small helpers ------------------------------------------
def _bare(s: Any) -> str:
  "A column name, with ezr's role flags taken off the end."
  s = str(s)
  while s and s[-1] in "+-!X": s = s[:-1]
  return (s if not s or s[0].isupper() else s[0].upper() + s[1:])


def _hdr(names: list[str], at: int | None = None) -> list[str]:
  """Every goal marked "X" (skip me entirely); AT becomes the one goal.

  With AT=None nothing is a goal and ezr's `tbl.x` is exactly the lab
  readings -- which is what both questions are about.
  """
  out = []
  for i, s in enumerate(names):
    s = str(s)
    if i == at: out.append(_bare(s) + "+")
    elif not s: out.append("X")                # nameless: nothing to say
    elif s[-1] in "+-!": out.append(s + "X")   # a goal: not a reading
    elif s[-1] == "X": out.append(s)           # already skipped upstream
    else: out.append(s if s[0].isupper() else s[0].upper() + s[1:])
  return out


def _blank(v: Any) -> bool:
  "An empty cell, as opposed to something we cannot read."
  return v is None or str(v).strip().lower() in BLANK


def _quantile(vs: list[float], q: float) -> float:
  "The Qth percentile of VS.  Rank-based: no interpolation needed."
  if not vs: return 0.0
  vs = sorted(vs)
  i = int(round(q * (len(vs) - 1)))
  return vs[min(len(vs) - 1, max(0, i))]


def _pad(model: Any, row: ROW) -> ROW:
  "A working copy of ROW; short rows get '?' cells."
  row = list(row)
  if len(row) < model.wide:
    row += ["?"] * (model.wide - len(row))
  return row


#-- what one column usually looks like ---------------------
def _stats(rows: ROWS, at: int) -> Any:
  "Column AT's history: its range, its middle, and a robust spread."
  vs = sorted(r[at] for r in rows if _known(r, at))
  if len(vs) < 4 or vs[0] == vs[-1]: return None
  med = _median(vs)
  s = adds(vs)
  scale = 1.4826 * _median([abs(v - med) for v in vs])
  if scale <= 0: scale = s.sd                  # tied middle: fall back
  if scale <= 0: return None
  return o(at=at, lo=vs[0], hi=vs[-1], med=med, mu=s.mu, sd=s.sd,
           scale=scale)


#-- each reading, from the rest of the sheet ---------------
def _recon(model: Any) -> dict:
  "One step4 ridge fit per reading: the other readings predict it."
  out: dict[int, Any] = {}
  if len(model.reads) < 2 or len(model.rows) < RECON_MIN: return out
  for at in model.reads:
    if at not in model.stats: continue
    rid = step4.start(_hdr(model.names, at))
    if not rid.p: continue
    for r in model.rows: step4.learn(rid, r)
    if rid.n >= RECON_MIN: out[at] = rid
  return out


def _residuals(model: Any) -> dict:
  "Train errors of each reconstruction, and how big one usually is."
  out: dict[int, Any] = {}
  for at, rid in model.recon.items():
    errs: list[Any] = []
    for r in model.rows:
      errs.append(step4.predict(rid, r) - r[at]
                  if _known(r, at) else None)
    live = [e for e in errs if e is not None]
    if len(live) < RECON_MIN: continue
    scale = 1.4826 * _median([abs(e) for e in live])
    if scale <= 0: scale = adds(live).sd
    if scale <= 0: continue
    out[at] = o(at=at, errs=errs, scale=scale)
  return out


def _calibrate(model: Any) -> None:
  """The cuts, read off the train sheets themselves.

  Per sheet we keep its *worst* reading on each statistic, then cut at
  the Qth percentile of those -- so "odd" means worse than nearly
  every sheet we have ever filed, and eleven chances to look strange
  are priced as eleven chances.
  """
  ms, rs = [], []
  for k, r in enumerate(model.rows):
    m = d = 0.0
    for at in model.reads:
      c = model.stats.get(at)
      if c is None or not _known(r, at): continue
      m = max(m, abs(r[at] - c.med) / c.scale)
      e = model.res.get(at)
      if e is not None and e.errs[k] is not None:
        d = max(d, abs(e.errs[k]) / e.scale)
    ms.append(m)
    rs.append(d)
  model.cutm = max(MARG_FLOOR, _quantile(ms, Q) * SLACK)
  model.cutr = max(RES_FLOOR, _quantile(rs, Q) * SLACK)


#-- the whole sheet, as one point --------------------------
def _vec(model: Any, row: ROW) -> list:
  "ROW's readings, normed to 0..1 -- the numbers `gap` would compute."
  out = []
  for col in model.xs:
    at = col.at
    out.append(norm(col, row[at]) if _known(row, at) else None)
  return out


def _near(model: Any, vec: list, skip: int = -1) -> float:
  "Mean distance to the NEAR_K nearest train batches."
  n = len(vec) or 1
  ds = []
  for i, p in enumerate(model.pool):
    if i == skip: continue
    s = 0.0
    for a, b in zip(vec, p):
      g = 1.0 if (a is None or b is None) else abs(a - b)
      s += g * g
    ds.append(sqrt(s / n))
  if not ds: return 0.0
  ds.sort()
  k = min(NEAR_K, len(ds))
  return sum(ds[:k]) / k


#-- the model ----------------------------------------------
def _fit(train: ROWS) -> Any:
  "One pass over the cellar's history: what normal looks like."
  names, data = _split(train)
  names = [str(s) for s in names]
  model = o(ok=False, names=names, wide=len(names), reads=[], rows=[],
            stats={}, recon={}, res={}, tbl=None, xs=[], pool=[],
            cutm=MARG_FLOOR, cutr=RES_FLOOR, cutn=1.0)
  if not names: return model
  model.reads = _readings(names, _target(names))
  if not model.reads: return model
  rows = [r for r in data if any(_known(r, i) for i in model.reads)]
  model.rows = rows
  if len(rows) < MIN_FIT: return model
  model.tbl = Tbl([_hdr(names)] + rows)       # x: readings, no goals
  model.xs = list(model.tbl.x)
  for at in model.reads:
    s = _stats(rows, at)
    if s is not None: model.stats[at] = s
  if not model.stats: return model
  model.recon = _recon(model)
  model.res = _residuals(model)
  _calibrate(model)
  rnd = random.Random(the.Seed)       # our own stream: leave `random` be
  pool = rows if len(rows) <= POOL else rnd.sample(rows, POOL)
  model.pool = [_vec(model, _pad(model, r)) for r in pool]
  ns = [_near(model, v, i) for i, v in enumerate(model.pool)]
  model.cutn = max(1e-12, _quantile(ns, QN) * SLACK)
  model.ok = True
  return model


_CACHE: dict[int, tuple[ROWS, Any]] = {}


def _cached(train: ROWS) -> Any:
  "One fit per train set.  We hold TRAIN, so its id cannot be reused."
  hit = _CACHE.get(id(train))
  if hit and hit[0] is train: return hit[1]
  model = _fit(train)
  if len(_CACHE) > 4: _CACHE.clear()
  _CACHE[id(train)] = (train, model)
  return model


#-- request 1: does this lab sheet look wrong? -------------
def _look(model: Any, row: ROW) -> Any:
  """The case against one lab sheet: hard faults, then evidence.

  Each reading contributes one number -- the worse of "out on its own"
  and "does not fit the rest" -- as a fraction of its calibrated cut.
  Over 1 is worse than nearly every sheet we have ever filed.
  """
  row = _pad(model, row)
  hard, ev = [], []
  for at in model.reads:
    name = _pretty(model.names[at])
    v = row[at]
    if not _known(row, at):
      if not _blank(v):
        hard.append(f"{name} is not a number ({v})")
      continue
    c = model.stats.get(at)
    if c is None: continue
    if v < 0 <= c.lo:
      hard.append(f"{name} is negative ({say(v,3)})")
    elif v == 0 and c.lo > 0:
      hard.append(f"{name} reads exactly zero")
    z = abs(v - c.med) / c.scale
    best = (z / model.cutm,
            f"{name} {say(v,3)} sits {say(z,1)} spreads from the "
            f"usual {say(c.med,3)}")
    e = model.res.get(at)
    if e is not None:
      p = step4.predict(model.recon[at], row)
      d = abs(p - v) / e.scale
      if d / model.cutr > best[0]:
        best = (d / model.cutr,
                f"{name} reads {say(v,3)} where the rest of the sheet "
                f"says about {say(p,3)}")
    ev.append(best)
  ev.sort(key=lambda z: -z[0])
  e1 = ev[0][0] if ev else 0.0
  e2 = ev[1][0] if len(ev) > 1 else 0.0
  why = list(hard) + [t for s, t in ev if s > SECOND][:2]
  return o(odd=bool(hard) or e1 > 1 or e2 > SECOND,
           hard=hard, e1=e1, e2=e2, why=why)


def odd(train: ROWS, row: ROW) -> bool:
  """True when this lab sheet looks wrong.

  Three ways to be wrong: a cell that cannot be a measurement at all,
  a reading further from its own history than almost any sheet we have
  filed, or a reading the other readings flatly contradict.  Goal
  columns are never read, so an unjudged batch can still be checked.
  With too little history to calibrate against we say False: we cannot
  accuse a sheet when we have nothing to compare it to.
  """
  model = _cached(train)
  return _look(model, row).odd if model.ok else False


#-- request 2: have we ever made anything like this? -------
def _strange(model: Any, row: ROW) -> Any:
  "The case for distrusting any prediction about this batch."
  row = _pad(model, row)
  vec = _vec(model, row)
  gaps = sum(1 for z in vec if z is None)
  why = []
  thin = bool(vec) and gaps > MISS * len(vec)
  if thin:
    why.append(f"only {len(vec)-gaps} of {len(vec)} readings were taken")
  for at in model.reads:
    c, name = model.stats.get(at), _pretty(model.names[at])
    if c is None or not _known(row, at): continue
    v = row[at]
    if v > c.hi + EDGE * c.sd:
      why.append(f"{name} {say(v,3)} is above anything we have made "
                 f"({say(c.hi,3)})")
    elif v < c.lo - EDGE * c.sd:
      why.append(f"{name} {say(v,3)} is below anything we have made "
                 f"({say(c.lo,3)})")
  d = _near(model, vec) / model.cutn if model.pool else 0.0
  if d > 1:
    why.append(f"its nearest {NEAR_K} batches are {say(d,2)} times "
               f"further off than usual")
  return o(novel=thin or d > 1 or bool(why), d=d, gaps=gaps, why=why)


def novel(train: ROWS, row: ROW) -> bool:
  """True when this batch is unlike any batch in TRAIN.

  Unlike by distance (its nearest neighbours are further away than the
  cellar's own neighbours ever are), unlike by range (a reading beyond
  everything we have produced), or unlike by omission (half the sheet
  is blank, so we cannot compare it at all).  True means: whatever the
  other steps predict for this batch, do not lean on it.
  """
  model = _cached(train)
  return _strange(model, row).novel if model.ok else True


#-- demo ---------------------------------------------------
def _spoil(rnd: Any, model: Any, row: ROW, how: str) -> ROW:
  "One lab sheet, with a known mistake put into it."
  live = [at for at in model.reads
          if at in model.stats and _known(row, at)]
  if len(live) < 2: return None
  r = list(row)
  if how == "slip":                       # the decimal point walked
    at = rnd.choice(live)
    r[at] = row[at] * 10
  elif how == "stuck":                    # the sensor stopped
    at = rnd.choice(live)
    r[at] = 0.0
  else:                                   # two columns transcribed swapped
    a, b = rnd.sample(live, 2)
    r[a], r[b] = row[b], row[a]
  return r


def _invent(rnd: Any, model: Any, row: ROW, how: str) -> ROW:
  "A batch we have never made: either a new mix, or past our range."
  live = [at for at in model.reads if at in model.stats]
  if not live: return None
  r = list(row)
  if how == "mix":          # every reading real, the combination new
    for at in live: r[at] = rnd.choice(model.rows)[at]
  else:                     # pushed outside what the cellar produces
    for at in rnd.sample(live, min(3, len(live))):
      c = model.stats[at]
      r[at] = (c.hi + 1.0 * c.sd if rnd.random() < 0.5
               else c.lo - 1.0 * c.sd)
  return r


def _rate(fn: Any, rows: ROWS) -> float:
  "Share of ROWS that FN flags."
  rows = [r for r in rows if r is not None]
  return 100.0 * sum(1 for r in rows if fn(r)) / len(rows) if rows else 0.0


def _report(rows: ROWS) -> None:
  "Half the cellar's history, half never seen.  Then break some sheets."
  names, data = _split(rows)
  at = _target(names)
  shuffled = random.sample(data, len(data))
  n = len(shuffled) // 2
  train = [names] + shuffled[:n]
  test = shuffled[n:]
  model = _cached(train)
  if not model.ok or not test: return print("\n# not enough batches")

  t0 = time.time()
  flagged = [(r, _look(model, r), _strange(model, r)) for r in test]
  t1 = time.time()

  print(f"\n# {len(model.rows)} sheets on file, {len(test)} never seen, "
        f"{len(model.reads)} lab readings")
  print(f"  readings we check    : "
        f"{', '.join(model.names[i] for i in model.reads)}")
  print(f"  goals left unread    : "
        f"{', '.join(str(s) for s in names if str(s)[-1] in '+-!')}")
  print(f"  reconstructed        : {len(model.res)} of "
        f"{len(model.reads)} readings")
  print(f"  cuts (calibrated)    : on its own {say(model.cutm,2)}, "
        f"vs the sheet {say(model.cutr,2)}, distance {say(model.cutn,3)}")

  print("\n## on the real lab sheets")
  print(f"  odd                  : "
        f"{say(100*sum(1 for _r,l,_s in flagged if l.odd)/len(test))}%")
  print(f"  novel                : "
        f"{say(100*sum(1 for _r,_l,s in flagged if s.novel)/len(test))}%")
  print(f"  both                 : "
        f"{say(100*sum(1 for _r,l,s in flagged if l.odd and s.novel)/len(test))}%")

  rnd = random.Random(the.Seed)
  print("\n## on sheets we broke on purpose")
  for how, tag in (("slip", "decimal point walked (x10)"),
                   ("stuck", "sensor stuck at zero"),
                   ("swap", "two columns transcribed swapped")):
    bad = [_spoil(rnd, model, r, how) for r in test]
    print(f"  {tag:<32}: odd caught "
          f"{say(_rate(lambda r: odd(train, r), bad))}%")

  print("\n## on batches we have never made")
  for how, tag in (("mix", "real readings, new combination"),
                   ("past", "three readings past our range")):
    new = [_invent(rnd, model, r, how) for r in test]
    print(f"  {tag:<32}: novel caught "
          f"{say(_rate(lambda r: novel(train, r), new))}%")

  scored = [(r, l, s) for r, l, s in flagged if _known(r, at)]
  if scored:
    def mae(these: list) -> str:
      if not these: return "--"
      es = [abs(step3.guess(train, r) - r[at]) for r, _l, _s in these]
      return f"{say(sum(es)/len(es),3)} over {len(es)}"
    print("\n## do the warnings earn their keep?")
    print("  (step3's guess, marked against the panel)")
    print(f"  novel sheets         : "
          f"mae {mae([x for x in scored if x[2].novel])}")
    print(f"  the rest             : "
          f"mae {mae([x for x in scored if not x[2].novel])}")
    print(f"  odd sheets           : "
          f"mae {mae([x for x in scored if x[1].odd])}")
    print(f"  the rest             : "
          f"mae {mae([x for x in scored if not x[1].odd])}")

  print(f"\n  ({2*len(test)} odd+novel calls: {say(t1-t0)}s)")

  print("\n## a few of them, out loud")
  shown = 0
  for r, l, s in flagged:
    if not (l.why or s.why) or shown >= 4: continue
    shown += 1
    print(f"\n  (sheet {shuffled[n:].index(r)}, "
          f"odd={l.odd}, novel={s.novel})")
    for line in (l.why + s.why)[:3]:
      print(f"    - {line}")
  if not shown: print("  every unseen sheet looked ordinary")


def main(args: list[str]) -> None:
  "Read a CSV (default: ezr's -File) and answer both requests."
  rows = list(ezr.csv(args[0] if args else the.File))
  random.seed(the.Seed)
  _report(rows)


if __name__ == "__main__":
  import sys
  main(sys.argv[1:])
