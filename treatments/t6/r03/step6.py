#!/usr/bin/env python3 -B
"""
step6.py: two more answers for the winemaker, built on ezr.py,
step1.py, step2.py and step4.py.

  "Which two or three readings matter most for whether a batch
   scores well?"
      -> blame(train, k=3)    # ['Alcohol', ...], top one first

  "Our low-scoring batches: which lab readings are dragging them
   down?"
      -> dragging(train)      # [(name, 'high'|'low'), ...]

TRAIN is ROWS = [header, *data]; the header names the columns
(`+` maximize, `-` minimize, the rest are lab readings).  Both
answers name lab readings only -- a goal column is never handed
back, because "Quality+ explains Quality+" is no use to anybody,
and neither is being told that strong wine is strong.

Scoring well means Quality+ alone here, not the whole goal
corner, so both functions first look at TRAIN through a header
where Quality+ is the only goal and every other goal is marked
skip (`X`).  After that, ezr's `ydist` on this table is just
"how far is this batch's score from the best score seen", and
the x columns are exactly the lab readings.  Batches with no
score yet are dropped: they cannot say what makes a score.

How blame works.  Two views of importance, averaged, each
scaled against its own best column:

  * Trees.  ezr's `tree` splits rows on the readings so each
    side is tight in score.  Every split removes some spread, so
    the weighted drop (the same quantity `cut` minimizes) is
    credit earned by the reading that was split on; summed over
    all nodes, and bagged over TREES trees on bootstrap samples
    so one lucky split cannot decide the answer.  This view sees
    interactions and non-monotone effects -- a reading that only
    matters once another is high still earns its credit.
  * Separation.  How far the reading shifts between poor and
    good batches, in pooled standard deviations (Cohen's d).
    This view is blind to interactions but immune to the tree's
    habit of giving all the credit to one of two readings that
    say the same thing.

How dragging works.  Poor batches are those scoring below PANEL
(6, step4's threshold); the rest are good.  For each reading the
poor and the good are compared with ezr's `same`: Cliff's delta
(rank imbalance), the 95% Kolmogorov-Smirnov test (shape), and
Cohen's d.  Readings that pass all three are tasting noise and
are dropped.  The survivors are reported 'high' if the poor
batches run above the good ones and 'low' if below, worst first
by the size of that shift.  Symbolic readings have no up or
down, so they are left out of this answer (this data has none).

Both are read-only: no input row or list is modified.

Cost.  The trees are the only real work: TREES bootstrap samples
of SAMPLE rows, with leaves kept fat (len(bag)//PARTS), which is
a few seconds on 1279 rows.  Everything else is one pass per
column.  One masked table per TRAIN is cached, so calling both
functions on the same rows builds it once.  Well inside the 90s
budget.
"""
# pylint: disable=bad-indentation,invalid-name,multiple-statements

import sys, random, time
from math import sqrt
import ezr
from ezr import Sym, Tbl, ydist, tree, adds, div, same, csv, say
import step1
from step1 import _tidy
import step2
from step2 import _goalAt
import step4
from step4 import PANEL, _cell

TREES  = 6      # trees bagged for the importance of a reading
SAMPLE = 512    # rows per bootstrap sample
PARTS  = 32     # leaves aim for len(bag)//PARTS rows: fat, few
EPS    = 0.2    # effect size: shifts this small are noise

#-- looking at the data through a one-goal header ----------
def _focus(names: list) -> tuple[list, int]:
  "NAMES with Quality+ the only goal; the other goals skipped."
  at  = _goalAt(Tbl([list(names)]))        # header only, no rows
  out = []
  for i, s in enumerate(names):
    out += [s if i == at or s[-1] not in "+-!" else s + "X"]
  return out, at

def _Focus(train: list[list]) -> "ezr.o":
  "TRAIN's scored rows, summarized under that one-goal header."
  if not train: raise ValueError("step6: no header row")
  names, at = _focus(train[0])
  rows = [r for r in train[1:] if _cell(r, at) != "?"]
  return ezr.o(tbl=Tbl([names] + rows), at=at, names=list(train[0]))

_CACHE: list = []            # [(train, focus)], newest first

def _focused(train: list[list]) -> "ezr.o":
  "Mask TRAIN once; a later call with the same rows reuses it."
  if not train: raise ValueError("step6: no header row")
  for t, f in _CACHE:
    if t is train: return f
  f = _Focus(train)
  _CACHE.insert(0, (train, f))
  del _CACHE[2:]
  return f

def _parts(f: "ezr.o") -> tuple[list, list]:
  "The poor batches (below PANEL), then the good ones."
  poor = [r for r in f.tbl.rows if r[f.at] <  PANEL]
  good = [r for r in f.tbl.rows if r[f.at] >= PANEL]
  return poor, good

def _vals(col: "ezr.COL", rows: list) -> list:
  "The known readings of COL in ROWS."
  return [v for v in (_cell(r, col.at) for r in rows) if v != "?"]

#-- view one: how far a reading shifts in poor batches -----
def _shift(col: "ezr.COL", poor: list, good: list) -> float:
  """Gap between the poor and the good, in pooled standard
  deviations.  Positive = the poor batches run high."""
  if type(col) is Sym: return 0.0
  a, b = adds(_vals(col, poor)), adds(_vals(col, good))
  if a.n < 2 or b.n < 2: return 0.0
  pool = ((a.n-1)*div(a)**2 + (b.n-1)*div(b)**2) / (a.n+b.n-2)
  return (a.mu - b.mu) / sqrt(pool) if pool > 1e-32 else 0.0

#-- view two: how much spread a reading's splits remove ----
def _walk(tbl: "ezr.TBL", node: "ezr.NODE", out: dict) -> None:
  "Credit each split with the weighted spread it removes."
  if not node.kids: return
  p    = adds(ydist(tbl, r) for r in node.rows)
  kids = [adds(ydist(tbl, r) for r in k.rows) for k in node.kids]
  drop = div(p)*p.n - sum(div(k)*k.n for k in kids)
  if drop > 0 and node.at in out: out[node.at] += drop
  for k in node.kids: _walk(tbl, k, out)

def _gains(f: "ezr.o") -> dict:
  "Spread removed per reading, bagged over TREES trees."
  tbl, rows = f.tbl, f.tbl.rows
  out = {c.at: 0.0 for c in tbl.x}
  if len(rows) < 2 * ezr.the.Leaf: return out
  rng, n, was = random.Random(ezr.the.Seed), \
                min(SAMPLE, len(rows)), ezr.the.Leaf
  try:
    ezr.the.Leaf = max(was, n // PARTS)    # fat leaves: fast, calm
    for _ in range(TREES):
      bag = [rng.choice(rows) for _ in range(n)]
      _walk(tbl, tree(tbl, bag), out)
  finally:
    ezr.the.Leaf = was
  return out

#-- the two requests ---------------------------------------
def blame(train: list[list], k: int = 3) -> list:
  """The K lab readings that matter most for Quality+, most
  important first.

  TRAIN is [header, *data].  Only lab readings are named: a goal
  column is never returned.  Fewer than K come back only if the
  header names fewer readings than that."""
  f = _focused(train)
  if k <= 0 or not f.tbl.rows: return []
  gain      = _gains(f)
  poor,good = _parts(f)
  sep       = {c.at: abs(_shift(c, poor, good)) for c in f.tbl.x}
  g         = max(gain.values(), default=0.0) or 1.0
  s         = max(sep.values(),  default=0.0) or 1.0
  score     = {at: 0.5*gain[at]/g + 0.5*sep[at]/s for at in gain}
  order     = sorted(score, key=lambda at: (-score[at],
                                            f.names[at]))
  return [f.names[at] for at in order[:k]]

def dragging(train: list[list]) -> list:
  """The readings that are out of place in the poor batches
  (Quality+ below 6): (name, 'high') if the poor batches run
  above the good ones, (name, 'low') if below.

  Worst first, by how far the reading shifts.  Readings whose
  shift is indistinguishable from noise are left out, so this
  can come back empty -- and does, if nothing scored below 6."""
  f = _focused(train)
  poor, good = _parts(f)
  if len(poor) < 2 or len(good) < 2: return []
  out = []
  for c in f.tbl.x:
    d = _shift(c, poor, good)
    if not d: continue
    xs, ys = _vals(c, poor), _vals(c, good)
    if same(xs, ys, eps=EPS): continue     # just tasting noise
    out += [(abs(d), f.names[c.at], "high" if d > 0 else "low")]
  out.sort(key=lambda z: (-z[0], z[1]))
  return [(name, way) for _, name, way in out]

#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)

def eg_step6() -> None:
  "Read -File, then answer both questions on all of it."
  rows = list(csv(ezr.the.File))
  t0   = time.time()
  f    = _focused(rows)
  poor, good = _parts(f)
  print(f"\n# {len(f.tbl.rows)} scored batches: {len(poor)} poor "
        f"(below {PANEL}), {len(good)} good")

  print("\n# blame: the readings that matter most")
  for i, name in enumerate(blame(rows, 3), 1):
    print(f"  {i}. {name}")

  cols = {f.names[c.at]: c for c in f.tbl.x}
  print("\n# dragging: out of place in the poor batches")
  print(f"  {'reading':>16} {'way':>5} {'poor':>8} {'good':>8}")
  for name, way in dragging(rows):
    c = cols[name]
    print(f"  {name:>16} {way:>5} "
          f"{say(_tidy(adds(_vals(c,poor)).mu)):>8} "
          f"{say(_tidy(adds(_vals(c,good)).mu)):>8}")

  print(f"\n  elapsed = {say(time.time()-t0)}s")

if __name__ == "__main__":
  ezr.main(sys.argv[1:] or ["--step6"], globals())
