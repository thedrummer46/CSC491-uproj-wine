#!/usr/bin/env python3 -B
"""
step7.py: a winemaker's assistant, built on ezr.py, step1..step4.

Two questions about one batch, asked out loud:

  "This batch was flagged as poor.  Explain why in words my
   cellar staff will understand."
      -> explain(train, row)

  "If a buyer asks why we rated this batch premium, give me a
   short reason I can defend."
      -> why(train, row), then explain(train, row)

  verdict(train, row) -> 'good' or 'poor'
  why(train, row)     -> [(column, op, number), ...]
  explain(train, row) -> one or two plain sentences

TRAIN is [header, *data], as in step1..step6: the header names
the columns (trailing "+" = maximize, "-" = minimize, the rest
are lab readings) and every later row holds numbers.

The verdict is step4's bar read off step2's forest: 'good' when
the predicted Quality+ is 6 or more.  That is a number, and a
number is not an explanation, so the work here is turning the
forest's opinion into something a cellar hand can check against
the lab sheet in front of them.

Where do the words come from?  From the forest itself.  Every
split inside those trees is already a sentence about one
reading ("alcohol above 10.5"), chosen because it separated
high-scoring batches from low ones.  So we harvest every split
the forest used, keep the ones each column leaned on most, and
turn each into a pair of conditions (<= v and > v).  For one
batch we keep only the conditions that are *true of that batch*,
then greedily stack up the two or three that best corner the
past batches sharing its verdict -- always leaving enough past
batches behind the rule for the claim to mean something.

That gives a rule with three properties worth defending:

  * every condition is true of this batch (we only ever
    consider true ones);
  * the past batches that meet all of them mostly got the same
    verdict from the panel, and `explain` says how many and
    what share, so the claim is auditable;
  * it is short, because a reason you cannot hold in your head
    is a reason you cannot defend at a tasting table.

Purity is scored against the panel's *actual* scores, which is
what a buyer can check.  If the forest's call is so unusual that
no honest region of past batches backs it, we fall back to the
region where the forest itself agrees, and `explain` still
reports the real panel share -- a low number there is the
warning it should be.

Two honest limits.  The rule describes where this batch sits
among past batches; it is not a promise that moving a reading
across one threshold moves the score (see step6 on that).  And
the thresholds come from the splits the forest happened to make,
so two correlated readings can swap places between runs.

Costs: one forest (step2 builds and caches it), one pass to
turn conditions into row bitsets, and then each verdict is a
handful of tree walks and each `why` a few hundred integer
intersections.  A whole 640/320 split runs in a second or two.
"""
# pylint: disable=invalid-name

import sys
import time
from random import Random
from typing import Any

import ezr
from ezr import Sym, o, the, say
import step1
from step1 import names, data
import step2
from step2 import goalAt, model, guess, score
import step3
from step3 import isHeader
import step4
from step4 import PANEL

#-- types --------------------------------------------------
type ROW   = list[Any]
type ROWS  = list[ROW]
type COND  = o       # o(at, op, v, mask)
type RULES = o       # the per-train-set workbench

#-- dials --------------------------------------------------
PURE    = 0.80   # a rule this pure is good enough to stop
HALF    = 0.50   # below this, the rule backs the wrong side
MAXC    = 3      # most conditions in one reason
SUPPORT = 0.03   # fewest past batches behind a rule
THRESH  = 12     # thresholds kept per reading

OPS = {"<": "is below", "<=": "is at or below",
       ">": "is above", ">=": "is at or above"}

PRETTY = {"fixedacidity": "fixed acidity",
          "volatileacidity": "volatile acidity",
          "citricacid": "citric acid",
          "residualsugar": "residual sugar",
          "cl": "chlorides", "freeso2": "free SO2",
          "totals02": "total SO2", "totalso2": "total SO2",
          "density": "density", "ph": "pH",
          "sulphates": "sulphates", "alcohol": "alcohol",
          "quality": "quality"}

WORDS = ("acidity", "acid", "sugar", "dioxide", "so2", "s02")

#-- small change -------------------------------------------
bits = getattr(int, "bit_count", None) or \
       (lambda x: bin(x).count("1"))

def num(v: Any) -> bool:
  "Is V a number we can compare?"
  return not isinstance(v, bool) and isinstance(v, (int, float))

def cell(row: ROW, at: int) -> Any:
  "Column AT of ROW, or '?' if it was never filled in."
  return row[at] if 0 <= at < len(row) else "?"

def pretty(s: Any) -> str:
  "A column name as the cellar says it out loud."
  k = str(s).strip()
  if k and k[-1] in "+-!X": k = k[:-1]
  low = k.lower()
  if low in PRETTY: return PRETTY[low]
  for w in WORDS:
    if low.endswith(w) and len(low) > len(w):
      return low[:-len(w)] + " " + w
  return k

#-- the conditions the forest already believes -------------
def splits(m: o) -> dict[tuple[int, Any], int]:
  "Every (column, threshold) the forest cut on, with its count."
  out: dict[tuple[int, Any], int] = {}
  def walk(z: o) -> None:
    if z.kids:
      col = m.tbl.cols.get(z.at)
      if col is not None and type(col) is not Sym \
         and z.at != m.at and num(z.v):
        out[(z.at, z.v)] = out.get((z.at, z.v), 0) + 1
      for kid in z.kids: walk(kid)
  for node in m.trees: walk(node)
  return out

def Cond(rows: ROWS, at: int, op: str, v: Any) -> COND:
  "One condition, plus a bitset of the rows that meet it."
  mask = 0
  if op == "<=":
    for i, r in enumerate(rows):
      x = cell(r, at)
      if num(x) and x <= v: mask |= 1 << i
  else:
    for i, r in enumerate(rows):
      x = cell(r, at)
      if num(x) and x > v: mask |= 1 << i
  return o(at=at, op=op, v=v, mask=mask)

def pool(m: o, rows: ROWS) -> list[COND]:
  "Both sides of the thresholds each reading leaned on most."
  byCol: dict[int, list[tuple[int, Any]]] = {}
  for (at, v), k in splits(m).items():
    byCol.setdefault(at, []).append((k, v))
  out = []
  for at, vs in byCol.items():
    vs.sort(key=lambda z: (-z[0], z[1]))   # most used first
    for v in sorted({v for _, v in vs[:THRESH]}):
      out += [Cond(rows, at, "<=", v), Cond(rows, at, ">", v)]
  return out

#-- the workbench, built once per train set ----------------
def Rules(train: ROWS) -> RULES | None:
  "The forest, its rows, and every condition worth trying."
  m = model(train)
  if m is None or not m.tbl.rows: return None
  rows = m.tbl.rows
  good = 0
  for i, r in enumerate(rows):
    y = score(r, m.at)
    if y is not None and y >= PANEL: good |= 1 << i
  whole = (1 << len(rows)) - 1
  return o(m=m, ns=names(train), rows=rows, all=whole,
           good=good, poor=whole & ~good, guessed=None,
           pool=pool(m, rows),
           min=max(the.Leaf, int(SUPPORT * len(rows))))

_cache: dict[int, tuple[ROWS, RULES | None]] = {}

def rules(train: ROWS) -> RULES | None:
  "Workbench for TRAIN, built once: why is called many times."
  hit = _cache.get(id(train))
  if hit and hit[0] is train: return hit[1]
  out = Rules(train) if train and len(train) > 1 else None
  if len(_cache) > 2: _cache.clear()   # one split at a time
  _cache[id(train)] = (train, out)     # keep TRAIN alive, so
  return out                           # its id stays its own

def guessed(rs: RULES, train: ROWS) -> int:
  "Bitset of train rows the forest itself calls good."
  if rs.guessed is None:
    g = 0
    for i, r in enumerate(rs.rows):
      if guess(train, r) >= PANEL: g |= 1 << i
    rs.guessed = g
  return rs.guessed

#-- stacking up a reason -----------------------------------
def holds(c: COND, row: ROW) -> bool:
  "Is this condition true of ROW?"
  x = cell(row, c.at)
  if not num(x): return False
  return x <= c.v if c.op == "<=" else x > c.v

def hits(rs: RULES, cs: list[COND]) -> int:
  "Bitset of train rows meeting every condition in CS."
  out = rs.all
  for c in cs: out &= c.mask
  return out

def purity(mask: int, t: int) -> float:
  "Share of the matching rows that sit on the target side."
  n = bits(mask)
  return bits(mask & t) / n if n else 0.0

def pick(rs: RULES, row: ROW, t: int) -> list[COND]:
  "Greedily corner the target side, using true conditions only."
  cand = [c for c in rs.pool if holds(c, row)]
  cur, out = rs.all, []
  while cand and len(out) < MAXC:
    p0 = purity(cur, t)
    if out and p0 >= PURE: break
    bestc, bestp, bests = None, -1.0, -1
    for c in cand:
      if any(c is x for x in out): continue
      m2 = cur & c.mask
      s  = bits(m2)
      if s < rs.min: continue
      p = bits(m2 & t) / s
      if p > bestp + 1e-9 or (p > bestp - 1e-9 and s > bests):
        bestc, bestp, bests = c, p, s
    if bestc is None: break
    if out and bestp <= p0 + 1e-9: break
    out += [bestc]
    cur &= bestc.mask
  return out

def prune(rs: RULES, cs: list[COND], t: int) -> list[COND]:
  "Drop any condition the rest of the rule already covers."
  out = list(cs)
  for c in cs:
    rest = [x for x in out if x is not c]
    if not rest: continue              # keep at least one
    m2 = hits(rs, rest)
    if bits(m2) < rs.min: continue
    want = min(PURE, purity(hits(rs, out), t))
    if purity(m2, t) >= want - 1e-9: out = rest
  return out

def tidy(c: COND, row: ROW) -> float | int:
  "The threshold, rounded -- but never past this batch's value."
  v, r = float(c.v), round(float(c.v), 3)
  x    = cell(row, c.at)
  ok   = (x <= r) if c.op == "<=" else (x > r)
  out  = r if ok else v
  return int(out) if float(out).is_integer() else out

#-- request 1: good or poor? -------------------------------
def verdict(train: ROWS, row: ROW) -> str:
  """'good' if this batch should score 6 or better, else 'poor'.

  Straight off step2's forest, against step4's bar.  With no
  model to go on (an empty train set), the honest answer is
  'poor': nothing here says otherwise.
  """
  return "good" if guess(train, row) >= PANEL else "poor"

#-- the rule behind one verdict ----------------------------
def reason(train: ROWS, row: ROW) -> o | None:
  """The verdict, the conditions behind it, and their backing.

  Returns o(want, picks, nums, n, share): the verdict, the rule,
  its numbers as reported, how many past batches meet the rule,
  and what share of those the panel put on the verdict's side.
  """
  rs = rules(train)
  if rs is None or not row or isHeader(row): return None
  want  = verdict(train, row)
  t     = rs.good if want == "good" else rs.poor
  picks = pick(rs, row, t)
  if purity(hits(rs, picks), t) < HALF:     # no honest region,
    g   = guessed(rs, train)                # so ask the forest
    t2  = g if want == "good" else rs.all & ~g
    alt = pick(rs, row, t2)
    if purity(hits(rs, alt), t2) > purity(hits(rs, picks), t):
      picks = alt
  picks = prune(rs, picks, t)
  mask  = hits(rs, picks)
  return o(rs=rs, want=want, picks=picks,
           nums=[tidy(c, row) for c in picks],
           n=bits(mask), share=purity(mask, t))

#-- request 2: the reason, as conditions -------------------
def why(train: ROWS, row: ROW) -> list[tuple[str, str, Any]]:
  """Conditions that hold for ROW and corner its verdict.

  Each is (column name, one of '<' '<=' '>' '>=', number).
  Every condition is true of ROW, and the past batches meeting
  all of them mostly earned ROW's verdict from the panel.  An
  empty list means this batch looks like the cellar's average:
  nothing on its sheet stands out.
  """
  r = reason(train, row)
  if r is None: return []
  return [(r.rs.ns[c.at], c.op, v)
          for c, v in zip(r.picks, r.nums)]

#-- request 3: the reason, in words ------------------------
def clause(rs: RULES, c: COND, v: Any) -> str:
  "One condition, said out loud."
  return f"{pretty(rs.ns[c.at])} {OPS[c.op]} {say(v, 3)}"

def explain(train: ROWS, row: ROW) -> str:
  """The verdict and its reason, in one or two plain sentences.

  Safe to read out at a tasting table: the reason names only
  readings off this batch's own lab sheet, and the numbers
  behind it are counts of past batches, not model internals.
  """
  r = reason(train, row)
  if r is None: return "No past batches to compare this with."
  g    = guess(train, row)
  head = (f"Premium: we expect about {say(g,1)} out of 10 "
          f"from the panel"
          if r.want == "good" else
          f"Poor: we expect only about {say(g,1)} out of 10 "
          f"from the panel")
  if not r.picks:
    return (head + ", but nothing on the lab sheet stands out: "
            "this batch reads like an average one.")
  txt  = " and ".join(clause(r.rs, c, v)
                      for c, v in zip(r.picks, r.nums))
  side = "6 or better" if r.want == "good" else "under 6"
  return (f"{head}, because {txt}. Of the {r.n} past batches "
          f"that also match that, {round(100*r.share)}% were "
          f"scored {side}.")

#-- show me ------------------------------------------------
def eg_h() -> None:
  "Print help."
  print(__doc__)

def eg_all() -> None:
  "Load ezr's -File, split it in half, and explain the test half."
  t0    = time.time()
  rows  = list(ezr.csv(ezr.the.File))
  ns, d = names(rows), data(rows)
  d     = Random(the.Seed).sample(d, len(d))
  n     = len(d) // 2
  at    = goalAt(ns)
  train = [ns] + d[:n]
  test  = [r for r in d[n:] if score(r, at) is not None]

  print(f"\n-- verdicts on {len(test)} unseen batches "
        f"({n} train) ----")
  hit = good = long = bad = 0
  share = size = 0.0
  for r in test:
    v  = verdict(train, r)
    rr = reason(train, r)
    cs = why(train, r)
    hit  += v == ("good" if score(r, at) >= PANEL else "poor")
    good += v == "good"
    long += len(cs)
    share += rr.share
    size  += rr.n
    for nm, op, num_ in cs:          # the rule's own promise
      x = cell(r, ns.index(nm))
      if not (x <= num_ if op in ("<", "<=") else x >= num_):
        bad += 1
  k = len(test)
  print(f"  called good       : {good} of {k}")
  print(f"  matched the panel : {round(100*hit/k)}%")
  print(f"  reason length     : {say(long/k,2)} conditions")
  print(f"  backed by         : {say(size/k,0)} past batches, "
        f"{round(100*share/k)}% on side")
  print(f"  conditions untrue of their own batch : {bad}")

  print(f"\n-- three batches, explained --------------------")
  picks = [max(test, key=lambda r: guess(train, r)),
           min(test, key=lambda r: guess(train, r)),
           min(test, key=lambda r: abs(guess(train, r) - PANEL))]
  for r in picks:
    print(f"\n  panel said {say(score(r,at),2)}; "
          f"we say {verdict(train, r)}")
    print(f"  {explain(train, r)}")
    for nm, op, v in why(train, r):
      print(f"      {nm:>18} {op:>2} {say(v,3)}")

  print(f"\n  all of that in {say(time.time()-t0,1)} seconds")

if __name__ == "__main__":
  ezr.main(sys.argv[1:], globals())
