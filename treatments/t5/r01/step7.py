#!/usr/bin/env python3 -B
"""
step7.py: two more answers for the winemaker, built on ezr and
step2.

  verdict(train, row) -> 'good' or 'poor'
  why(train, row)     -> the conditions that make that call
  explain(train, row) -> both, in plain English

Rows arrive as before: train[0] is the header (strings) and the
rest are numbers; `+` marks what to maximize, `-` what to
minimize, everything else is a lab reading.  step2.goalAt finds
the panel's score (Quality+).  It is never a predictor, so
nothing here can leak it.

verdict.  The cellar's own line is 6 out of 10, so 'good' means
the Quality+ we expect for this batch is 6 or more.  The number
itself is step2.guess -- the same forest we quote everywhere
else -- so this layer never contradicts the earlier ones.

why.  Staff cannot act on a weight vector, so the reason has to
be a handful of conditions they can read off the lab sheet:
"volatile acidity above 0.65 and alcohol at most 10.1".  Three
rules of thumb shape it.

  It must be true of this batch.  Every condition is checked
  against the row before we hand it back, so nothing we say of
  the batch is false of it.

  It must be true of the cellar.  Of the past batches that meet
  all the conditions, most must share this batch's verdict --
  that is what makes the reason defensible, and it is measured
  against the panel's real scores, not against our own guesses.

  It must be short.  At most three conditions, each on a lab
  reading.  A goal column can never appear: we rewrite the
  header the way step2 does (Quality+ the only goal, Alcohol-
  marked X and so skipped), and then the table's own x columns
  *are* the readings, by construction.

How we find it.  Two searches, and we keep the better rule.
First, one shallow ezr tree over the readings: the path down to
this batch's leaf is already a conjunction of `<=` and `>` tests,
so we merge it per column, drop the conditions the batch does
not satisfy, and prune it back while the majority holds.
Second, a greedy grow from scratch: from quantile cuts on each
reading, repeatedly add whichever condition most raises the
share of matching past batches that agree with the verdict.  The
tree rule knows about interactions; the grown rule is free to
ignore the tree's first split when that split was not really
about this batch.  Either may win.

Then every threshold is rounded to something a human would say
-- always in the safe direction, so rounding can never make a
condition false of the batch -- and the conditions are ordered
strongest first.

Speed.  Past batches are held as bitmasks, one per condition, so
scoring a candidate rule is a couple of integer ANDs and a
popcount rather than a scan of the cellar.  The forest and the
tree are each grown at most once per train set (with a cap on
the clock), and every batch's verdict and reason are cached, so
`explain` costs nothing after `why`.  The whole workload -- 320
verdicts, 320 reasons, a few explanations -- runs in a few
seconds.
"""
import sys, time, random
from math import ceil, floor
import ezr, step2

LINE  = 6.0    # verdict: at this score or better, 'good'
MAXC  = 3      # why: most conditions in one reason
NEED  = 0.6    # why: share of matching batches that must agree
SLACK = 0.02   # why: purity we will trade for a shorter reason
CUTS  = 8      # why: thresholds to try, per reading
LEAF  = 20     # why: leaves hold at least n/LEAF batches
TOL   = 0.1    # why: round a threshold within this much of a sd
SHARE = 12.0   # seconds any one forest may spend growing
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

def _bits(x: int) -> int:
  "How many past batches are in this mask?"
  try:              return x.bit_count()
  except AttributeError: return bin(x).count("1")

def _holds(x: ezr.QTY, op: str, v: ezr.QTY) -> bool:
  "Does one condition hold for one value?"
  if op == "<=": return x <= v
  if op == "<":  return x <  v
  if op == ">=": return x >= v
  return x > v

def _isgood(name: str, y: float) -> bool:
  "Is this score on the good side of the cellar's line?"
  return y <= LINE if name[-1] == "-" else y >= LINE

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
    raise ValueError("step7: no train rows given")
  if not all(isinstance(s, str) for s in train[0]):
    raise ValueError("step7: train[0] must be the header")
  k = _key(train)
  if k not in _SEEN:
    _SEEN.clear()                   # one train set at a time
    _SEEN[k] = _setup(train)
  return _SEEN[k]

def _setup(train: ezr.ROWS) -> ezr.o:
  "The single-goal table, plus who scored well and who did not."
  names = list(train[0])
  at    = step2.goalAt(names)
  data  = [r for r in train[1:] if at < len(r) and _num(r[at])]
  if not data: raise ValueError("step7: no scores in train")
  tbl = ezr.Tbl([step2.xnames(names, at)] + data)
  if not tbl.x: raise ValueError("step7: no lab readings")
  ys   = [float(r[at]) for r in data]
  good = 0
  for i, r in enumerate(data):
    if _isgood(names[at], float(r[at])): good |= 1 << i
  everyone = (1 << len(data)) - 1
  return ezr.o(train=train, names=names, at=at, data=data,
               tbl=tbl, n=len(data), mu=sum(ys)/len(ys),
               good=good, poor=everyone & ~good, all=everyone,
               min=max(10, len(data)//50), masks={}, vals={},
               cands=None, tree=None, paths=None, ys={},
               rules={})

#-- what the forest expects --------------------------------
def _capped(fn, *args):
  "Run FN with a cap on how long a new forest may grow."
  old = step2.BUDGET
  try:
    step2.BUDGET = min(old, SHARE)
    return fn(*args)
  finally:
    step2.BUDGET = old

def _guess(c: ezr.o, row: ezr.ROW) -> float:
  "The Quality+ to expect for ROW, from step2.  Cached."
  k = tuple(row)
  if k not in c.ys:
    if len(c.ys) > KEEP: c.ys.clear()
    c.ys[k] = float(_capped(step2.guess, c.train, row))
  return c.ys[k]

#-- past batches, as bitmasks ------------------------------
def _vals(c: ezr.o, at: int) -> list:
  "One reading, over every past batch."
  vs = c.vals.get(at)
  if vs is None:
    vs = c.vals[at] = [(r[at] if at < len(r) else "?")
                       for r in c.data]
  return vs

def _mask(c: ezr.o, cond: tuple) -> int:
  "Which past batches meet this one condition.  Cached."
  m = c.masks.get(cond)
  if m is None:
    at, op, v = cond
    m = 0
    for i, x in enumerate(_vals(c, at)):
      if _num(x) and _holds(x, op, v): m |= 1 << i
    c.masks[cond] = m
  return m

def _match(c: ezr.o, rule: list) -> int:
  "Which past batches meet every condition."
  m = c.all
  for cond in rule: m &= _mask(c, cond)
  return m

def _score(c: ezr.o, rule: list, want: int) -> tuple:
  "How many past batches match, and what share of them agree."
  m = _match(c, rule)
  n = _bits(m)
  return n, (_bits(m & want)/n if n else 0.0)

def _fits(c: ezr.o, cond: tuple, row: ezr.ROW) -> bool:
  "Is this condition true of the batch in hand?"
  at, op, v = cond
  x = row[at] if at < len(row) else "?"
  return _num(x) and _holds(x, op, v)

#-- the tree, and the path to one batch --------------------
def _tree(c: ezr.o) -> ezr.NODE:
  "One shallow tree over the readings alone.  Grown once."
  if c.tree is None:
    old = {k: ezr.the[k] for k in ("Leaf", "Cuts")}
    try:
      ezr.the.Leaf = max(ezr.the.Leaf, c.n // LEAF)
      ezr.the.Cuts = CUTS
      c.tree = ezr.tree(c.tbl, c.tbl.rows)
    finally:
      ezr.the.update(old)
  return c.tree

def _paths(c: ezr.o) -> dict:
  "Per leaf, the conditions you pass through to reach it."
  if c.paths is None:
    c.paths = {}
    def walk(node: ezr.NODE, conds: list) -> None:
      if not node.kids:
        c.paths[id(node)] = conds
        return
      at, v = node.at, node.v
      walk(node.kids[0], conds + [(at, "<=", v)])
      walk(node.kids[1], conds + [(at, ">",  v)])
    walk(_tree(c), [])
  return c.paths

def _merge(conds: list) -> list:
  "One condition per column per direction: the tightest."
  best: dict = {}
  for at, op, v in conds:
    k = (at, op)
    if k not in best:            best[k] = v
    elif op in ("<", "<="):      best[k] = min(best[k], v)
    else:                        best[k] = max(best[k], v)
  return [(at, op, best[(at, op)])
          for (at, op) in sorted(best, key=lambda z: (z[0], z[1]))]

#-- the two searches ---------------------------------------
def _ok(c: ezr.o, at: int) -> bool:
  "A column we may name: a numeric lab reading."
  return type(c.tbl.cols.get(at)) is ezr.Num

def _pruned(c: ezr.o, row: ezr.ROW, want: int) -> list:
  "The tree's path to this batch, cut back to its core."
  node = ezr.leaf(_tree(c), row)
  rule = [x for x in _merge(_paths(c).get(id(node), []))
          if _ok(c, x[0]) and _fits(c, x, row)]
  while rule:
    n, pur = _score(c, rule, want)
    if n >= c.min and len(rule) <= MAXC and pur >= NEED: break
    best = None
    for i in range(len(rule)):
      cand = rule[:i] + rule[i+1:]
      n2, p2 = _score(c, cand, want)
      if cand and n2 < c.min: continue
      key = (round(p2, 3), n2)
      if best is None or key > best[0]: best = (key, cand, p2)
    if best is None: break
    _, cand, p2 = best
    if len(rule) > MAXC:
      rule = cand
    elif cand and p2 >= NEED and p2 >= pur - SLACK:
      rule = cand
    else:
      break
  return rule

def _cands(c: ezr.o) -> list:
  "Thresholds worth trying: quantile cuts on every reading."
  if c.cands is None:
    out = []
    for col in c.tbl.x:
      at = col.at
      if not _ok(c, at): continue
      xs = sorted(x for x in _vals(c, at) if _num(x))
      if len(xs) < 2*c.min: continue
      k = max(1, len(xs)//CUTS)
      for v in sorted(set(xs[k-1:-1:k])):
        out += [(at, "<=", v), (at, ">", v)]
    c.cands = out
  return c.cands

def _grown(c: ezr.o, row: ezr.ROW, want: int) -> list:
  "Grow a reason: add whatever most raises the share agreeing."
  rule, used = [], set()
  pur = _bits(want)/c.n if c.n else 0.0
  while len(rule) < MAXC:
    best = None
    for cond in _cands(c):
      if cond[0] in used:            continue
      if not _fits(c, cond, row):    continue
      n2, p2 = _score(c, rule + [cond], want)
      if n2 < c.min: continue
      key = (round(p2, 3), n2)
      if best is None or key > best[0]: best = (key, cond, p2)
    if best is None: break
    _, cond, p2 = best
    if p2 <= pur + 1e-9: break       # nothing more to gain
    rule += [cond]
    used.add(cond[0])
    pur = p2
    if pur >= 0.95: break
  return rule

def _rank(c: ezr.o, rule: list, want: int) -> tuple:
  "Better reasons agree more, say less, and cover more."
  n, pur = _score(c, rule, want)
  return (round(pur, 2), -len(rule), n)

def _best(c: ezr.o, row: ezr.ROW, want: int) -> list:
  "The better of the two searches; failing both, one condition."
  rules = [r for r in (_pruned(c, row, want),
                       _grown(c, row, want)) if r]
  if rules:
    return max(rules, key=lambda r: _rank(c, r, want))
  best, pick = (-1.0, -1), []
  for cond in _cands(c):
    if not _fits(c, cond, row): continue
    n, pur = _score(c, [cond], want)
    if n >= c.min and (pur, n) > best: best, pick = (pur, n), [cond]
  return pick

#-- numbers a person would say -----------------------------
def _nice(c: ezr.o, at: int, op: str, v: ezr.QTY,
          x: ezr.QTY) -> float:
  """A rounder threshold, moved only in the safe direction, so
  the condition stays true of the batch in hand."""
  col = c.tbl.cols.get(at)
  tol = TOL * ((col.sd if col is not None else 0) or 0)
  up  = op in ("<", "<=")
  for p in (0, 1, 2, 3, 4):
    s = 10.0**p
    w = (ceil(v*s)/s) if up else (floor(v*s)/s)
    if abs(w - v) <= tol and _holds(x, op, w):
      return float(round(w, p))
  return float(v)

#-- the answers --------------------------------------------
def _why(c: ezr.o, row: ezr.ROW) -> ezr.o:
  "The verdict and the reason for one batch, worked out once."
  k = tuple(row)
  if k not in c.rules:
    if len(c.rules) > KEEP: c.rules.clear()
    y    = _guess(c, row)
    good = _isgood(c.names[c.at], y)
    want = c.good if good else c.poor
    rule = [(at, op, _nice(c, at, op, v, row[at]))
            for at, op, v in _best(c, row, want)]
    rule = [x for x in rule if _fits(c, x, row)]  # never false
    rule.sort(key=lambda z: -_score(c, [z], want)[1])
    n, pur = (_score(c, rule, want) if rule
              else (c.n, _bits(want)/c.n if c.n else 0.0))
    c.rules[k] = ezr.o(good=good, y=y, rule=rule, n=n, pur=pur)
  return c.rules[k]

def verdict(train: ezr.ROWS, row: ezr.ROW) -> str:
  """'good' if the Quality+ we expect for this batch is 6 or
  more, else 'poor'.  The expectation is step2's forest, so it
  is the same number we quote elsewhere."""
  return "good" if _why(_seen(train), row).good else "poor"

def why(train: ezr.ROWS, row: ezr.ROW) -> list:
  """The reason for that verdict: (column, operator, number)
  conditions, strongest first.  Every one is true of ROW, each
  names a lab reading (never a goal), and most of the past
  batches meeting all of them share ROW's verdict."""
  c = _seen(train)
  return [(c.names[at], op, v) for at, op, v in _why(c, row).rule]

#-- explain ------------------------------------------------
def _word(op: str) -> str:
  "An operator, as the cellar would say it."
  return {"<": "below", "<=": "at most",
          ">": "above", ">=": "at least"}[op]

def _name(c: ezr.o, at: int) -> str:
  "A column, as the cellar would say it."
  s = c.names[at]
  s = s[:-1] if s and s[-1] in "+-!X" else s
  return NICE.get(s.lower(), s.lower())

def explain(train: ezr.ROWS, row: ezr.ROW) -> str:
  """The verdict and its reason, in one or two sentences: what we
  expect the panel to say, and the evidence from past batches
  that backs it up."""
  c = _seen(train)
  w = _why(c, row)
  q, line = ezr.say(round(w.y, 1), 1), ezr.say(LINE, 1)
  share   = f"{round(100*w.pur)}%"
  clause  = " and ".join(
    f"its {_name(c, at)} is {_word(op)} {ezr.say(v, 4)}"
    for at, op, v in w.rule)
  if w.good:
    one = (f"We would rate this batch premium: from its lab sheet"
           f" alone we expect about {q} out of 10, which is"
           f" {line} or better.")
    two = (f"The reason we can defend: {clause}, and {share} of"
           f" the {w.n} past batches that match that also scored"
           f" {line} or better."
           if w.rule else
           f"We have no sharper reason than our own record:"
           f" {share} of all {w.n} past batches scored {line} or"
           f" better.")
  else:
    one = (f"This batch comes out poor: from its lab sheet alone"
           f" we expect about {q} out of 10, under the {line} the"
           f" cellar asks for.")
    two = (f"We flag it because {clause}, and {share} of the"
           f" {w.n} past batches that match that also came in"
           f" under {line}."
           if w.rule else
           f"We have no sharper reason than our own record:"
           f" {share} of all {w.n} past batches came in under"
           f" {line}.")
  return one + " " + two

#-- demo ---------------------------------------------------
def main(args: list[str]) -> None:
  "step7.py [file.csv] -- hold out a fifth, then justify it."
  rows = list(ezr.csv(args[0] if args else ezr.the.File))
  random.seed(ezr.the.Seed)
  data = rows[1:]
  random.shuffle(data)
  n     = max(1, len(data)//5)
  test  = data[:n]
  train = [rows[0]] + data[n:]
  c     = _seen(train)
  at    = c.at
  t0    = time.time()
  ok = hits = held = most = terms = 0
  pure  = 0.0
  for r in test:
    v, rule = verdict(train, r), why(train, r)
    w = _why(c, r)
    terms += len(rule)
    pure  += w.pur
    most  += w.pur > 0.5
    held  += all(_fits(c, x, r) for x in w.rule)
    if _num(r[at]):
      ok   += 1
      hits += (v == "good") == _isgood(c.names[at], float(r[at]))
  secs = time.time() - t0
  print(f"# {len(test)} unseen batches, verdict and why,"
        f" in {secs:.1f}s")
  print(f"  verdict agrees with the panel  "
        f"{ezr.say(100*hits/max(1, ok), 1)}%")
  print(f"  reason: {ezr.say(terms/len(test), 2)} conditions,"
        f" {ezr.say(100*pure/len(test), 1)}% of matching past"
        " batches agree")
  print(f"  every condition true of its own batch  "
        f"{held}/{len(test)}")
  print(f"  reasons backed by a majority           "
        f"{most}/{len(test)}")
  print("# a few reasons, as conditions")
  for r in test[:4]:
    print(f"  {verdict(train, r):>4}  "
          + ", ".join(f"{a} {op} {ezr.say(v, 4)}"
                      for a, op, v in why(train, r)))
  print("# explain")
  shown = {"good": 0, "poor": 0}
  for r in test:
    v = verdict(train, r)
    if shown[v] < 2:
      shown[v] += 1
      print("  -", explain(train, r))
    if min(shown.values()) >= 2: break

if __name__ == "__main__": main(sys.argv[1:])
