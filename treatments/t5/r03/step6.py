#!/usr/bin/env python3 -B
"""
step6.py: names the readings that make, or break, a batch.

  "Our low-scoring batches: which lab readings are dragging
   them down?"                      -> dragging(train)

  "Which two or three readings matter most for whether a
   batch scores well?"              -> blame(train, k=3)

Rows arrive as a list of lists: row[0] is the header of
strings, the rest are numbers.  In the header a name ending
in "+" is a goal to maximize, "-" one to minimize, and
everything else is a lab reading.  The score under discussion
is Quality+, found the way step2 finds it.

Only lab readings are ever named here.  Alcohol- is a goal,
not a reading, so it is dropped before any counting starts
(its column is marked X, which is how ezr is told to skip a
column): "alcohol explains quality" would be one goal
standing in for another, which tells the winemaker nothing
they can act on at the press.

blame() blends two readings of importance, each scaled to
0..1 so neither can shout the other down:

  * out-of-sample permutation importance (weight .7).  A
    small forest of shallow trees -- grown with ezr.cut, so
    the splits are chosen by ezr's own measure of goal
    spread -- is fitted on 70% of the batches.  On the held
    back 30%, one reading at a time is shuffled, and we see
    how much worse the guesses get.  This is the measure
    that survives interactions: a reading only scores if the
    model truly leans on it.
  * marginal gain (weight .3).  The best single split of
    that reading alone, scored by how much of the score's
    spread it removes.  Steady, and a useful tiebreak when
    two correlated readings split the permutation credit.

Both are averaged over several random splits, and the whole
ranking stops adding work when its time budget runs out.

dragging() takes the batches that scored under GOOD (6) and
compares each reading against the batches that scored at or
above it.  A reading is listed only when the two groups
really sit apart -- ezr.same (Cliff's delta, then
Kolmogorov-Smirnov) must say they are distinguishable -- and
when the standardized gap between them reaches MIN_D.  The
word is "high" when poor batches run above the good ones on
that reading, "low" when they run below, and the list is
worst gap first.  So an empty list means "nothing in the lab
sheet separates our poor batches", which is the honest
answer when it happens.

Costs.  One forest is six trees of depth four over 500
bagged batches, and the whole of blame plus dragging on 1279
batches is a few seconds: the budget below caps it well
inside 90.
"""
import math
import random
import sys
import time

import ezr
import step2

GOOD        = 6.0   # at or above this, a batch scored well
TREES       = 6     # trees per forest, time permitting
DEPTH       = 4     # deepest a forest tree may go
BAG         = 500   # most batches drawn into one tree's bag
LEAF        = 8     # fewest batches in a leaf
CUTS        = 6     # numeric splits to try, per reading
REPEATS     = 4     # train/test splits, for permutation
TEST        = .3    # share of batches held back in each split
GAIN_REPS   = 3     # subsamples, for marginal gain
GAIN_PART   = .7    # size of each of those subsamples
PERM_W      = .7    # permutation's share of the blend
MIN_D       = .1    # smallest gap worth calling a drag
MIN_N       = 20    # fewest batches in a group worth comparing
BUDGET_SECS = 25    # ranking stops after this many seconds


#-- misc ---------------------------------------------------
def _num(v):
  "Is V a number we can do arithmetic on?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _mean(rows, at, fallback):
  "Mean of column AT; FALLBACK if nothing there to average."
  vs = [r[at] for r in rows if len(r) > at and _num(r[at])]
  return sum(vs) / len(vs) if vs else fallback


def _better(names, at):
  "+1 if a bigger score is the better score, -1 if smaller."
  s = str(names[at]).strip()
  return -1 if s and s[-1] == "-" else 1


class _opt:
  "Poke ezr's options for a while, then put them back."
  def __init__(self, **kw): self.kw, self.old = kw, {}
  def __enter__(self):
    self.old = {k: ezr.the[k] for k in self.kw}
    ezr.the.update(self.kw)
  def __exit__(self, *_):
    ezr.the.update(self.old)
    return False


#-- reading the header -------------------------------------
def _bare(s):
  "A column name, with any goal mark taken off."
  s = str(s).strip()
  return s[:-1].strip() if s and s[-1] in "+-!" else s


def _safe(s, sym):
  "A reading's name, fit for ezr: no mark, no X, right case."
  t = _bare(s) or "Col"
  if t[-1] in "+-!X": t += "_"
  return (t[0].lower() if sym else t[0].upper()) + t[1:]


def _prep(train):
  """TRAIN -> o(tbl, at, readings, rows, names), or None.

  The header is rewritten so the score is the only goal
  column, every lab reading is an x column, and any other
  goal is marked X so ezr drops it entirely.  READINGS holds
  the original column indexes of the readings, so answers can
  be reported under the header's own words."""
  if not train or len(train) < 2: return None
  names = [str(s) for s in train[0]]
  at    = step2._target(names)
  if not 0 <= at < len(names): at = len(names) - 1
  marks = {i for i, s in enumerate(names)
           if s.strip() and s.strip()[-1] in "+-!"}
  reads = [i for i in range(len(names))
           if i != at and i not in marks]
  rows  = []
  for r in train[1:]:
    if not isinstance(r, (list, tuple)): continue
    q = list(r) + ["?"] * (len(names) - len(r))
    if _num(q[at]): rows += [q]
  if not rows or not reads: return None
  syms = {i for r in rows[:50] for i, v in enumerate(r)
          if isinstance(v, str) and v != "?"}
  mark = names[at].strip()[-1]
  mark = mark if mark in "+-!" else "+"
  t    = _bare(names[at]) or "Y"
  hdr  = []
  for i, s in enumerate(names):
    if   i == at:      hdr += [t[0].upper() + t[1:] + mark]
    elif i in reads:   hdr += [_safe(s, i in syms)]
    else:              hdr += [f"Skip{i}X"]
  tbl = ezr.Tbl([hdr] + rows)
  return ezr.o(tbl=tbl, at=at, names=names, rows=tbl.rows,
               better=_better(names, at),
               readings=[i for i in reads if i in tbl.cols])


#-- trees, and a forest of them ----------------------------
def _grow(tbl, rows, at, fallback, depth):
  """Like ezr.tree, but depth capped and score aware.

  Each node keeps the mean score of its rows (yhat), so a
  walk down the tree ends at a guess."""
  node = ezr.o(rows=rows, at=None, v=None, go=None, kids=[],
               yhat=_mean(rows, at, fallback))
  if depth > 0 and len(rows) >= 2 * ezr.the.Leaf:
    if found := ezr.cut(tbl, rows):
      cut_at, v, go = found
      yes, no = [], []
      for r in rows: (yes if go(r) else no).append(r)
      if yes and no:
        node.at, node.v, node.go = cut_at, v, go
        node.kids = [
          _grow(tbl, yes, at, node.yhat, depth - 1),
          _grow(tbl, no,  at, node.yhat, depth - 1)]
  return node


def _forest(tbl, at, rows, deadline):
  "Bagged trees, each seeing a random half of the readings."
  out, n = [], len(rows)
  base   = _mean(rows, at, 0)
  with _opt(Leaf=LEAF, Cuts=CUTS):
    for _ in range(TREES):
      if out and time.time() > deadline: break
      bag = [rows[random.randrange(n)]
             for _ in range(min(n, BAG))]
      sub = ezr.clone(tbl, bag)
      k   = max(2, (len(sub.x) + 1) // 2)
      if len(sub.x) > k: sub.x = random.sample(sub.x, k)
      out += [_grow(sub, sub.rows, at, base, DEPTH)]
  return out


def _guess(forest, row):
  "Mean of what every tree says; None if none can say."
  vs = []
  for node in forest:
    try: vs += [ezr.leaf(node, row).yhat]
    except Exception: pass   # a row this tree cannot read
  return sum(vs) / len(vs) if vs else None


def _err(forest, rows, at, base):
  "Mean error of the forest over ROWS."
  tot = n = 0
  for r in rows:
    if len(r) <= at or not _num(r[at]): continue
    y    = _guess(forest, r)
    tot += abs((base if y is None else y) - r[at])
    n   += 1
  return tot / n if n else 0.0


#-- importance, two ways -----------------------------------
def _perm(info, deadline):
  """Shuffle one reading, see how much worse the guesses get.

  Measured on batches the forest never saw, so a reading
  earns credit only when it really carries the score."""
  tbl, at, rows = info.tbl, info.at, info.rows
  imp, reps = {j: 0.0 for j in info.readings}, 0
  for _ in range(REPEATS):
    if reps and time.time() > deadline: break
    rs = random.sample(rows, len(rows))
    n  = max(1, int(TEST * len(rs)))
    te, tr = rs[:n], rs[n:]
    if len(tr) < 4 * LEAF or not te: continue
    forest = _forest(tbl, at, tr, deadline)
    if not forest: continue
    base = _mean(tr, at, 0)
    was  = _err(forest, te, at, base)
    reps += 1
    for j in info.readings:
      vs = [r[j] for r in te]
      random.shuffle(vs)
      fake = []
      for r, v in zip(te, vs):
        q = list(r)
        q[j] = v
        fake += [q]
      imp[j] += _err(forest, fake, at, base) - was
  if reps:
    for j in imp: imp[j] /= reps
  return imp, reps


def _gain(col, rows, at):
  "How much of the score's spread one split of COL explains."
  whole = ezr.Num()
  for r in rows: ezr.add(whole, r[at])
  base, best = ezr.div(whole), 0.0
  if base <= 0: return 0.0
  for v, go in ezr.candidates(col, rows):
    a, b = ezr.Num(), ezr.Num()
    for r in rows: ezr.add(a if go(r) else b, r[at])
    if a.n >= ezr.the.Leaf and b.n >= ezr.the.Leaf:
      after = (ezr.div(a)*a.n + ezr.div(b)*b.n) / (a.n + b.n)
      best  = max(best, (base - after) / base)
  return best


def _gains(info, deadline):
  "Marginal strength of each reading, over a few subsamples."
  out  = {j: 0.0 for j in info.readings}
  rows = info.rows
  reps = 0
  with _opt(Leaf=LEAF, Cuts=CUTS):
    for _ in range(GAIN_REPS):
      if reps and time.time() > deadline: break
      m  = max(2 * LEAF, int(GAIN_PART * len(rows)))
      rs = (random.sample(rows, m) if m < len(rows) else rows)
      if len(rs) < 2 * LEAF: continue
      reps += 1
      for j in info.readings:
        out[j] += _gain(info.tbl.cols[j], rs, info.at)
  if reps:
    for j in out: out[j] /= reps
  return out


def _rank(info, deadline):
  "Blend the two measures, each on its own 0..1 scale."
  perm, reps = _perm(info, deadline)
  gains      = _gains(info, deadline)
  w  = PERM_W if reps else 0.0
  pm = max([max(0.0, perm[j]) for j in info.readings] + [0.0])
  gm = max([gains[j] for j in info.readings] + [0.0])
  pm, gm = pm or 1.0, gm or 1.0
  return {j: w * max(0.0, perm[j]) / pm
             + (1 - w) * gains[j] / gm
          for j in info.readings}, perm, gains


#-- fitting, once ------------------------------------------
_INFO = ezr.o(key=None, val=None)


def _build(train):
  "Everything both answers need, built one time only."
  info = _prep(train)
  if info is None: return None
  score, perm, gains = _rank(info, time.time() + BUDGET_SECS)
  info.score, info.perm, info.gains = score, perm, gains
  return info


def _info(train):
  "Cache on TRAIN: one ranking serves blame and dragging."
  key = (id(train), len(train), id(train[0]) if train else 0)
  if _INFO.key != key: _INFO.key, _INFO.val = key, _build(train)
  return _INFO.val


#-- the two answers ----------------------------------------
def blame(train, k=3):
  """The K lab readings that matter most for the score.

  Named as the header names them, most important first.  Goal
  columns are never returned: these are readings the cellar
  can act on, not other goals.  Fewer than K come back only
  when the sheet holds fewer readings than that."""
  info = _info(train)
  if info is None or not k or int(k) <= 0: return []
  order = sorted(info.readings,
                 key=lambda j: (-info.score[j], info.names[j]))
  return [info.names[j] for j in order[:int(k)]]


def _poor(info, y):
  "Did this batch score under par?"
  return y < GOOD if info.better > 0 else y > GOOD


def _d(xs, ys):
  "Standardized gap: how far the poor sit from the good."
  a, b = ezr.adds(xs), ezr.adds(ys)
  if a.n < 2 or b.n < 2: return 0.0
  pool = ((a.n-1)*ezr.div(a)**2 + (b.n-1)*ezr.div(b)**2) \
         / (a.n + b.n - 2)
  pool = math.sqrt(pool)
  return (a.mu - b.mu) / pool if pool > 0 else 0.0


def dragging(train):
  """Readings that run wrong in the batches that scored poorly.

  Each pair is (the header's name for a reading, "high" or
  "low"), meaning: in batches scoring under GOOD (6), this
  reading sits above -- or below -- where it sits in the
  batches that scored well.  Worst gap first.

  A reading is listed only when the two groups are really
  apart (ezr.same, so Cliff's delta and Kolmogorov-Smirnov
  must both say "different") and the gap reaches MIN_D pooled
  standard deviations.  Should the test reject everything
  while some gap still clears MIN_D, those gaps are reported
  on their size alone.  Symbolic readings are skipped: "high"
  has no meaning for a word."""
  info = _info(train)
  if info is None: return []
  at   = info.at
  poor = [r for r in info.rows if _poor(info, r[at])]
  good = [r for r in info.rows if not _poor(info, r[at])]
  if len(poor) < MIN_N or len(good) < MIN_N: return []
  found = []
  for j in info.readings:
    if not isinstance(info.tbl.cols[j], ezr.Num): continue
    xs = [r[j] for r in poor if _num(r[j])]
    ys = [r[j] for r in good if _num(r[j])]
    if len(xs) < MIN_N or len(ys) < MIN_N: continue
    d = _d(xs, ys)
    if not d: continue
    try:              real = not ezr.same(xs, ys)
    except Exception: real = True
    found += [(info.names[j], "high" if d > 0 else "low",
               abs(d), real)]
  keep = [t for t in found if t[3] and t[2] >= MIN_D] \
         or [t for t in found if t[2] >= MIN_D]
  keep.sort(key=lambda t: (-t[2], t[0]))
  return [(name, way) for name, way, _, _ in keep]


#-- demo ---------------------------------------------------
def _demo(file):
  "Rank the readings of one CSV, then diagnose its poor batches."
  rows = list(ezr.csv(file))
  random.seed(ezr.the.Seed)
  t0   = time.time()
  info = _info(rows)
  if info is None:
    print("nothing to blame"); return
  at   = info.at
  poor = [r for r in info.rows if _poor(info, r[at])]
  print(f"\n-- what drives {rows[0][at]}, over "
        f"{len(info.rows)} batches --")
  print("  (goal columns are not readings, so they are out)")
  print("\n  reading           score   shuffled   one split")
  order = sorted(info.readings, key=lambda j: -info.score[j])
  for j in order:
    print(f"  {info.names[j]:>16} {ezr.say(info.score[j],3):>7} "
          f"{ezr.say(info.perm[j],3):>10} "
          f"{ezr.say(info.gains[j],3):>11}")
  print(f"\n  blame(train, 3) : {', '.join(blame(rows, 3))}")
  print(f"\n-- in the {len(poor)} batches under "
        f"{ezr.say(GOOD,1)} --")
  out = dragging(rows)
  if not out:
    print("  nothing in the lab sheet sets them apart")
  for name, way in out:
    j  = info.names.index(name)
    xs = [r[j] for r in poor if _num(r[j])]
    ys = [r[j] for r in info.rows
          if not _poor(info, r[at]) and _num(r[j])]
    print(f"  {name:>16} runs {way:<5} "
          f"({ezr.say(sum(xs)/len(xs),3)} vs "
          f"{ezr.say(sum(ys)/len(ys),3)} in the good ones)")
  print(f"\n  seconds, both answers : "
        f"{ezr.say(time.time() - t0, 1)}")


if __name__ == "__main__":
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
