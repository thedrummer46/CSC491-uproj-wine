#!/usr/bin/env python3 -B
"""
step2.py: predicts panel scores for wine batches from lab sheets.

  "Before the panel sits, estimate what score this new batch
   will get from its lab sheet alone."   -> guess(train, row)

  "Group our batches into a few kinds, and tell me what score
   to expect from each kind."            -> kinds(train)

Rows arrive as a list of lists: row[0] is the header of
strings, the rest are numbers.  A header name ending in "+"
is a goal to maximize, "-" one to minimize, and everything
else is a lab reading.  The goal predicted here is Quality+,
the panel's score.  Every other cell -- including Alcohol-,
which the lab measures long before the panel sits -- is fair
game as an input.  No row's own Quality+ is ever read when
guessing for that row.

guess() fits two models on the train rows and blends them:

  * a small forest of regression trees (bagged rows, and a
    random half of the readings per tree), grown with
    ezr.cut, so the splits are chosen by ezr's own measure
    of goal spread, and
  * distance weighted nearest neighbours, over readings
    squashed to 0..1 by ezr.norm.

The blend is not hard-wired: the forest's share is chosen on
an inner 25% holdout of the train rows.  Fitting happens
once, on the first call, and is cached -- so 320 guesses on
the same train rows cost one fit plus 320 lookups.  Fitting
also watches the clock, and stops adding trees when its
budget runs out, so bigger cellars stay inside the time
limit instead of falling off it.

kinds() grows one shallow tree (depth 3, so at most eight
groups) over all the train rows, and reports each leaf with
the mean Quality+ of the batches that landed in it.
"""
import heapq
import math
import random
import sys
import time

import ezr

TREES       = 12     # trees in the forest, time permitting
DEPTH       = 10     # deepest a forest tree may go
MIN_LEAF    = 5      # fewest batches in a forest leaf
CUTS        = 10     # numeric splits to try, per reading
NEIGHBOURS  = 10     # k, for the nearest neighbour model
KINDS_DEPTH = 3      # so kinds() returns at most 8 groups
KINDS_PART  = 20     # smallest kind = len(rows)/KINDS_PART
WEIGHTS     = (0, .25, .5, .75, 1)   # forest's share, to try
WEIGHT      = .75    # share used when there is no time to tune
FIT_SECS    = 26     # fitting stops after this many seconds
TUNE_SECS   = 9      # ... of which this much may go to tuning


#-- misc ---------------------------------------------------
def _num(v):
  "Is V a number we can do arithmetic on?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _mean(rows, at, fallback):
  "Mean of column AT; FALLBACK if nothing there to average."
  vs = [r[at] for r in rows if len(r) > at and _num(r[at])]
  return sum(vs) / len(vs) if vs else fallback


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


def _target(names):
  "Which column holds the score we must predict?"
  goals = [i for i, s in enumerate(names)
           if str(s).strip() and str(s).strip()[-1] in "+-!"]
  for i in goals:
    if _bare(names[i]).lower().startswith("quality"): return i
  return goals[-1] if goals else len(names) - 1


def _prep(train):
  """TRAIN -> (table whose one goal is the score, score's index).

  The header is rewritten so the score is the only goal
  column and every other cell becomes an x column that the
  trees and the neighbours may use.  Columns holding text
  are renamed to lower case, which is how ezr is told to
  summarize them as symbols rather than numbers."""
  names = [str(s) for s in train[0]]
  at    = _target(names)
  syms  = {i for r in train[1:51] for i, v in enumerate(r)
           if isinstance(v, str) and v != "?"}
  hdr   = []
  for i, s in enumerate(names):
    t = _bare(s) or f"Col{i}"
    if i == at:            t += "+"
    elif i in syms:        t = t[0].lower() + t[1:]
    hdr += [t]
  rows = [r for r in train[1:] if len(r) > at and _num(r[at])]
  return (ezr.Tbl([hdr] + rows) if rows else None), at


#-- trees --------------------------------------------------
def _grow(tbl, rows, at, fallback, depth):
  """Like ezr.tree, but depth capped and score aware.

  Each node remembers the mean score of its rows (yhat), so
  a walk down the tree ends at a prediction."""
  node = ezr.o(rows=rows, at=None, v=None, go=None, kids=[],
               mu=sum(ezr.ydist(tbl, r) for r in rows)/len(rows),
               yhat=_mean(rows, at, fallback))
  if depth > 0 and len(rows) >= 2 * ezr.the.Leaf:
    if found := ezr.cut(tbl, rows):
      cut_at, v, go = found
      yes, no = [], []
      for r in rows: (yes if go(r) else no).append(r)
      if yes and no:
        node.at, node.v, node.go = cut_at, v, go
        node.kids = [_grow(tbl, yes, at, fallback, depth - 1),
                     _grow(tbl, no,  at, fallback, depth - 1)]
  return node


def _forest(tbl, at, rows, fallback, trees, deadline):
  "Bagged trees, each seeing a random half of the readings."
  out, n = [], len(rows)
  with _opt(Leaf=MIN_LEAF, Cuts=CUTS):
    for _ in range(trees):
      if out and time.time() > deadline: break
      bag  = [rows[random.randrange(n)] for _ in range(n)]
      sub  = ezr.clone(tbl, bag)
      k    = max(3, (len(sub.x) + 1) // 2)
      sub.x = random.sample(sub.x, min(k, len(sub.x)))
      out += [_grow(sub, sub.rows, at, fallback, DEPTH)]
  return out


def _forest_guess(forest, row):
  "Mean of what every tree says; None if none can say."
  vs = []
  for node in forest:
    try: vs += [ezr.leaf(node, row).yhat]
    except Exception: pass    # a row this tree cannot read
  return sum(vs) / len(vs) if vs else None


#-- neighbours ---------------------------------------------
def _vec(cols, row):
  "ROW's readings, squashed to 0..1; unknowns sit mid-range."
  return [ezr.norm(c, row[c.at])
          if len(row) > c.at and _num(row[c.at]) else .5
          for c in cols]


def _neighbours(tbl, at, rows):
  "Normalized readings, paired with scores, ready to search."
  cols = [c for c in tbl.x if isinstance(c, ezr.Num)]
  data = [(_vec(cols, r), r[at]) for r in rows
          if len(r) > at and _num(r[at])]
  return ezr.o(cols=cols, data=data,
               k=min(NEIGHBOURS, max(1, len(data) // 10)))


def _knn(nn, row):
  "Distance weighted mean score of the k closest batches."
  if not nn.data: return None
  q    = _vec(nn.cols, row)
  near = heapq.nsmallest(nn.k, (
    (sum((a - b) ** 2 for a, b in zip(q, v)), y)
    for v, y in nn.data))
  num = den = 0
  for d, y in near:
    w    = 1 / (math.sqrt(d) + 1e-4)   # closer counts more
    num += w * y
    den += w
  return num / den if den else None


#-- blending the two models --------------------------------
def _blend(w, f, k, fallback):
  "W of the forest, the rest from the neighbours."
  if f is None and k is None: return fallback
  if f is None: return k
  if k is None: return f
  return w * f + (1 - w) * k


def _tune(tbl, at, rows, fallback, deadline):
  "Pick the forest's share, on an inner holdout of ROWS."
  rs       = random.sample(rows, len(rows))
  n        = max(1, len(rs) // 4)
  test, tr = rs[:n], rs[n:]
  sub      = ezr.clone(tbl, tr)
  forest   = _forest(sub, at, sub.rows, fallback,
                     max(2, TREES // 2), deadline)
  nn       = _neighbours(sub, at, sub.rows)
  said     = [(_forest_guess(forest, r), _knn(nn, r), r[at])
              for r in test]
  best, pick = None, WEIGHT
  for w in WEIGHTS:
    err = sum(abs(_blend(w, f, k, fallback) - y)
              for f, k, y in said)
    if best is None or err < best: best, pick = err, w
  return pick


#-- fitting, once ------------------------------------------
_FIT = ezr.o(key=None, val=None)


def _fit(train):
  "Everything guess() needs, built one time only."
  if not train or len(train) < 2: return None
  tbl, at = _prep(train)
  if tbl is None or not tbl.rows: return None
  rows = tbl.rows
  ys   = [r[at] for r in rows]
  base = sum(ys) / len(ys)
  t0   = time.time()
  w    = (_tune(tbl, at, rows, base, t0 + TUNE_SECS)
          if len(rows) >= 60 else WEIGHT)
  return ezr.o(at=at, w=w, base=base, lo=min(ys), hi=max(ys),
               forest=_forest(tbl, at, rows, base, TREES,
                              t0 + FIT_SECS),
               nn=_neighbours(tbl, at, rows))


def _model(train):
  "Fit once, then reuse: many guesses share one forest."
  key = (id(train), len(train), id(train[0]) if train else 0)
  if _FIT.key != key: _FIT.key, _FIT.val = key, _fit(train)
  return _FIT.val


#-- the two answers ----------------------------------------
def guess(train, row):
  """The score we expect the panel to give this batch.

  Uses only the TRAIN rows and ROW's lab readings.  The
  answer is held inside the range of scores ever seen in
  training, and left as a float (no rounding), since that is
  the kinder number to average or to show as a trend."""
  m = _model(train)
  if m is None: return 0.0
  y = _blend(m.w, _forest_guess(m.forest, row), _knn(m.nn, row),
             m.base)
  return float(min(m.hi, max(m.lo, y)))


_KINDS = ezr.o(key=None, val=None)


def _kinds_tree(train):
  "(table, score index, shallow tree) over all TRAIN rows."
  if not train or len(train) < 2: return None
  tbl, at = _prep(train)
  if tbl is None or not tbl.rows: return None
  base = _mean(tbl.rows, at, 0)
  with _opt(Leaf=max(MIN_LEAF, len(tbl.rows) // KINDS_PART),
            Cuts=CUTS):
    node = _grow(tbl, tbl.rows, at, base, KINDS_DEPTH)
  return tbl, at, node


def kinds(train):
  """A few kinds of batch, the most promising kind first.

  Each pair is (the train rows of that kind, the score to
  expect from it).  The kinds are the leaves of one shallow
  tree over the lab readings, so they are disjoint, they
  cover every train row that has a score, and there are at
  most eight of them -- few enough to read in one sitting.
  The expected score is the mean Quality+ of the rows in
  that kind."""
  key = (id(train), len(train))
  if _KINDS.key != key:
    _KINDS.key, _KINDS.val = key, _kinds_tree(train)
  if _KINDS.val is None: return []
  _, _, node = _KINDS.val
  return sorted([(list(z.rows), z.yhat) for z in ezr.leafs(node)],
                key=lambda pair: -pair[1])


#-- demo ---------------------------------------------------
def _demo(file):
  "Hold out a fifth of a CSV, then guess it and group it."
  rows = list(ezr.csv(file))
  hdr, data = rows[0], rows[1:]
  random.seed(ezr.the.Seed)
  data = random.sample(data, len(data))
  n    = max(1, len(data) // 5)
  test, train = data[:n], [hdr] + data[n:]
  at   = _target(hdr)
  mu   = _mean(train[1:], at, 0)
  t0   = time.time()
  err  = sum(abs(guess(train, r) - r[at]) for r in test)
  dull = sum(abs(mu - r[at]) for r in test)
  print(f"\n-- guessing {hdr[at]} on {len(test)} held out "
        f"batches (of {len(data)}) --")
  print(f"  mean error     : {ezr.say(err/len(test), 3)}")
  print(f"  (always-mean   : {ezr.say(dull/len(test), 3)})")
  print(f"  blend          : {ezr.say(_model(train).w, 2)} forest")
  print(f"  seconds        : {ezr.say(time.time() - t0, 1)}")
  print("\n-- kinds of batch ---------------------------------")
  for grp, y in kinds(train):
    print(f"  {len(grp):>5} batches, expect {ezr.say(y, 2)}")
  if _KINDS.val:
    tbl, _, node = _KINDS.val
    print()
    ezr.show(tbl, node)


if __name__ == "__main__":
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
