#!/usr/bin/env python3 -B
"""
step5.py: spends a tasting budget to find the best batch.

  "The panel can only taste 20 batches this month.  Which 20
   should they taste to find our best wine?"
                             -> taste(rows, label, budget=20)

  "Find me a batch that scores high but stays low in alcohol,
   while tasting as few batches as possible."
                            -> choose(rows, label, budget=20)

Rows arrive as a list of lists: row[0] is the header of
strings, the rest are batches.  In the header a name ending
in "+" is a goal to maximize, "-" one to minimize, and
everything else a lab reading.  Here BOTH goals (Quality+ and
Alcohol-) are "?" in every data row until the batch is
tasted: label(row) fills them in, and each call to label is
one tasting off the panel's budget.  So the only thing known
for free about a batch is its lab sheet -- ten readings, for
this cellar -- and "best" means closest to the corner where
Quality+ is high and Alcohol- is low, measured over the goal
columns by ezr.ydist, which weighs the two goals equally and
needs no hand-written weights.

How the budget is spent (ezr's acquire, kept small and
explicit here so the tasting order can be returned):

  * the first few tastings go to batches spread as widely as
    possible across the lab readings -- start by looking at
    the whole cellar, not at one corner of it.  Those picks
    use readings only, so they cost no knowledge of scores.
  * after that, every untasted batch is scored by how near it
    sits to the tasted winners and how far from the tasted
    also-rans, and the leader is tasted next.  Each new result
    moves those two centroids, so the search walks towards
    whatever the panel keeps liking.

taste() returns exactly what the panel should pour, in order:
the wide looks first, the promising ones after.  Tasting them
in that order means the panel can stop early and still have
spent its pours well.

choose() runs the same search, but holds RESERVE pours back.
With the rest spent, it grows one small ezr tree over the
tasted batches, uses it to rank the untasted ones, and spends
the reserve on the best of those guesses -- a second opinion
from a different kind of model.  It then returns the best
batch it actually tasted, so the answer is always a measured
batch, never a guess.  Should the tree have nothing to say
(too few splits to make), the reserve goes back to the search
instead of being wasted.

Costs.  One round scores every untasted batch, so 20 pours
over 1279 batches is about half a million column distances:
under a second, with no model fitting anywhere.
"""
import random
import sys
import time

import ezr

START    = 4     # first tastings, spread wide, before guessing
RESERVE  = 3     # choose(): pours held back to check a guess
CHECK_AT = 12    # ... and only when the budget is this big
POOL     = 4000  # most candidates ranked per round


#-- misc ---------------------------------------------------
def _num(v):
  "Is V a number we can do arithmetic on?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _known(row, ats):
  "Has this batch been tasted: are all its goal cells readable?"
  return all(len(row) > a and _num(row[a]) for a in ats)


def _setup(rows):
  """Header plus data -> (table, goal indexes, candidates).

  The row objects themselves go into the table, never copies,
  so whatever label() does to a row is seen here too."""
  if not rows or len(rows) < 2: return None, [], []
  names = [str(s) for s in rows[0]]
  data  = [r for r in rows[1:] if isinstance(r, (list, tuple))]
  if not data: return None, [], []
  tbl  = ezr.Tbl([names] + data)
  ats  = [c.at for c in tbl.y]
  todo = list(tbl.rows)
  if len(todo) > POOL: todo = random.sample(todo, POOL)
  return tbl, ats, todo


class _Oracle:
  "Calls LABEL at most BUDGET times, and remembers the order."
  def __init__(self, label, budget):
    self.label = label
    self.left  = max(0, int(budget or 0))
    self.order = []

  def __call__(self, row):
    "One tasting; None when the budget is gone."
    if self.left <= 0: return None
    self.left -= 1
    try: out = self.label(row)
    except Exception: out = None
    if out is None or not hasattr(out, "__len__"): out = row
    self.order += [out]
    return out


#-- the first few: look widely -----------------------------
def _spread(tbl, todo, k):
  """K batches spread out over the lab readings.

  Start at the most ordinary batch in the cellar, then keep
  taking whatever sits furthest from everything taken so
  far.  Readings only: no goal cell is read."""
  if k <= 0 or not todo: return []
  mid  = ezr.mids(tbl)
  seed = min(todo, key=lambda r: ezr.xdist(tbl, r, mid))
  out  = [seed]
  rest = [r for r in todo if r is not seed]
  gaps = [ezr.xdist(tbl, r, seed) for r in rest]
  while rest and len(out) < k:
    i    = max(range(len(rest)), key=lambda j: gaps[j])
    pick = rest.pop(i)
    gaps.pop(i)
    out += [pick]
    for j, r in enumerate(rest):
      gaps[j] = min(gaps[j], ezr.xdist(tbl, r, pick))
  return out


#-- the search ---------------------------------------------
def _keep(lab, row, ats):
  "A tasted batch joins the tasted table, if it came back scored."
  if row is not None and _known(row, ats): ezr.addRow(lab, row)
  return row


def _next(tbl, lab, todo):
  "Index of the batch nearest the winners, furthest from the rest."
  lab.rows.sort(key=lambda r: ezr.ydist(lab, r))
  n    = max(1, int(len(lab.rows) ** .5))
  best = ezr.clone(lab, lab.rows[:n])
  rest = ezr.clone(lab, lab.rows[n:])
  cb   = ezr.mids(best)
  cr   = ezr.mids(rest) if rest.rows else None

  def score(z):
    out = -ezr.xdist(tbl, z, cb)
    if cr: out += ezr.xdist(tbl, z, cr)
    return out

  return max(range(len(todo)), key=lambda j: score(todo[j]))


def _search(tbl, lab, todo, ask, ats, cap):
  """Taste up to CAP more batches; returns how many were poured.

  TODO shrinks as batches are taken from it, so no batch is
  ever poured twice."""
  used = 0
  if not lab.rows and todo and cap > 0:
    seeds = _spread(tbl, todo, min(cap, START))
    done  = {id(r) for r in seeds}
    todo[:] = [z for z in todo if id(z) not in done]
    for r in seeds:
      if ask.left <= 0: break
      _keep(lab, ask(r), ats)
      used += 1
  while todo and used < cap and ask.left > 0:
    i = (_next(tbl, lab, todo) if len(lab.rows) > 1
         else random.randrange(len(todo)))
    _keep(lab, ask(todo.pop(i)), ats)
    used += 1
  return used


#-- a second opinion, from one small tree ------------------
def _guesses(lab, todo, k):
  """The K untasted batches a tree on LAB puts nearest the best.

  Empty when the tasted batches do not yet support a single
  split -- then the pours are better spent on the search."""
  old = ezr.the.Leaf
  try:
    ezr.the.Leaf = 2
    node = ezr.tree(lab, lab.rows)
  except Exception:
    return []
  finally:
    ezr.the.Leaf = old
  if not node.kids: return []
  try:
    order = sorted(range(len(todo)),
                   key=lambda j: ezr.leaf(node, todo[j]).mu)
  except Exception:
    return []
  out = []
  for j in sorted(order[:k], reverse=True): out += [todo.pop(j)]
  return out


#-- the two answers ----------------------------------------
def taste(rows, label, budget=20):
  """The batches to pour, in the order to pour them.

  Calls LABEL at most BUDGET times and returns those tasted
  batches (goals now filled in), earliest pour first: a few
  wide looks across the cellar, then a walk towards whatever
  the panel liked.  So reading the list from the top is
  reading the search as it happened, and the standouts are
  at the end."""
  tbl, ats, todo = _setup(rows)
  if tbl is None: return []
  ask = _Oracle(label, budget)
  if not ats:                      # no goals marked: just look wide
    for r in _spread(tbl, todo, ask.left): ask(r)
    return ask.order
  _search(tbl, ezr.clone(tbl), todo, ask, ats, ask.left)
  return ask.order


def choose(rows, label, budget=20):
  """The best batch found: high Quality+, low Alcohol-.

  Tastes at most BUDGET batches, then returns the tasted
  batch closest to the ideal corner of goal space (ezr.ydist
  over the goal columns, both goals weighed alike).  The
  answer is a batch the panel actually scored, so its
  Quality+ and Alcohol- are facts, not estimates."""
  tbl, ats, todo = _setup(rows)
  if tbl is None:
    return rows[1] if rows and len(rows) > 1 else None
  ask = _Oracle(label, budget)
  if ask.left <= 0 or not todo: return todo[0] if todo else None
  if not ats:
    for r in _spread(tbl, todo, ask.left): ask(r)
    return ask.order[0] if ask.order else todo[0]
  lab  = ezr.clone(tbl)
  keep = RESERVE if ask.left >= CHECK_AT else 0
  _search(tbl, lab, todo, ask, ats, ask.left - keep)
  if keep and todo and len(lab.rows) > 1:
    for r in _guesses(lab, todo, keep): _keep(lab, ask(r), ats)
  if ask.left > 0 and todo:        # nothing to check: keep looking
    _search(tbl, lab, todo, ask, ats, ask.left)
  if lab.rows:
    return min(lab.rows, key=lambda r: ezr.ydist(lab, r))
  return ask.order[0] if ask.order else todo[0]


#-- demo ---------------------------------------------------
def _blank(rows):
  "ROWS with every goal cell hidden, plus the hidden truth."
  names = [str(s) for s in rows[0]]
  ats   = [i for i, s in enumerate(names)
           if s and s[-1] in "+-!"]
  out, truth = [names], {}
  for r in rows[1:]:
    q = list(r)
    for i in ats: q[i] = "?"
    out  += [q]
    truth[id(q)] = list(r)
  return out, truth, ats


def _taster(truth, ats, tally):
  "A label() that pours one batch and keeps count."
  def label(row):
    tally[0] += 1
    was = truth.get(id(row))
    if was:
      for i in ats: row[i] = was[i]
    return row
  return label


def _rank(full, ys, row):
  "What share of the cellar this batch beats."
  try: y = ezr.ydist(full, row)
  except Exception: return 0.0
  return 100 * sum(1 for v in ys if v > y) / len(ys)


def _demo(file):
  "Hide every score, then spend 20 pours twice over."
  rows = list(ezr.csv(file))
  random.seed(ezr.the.Seed)
  full = ezr.Tbl([[str(s) for s in rows[0]]] +
                 [list(r) for r in rows[1:]])
  ys   = sorted(ezr.ydist(full, r) for r in full.rows)
  hdr  = [str(s) for s in rows[0]]

  blind, truth, ats = _blank(rows)
  tally = [0]
  t0    = time.time()
  poured = taste(blind, _taster(truth, ats, tally), 20)
  print(f"\n-- 20 pours, chosen from {len(rows)-1} batches "
        f"(every score hidden) --")
  print("  " + "  ".join(f"{hdr[i]:>14}" for i in ats)
        + "     beats")
  for row in poured:
    print("  " + "  ".join(f"{ezr.say(row[i], 2):>14}" for i in ats)
          + f"   {ezr.say(_rank(full, ys, row), 1):>6}%")
  best = min(poured, key=lambda r: ezr.ydist(full, r))
  print(f"  pours used     : {tally[0]}")
  print(f"  best of them   : beats "
        f"{ezr.say(_rank(full, ys, best), 1)}% of the cellar")
  print(f"  seconds        : {ezr.say(time.time() - t0, 1)}")

  blind, truth, ats = _blank(rows)
  tally = [0]
  t1    = time.time()
  pick  = choose(blind, _taster(truth, ats, tally), 20)
  print("\n-- one batch: high Quality+, low Alcohol- ---------")
  for i in ats: print(f"  {hdr[i]:>16} : {ezr.say(pick[i], 2)}")
  print(f"  pours used     : {tally[0]}")
  print(f"  beats          : "
        f"{ezr.say(_rank(full, ys, pick), 1)}% of the cellar")
  print(f"  seconds        : {ezr.say(time.time() - t1, 1)}")


if __name__ == "__main__":
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
