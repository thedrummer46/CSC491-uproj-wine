#!/usr/bin/env python3 -B
"""
step4.py: two online answers for the winemaker, built on ezr.py
and steps 1-3.

  "As each new batch comes off the line, tell me right away
   whether it's worth sending to the panel."
      -> worth(model, row)

  "Keep sharpening your sense of what makes a good batch as this
   season's scores come in, without starting over."
      -> start(names), then learn(model, row) per scored batch

Rows arrive as a list of lists: row[0] is the header of column
names (a name ending in `+` is a goal to maximize, `-` a goal to
minimize, anything else is a lab reading), and the rest are
numbers.  Here the header comes in once, to `start`; after that
every call is handed a bare row.

Steps 2 and 3 grew a regression tree over the whole train set.  A
tree cannot be nudged -- one new batch can change a split near
the root, so keeping it true would mean regrowing it, and the
winemaker asked for the opposite: no starting over.  So this step
swaps the tree for a thing ezr already keeps incrementally.

ezr.Num is a Welford accumulator: ezr.add shows it one number and
it updates mean and standard deviation in O(1), with no memory of
the rows.  ezr.norm reads a value against such a Num on a 0..1
logistic curve, and ezr.gap/ezr.xdist measure distance that way.
All of that is already online.  What step2's tree gave us was a
*group* of past batches that look alike, whose mean Quality+ is
the guess.  We keep the groups and drop the tree: the model is a
small fixed set of prototypes, each one a running centroid over
the lab readings plus a running Num over the scores.

learn(model, row) therefore does three O(1) things: show the row
to the table's own columns (so norm keeps scaling correctly as
the season drifts), find the nearest prototype by ezr.xdist, and
fold the row into it -- the centroid moves a little toward the
row, the score Num takes the new score.  Nothing is refit and no
rows are stored.  The first PROTOS batches each open a prototype
of their own, so the model spreads out before it starts merging.

predict(model, row) walks the same short list, takes the nearest
K prototypes, and returns their scores' mean, weighted by
closeness.  Blending K beats taking 1: a single running centroid
is a coarse summary, and its neighbours carry the rest of the
signal.  Before anything has been learned there is no signal at
all, so predict falls back on the mean score so far (and 0 before
even that).

worth is predict read against the panel's own bar: a batch is
worth sending when its predicted score rounds up to 6 or better,
half-up, which is step3's `_half_up` -- the same reading of a
number that step3 scored the model's accuracy with.

Cost: learn is O(PROTOS) distance calls, predict the same, both
independent of how many batches have been seen.  Over the stated
workload (1279 learns, ~4000 predicts) that is a few hundred
thousand cell comparisons -- well inside the budget.
"""
from typing import Any

import ezr
import step1  # noqa: F401  (imported for the winemaker's step 1)
import step2  # noqa: F401  (imported for the winemaker's step 2)
import step3
from ezr import NUMS, ROW, ROWS, TBL, o

# How many prototypes is the model allowed?  Enough that the
# groups are finer than step2's "few kinds", few enough that
# learn and predict stay flat as the season goes on.
PROTOS = 32

# How many prototypes does a prediction blend?  1 would parrot
# one coarse centroid; all of them would wash out to the global
# mean.
K = 5

# The panel's bar: a batch is worth sending when its predicted
# score reads as 6 or more.
BAR = 6


def start(names: list[Any]) -> o:
  """An empty model that knows only the column names.

  TBL is a real ezr table with no rows: we never append to
  tbl.rows (that would be the "starting over" we are avoiding),
  but its columns are Welford accumulators, so showing them each
  row keeps ezr.norm honest without keeping the row.  AT is the
  Quality+ column; GOAL says which way is better."""
  head = [str(s) for s in names]
  tbl: TBL = ezr.Tbl([head])
  goals = tbl.y
  return o(tbl=tbl, names=head, protos=[],
           at=(goals[0].at if goals else None),
           goal=(goals[0].goal if goals else 1),
           ys=ezr.Num())


def learn(model: o, row: ROW) -> o:
  "The model after one more scored batch.  O(PROTOS), no refit."
  at = model.at
  if at is None or row[at] == "?":
    return model            # no score to learn from
  ezr.addCols(model.tbl, row)          # keeps norm's scaling true
  ezr.add(model.ys, row[at])
  near = (None if len(model.protos) < PROTOS
          else _nearest(model, row, 1)[0][1])
  if near is None:
    model.protos.append(_proto(model, row))
  else:
    _fold(model, near, row)
  return model


def predict(model: o, row: ROW) -> float:
  "Predicted Quality+ for one batch, from the season so far."
  if not model.protos:
    # Nothing learned yet, or nothing but unscored batches.
    return float(model.ys.mu) if model.ys.n else 0.0
  close = _nearest(model, row, K)
  num = den = 0.0
  for d, p in close:
    w = 1 / (d * d + 1e-12)            # nearer counts for more
    num += w * p.ys.mu
    den += w
  return num / den if den else float(model.ys.mu)


def worth(model: o, row: ROW) -> bool:
  "True if this batch looks worth the panel's time."
  guess = predict(model, row)
  # step3's half-up reading: the panel awards whole numbers, so
  # 5.5 is a 6 and goes.  A `-` goal would want the other side.
  score = step3._half_up(guess)
  return score >= BAR if model.goal == 1 else score <= BAR


#-- prototypes ---------------------------------------------
# PROTO = o(mids, ys): MIDS is a running centroid over the lab
# readings, one Num or Sym per x column; YS is a running Num over
# the scores of the batches folded into it.
def _proto(model: o, row: ROW) -> o:
  "A new prototype, holding this one batch."
  p = o(mids={c.at: ezr.Col(c.txt, c.at) for c in model.tbl.x},
        ys=ezr.Num())
  _fold(model, p, row)
  return p


def _fold(model: o, p: o, row: ROW) -> None:
  "Show one batch to a prototype: O(columns), nothing kept."
  for at, col in p.mids.items():
    ezr.add(col, row[at])
  ezr.add(p.ys, row[model.at])


def _center(p: o) -> dict[int, Any]:
  """The prototype as a row-like map, for ezr.xdist.  Cached on
  the prototype and dropped by _fold's next call via `n`: the
  count tells us whether the cache is stale."""
  if p.get("_at_n") != p.ys.n:
    p._mids = {at: ezr.mid(c) for at, c in p.mids.items()}
    p._at_n = p.ys.n
  return p._mids


def _nearest(model: o, row: ROW, k: int) -> list[tuple[float, o]]:
  "The K prototypes closest to ROW over the lab readings."
  tbl = model.tbl
  out = [(ezr.xdist(tbl, row, _center(p)), p) for p in model.protos]
  if len(out) > k:
    out.sort(key=lambda z: z[0])
    out = out[:k]
  return out


#-- demo ---------------------------------------------------
def _demo(file: str) -> None:
  "Learn FILE's first half one batch at a time, score the rest."
  import random
  import time
  rows = list(ezr.csv(file))
  head, data = step1._split(rows)
  random.seed(ezr.the.Seed)
  data = random.sample(data, len(data))
  n = len(data) // 2
  train, test = data[:n], data[n:]
  at = ezr.Tbl([head]).y[0].at

  t0 = time.time()
  model = start(head)
  print("\n# sharpening, as the season comes in")
  print(f"  {'seen':>6} {'err':>8} {'hits':>7} {'worth':>7}")
  for i, row in enumerate(train, 1):
    learn(model, row)
    if i % 100 == 0 or i == len(train):
      err: Any = ezr.Num()
      hits = sent = 0
      for r in test:
        g = predict(model, r)
        ezr.add(err, abs(g - r[at]))
        hits += step3._half_up(g) == step3._half_up(r[at])
        sent += worth(model, r)
      print(f"  {i:>6} {ezr.say(err.mu):>8} "
            f"{ezr.say(100*hits/len(test)):>6}% {sent:>7}")
  print(f"  {len(model.protos)} prototypes, "
        f"{ezr.say(time.time()-t0)} secs")

  print("\n# the kinds the season settled on, best first")
  print(f"  {'n':>5} {'expect':>8}   typical lab sheet")
  for p in sorted(model.protos, key=lambda z: -z.ys.mu):
    labs = ", ".join(f"{c.txt}={ezr.say(ezr.mid(c))}"
                     for c in p.mids.values())
    print(f"  {p.ys.n:>5} {ezr.say(p.ys.mu):>8}   {labs}")


if __name__ == "__main__":
  import sys
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
