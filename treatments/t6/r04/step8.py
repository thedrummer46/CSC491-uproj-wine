#!/usr/bin/env python3 -B
"""
step8.py: two recipes for the winemaker, built on ezr.py and
steps 1-7.

  "This batch is heading for a poor score.  What's the smallest
   change to its chemistry that would lift it?"
      -> fix(train, row)

  "If we can only adjust sulphates and acidity, how should we
   change them to move this batch up a grade?"
      -> fix(train, row, only=["Sulphates", "Fixedacidity",
                               "Volatileacidity", "Citricacid"])

Rows arrive as a list of lists: row[0] is the header of column
names (a name ending in `+` is a goal to maximize, `-` a goal to
minimize, anything else is a lab reading), and the rest are
numbers.  TRAIN's goals are filled in; ROW is the batch we are
trying to lift.  The answer is a dict: lab reading -> the value to
change it to.  A reading the batch should leave alone is simply
absent, so an empty dict means "we cannot see a change that
helps".

Steps 2-7 all read one model: a regression tree over the lab
readings whose leaf mean is the predicted Quality+, with 6 as the
panel's bar (step4) read half-up (step3).  step7 explained a
verdict by the path ROW took down that tree.  This step runs the
same path *backwards*.

Why the tree, and not a search over the chemistry
-------------------------------------------------
A tree's leaves partition the lab readings into boxes, and every
box carries a predicted score.  So "what change would lift this
batch" has an exact answer inside this model: move ROW into a
better box.  Each leaf of ezr's tree is the conjunction of the
splits above it (step7._path reads them), so a target leaf hands
us its box for free -- `Sulphates > 0.64`, `Alcohol_ > 10.4`, and
so on -- and the change needed is just the readings where ROW sits
outside that box.  No gradient, no sampling, no second model.

That also makes "smallest" honest rather than hopeful.  We are not
minimizing over the real chemistry, which we cannot see; we are
minimizing over the moves this model can actually vouch for.  Any
other recipe would be a number the model has no batches behind.

What "smallest" means
---------------------
Readings are measured in wildly different units -- TotalS02 in
tens, PH in tenths -- so counting raw units would call a PH change
free and an SO2 change ruinous.  ezr.norm already solves this: it
maps a value onto 0..1 against the column's own spread, and
ezr.gap/ezr.xdist are distances in exactly that scale.  So a
candidate's cost is ezr.xdist between ROW and the fixed row, over
the lab readings: the same metric step5's acquisition steers by,
and step4's prototypes group by.  Cheapest wins, and among equal
costs, fewer readings touched wins -- a two-dial change is easier
in a cellar than a four-dial one, even at the same distance.

Each changed reading is moved just past the box's edge and no
further: a `> v` split is met at v plus a hair, a `<= v` split at
v exactly.  Landing deep inside the box would cost more distance
for the same prediction.  The hair is scaled to the column's own
spread (EDGE of a standard deviation), so it survives the float
comparison without being a change anybody has to measure.

Which leaves count as "better"
------------------------------
A target leaf must clear two tests.  First it must actually lift
the batch: its mean reads at or above the bar half-up, i.e.
step7.verdict on the fixed row comes back 'good' -- the same
reading of a number every earlier step used.  Second it must be
worth quoting: at least MIN_SUPPORT past batches in the leaf, and
most of them (step7.MOSTLY) truly good by their own panel scores.
A leaf of three rows whose mean squeaks over 6 is noise, and
recommending chemistry off it would be the dishonest version of
this answer.  Leaves are tried best-mean-first, but every one that
clears both tests is costed, because a slightly weaker leaf can
sit much closer to ROW -- and the winemaker asked for the smallest
change, not the highest ceiling.

`only` -- when just two dials turn
----------------------------------
With ONLY set, a target leaf is admissible only if every reading
ROW must change to enter it is in ONLY; a box needing an untouchable
dial is skipped, not approximated.  Returning a partial move into a
box would be the one truly misleading answer available here: it is
chemistry the model does not predict will lift anything.

Goal columns are never returned, with or without ONLY.  As in
steps 6 and 7 the table is seen through step2._quality_only, so
Quality+ is the one goal and Alcohol- is demoted to an ordinary
reading -- the winemaker *can* dial alcohol, so it may appear in a
recipe; it just is not mistaken for the score.  A name in ONLY that
is a goal, or not a column at all, is ignored (and if ONLY leaves
nothing adjustable, the answer is an empty dict).

Honest about what this is
-------------------------
This is the model's advice, not a promise from the vineyard.  It
says: past batches with these readings scored well, so moving
yours there is predicted to lift it.  The tree is grown on the lab
readings only, so it carries correlation, not mechanism; `fix`
reports the smallest move it can support and nothing about how to
achieve it in a tank.

Cost
----
A recipe depends on ROW's position, not on its leaf, so each call
costs one pass over the tree's leaves: for each, read its box
(step7._path-style, from a child-to-parent map built once), then
one ezr.xdist over the lab readings.  Leaf boxes and leaf quality
are computed once per train set and cached, as step2 and step7
cache theirs.  With a few dozen leaves and 50 batches that is a
few thousand distance calls over 9 readings -- milliseconds, on
top of step2's one tree build.  The 90 seconds are not in danger.
"""
from typing import Any

import ezr
import step1  # noqa: F401  (imported for the winemaker's step 1)
import step2
import step3  # noqa: F401  (imported for the winemaker's step 3)
import step4  # noqa: F401  (imported for the winemaker's step 4)
import step5  # noqa: F401  (imported for the winemaker's step 5)
import step6
import step7
from ezr import COL, NODE, ROW, ROWS, TBL, o

# The panel's bar, as steps 4, 6 and 7 read it.
BAR = step7.BAR

# A target leaf must describe more than a handful of past
# batches, and most of them must really have been good.  Same
# numbers step7 demanded of a reason it would quote at a buyer.
MIN_SUPPORT = step7.MIN_SUPPORT
MOSTLY = step7.MOSTLY

# How far past a `> v` edge to step: a fraction of the column's
# own standard deviation, so the move clears the comparison
# without being a change anyone could measure.  Scaled per
# column, never a bare epsilon on a raw unit.
EDGE = 0.01

# Two changes at the same cost: prefer the one that turns fewer
# dials.  TIE is how close "the same cost" is, in ezr.xdist units
# (which run 0..1 over the whole lab sheet).
TIE = 0.02

# One train set at a time, as step2, step3 and step7 do it.
_cache: dict[int, Any] = {}


def fix(train: ROWS, row: ROW,
        only: list[str] | None = None) -> dict[str, Any]:
  """The smallest change to ROW's chemistry predicted to lift its
  Quality+.

  Maps lab-reading name -> new value; readings to leave alone are
  absent, and an empty dict means no change we can vouch for.
  With ONLY, no reading outside ONLY is ever changed.  Goal
  columns are never returned."""
  st = _state(train)
  if st is None:
    return {}
  dials = _dials(st, only)
  if not dials:
    return {}               # nothing we are allowed to turn
  best = None
  for box, _ in st.targets:
    moved = _move(st, row, box, dials)
    if moved is None:
      continue              # needs a dial we may not turn
    fixed, changes = moved
    if not changes:
      continue              # ROW is already in this box
    if step7.verdict(train, fixed) != "good":
      continue              # the model does not call it lifted
    cost = ezr.xdist(st.view, row, fixed)
    if best is None or _cheaper(cost, len(changes), best):
      best = (cost, len(changes), changes)
  if best is None:
    return {}
  return {st.view.names[at]: v for at, v in best[2].items()}


#-- which dials may we turn? -------------------------------
def _dials(st: o, only: list[str] | None) -> dict[int, COL]:
  """The lab readings we are allowed to change, by column index.

  Goals are never adjustable: Quality+ is the thing we are
  lifting, and a name in ONLY that is a goal (or not a column at
  all) is simply ignored.  Alcohol- is a reading here -- step2's
  one-goal view demoted it -- so the winemaker may dial it."""
  xs = {c.at: c for c in st.view.x}
  if only is None:
    return xs
  want = {str(s) for s in only}
  out = {}
  for at, col in xs.items():
    # Match on the header's own spelling, and on the plain name
    # (step7._plain), so 'Alcohol' finds the demoted 'Alcohol_'.
    if col.txt in want or step7._plain(col.txt) in want:
      out[at] = col
  return out


#-- moving one batch into one box --------------------------
def _move(st: o, row: ROW, box: dict[tuple[int, str], float],
          dials: dict[int, COL]
          ) -> tuple[ROW, dict[int, Any]] | None:
  """ROW, nudged just inside BOX, and the readings that moved.

  None when the move needs a dial we may not turn.  Each changed
  reading stops at the box's edge: `<= v` lands on v, `> v` lands
  a hair above it, since anywhere deeper costs more distance for
  the same prediction."""
  fixed = list(row)
  changes: dict[int, Any] = {}
  for (at, op), v in box.items():
    x = fixed[at]
    if x != "?" and (x <= v if op == "<=" else x > v):
      continue              # already satisfied: nothing to do
    if at not in dials:
      return None           # this box is out of reach
    fixed[at] = v if op == "<=" else v + _hair(st, at)
    changes[at] = fixed[at]
  return fixed, changes


def _hair(st: o, at: int) -> float:
  """How far past a `> v` edge to step.

  A slice of the column's own spread, so the step clears the
  comparison on any scale.  A flat column (no spread) still needs
  to clear it, hence the floor."""
  sd = ezr.div(st.view.cols[at])
  return max(EDGE * sd, 1e-9)


def _cheaper(cost: float, n: int, best: tuple[float, int, Any]
             ) -> bool:
  """Is this change better than the best so far?  Cheaper wins;
  within TIE of the same cost, fewer dials turned wins."""
  was, wasN = best[0], best[1]
  if cost < was - TIE:
    return True
  if cost > was + TIE:
    return False
  return (n, cost) < (wasN, was)


#-- the boxes worth aiming at ------------------------------
def _targets(st: o) -> list[tuple[dict[tuple[int, str], float],
                                  float]]:
  """Every leaf that would count as a lift, best mean first.

  A leaf qualifies when its own mean score reads good at the bar,
  it holds MIN_SUPPORT past batches, and MOSTLY of those batches
  were truly good by their panel scores.  The second and third
  tests are step7's: a leaf too small or too mixed to quote is
  not chemistry we would recommend."""
  out = []
  for node in ezr.leafs(st.node):
    score = step2._score(st.tbl, node)
    if not step7._good(score, st.high):
      continue
    rows = [r for r in node.rows if r[st.at] != "?"]
    if len(rows) < MIN_SUPPORT:
      continue              # too few batches to stand behind
    good = sum(step7._good(r[st.at], st.high) for r in rows)
    if good / len(rows) < MOSTLY:
      continue              # the leaf's own batches disagree
    out.append((_box(st, node), score))
  out.sort(key=lambda z: -z[1] if st.high else z[1])
  return out


def _box(st: o, node: NODE) -> dict[tuple[int, str], float]:
  """The conditions that define one leaf, tightest only.

  step7._path reads a path downwards, for a row we have; here we
  have a leaf and no row, so we climb from it instead, via the
  parent map, and read each step the way step7 does: a `yes`
  child means `<= v`, a `no` child means `> v`.  Then
  step7._merge keeps one bound per column per direction, as a
  path can bound one reading twice."""
  conds = []
  at_node = node
  while at_node in st.up:
    parent, yes = st.up[at_node]
    if type(st.view.cols[parent.at]) is not ezr.Sym:
      conds.append((parent.at, "<=" if yes else ">", parent.v))
    at_node = parent
  conds.reverse()           # root first, as step7 writes them
  return {(at, op): v for at, op, v in step7._merge(conds)}


def _up(node: NODE) -> dict[int, tuple[NODE, bool]]:
  """Child -> (parent, came down the yes branch).

  Keyed by id: a NODE is a dict, so it is not hashable, and two
  leaves can hold equal rows."""
  out: dict[int, tuple[NODE, bool]] = {}
  todo = [node]
  while todo:
    z = todo.pop()
    for i, kid in enumerate(z.kids):
      out[id(kid)] = (z, i == 0)
      todo.append(kid)
  return out


#-- state --------------------------------------------------
class _Up(dict):
  "A parent map that takes NODEs (unhashable) and keys by id."
  __contains__ = lambda self, k: dict.__contains__(self, id(k))
  __getitem__ = lambda self, k: dict.__getitem__(self, id(k))


def _state(train: ROWS) -> o | None:
  "Everything we need about TRAIN, worked out once."
  key = id(train)
  if key not in _cache:
    _cache.clear()          # one train set at a time, as step2
    _cache[key] = _build(train)
  return _cache[key]


def _build(train: ROWS) -> o | None:
  "step2's tree, step6's one-goal view, and the target boxes."
  head, data = step1._split(train)
  model = step2._model(train)
  view = step6._view(head, data) if data else None
  if model is None or view is None:
    return None
  tbl, node = model
  if not tbl.y:
    return None
  st = o(head=head, tbl=tbl, node=node, view=view,
         at=tbl.y[0].at, high=tbl.y[0].goal == 1,
         up=_Up(_up(node)), targets=[])
  st.targets = _targets(st)
  return st


#-- demo ---------------------------------------------------
def _demo(file: str) -> None:
  "Split FILE in half, then prescribe for the poor batches."
  import random
  import time
  rows = list(ezr.csv(file))
  head, data = step1._split(rows)
  random.seed(ezr.the.Seed)
  data = random.sample(data, len(data))
  n = len(data) // 2
  train, test = [head] + data[:n], data[n:]
  st = _state(train)
  at = st.at

  poor = [r for r in test if verdict_is_poor(train, r)][:50]
  print(f"\n# {len(st.targets)} leaves worth aiming at, "
        f"{len(poor)} poor batches to fix")

  t0 = time.time()
  got: Any = ezr.Num()
  dials: Any = ezr.Num()
  lifted = stuck = 0
  for row in poor:
    plan = fix(train, row)
    if not plan:
      stuck += 1
      continue
    lifted += 1
    ezr.add(dials, len(plan))
    fixed = list(row)
    for name, v in plan.items():
      fixed[head.index(name)] = v
    ezr.add(got, step2.guess(train, fixed) - step2.guess(train, row))
  print(f"\n# the smallest change, anywhere in the chemistry "
        f"({ezr.say(time.time()-t0)} secs)")
  print(f"  {lifted} got a recipe, {stuck} had none to give")
  print(f"  {ezr.say(dials.mu)} readings changed on average, "
        f"lifting the guess by {ezr.say(got.mu)}")

  only = ["Sulphates", "Fixedacidity", "Volatileacidity",
          "Citricacid"]
  t0 = time.time()
  few = sum(1 for r in poor if fix(train, r, only))
  print(f"\n# only sulphates and acidity "
        f"({ezr.say(time.time()-t0)} secs)")
  print(f"  {few} of {len(poor)} can be lifted on those dials "
        "alone")

  print("\n# a few recipes, in words")
  for row in poor[:3]:
    print(f"\n  panel said {ezr.say(row[at])}; "
          f"we guess {ezr.say(step2.guess(train, row), 1)}")
    for kind, plan in (("anything", fix(train, row)),
                       ("sulphates+acidity",
                        fix(train, row, only))):
      if not plan:
        print(f"    {kind:<18} no change we can vouch for")
        continue
      says = ", ".join(
        f"{step7._plain(nm)} {ezr.say(row[head.index(nm)], 3)}"
        f" -> {ezr.say(v, 3)}" for nm, v in plan.items())
      print(f"    {kind:<18} {says}")


def verdict_is_poor(train: ROWS, row: ROW) -> bool:
  "The batches this step is for: the ones heading for a poor score."
  return step7.verdict(train, row) == "poor"


if __name__ == "__main__":
  import sys
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
