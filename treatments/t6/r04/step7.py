#!/usr/bin/env python3 -B
"""
step7.py: two plain-words explanations for the winemaker, built
on ezr.py and steps 1-6.

  "This batch was flagged as poor.  Explain why in words my
   cellar staff will understand."
      -> explain(train, row)

  "If a buyer asks why we rated this batch premium, give me a
   short reason I can defend."
      -> explain(train, row), again -- the same machinery read
         from the other side

Rows arrive as a list of lists: row[0] is the header of column
names (a name ending in `+` is a goal to maximize, `-` a goal to
minimize, anything else is a lab reading), and the rest are
numbers.  TRAIN's goals are filled in; ROW is a batch we are
explaining.

Three functions:

  verdict(train, row) -> 'good' or 'poor'
  why(train, row)     -> [(column name, operator, number), ...]
  explain(train, row) -> one or two plain sentences

`verdict` -- the call being explained
-------------------------------------
Nothing new is fitted here.  step2 already predicts a batch's
Quality+ by walking its lab sheet down a regression tree and
reading the mean score of the leaf it lands in, and step3 already
decided how a number is read as a score: half-up, the way a panel
awards whole numbers.  step4 set the bar at 6.  So verdict is
exactly those three, composed: `good` when step2.guess reads 6 or
better.  (A `-` goal would want the other side of the bar, as in
step4.worth, so the direction is taken from the column, not
assumed.)

Explaining a *prediction* and not the true score is the point: the
staff want to know why the model flagged this batch, and the buyer
wants a reason that was available before the panel sat.

`why` -- the reason, as conditions
----------------------------------
The tree that made the call already is the reason.  Walking ROW
down it, every node it passes asks one question about one lab
reading -- `Volatileacidity <= 0.52`, say -- and the conjunction
of those answers is precisely the group of past batches the guess
was averaged over.  So `why` reads the path, not a new model: that
is why its conditions are the ones that actually drove the number.

A path is too long to say out loud, though, and much of it is
scaffolding (a split near the root that barely moved this batch).
So the path is then shortened, which is where the "mostly share
ROW's verdict" requirement does its work.  For a candidate set of
conditions we count the train batches that satisfy all of them and
ask what share of those batches carry ROW's own verdict -- by
their *true* Quality+, read at the same bar.  A condition is
dropped only when the shortened set still holds a majority
(MOSTLY) and does not give up more than SLACK of what it had.
Conditions are dropped worst-first until no drop is safe, aiming
for at most MAX_CONDS.  Brevity never wins over the majority: if
the only honest reason needs four conditions, four come back.

Two wrinkles, both from ezr's own split semantics.  A numeric
split sends unknowns down the `no` branch, so that branch's
condition is written `>` and an unknown reading cannot satisfy it;
a condition that does not hold for ROW is therefore dropped before
`why` returns, since every returned condition must hold for ROW.
And a symbolic split (`=`) cannot be written with the four
operators asked for, so such a step is left out of the path --
this CSV has none, but ezr allows them.

If the path cannot reach a majority (a leaf whose mean rounds one
way while most of its rows went the other), `why` grows the
reason instead of shrinking it: it tries ezr.candidates' own cuts
on the lab readings, keeping whichever extra condition holds for
ROW and most improves the share.  Same grain as the tree, so the
reason stays in the tree's vocabulary.

Only lab readings are ever named.  As in step6, the table is seen
through step2._quality_only, so Quality+ is the one goal and
Alcohol- is demoted to an ordinary reading: it can appear in a
reason, but it is never mistaken for the score we are explaining.
No reason is ever "Quality+ is low".

`explain` -- the sentences
--------------------------
The verdict, the expected score against the bar, the conditions in
words ('at or below', 'above'), and the count that makes it
defensible: of the past batches matching this reason, how many
were called the same way.  The count is recomputed from the
conditions `explain` actually prints, so the number in the
sentence is a claim about the sentence, not about some longer
reason we trimmed.

Cost
----
A reason depends on the leaf, not the batch, so reasons are cached
per leaf: 320 test batches share a few dozen leaves, and each
cached reason costs a handful of passes over the ~160 train rows.
verdict is step2's cached tree plus a tree walk.  The whole split
runs in well under a second; the 90 is not in danger.
"""
from typing import Any

import ezr
import step1  # noqa: F401  (imported for the winemaker's step 1)
import step2
import step3
import step4  # noqa: F401  (imported for the winemaker's step 4)
import step5  # noqa: F401  (imported for the winemaker's step 5)
import step6
from ezr import ROW, ROWS, o

# The panel's bar, as step4 and step6 read it: a batch is good
# when its score reads 6 or better, half-up.
BAR = step6.BAR

# "Mostly share ROW's verdict": what share of the matching train
# batches must agree before a set of conditions may be called the
# reason.  A majority, with a little room above half.
MOSTLY = 0.6

# How many conditions is "short"?  A target, not a cap: we would
# rather say four true things than three misleading ones.
MAX_CONDS = 3

# How much agreement a drop may cost once we are already short
# enough.  Dropping a condition widens the group, so the share
# usually wobbles; this allows wobble, not collapse.
SLACK = 0.05

# A reason has to describe more than a handful of past batches
# before we quote its hit rate at a buyer.
MIN_SUPPORT = 2 * step6.LEAF

# The four operators, said out loud.
WORDS = {"<": "below", "<=": "at or below",
         ">": "above", ">=": "at or above"}

# One train set at a time, as step2 and step3 do it: the tree, the
# one-goal view, the train rows with their true verdicts, and the
# reasons worked out so far (keyed by leaf, since every batch in a
# leaf has the same reason).
_cache: dict[int, Any] = {}


def verdict(train: ROWS, row: ROW) -> str:
  "'good' if this batch's predicted Quality+ reads 6 or more."
  st = _state(train)
  if st is None:
    return "poor"
  return "good" if _good(step2.guess(train, row), st.high) else "poor"


def why(train: ROWS, row: ROW) -> list[tuple[str, str, float]]:
  """The conditions behind ROW's verdict, most telling first.

  Every condition holds for ROW, names a lab reading (never a
  goal), and the train batches meeting all of them mostly carry
  ROW's verdict."""
  st = _state(train)
  if st is None:
    return []
  want = verdict(train, row) == "good"
  node = ezr.leaf(st.node, row)
  key = (id(node), want)
  if key not in st.why:
    st.why[key] = _reason(st, node, row, want)
  # Every returned condition must hold for ROW.  The cached
  # reason was worked out for this leaf, and an unknown reading
  # can fail a `>` step that the leaf itself allowed.
  return [(st.head[at], op, v) for at, op, v in st.why[key]
          if _holds(row, (at, op, v))]


def explain(train: ROWS, row: ROW) -> str:
  "The verdict and its reason, in one or two plain sentences."
  st = _state(train)
  said = verdict(train, row)
  if st is None:
    return f"We read this batch as {said}, but we have no past "\
           "batches to explain it with."
  guess = step2.guess(train, row)
  out = (f"We read this batch as {said}: its lab sheet puts the "
         f"score at about {ezr.say(guess, 1)}, against the "
         f"panel's bar of {BAR}.")
  shown = why(train, row)
  if not shown:
    return (out + f" There is no one reading to point at -- the "
            f"whole lab sheet just reads like our {said} batches.")
  conds = [(st.head.index(name), op, v) for name, op, v in shown]
  share, hit = _share(st, conds, said == "good")
  agree = round(share * hit)
  return (out + f" The reason is that {_clause(shown)}: of the "
          f"{hit} past batches that match, {agree} "
          f"({ezr.say(100 * share, 0)}%) were {said} too.")


#-- the reason ---------------------------------------------
def _reason(st: o, node: Any, row: ROW,
            want: bool) -> list[tuple[int, str, float]]:
  """The conditions for one leaf: the tree's own path, shortened
  while it keeps its majority, or lengthened if it never had
  one."""
  conds = _merge(_path(st, row))
  conds, share = _shrink(st, conds, want)
  if share < MOSTLY:
    conds, share = _grow(st, conds, row, want, share)
  return conds


def _path(st: o, row: ROW) -> list[tuple[int, str, float]]:
  """The questions the tree asked on ROW's way down.

  A `yes` branch means `<= v`; a `no` branch means `> v` (which
  is also how ezr sends unknowns, so `>` is the honest reading of
  it).  Symbolic splits ask `= v`, which none of the four allowed
  operators can say, so they are skipped."""
  out: list[tuple[int, str, float]] = []
  node = st.node
  while node.kids:
    yes = node.go(row)
    if type(st.view.cols[node.at]) is not ezr.Sym:
      out.append((node.at, "<=" if yes else ">", node.v))
    node = node.kids[0 if yes else 1]
  return out


def _merge(conds: list[tuple[int, str, float]]
           ) -> list[tuple[int, str, float]]:
  """One condition per column per direction, the tightest.

  A path can ask about one reading twice (`Alcohol_ > 9.5` then
  `Alcohol_ > 10.4`); only the tighter bound says anything.
  Order is kept: the root's question comes first."""
  best: dict[tuple[int, str], float] = {}
  order: list[tuple[int, str]] = []
  for at, op, v in conds:
    key = (at, op)
    if key not in best:
      best[key], _ = v, order.append(key)
    else:
      best[key] = min(best[key], v) if op == "<=" \
                  else max(best[key], v)
  return [(at, op, best[(at, op)]) for at, op in order]


def _shrink(st: o, conds: list[tuple[int, str, float]],
            want: bool) -> tuple[list[tuple[int, str, float]], float]:
  """Drop conditions while the rest keep ROW's verdict.

  Worst-first: at each step we drop whichever condition leaves
  the highest agreement.  A drop needs a majority (MOSTLY), and
  once we are already short enough it must not cost more than
  SLACK.  If no drop is safe we stop, even above MAX_CONDS: the
  majority is the promise, brevity is only the preference."""
  keep = list(conds)
  if not keep:
    return keep, 0.0
  share = _share(st, keep, want)[0]
  while len(keep) > 1:
    best = None
    for i in range(len(keep)):
      less = keep[:i] + keep[i+1:]
      got, hit = _share(st, less, want)
      if hit and (best is None or got > best[0]):
        best = (got, i)
    if best is None:
      break
    got, i = best
    long = len(keep) > MAX_CONDS
    if got >= MOSTLY and (long or got >= share - SLACK):
      keep.pop(i)
      share = got
    else:
      break
  return keep, share


def _grow(st: o, conds: list[tuple[int, str, float]], row: ROW,
          want: bool,
          share: float) -> tuple[list[tuple[int, str, float]], float]:
  """Add conditions until the reason holds a majority.

  Only reached when the leaf's own path never had one.  The cuts
  tried are ezr.candidates' -- the tree's own grain -- over the
  lab readings, and a cut only counts if it holds for ROW and
  still leaves MIN_SUPPORT batches to quote."""
  out = list(conds)
  while len(out) < MAX_CONDS and share < MOSTLY:
    rows = [r for r in st.rows if _all(r, out)]
    if len(rows) < MIN_SUPPORT:
      break
    best = None
    for col in st.view.x:
      for v in _tries(col, rows):
        for op in ("<=", ">"):
          cond = (col.at, op, v)
          if not _holds(row, cond):
            continue
          got, hit = _share(st, out + [cond], want)
          if hit >= MIN_SUPPORT and (best is None or got > best[0]):
            best = (got, cond)
    if best is None or best[0] <= share + 1e-9:
      break               # nothing left to add that helps
    share, cond = best
    out.append(cond)
  return out, share


def _tries(col: Any, rows: ROWS) -> list[float]:
  "The cut values ezr.tree would try on COL, over ROWS."
  if type(col) is ezr.Sym:
    return []             # `= v` is not one of our operators
  old, ezr.the.Cuts = ezr.the.Cuts, step6.CUTS
  try:
    return [v for v, _ in ezr.candidates(col, rows)]
  finally:
    ezr.the.Cuts = old


#-- do the past batches agree? -----------------------------
def _share(st: o, conds: list[tuple[int, str, float]],
           want: bool) -> tuple[float, int]:
  """Of the train batches meeting every condition, what share
  carry the verdict we are explaining?  Also how many matched."""
  hit = agree = 0
  for row, good in zip(st.rows, st.labs):
    if _all(row, conds):
      hit += 1
      agree += good == want
  return (agree / hit if hit else 0.0), hit


def _all(row: ROW, conds: list[tuple[int, str, float]]) -> bool:
  "Does ROW meet every condition?"
  return all(_holds(row, c) for c in conds)


def _holds(row: ROW, cond: tuple[int, str, float]) -> bool:
  "Does one condition hold for ROW?  Unknown readings do not."
  at, op, v = cond
  x = row[at]
  if x == "?":
    return False          # we cannot claim anything about it
  if op == "<=": return x <= v
  if op == "<":  return x < v
  if op == ">=": return x >= v
  return x > v


#-- plain words --------------------------------------------
def _clause(conds: list[tuple[str, str, float]]) -> str:
  "The conditions as something a cellar hand would say."
  says = [f"{_plain(name)} is {WORDS[op]} {ezr.say(v, 3)}"
          for name, op, v in conds]
  if len(says) == 1:
    return says[0]
  return ", ".join(says[:-1]) + " and " + says[-1]


def _plain(name: str) -> str:
  "A column name without ezr's role marker on the end."
  return name[:-1] if name[-1] in "+-!_" else name


#-- state --------------------------------------------------
def _state(train: ROWS) -> o | None:
  "Everything we need about TRAIN, worked out once."
  key = id(train)
  if key not in _cache:
    _cache.clear()        # one train set at a time, as step2
    _cache[key] = _build(train)
  return _cache[key]


def _build(train: ROWS) -> o | None:
  "step2's tree, step6's one-goal view, and the true verdicts."
  head, data = step1._split(train)
  model = step2._model(train)
  view = step6._view(head, data) if data else None
  if model is None or view is None:
    return None
  tbl, node = model
  if not tbl.y:
    return None
  at, high = tbl.y[0].at, tbl.y[0].goal == 1
  rows = [r for r in tbl.rows if r[at] != "?"]
  return o(head=head, tbl=tbl, node=node, view=view,
           at=at, high=high, rows=rows,
           labs=[_good(r[at], high) for r in rows], why={})


def _good(score: float, high: bool) -> bool:
  """Does this score read as good?  step3's half-up reading at
  step4's bar, and the goal's own direction: a `-` goal would
  want to be under the bar, not over it."""
  read = step3._half_up(score)
  return read >= BAR if high else read <= BAR


#-- demo ---------------------------------------------------
def _demo(file: str) -> None:
  "Split FILE in half, then explain the held-out batches."
  import random
  import time
  rows = list(ezr.csv(file))
  head, data = step1._split(rows)
  random.seed(ezr.the.Seed)
  data = random.sample(data, len(data))
  n = len(data) // 2
  train, test = [head] + data[:n], data[n:]
  st = _state(train)
  at, high = st.at, st.high

  t0 = time.time()
  calls = {"good": 0, "poor": 0}
  right = 0
  sizes: Any = ezr.Num()
  honest = 0
  for row in test:
    said = verdict(train, row)
    calls[said] += 1
    right += said == ("good" if _good(row[at], high) else "poor")
    reason = why(train, row)
    ezr.add(sizes, len(reason))
    conds = [(head.index(nm), op, v) for nm, op, v in reason]
    share, _ = _share(st, conds, said == "good")
    honest += bool(reason) and share >= MOSTLY
  print(f"\n# {len(test)} unseen batches "
        f"({ezr.say(time.time()-t0)} secs)")
  print(f"  called {calls['good']} good, {calls['poor']} poor")
  print(f"  the call matched the panel {ezr.say(100*right/len(test))}"
        "% of the time")
  print(f"  reasons: {ezr.say(sizes.mu)} conditions on average, "
        f"{honest} of {len(test)} with a clear majority")

  print("\n# a few, in words")
  for row in test[:3] + [min(test, key=lambda r: r[at]),
                         max(test, key=lambda r: r[at])]:
    print(f"\n  panel said {ezr.say(row[at])}")
    print("  " + explain(train, row))
    for name, op, v in why(train, row):
      print(f"    {name:<16} {op:<3} {ezr.say(v, 3)}")


if __name__ == "__main__":
  import sys
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
