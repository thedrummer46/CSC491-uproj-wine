#!/usr/bin/env python3 -B
"""
step2.py: the winemaker's next two questions.

  guess(train, row) -> the score the panel will probably give one batch
  kinds(train)      -> [(group_rows, expected_quality), ...]

`train` and `row` keep step1's shapes: `train` is [header, *numeric_rows]
and `row` is one of those numeric rows (its goal cells may be missing).

How this works, and why:

* The header already says which column the panel fills in: the one
  ending in "+" ("Quality+").  That is what we predict.  Any *other*
  goal column ("Alcohol-") is a lab reading -- it comes off the same
  lab sheet as the acids and the sulphites -- so we rewrite its name
  to drop the "-" and let ezr treat it as an input.  After that
  rewrite, `ydist` over the single remaining goal is a monotone
  restatement of Quality, so ezr's own `tree` becomes a regression
  tree on Quality, and `cut` is already choosing the split that makes
  both sides as score-pure as it can.

* `guess` bags TREES of those trees over bootstrap samples and
  averages the Quality mean of the leaf each tree drops the row into.
  Bagging costs little and takes the edge off the single-tree jumps.
  The model is built once and cached on the identity of `train`, so
  320 calls with the same train rows pay for one fit (a few seconds
  at 320x12; the 90s budget is never in danger).

* `kinds` grows one deliberately shallow tree over all the train rows
  and reports its leaves: each leaf is a "kind" of wine described by
  plain lab thresholds, and its mean Quality is what to expect from
  that kind.  Leaf size is raised until there are at most KINDS_MAX
  of them, because "a few kinds" is the request.

Rows whose Quality cell is missing cannot teach us anything about
Quality, so they are dropped from training and from the kinds.
"""
# pylint: disable=invalid-name,protected-access

from contextlib import contextmanager
from typing import Any, Iterator
import random

import ezr
from ezr import Tbl, leaf, leafs, o, say, the, tree
import step1

type ATOM = ezr.ATOM
type ROW = ezr.ROW
type ROWS = ezr.ROWS

_split = step1._split          # header off the top; reuse step1's

#-- knobs --------------------------------------------------
TREES = 6               # bagged trees behind every guess
KINDS_MAX = 7           # "a few kinds" means at most this many
KINDS_FRAC = 0.08       # ...each holding at least this fraction


#-- small helpers ------------------------------------------
@contextmanager
def _opts(**kw: Any) -> Iterator[None]:
  "Poke ezr's options, then always put them back."
  old = {k: the[k] for k in kw}
  the.update(kw)
  try: yield
  finally: the.update(old)


def _known(row: ROW, at: int) -> bool:
  "Does ROW have a real number in column AT?"
  v = row[at] if at < len(row) else "?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _mean(rows: ROWS, at: int, default: float = 0.0) -> float:
  "Mean of column AT over ROWS; DEFAULT if nothing is known."
  vs = [row[at] for row in rows if _known(row, at)]
  return sum(vs) / len(vs) if vs else default


#-- reading the header -------------------------------------
def _target(names: list[str]) -> int:
  """Which column does the panel fill in?

  Prefer a maximized goal that says "quality"; else any maximized
  goal; else any goal at all; else the last column.
  """
  goals = [at for at, s in enumerate(names) if s and s[-1] in "+-!"]
  for at in goals:
    if names[at][-1] == "+" and "quality" in names[at].lower():
      return at
  for at in goals:
    if names[at][-1] == "+": return at
  return goals[0] if goals else max(0, len(names) - 1)


def _names(names: list[str], at: int) -> list[str]:
  "AT stays the one goal.  Other goals become lab readings."
  out = []
  for i, s in enumerate(names):
    if i == at:
      out.append(s if s and s[-1] == "+" else s.rstrip("+-!") + "+")
    elif s and s[-1] in "+-!":
      s = s[:-1] or "X"                 # ""  -> X, i.e. skip it
      out.append(s if s[0].isupper() else s[0].upper() + s[1:])
    else:
      out.append(s)
  return out


def _table(train: ROWS) -> tuple[Any, int, ROWS, float]:
  "A Tbl with one goal (the panel's score) and everything else as x."
  names, data = _split(train)
  if not names: return None, 0, [], 0.0
  at = _target(names)
  rows = [row for row in data if _known(row, at)]
  if not rows: return None, at, [], 0.0
  mu = _mean(rows, at)
  return Tbl([_names(names, at)] + rows), at, rows, mu


#-- question 3: the score, before the panel sits -----------
def _score(node: Any, at: int, mu: float) -> Any:
  "Tag every leaf with the mean score of the rows that landed there."
  for lf in leafs(node): lf.q = _mean(lf.rows, at, mu)
  return node


def _model(train: ROWS) -> Any:
  "Fit the bag of trees.  Called once per set of train rows."
  tbl, at, rows, mu = _table(train)
  if tbl is None or len(rows) < 2 * the.Leaf:
    return o(at=at, mu=mu, trees=[])
  rnd = random.Random(the.Seed)      # our own stream: leave `random` be
  trees = []
  for _ in range(TREES):
    bag = [rnd.choice(tbl.rows) for _ in tbl.rows]
    trees.append(_score(tbl, tree(tbl, bag), at, mu))
  return o(at=at, mu=mu, trees=trees)


_CACHE: dict[int, tuple[ROWS, Any]] = {}


def _cached(train: ROWS) -> Any:
  "One fit per train set.  We hold TRAIN, so its id cannot be reused."
  hit = _CACHE.get(id(train))
  if hit and hit[0] is train: return hit[1]
  model = _model(train)
  if len(_CACHE) > 4: _CACHE.clear()
  _CACHE[id(train)] = (train, model)
  return model


def guess(train: ROWS, row: ROW) -> float:
  """Predicted Quality+ for ROW, learned from TRAIN only.

  ROW's own goal cells are never read: the trees only ever test the
  lab readings, so a brand new, unjudged batch scores just fine.
  """
  model = _cached(train)
  if not model.trees: return float(model.mu)
  return sum(leaf(t, row).q for t in model.trees) / len(model.trees)


#-- question 4: a few kinds of wine ------------------------
def _kinds(train: ROWS) -> tuple[Any, Any, int, float]:
  "The shallow tree behind `kinds` (kept apart so the demo can show it)."
  tbl, at, rows, mu = _table(train)
  if tbl is None: return None, None, at, mu
  big = max(the.Leaf, int(KINDS_FRAC * len(rows)))
  node = None
  for _ in range(8):
    with _opts(Leaf=big):
      node = tree(tbl, tbl.rows)
    if len(leafs(node)) <= KINDS_MAX: break
    big *= 2                          # too many kinds: ask for fewer
  return tbl, _score(node, at, mu), at, mu


def kinds(train: ROWS) -> list[tuple[ROWS, float]]:
  """Group the batches, best kind first.

  Each pair is (the rows of that kind, the score to expect from it).
  The rows are the caller's own row objects, so they can be matched
  back to source; batches with no panel score are left out.
  """
  _, node, _, _ = _kinds(train)
  if node is None: return []
  out = [(lf.rows, lf.q) for lf in leafs(node)]
  return sorted(out, key=lambda z: -z[1])


#-- demo ---------------------------------------------------
def _report(rows: ROWS) -> None:
  "Split in half, guess the held-out scores, then show the kinds."
  names, data = _split(rows)
  at = _target(names)
  shuffled = random.sample(data, len(data))
  n = len(shuffled) // 2
  train = [names] + shuffled[:n]
  test = [r for r in shuffled[n:] if _known(r, at)]

  errs, flat = [], []
  mu = _mean(shuffled[:n], at)
  for row in test:
    errs.append(abs(guess(train, row) - row[at]))
    flat.append(abs(mu - row[at]))          # the straw man: one number
  if errs:
    print(f"\n# {names[at]}: {len(test)} held-out batches")
    print(f"  guess  mae : {say(sum(errs)/len(errs), 3)}")
    print(f"  always-{say(mu,2)} mae : {say(sum(flat)/len(flat), 3)}")
    close = sum(e <= 0.5 for e in errs) / len(errs)
    print(f"  within 0.5 : {say(100*close)}%")

  tbl, node, _, _ = _kinds(train)
  if node is not None:
    print(f"\n# kinds of wine (ydist on {names[at]} alone)")
    ezr.show(tbl, node)
  print("\n# what to expect from each kind")
  for group, q in kinds(train):
    print(f"  {len(group):>5} batches : {say(q, 2)}")


def main(args: list[str]) -> None:
  "Read a CSV (default: ezr's -File) and answer both questions."
  rows = list(ezr.csv(args[0] if args else the.File))
  random.seed(the.Seed)
  _report(rows)


if __name__ == "__main__":
  import sys
  main(sys.argv[1:])
