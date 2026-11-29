#!/usr/bin/env python3 -B
"""
step7.py: two more answers for the winemaker, built on ezr.py
and step2.py.

  "This batch was flagged as poor.  Explain why in words my
   cellar staff will understand."
      -> explain(train, row)  -> one or two plain sentences

  "If a buyer asks why we rated this batch premium, give me a
   short reason I can defend."
      -> verdict(train, row)  -> 'good' or 'poor'
         why(train, row)      -> [(column, op, number), ...]

Rows arrive as lists: train[0] is the header of strings, the
rest are numbers.  `row` is one batch, and only its lab readings
are read -- whatever score it happens to be carrying is ignored,
so these answers are honest about batches the panel has not sat
for yet.

Four decisions shape this file.

1. ONE GOAL, THE SAME ONE AS STEP2.  The verdict is a statement
   about the panel's score, so we reuse step2's answer for it:
   `verdict` is step2's `guess` compared with GOOD.  Nothing is
   re-learned and nothing can drift, so step2's number and
   step7's verdict can never tell different stories -- if step2
   says 6.4, step7 says good.  As in step2, the other goal
   column (Alcohol-) is demoted to a plain lab reading, because
   alcohol IS on the lab sheet and so is fair game both as a
   predictor and as part of a reason a cellar hand can check.

2. EXPLAIN THE VERDICT, NOT THE WINE.  A reason is only any good
   if it explains the call we actually made.  So the rules here
   are grown on the verdict ITSELF: we take copies of the train
   rows with the score cell replaced by 1 (good) or 0 (poor) --
   the verdict step2's model gives that batch -- and build an
   ezr table where that 0/1 column is the only goal.  With one
   maximized goal, ezr's ydist is a monotone restatement of that
   column, so ezr's `tree`, which splits to make ydist tight on
   both sides, is now splitting to make the VERDICT pure on both
   sides.  That is a classification tree, and we get it free.

   The path from the root to a batch's leaf is then already a
   rule in the library's own currency: a handful of tests on lab
   readings, every one of them true of this batch, leading to a
   group of past batches that mostly got the same call.

   No leakage: a tree only tests x columns, so walking a batch
   down it never reads that batch's own score.

3. A RULE THAT HOLDS, AND MOSTLY AGREES.  The raw path can test
   the same reading twice ("alcohol <= 11.6" above "alcohol <=
   10.9"), so first we tighten it: one bound per reading per
   direction, keeping the binding one.  Then we prune greedily,
   dropping any condition we can lose while the matching past
   batches still MOSTLY share the verdict (purity >= MOSTLY) and
   are still numerous enough to be worth quoting (>= MIN_N).
   What is left is ordered by how much each condition is
   carrying -- drop it and watch purity fall -- so the first
   thing the winemaker reads is the main reason.

   Three honest escapes.  A "?" reading cannot be part of a
   condition that holds for this batch, so such conditions are
   dropped and the rest re-checked.  If no pruned path clears
   the bar, we fall back to a single reading cut at its running
   mean, on whichever side this batch sits.  And if even that
   fails, `why` returns [] and `explain` says plainly that no
   short rule covers a batch like this -- better than inventing
   a reason that the next batch will embarrass.

   Only '<=' and '>' ever come back: those are the tests the
   tree itself makes, and a rule should quote the evidence, not
   paraphrase it.  '<' and '>=' are allowed by the contract but
   never needed.

4. WORDS, NOT COLUMN NAMES.  `why` returns header names exactly
   as given (so a caller can match them back to the header),
   but `explain` is for people: names are spelled out ("volatile
   acidity", "pH"), operators become "above" and "at most", and
   every figure quoted -- how many past batches match, what
   share got the same call, what they actually scored -- is a
   real count off the books, not a confidence invented for the
   occasion.

Cost.  One step2 model (shared with step2, cached on the train
rows' identity), one verdict per train row, and one coarse tree:
a second or two in total.  After that, `verdict` is a bag walk
and `why` is a walk down one short tree, with the pruned rule
cached per leaf -- so 320 of each cost about as much as a dozen,
and the whole split lands far inside 90s.  The demo prints the
real figure.
"""
# pylint: disable=bad-indentation,invalid-name
# pylint: disable=multiple-statements,protected-access
# pylint: disable=too-few-public-methods

import random
import sys
import time

import ezr
import step2
from ezr import Num, Tbl, adds, mid, say, tree

#-- knobs --------------------------------------------------
GOOD       = 6     # predicted Quality+ at or above this = good
MOSTLY     = 0.60  # a reason must agree with this share of them
MIN_N      = 10    # ... over at least this many past batches
MAX_CONDS  = 3     # a reason longer than this is not a reason
SLACK      = 0.03  # purity we will trade for a shorter reason
LEAF_SHARE = 16    # rule leaves hold at least n/this rows

#-- words for the staff, not for the header ----------------
PRETTY = {
  "Fixedacidity": "fixed acidity", "Volatileacidity": "volatile acidity",
  "Citricacid": "citric acid", "Residualsugar": "residual sugar",
  "CL": "chloride", "FreeSO2": "free SO2", "TotalS02": "total SO2",
  "Density": "density", "PH": "pH", "Sulphates": "sulphates",
  "Alcohol": "alcohol", "Quality": "quality"}

SAYS = {"<=": "at most", "<": "below", ">": "above", ">=": "at least"}


def pretty(name: str) -> str:
  "Header name -> something a cellar hand says out loud."
  s = name[:-1] if name[-1] in "+-!X" else name
  return PRETTY.get(s, s.lower())


#-- plumbing -----------------------------------------------
def _scored(row: list, at: int) -> bool:
  "Does ROW carry a real panel score?"
  return (at < len(row) and isinstance(row[at], (int, float))
          and not isinstance(row[at], bool))


def _holds(cond: tuple, row: list) -> bool:
  "Is this condition true of ROW?  An unknown reading is not."
  at, op, v = cond
  if at >= len(row): return False
  x = row[at]
  if x == "?" or isinstance(x, str): return False
  return (x <= v if op == "<=" else x > v if op == ">" else
          x <  v if op == "<"  else x >= v)


def _matches(conds: list, row: list) -> bool:
  "Does ROW meet every condition?"
  return all(_holds(c, row) for c in conds)


def _english(name: str, op: str, v) -> str:
  "One condition, in words."
  return f"{pretty(name)} {SAYS[op]} {say(v, 3)}"


#-- the model ----------------------------------------------
class Model:
  """step2's verdicts, plus one tree grown to explain them.

  Keeps no new opinion about the wine: the verdict is step2's,
  and everything here is about saying WHY step2 said it."""

  def __init__(self, train: list[list]) -> None:
    self.names = list(train[0])
    self.m2    = step2._model(train)      # predicted Quality+
    self.at    = at = self.m2.at
    # a batch with no score has no verdict to explain
    rows = [r for r in train[1:] if _scored(r, at)]
    self.cases, copies = [], []
    for r in rows:
      lab = 1 if step2.guess(train, r) >= GOOD - 1e-9 else 0
      self.cases.append((r, lab, r[at]))
      c = list(r); c[at] = lab          # the goal is the VERDICT
      copies.append(c)
    # support a reason needs: generous books, generous floor
    self.minn = max(2, min(MIN_N, len(self.cases) // 10 or 2))
    self.tbl  = Tbl([step2._names(self.names, at)] + copies)
    self.node = None
    if len(copies) >= 2 * max(1, ezr.the.Leaf):
      old = ezr.the.Leaf
      try:                      # big leaves: short, told rules
        ezr.the.Leaf = max(old, len(copies) // LEAF_SHARE)
        self.node = tree(self.tbl, self.tbl.rows)
      finally:
        ezr.the.Leaf = old                   # knob put back
    # one reading cut at its mean: the fallback's candidates
    self.cuts = [(c.at, mid(c)) for c in self.tbl.x
                 if type(c) is Num]
    self.memo = {}                   # rules, cached per leaf

  #-- how a rule actually did, on the books
  def score(self, conds: list, lab: int) -> ezr.o:
    "n matching past batches, what share agree, what they got."
    n = agree = 0
    tot = 0.0
    for row, l, y in self.cases:
      if _matches(conds, row):
        n     += 1
        agree += (l == lab)
        tot   += y
    return ezr.o(n=n, purity=agree/n if n else 0.0,
                 mu=tot/n if n else 0.0)

  def ok(self, s: ezr.o) -> bool:
    "Enough batches, and most of them with the same verdict."
    return s.n >= self.minn and s.purity >= MOSTLY

  #-- root-to-leaf, as conditions
  def path(self, row: list) -> tuple:
    "Walk ROW down the rule tree; collect the tests it passed."
    node, out = self.node, []
    while node.kids:
      yes = node.go(row)
      if type(self.tbl.cols[node.at]) is Num:   # numbers only
        out.append((node.at, "<=" if yes else ">", node.v))
      node = node.kids[0 if yes else 1]
    return node, out

  #-- the rule for one leaf and one verdict
  def rule(self, node, conds: list, lab: int) -> list:
    "Tighten, prune, order.  Cached: 320 rows, a dozen leaves."
    key = (id(node), lab)
    if key not in self.memo:
      self.memo[key] = self._rule(self._tight(conds), lab)
    return self.memo[key]

  @staticmethod
  def _tight(conds: list) -> list:
    "One bound per reading per direction: keep the binding one."
    lo, hi = {}, {}
    for at, op, v in conds:
      if op == "<=": hi[at] = min(hi.get(at, v), v)
      else:          lo[at] = max(lo.get(at, v), v)
    return ([(at, ">", v) for at, v in lo.items()] +
            [(at, "<=", v) for at, v in hi.items()])

  def _rule(self, conds: list, lab: int) -> list:
    "Drop what we can spare; order what is left by its weight."
    base = self.score(conds, lab)
    if not conds or not self.ok(base): return []
    while len(conds) > 1:
      best = None
      for i in range(len(conds)):
        less = conds[:i] + conds[i+1:]
        s    = self.score(less, lab)
        # a shorter reason is worth a little purity, but a
        # reason past MAX_CONDS is worth more than a little
        if self.ok(s) and (s.purity >= base.purity - SLACK
                           or len(conds) > MAX_CONDS):
          if best is None or s.purity > best[1]:
            best = (less, s.purity)
      if best is None: break
      conds = best[0]
    def weight(i: int) -> tuple:
      less = conds[:i] + conds[i+1:]
      return (self.score(less, lab).purity,
              str(self.names[conds[i][0]]))
    return [conds[i] for i in
            sorted(range(len(conds)), key=weight)]

  #-- when no path survives: one reading, cut at its mean
  def fallback(self, row: list, lab: int) -> list:
    "The single best one-reading reason that holds for ROW."
    sides = tuple(-1 if not _holds((at, "<=", v), row) and
                        not _holds((at, ">", v), row)
                  else (1 if row[at] > v else 0)
                  for at, v in self.cuts)
    key = ("one", lab, sides)            # same sides, same rule
    if key not in self.memo:
      best = None
      for (at, v), side in zip(self.cuts, sides):
        if side < 0: continue            # unknown reading
        cond = (at, ">" if side else "<=", v)
        s    = self.score([cond], lab)
        if self.ok(s) and (best is None or s.purity > best[1]):
          best = ([cond], s.purity)
      self.memo[key] = best[0] if best else []
    return self.memo[key]

  #-- the conditions to hand back for one batch
  def conds(self, row: list, lab: int) -> list:
    "A rule that holds for ROW and mostly agrees with LAB."
    if self.node is not None:
      node, path = self.path(row)
      full = self.rule(node, path, lab)
      # a "?" reading cannot support a claim about this batch
      out  = [c for c in full if _holds(c, row)]
      if out and (len(out) == len(full)
                  or self.ok(self.score(out, lab))):
        return out
    return self.fallback(row, lab)


#-- build once, reuse for every test batch -----------------
_last = ezr.o(key=None, model=None)


def _model(train: list[list]) -> Model:
  "Cache on TRAIN's identity: 320 batches, one set of trees."
  key = (id(train), len(train), id(train[0]))
  if _last.key != key:
    _last.key, _last.model = key, Model(train)
  return _last.model


#-- the three answers --------------------------------------
def verdict(train: list[list], row: list) -> str:
  """'good' if this batch's predicted Quality+ is GOOD (6) or
  more, else 'poor'.

  The prediction is step2's, so this call and step2's number
  always agree.  Only ROW's lab readings are read."""
  if not train or len(train) < 2: return "poor"
  return ("good" if step2.guess(train, row) >= GOOD - 1e-9
          else "poor")


def why(train: list[list], row: list) -> list:
  """The reason for this batch's verdict: conditions on its lab
  readings, most important first.

  Each is (column name as it stands in the header, one of '<',
  '<=', '>', '>=', a number).  Every condition is true of ROW,
  and the TRAIN batches meeting all of them mostly carry the
  same verdict as ROW -- over at least a handful of batches, so
  the claim is worth defending.  An empty list is an honest
  answer: no short rule covers a batch like this."""
  if not train or len(train) < 2: return []
  m = _model(train)
  if not m.cases: return []
  lab = 1 if step2.guess(train, row) >= GOOD - 1e-9 else 0
  return [(m.names[at], op, v) for at, op, v in m.conds(row, lab)]


def explain(train: list[list], row: list) -> str:
  """The verdict and its reason, in one or two plain sentences.

  Same verdict as `verdict`, same conditions as `why` -- said in
  words, with the real counts off the books behind them."""
  if not train or len(train) < 2:
    return "No past batches on the books, so no call on this one."
  m   = _model(train)
  y   = step2.guess(train, row)
  lab = 1 if y >= GOOD - 1e-9 else 0
  call = "good" if lab else "poor"
  head = (f"This batch reads {call}: from its lab sheet alone we "
          f"expect the panel to score it about {say(y, 1)}, "
          + (f"at or above the {GOOD} we call good."
             if lab else f"under the {GOOD} we call good."))
  conds = m.conds(row, lab) if m.cases else []
  if not conds:
    return (head + " No one short rule covers a batch like this,"
            " so the reason is the lab sheet as a whole rather"
            " than any single reading.")
  s    = m.score(conds, lab)
  said = " and ".join(_english(m.names[at], op, v)
                      for at, op, v in conds)
  return (head + f" The reason: {said} -- of the {s.n} past "
          f"batches on the books that read like that, "
          f"{100*s.purity:.0f}% came out {call}, and their panel "
          f"scores averaged {say(s.mu, 1)}.")


#-- demo ---------------------------------------------------
def report(rows: list[list]) -> None:
  "Train on half; call the other half, then read some reasons."
  names = rows[0]
  data  = random.sample(rows[1:], len(rows) - 1)
  n     = len(data) // 2
  train, test = [names] + data[:n], data[n:]
  t0    = time.perf_counter()
  m     = _model(train)
  at    = m.at
  score = names[at]
  seen  = [r for r in test if _scored(r, at)]

  print(f"\n# the call on {len(seen)} unseen batches "
        f"({len(train)-1} train, {score} >= {GOOD} = good)")
  hit  = adds(float((verdict(train, r) == "good")
                    == (r[at] >= GOOD)) for r in seen)
  truly = adds(float(r[at] >= GOOD) for r in seen)
  flat  = max(truly.mu, 1 - truly.mu)
  print(f"  verdict agrees with the panel   {100*hit.mu:>5.1f}%")
  print(f"  always say the common call      {100*flat:>5.1f}%"
        "   (the straw man)")

  print(f"\n# are the reasons defensible? ({len(seen)} reasons)")
  got  = [(r, why(train, r)) for r in seen]
  held = adds(float(all(_holds((names.index(c[0]), c[1], c[2]), r)
                        for c in cs)) for r, cs in got)
  some = [(r, cs) for r, cs in got if cs]
  pure = adds(m.score([(names.index(c[0]), c[1], c[2])
                       for c in cs],
                      1 if verdict(train, r) == "good" else 0
                      ).purity for r, cs in some)
  wide = adds(m.score([(names.index(c[0]), c[1], c[2])
                       for c in cs],
                      1 if verdict(train, r) == "good" else 0
                      ).n for r, cs in some)
  print(f"  every condition holds for the batch   "
        f"{100*held.mu:>5.1f}%")
  print(f"  a reason was found                    "
        f"{100*len(some)/max(1,len(got)):>5.1f}%")
  print(f"  past batches matching it, mean        "
        f"{wide.mu:>5.0f}")
  print(f"  of those, share with the same call    "
        f"{100*pure.mu:>5.1f}%")
  print(f"  conditions per reason, mean           "
        f"{adds(len(cs) for _, cs in some).mu:>5.1f}")

  print("\n# reasons, as the cellar would hear them")
  poor = [r for r in seen if verdict(train, r) == "poor"]
  fine = [r for r in seen if verdict(train, r) == "good"]
  for tag, pile in (("flagged poor", poor), ("rated premium", fine)):
    for r in pile[:2]:
      print(f"\n  ({tag}, panel actually said {say(r[at], 1)})")
      print(f"  {explain(train, r)}")
      for name, op, v in why(train, r):
        print(f"      {name:<18} {op:>2} {say(v, 3)}")

  print(f"\n  all of the above took "
        f"{time.perf_counter()-t0:.1f}s (budget: 90s)")


def main(args: list[str]) -> None:
  "step7.py [csvfile]"
  file = args[0] if args else ezr.the.File
  random.seed(ezr.the.Seed)
  report(list(ezr.csv(file)))


if __name__ == "__main__":
  main(sys.argv[1:])
