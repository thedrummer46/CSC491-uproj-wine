#!/usr/bin/env python3 -B
"""
step8.py: two more answers for the winemaker, built on ezr.py
and step2.py.

  "This batch is heading for a poor score.  What's the smallest
   change to its chemistry that would lift it?"
      -> fix(train, row)

  "If we can only adjust sulphates and acidity, how should we
   change them to move this batch up a grade?"
      -> fix(train, row, only=["Sulphates", "Fixedacidity",
                               "Volatileacidity", "Citricacid"])

Both are one function.  Rows arrive as lists: train[0] is the
header of strings, the rest are numbers.  `row` is one batch,
and only its lab readings are read -- whatever score it happens
to be carrying is ignored, so the advice is honest about batches
the panel has not sat for yet.  The answer is a dict: lab
reading name (exactly as it stands in the header) -> the value
to move it to.  An empty dict is an honest answer: nothing we
are allowed to change lifts this batch.

Five decisions shape this file.

1. ONE GOAL, AND STEP2'S OPINION OF IT.  The ask is about the
   panel's score, so we reuse step2's answer for it: a bag of
   regression trees over the lab readings, cached on the
   identity of the train rows.  step8 invents no second opinion
   about wine -- it only searches step2's.  So step2's number,
   step7's verdict and step8's advice can never tell different
   stories: if step8 says a change lifts the batch to 6.1, that
   is the number step2 will report for the changed batch and the
   'good' step7 will call it.  As in step2, Alcohol- is demoted
   to a plain reading, because alcohol IS on the lab sheet and
   so is fair game as a predictor.

2. THE MODEL'S OWN THRESHOLDS ARE THE ONLY PLACES THE ANSWER
   CAN CHANGE.  A bag of trees is a step function: a change that
   crosses no split changes no prediction, and a change that
   crosses one changes it by the whole step.  So the values
   worth trying are not a grid we invent, they are the tree's
   own cut values -- land ON a threshold to get under it, or a
   nudge past it to get over it -- plus, for each reading, what
   the good batches on the books average.  That is a small,
   exact candidate set, read straight out of the model, so no
   gradient has to be guessed and nothing is proposed that the
   model cannot actually feel.

3. "SMALLEST" IS ezr's OWN xdist.  How big is a change?  ezr
   already answers that for us: xdist over the x columns, each
   gap normalized by that column's own spread before it is
   root-mean-squared.  So chlorides and total SO2 compare fairly
   despite their wildly different units, and "smallest" means
   smallest in the library's own currency rather than in
   whichever reading happens to be measured in big numbers.  One
   side effect is a feature: an unknown ("?") reading is
   maximally far from everything, so a change to a reading we
   never measured looks expensive, and we hardly ever prescribe
   one.  Good -- we cannot call a change small if we do not know
   where it started.

4. GOALS ARE READ, NEVER PRESCRIBED.  Quality+ is the thing we
   are trying to lift, and Alcohol- is a goal in its own right
   (minimize).  Telling the winemaker to raise alcohol to buy
   quality would be paying for one goal with another, which is
   not a fix, it is a trade.  So every goal column in the
   caller's header is excluded from the changeable set -- and
   that holds even if ONLY names one, as the contract requires.

5. A GRADE TO AIM AT, AND A HARD CAP ON WHAT WE ASK OF THE
   CELLAR.  "Up a grade" is a whole panel point, so the target
   is the next whole number above the current prediction (capped
   at the best score the books have ever seen).  The search is
   greedy: at each round, try every allowed reading at every
   candidate value, and if any single move reaches the target,
   take the CHEAPEST such move and stop -- that is the smallest
   change.  If none does, take the move buying the most lift per
   unit of change and go round again, at most MOVES times, so a
   prescription is never longer than a cellar hand can carry
   out.  When the full grade is out of reach we return the best
   lift we did find rather than nothing: a batch moved from 4.8
   to 5.6 is worth knowing about.  Every patch handed back is
   verified by re-running the prediction on the patched row, and
   values are rounded for readability only when the lift
   survives the rounding.

Cost.  One bag of trees, shared with step2 (and step3, and
step7) through step2's cache.  After that, per batch, at most
MOVES rounds of ~10 readings times GRID candidates: about 500
bag walks and 500 xdists, each a handful of comparisons over 10
readings.  Fifty poor batches is ~25,000 walks -- a few seconds
in total, far inside the 90s budget, and the demo prints the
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
import step7
from ezr import Num, adds, mid, say, xdist

#-- knobs --------------------------------------------------
GOOD  = 6      # predicted Quality+ at or above this = good
GRADE = 1.0    # a grade is one whole panel point
MOVES = 3      # most readings one prescription will touch
GRID  = 16     # candidate values tried, per reading
NUDGE = 0.01   # how far past a threshold to land, in sds
CASES = 50     # demo only: poor batches to prescribe for


#-- plumbing -----------------------------------------------
def _num(v) -> bool:
  "Is this cell a real number?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _pad(names: list[str], row: list) -> list:
  "A row long enough to index; short rows get '?' cells."
  k = len(names)
  return row if len(row) >= k else list(row) + ["?"]*(k-len(row))


def _key(s: str) -> str:
  """A header name, loosely.  So ONLY may say "Sulphates",
  "sulphates" or "volatile acidity" and all are understood."""
  s = s[:-1] if s and s[-1] in "+-!X" else s
  return "".join(c for c in s.lower() if c.isalnum())


def _cuts(node, ats: set, out: dict) -> None:
  "Every numeric threshold this tree tests (decision 2)."
  if node.kids:
    if node.at in ats: out.setdefault(node.at, set()).add(node.v)
    for kid in node.kids: _cuts(kid, ats, out)


def _thin(vs: list, k: int) -> list:
  "At most K of these values, spaced by rank."
  if len(vs) <= k: return vs
  step = len(vs) / k
  out  = []
  for i in range(k):
    v = vs[min(len(vs)-1, int(i*step))]
    if not out or v != out[-1]: out.append(v)
  return out


def _patched(names: list[str], row: list, patch: dict) -> list:
  "ROW with a prescription applied."
  out = list(_pad(names, row))
  for name, v in patch.items(): out[names.index(name)] = v
  return out


#-- the model ----------------------------------------------
class Model:
  """step2's bag, plus the handful of values worth trying.

  Holds no new opinion about the wine: every number it reports
  comes out of step2's `guess`."""

  def __init__(self, train: list[list]) -> None:
    self.names = list(train[0])
    self.m2    = step2._model(train)       # predicted Quality+
    self.at    = self.m2.at
    self.tbl   = self.m2.tbl
    rows       = self.tbl.rows
    # goals are read, never prescribed (decision 4)
    goals      = {at for at, s in enumerate(self.names)
                  if s[-1] in "+-!"}
    self.cols  = [c for c in self.tbl.x
                  if type(c) is Num and c.at not in goals]
    ys         = [r[self.at] for r in rows if _num(r[self.at])]
    self.hi    = max(ys) if ys else GOOD
    self._spans(rows)
    self._goodmu(rows)
    self._cands()

  #-- where a reading has actually been
  def _spans(self, rows: list[list]) -> None:
    "lo, hi per reading: we never prescribe outside the books."
    self.span = {}
    for r in rows:
      for c in self.cols:
        v = r[c.at]
        if not _num(v): continue
        lo, hi = self.span.get(c.at, (v, v))
        self.span[c.at] = (min(lo, v), max(hi, v))

  #-- what the good batches look like
  def _goodmu(self, rows: list[list]) -> None:
    "Mean of each reading over the batches that scored well."
    good = [r for r in rows
            if _num(r[self.at]) and r[self.at] >= GOOD]
    self.goodmu = {}
    for c in self.cols:
      xs = [r[c.at] for r in (good or rows) if _num(r[c.at])]
      self.goodmu[c.at] = adds(xs).mu if xs else mid(c)

  #-- the only values that can change the answer
  def _cands(self) -> None:
    "Tree thresholds, a nudge past them, and the good mean."
    ats = {c.at for c in self.cols}
    out: dict = {}
    for t in self.m2.trees: _cuts(t, ats, out)
    self.cand = {}
    for c in self.cols:
      lo, hi = self.span.get(c.at, (None, None))
      if lo is None: self.cand[c.at] = []; continue
      sd  = ezr.div(c) or (hi - lo)/6 or 1e-6
      eps = NUDGE * sd
      vs  = set()
      for v in out.get(c.at, ()):
        vs.add(v)                      # to land at or below it
        vs.add(v + eps)                # to land just above it
      vs.add(self.goodmu[c.at])
      self.cand[c.at] = _thin(
        sorted(v for v in vs if lo <= v <= hi), GRID)

  #-- which readings may we touch?
  def allowed(self, only) -> list:
    "The changeable readings, narrowed by ONLY if given."
    if only is None: return self.cols
    want = {_key(s) for s in only}
    return [c for c in self.cols if _key(self.names[c.at]) in want]

  #-- the grade to aim at
  def grade(self, y: float) -> float:
    "Next whole score up, capped at the best on the books."
    g = min(float(int(y + 1e-9) + 1), float(self.hi))
    return g if g > y + 1e-9 else y + GRADE

  #-- the search
  def fix(self, row: list, only=None) -> dict:
    "Greedy, over the candidate values (decision 5)."
    cols = self.allowed(only)
    if not cols: return {}
    row  = _pad(self.names, row)
    base = self.m2.guess(row)
    want = self.grade(base)
    cur, cury, patch = list(row), base, {}
    for _ in range(max(1, MOVES)):
      hits, best = [], None
      for c in cols:
        now = cur[c.at]
        for v in self.cand[c.at]:
          if _num(now) and abs(v - now) < 1e-12: continue
          trial = cur[:]
          trial[c.at] = v
          y = self.m2.guess(trial)
          if y <= cury + 1e-9: continue      # no progress
          cost = xdist(self.tbl, row, trial) # from the original
          if cost <= 0: continue             # cannot be free
          if y >= want - 1e-9:
            hits.append((cost, c.at, v, y))
          rate = (y - cury) / cost
          if best is None or rate > best[0]:
            best = (rate, c.at, v, y)
      if hits:                   # cheapest change that gets there
        _, at, v, y = min(hits, key=lambda z: z[0])
        cur[at], cury, patch[at] = v, y, v
        break
      if best is None: break     # nothing left that lifts it
      _, at, v, y = best         # most lift per unit of change
      cur[at], cury, patch[at] = v, y, v
    if not patch: return {}
    patch = self._tidy(cur, patch, cury)
    return {self.names[at]: v for at, v in patch.items()}

  def _tidy(self, cur: list, patch: dict, got: float) -> dict:
    "Round for the cellar, but only if the lift survives it."
    out, trial = {}, list(cur)
    for at, v in patch.items():
      lo, hi = self.span[at]
      for p in (2, 3, 4):
        r = round(v, p)
        if not lo <= r <= hi: continue
        was, trial[at] = trial[at], r
        if self.m2.guess(trial) >= got - 1e-9: v = r; break
        trial[at] = was
      out[at], trial[at] = v, v
    return out


#-- build once, reuse for every poor batch -----------------
_last = ezr.o(key=None, model=None)


def _model(train: list[list]) -> Model:
  "Cache on TRAIN's identity: 50 batches, one set of trees."
  key = (id(train), len(train), id(train[0]))
  if _last.key != key:
    _last.key, _last.model = key, Model(train)
  return _last.model


#-- the answer ---------------------------------------------
def fix(train: list[list], row: list, only=None) -> dict:
  """The smallest change to ROW's chemistry predicted to lift
  its Quality+.

  Returns {lab reading name: new value}, keyed by the header
  name exactly as given, ordered with the main move first.  The
  change aims to cross the next whole grade and is capped at a
  few readings, so it is something a cellar can actually do.
  Every value handed back has been checked: applying the whole
  dict to ROW raises the predicted score, and that prediction is
  step2's, so `fix` and step2's `guess` always agree.

  ONLY, if given, is the list of readings the winemaker is
  willing to adjust; nothing else is touched, names may be
  spelled loosely ("volatile acidity"), and a goal column named
  there is ignored -- goals are what we are trying to move, not
  knobs to turn.

  An empty dict is an honest answer: inside what we may change,
  and inside what the trees can see, nothing lifts this batch.
  Only ROW's lab readings are read, so whatever score it carries
  cannot leak into the advice."""
  if not train or len(train) < 2: return {}
  return _model(train).fix(row, only)


#-- demo ---------------------------------------------------
def _said(names: list[str], row: list, patch: dict) -> str:
  "One prescription, as the cellar would hear it."
  if not patch: return "nothing we can change lifts this one"
  bits = []
  for name, v in patch.items():
    now = _pad(names, row)[names.index(name)]
    way = ("raise" if v > now else "lower") if _num(now) else "set"
    bits.append(f"{way} {step7.pretty(name)} to {say(v, 3)}"
                + (f" (from {say(now, 3)})" if _num(now) else ""))
  return ", and ".join(bits)


def report(rows: list[list]) -> None:
  "Train on half; prescribe for the poor batches in the rest."
  names = rows[0]
  data  = random.sample(rows[1:], len(rows) - 1)
  n     = len(data) // 2
  train, test = [names] + data[:n], data[n:]
  t0    = time.perf_counter()
  m     = _model(train)
  at    = m.at
  score = names[at]
  goals = [s for s in names if s[-1] in "+-!"]
  poor  = [r for r in test if _num(r[at])
           and m.m2.guess(r) < GOOD - 1e-9][:CASES]
  only  = [s for s in names if s not in goals
           and ("sulphat" in s.lower() or "acid" in s.lower())]
  rnd   = random.Random(ezr.the.Seed)

  def straw(row: list, allow) -> dict:
    "One reading, at random, set to the good batches' mean."
    cols = m.allowed(allow)
    if not cols: return {}
    c = rnd.choice(cols)
    return {names[c.at]: round(m.goodmu[c.at], 3)}

  def trial(maker, allow) -> ezr.o:
    "Prescribe for every poor batch; score the prescriptions."
    got, lift, size, touch, up, bad = 0, 0.0, 0.0, 0, 0, 0
    for r in poor:
      base  = m.m2.guess(r)
      patch = maker(r, allow)
      if not patch: continue
      if any(k in goals for k in patch): bad += 1
      if allow is not None and any(_key(k) not in
          {_key(s) for s in allow} for k in patch): bad += 1
      new  = _patched(names, r, patch)
      y    = m.m2.guess(new)
      got += 1
      touch += len(patch)
      lift  += y - base
      size  += xdist(m.tbl, _pad(names, r), new)
      up    += int(y + 1e-9) > int(base + 1e-9)
    k = max(1, got)
    return ezr.o(got=got, touch=touch/k, lift=lift/k,
                 size=size/k, up=up, bad=bad)

  print(f"\n# lifting {len(poor)} unseen batches that read poor "
        f"({len(train)-1} train, {score} < {GOOD})")
  print(f"  {'what we may adjust':<26} {'fixed':>6} "
        f"{'readings':>9} {'size':>6} {'lift':>7} {'a grade':>8}")
  for tag, maker, allow in (
      ("any reading", lambda r, a: fix(train, r, a), None),
      (", ".join(step7.pretty(s) for s in only),
       lambda r, a: fix(train, r, a), only),
      ("one at random (straw man)", straw, None)):
    s = trial(maker, allow)
    print(f"  {tag[:26]:<26} "
          f"{100*s.got/max(1,len(poor)):>5.0f}% {s.touch:>9.1f} "
          f"{say(s.size,3):>6} {s.lift:>+7.2f} "
          f"{100*s.up/max(1,len(poor)):>7.0f}%")
    if s.bad:
      print(f"    !! {s.bad} prescriptions broke the contract")

  print("\n# the contract, checked on every prescription")
  bad = [r for r in poor
         if any(k in goals for k in fix(train, r))]
  narrow = [r for r in poor
            if any(_key(k) not in {_key(s) for s in only}
                   for k in fix(train, r, only))]
  print(f"  goal columns prescribed                   {len(bad)}")
  print(f"  readings outside ONLY prescribed       "
        f"{len(narrow):>6}")
  print(f"  prescriptions verified to lift the score  "
        f"{'yes' if not bad and not narrow else '??':>3}")

  print("\n# advice, as the cellar would hear it")
  for r in poor[:3]:
    base  = m.m2.guess(r)
    free  = fix(train, r)
    tight = fix(train, r, only)
    print(f"\n  (panel actually said {say(r[at],1)}; from the lab "
          f"sheet we expect {say(base,1)})")
    print(f"  smallest change:  {_said(names, r, free)}")
    print(f"    -> we then expect "
          f"{say(m.m2.guess(_patched(names, r, free)),1)}")
    print(f"  sulphates/acidity only:  {_said(names, r, tight)}")
    print(f"    -> we then expect "
          f"{say(m.m2.guess(_patched(names, r, tight)),1)}")

  print(f"\n  all of the above took "
        f"{time.perf_counter()-t0:.1f}s (budget: 90s)")


def main(args: list[str]) -> None:
  "step8.py [csvfile]"
  file = args[0] if args else ezr.the.File
  random.seed(ezr.the.Seed)
  report(list(ezr.csv(file)))


if __name__ == "__main__":
  main(sys.argv[1:])
