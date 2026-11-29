#!/usr/bin/env python3 -B
"""
step10.py: two more answers for the winemaker, built on ezr.py,
step2.py and step5.py.

  "Are your picks for the panel any better than just tasting
   batches at random?"
      -> vs_random(rows, label, budget=20)
             -> 'better', 'same' or 'worse'

  "How does your scoring stack up against a standard
   off-the-shelf model?"
      -> vs_baseline(train, test)
             -> 'better', 'same' or 'worse'

Rows arrive as lists: row[0] is the header of strings, the rest
are numbers.  For `vs_random`, as in step5, the goal cells
(Alcohol-, Quality+) of every data row are "?" until tasted, and
label(row) returns that batch with its goals filled in -- each
call is one tasting.  For `vs_baseline`, train rows carry their
scores and `test` may be bare data rows or may bring its own
header row along.

Every step so far answered a question about WINE.  These two
answer a question about the ANSWERS: should the winemaker
believe them.  So this file adds no new opinion about either --
the picks are step5's `choose`, the scores are step2's `guess`
-- and spends all its effort on measuring them honestly.

Five decisions shape this file.

1. A VERDICT ABOUT A METHOD, NOT ABOUT ONE RUN.  `choose` leans
   on a random opening draw, so one run of it beating one run of
   random tastings says almost nothing: do it again and the
   ordering can flip.  The question is which METHOD is better,
   and that is a question about two distributions, so we run
   both several times and compare the piles.  `vs_baseline` gets
   its spread for free -- one error per test batch is already a
   pile -- so there the single train/test split is run once and
   the test is over the per-batch errors.

2. ONE RULER, AND BOTH ARMS PICK BLIND.  Each repeat gives each
   arm its own fresh, blind copy of the cellar, so no tasting
   from an earlier repeat can leak into a later search: the
   copies' goal cells are "?" and only the batches that arm
   actually tastes ever get filled in.  Each arm then names its
   best batch the same way -- smallest ydist over both goals, at
   once, scored among its own tastings and nothing else.

   Only afterwards are the named batches compared, and then
   under ONE ruler: a single ezr table built from every batch
   this trial tasted, so the normalizing of Quality+ against
   Alcohol- is identical for both arms and for every repeat.
   The ruler can only be built from tasted batches -- the
   untasted ones have no goals to normalize, which is the whole
   point of the budget -- so it is the cellar's own honest
   yardstick rather than an answer key.

3. EQUAL BUDGETS, UNEQUAL REPEATS.  Fairness is about the price,
   not the count: every pick, guided or random, is allowed the
   same BUDGET tastings and no more (step5's `taste` enforces
   that with a counting wrapper, and the random arm draws
   exactly as many).  But measuring the random arm is nearly
   free -- re-tasting a batch we have already tasted costs
   nothing, so those tastings are remembered -- while each
   guided pick is a real search.  So we run DRAWS random repeats
   per guided repeat: a sharper picture of what random achieves,
   at no extra cost, and a sharper test for it.

4. WHICH TESTS, AND WHY ALL THREE MUST AGREE.  ezr offers three.
   cliff's delta and Cohen's d ask "is the gap BIG" -- answers
   that do not move with sample size.  Kolmogorov-Smirnov asks
   "could these two piles have come from one distribution" --
   an answer that sharpens as n grows.

   step3 dropped ks because its n was partly fake, inflated by
   bagging.  step6 dropped it because its n was real but huge,
   so ks would call every gap detectable.  Here ks earns its
   keep both times: for `vs_random` n is the number of repeats,
   small and real, which is exactly the case where a big-looking
   gap really can be twenty coin flips; for `vs_baseline` n is
   the number of test batches, also real, and the piles are
   paired (both arms are scored on the same batches), which with
   positively correlated samples makes a two-sample test err
   toward 'same' -- the direction we want to err.

   So a difference is only named when all three tests agree it
   is one: big by rank, big next to the scatter, and unlikely to
   be this run's luck.  Any one of them saying "could be noise"
   ends it, and the answer is 'same'.  Direction comes from the
   means, never from the tests, so the verdict can never
   contradict the numbers the demo prints beside it.

5. 'SAME' IS A REAL ANSWER.  A verdict machine that always finds
   its own methods better is worth nothing, so the straw man
   here is the test itself: the demo runs random against random,
   where the true answer is known to be 'same', and reports what
   `_decide` says.  It also prints the verdict a single
   comparison of two means would have given -- which is 'better'
   or 'worse' always, and never 'same', because an untested
   comparison cannot say "I don't know".  With too few repeats
   or too few scored batches to test anything, both answers are
   'same': no evidence, no claim.

Cost.  `vs_random` is REPEATS guided searches over 1,279
batches -- each one 16 guided tastings, each tasting one sort of
the untasted batches by two distances over 10 readings -- plus
REPEATS*DRAWS random draws, which are a handful of lookups
apiece.  That is the whole bill: tens of seconds at worst, and
the demo prints the real figure.  `vs_baseline` pays for one bag
of trees, shared with step2 (and step3, step7, step8) through
step2's cache, then one bag walk per test batch: a second or
two.  Both sit inside the 90s budget for one split.
"""
# pylint: disable=bad-indentation,invalid-name
# pylint: disable=multiple-statements,protected-access
# pylint: disable=too-few-public-methods

import random
import sys
import time

import ezr
import step2
import step5
from ezr import Tbl, adds, cliffs, cohen, ks, say, ydist

#-- knobs --------------------------------------------------
BUDGET  = 20     # tastings per pick, unless told otherwise
REPEATS = 20     # guided picks to judge the method on
DRAWS   = 3      # random picks per guided pick (random is free)
CLIFF   = 0.197  # rank gap this small = noise
EFFECT  = 0.35   # mean gap this small = noise
ALPHA   = 1.36   # 95% Kolmogorov-Smirnov
MIN_N   = 4      # below this many samples, no claim


#-- plumbing -----------------------------------------------
def _num(v) -> bool:
  "Is this cell a real number?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _header(rows: list[list]) -> bool:
  "Does ROWS start with a row of column names?"
  return bool(rows) and all(isinstance(v, str) for v in rows[0])


def _data(rows: list[list]) -> list[list]:
  "Drop a header row, if TEST brought one along."
  return rows[1:] if _header(rows) else rows


def _goals(names: list[str]) -> list[int]:
  "Where the goal columns sit in the header."
  return [at for at, s in enumerate(names) if s[-1] in "+-!"]


def _scored(names: list[str], row: list) -> bool:
  "Did every goal cell of ROW come back as a number?"
  return all(at < len(row) and _num(row[at])
             for at in _goals(names))


#-- the test -----------------------------------------------
def _decide(xs: list, ys: list) -> str:
  """'better' if XS beats YS, 'worse' if the reverse, else
  'same'.  Smaller is better in both our uses (ydist to the
  ideal corner; absolute error), so XS wins by being low.

  All three of ezr's tests must agree the two piles differ
  (decision 4); any one of them saying "could be noise" ends it
  at 'same'.  Direction is then read off the means, so this
  verdict always matches the numbers beside it."""
  if len(xs) < MIN_N or len(ys) < MIN_N: return "same"
  p, q = sorted(xs), sorted(ys)          # cliffs and ks need it
  if cliffs(p, q, d=CLIFF):      return "same"   # rank gap small
  if ks(p, q, a=ALPHA):          return "same"   # could be luck
  if cohen(p, q, d=EFFECT):      return "same"   # inside scatter
  mx, my = adds(xs).mu, adds(ys).mu
  if mx == my: return "same"
  return "better" if mx < my else "worse"


#-- a cellar whose goals must be bought --------------------
class _Cellar:
  """The caller's batches, kept blind, plus one counted label.

  Each repeat gets a FRESH blind copy (decision 2), so a batch
  tasted in an earlier repeat arrives unlabelled in the next one
  and cannot leak into the search.  What is remembered is only
  the price: a batch we have already paid to taste is not paid
  for twice (decision 3)."""

  def __init__(self, rows: list[list], label) -> None:
    self.names  = list(rows[0])
    self.data   = rows[1:]
    self.ats    = _goals(self.names)
    self.label  = label
    self.known  = {}        # id(original) -> {at: goal value}
    self.spent  = 0         # tastings actually paid for

  def blind(self) -> tuple:
    """A blind copy of every batch, and the labeller for it.

    The labeller hands the caller's OWN row to the caller's own
    `label` -- an oracle may well recognize its rows by identity
    -- then copies the goals it returns into our copy."""
    copies, back = [], {}
    for r in self.data:
      c = list(r)
      for at in self.ats:
        if at < len(c): c[at] = "?"
      copies.append(c)
      back[id(c)] = r
    def lab(row: list) -> list:
      orig = back.get(id(row), row)
      got  = self.known.get(id(orig))
      if got is None:
        self.spent += 1
        full = self.label(orig)
        full = orig if full is None else full
        got  = {at: (full[at] if at < len(full) else "?")
                for at in self.ats}
        self.known[id(orig)] = got
      for at, v in got.items():
        if at < len(row): row[at] = v
      return row
    return [self.names] + copies, lab

  def tasted(self) -> list[list]:
    "Every batch this trial tasted, with its goals filled in."
    out = []
    for r in self.data:
      got = self.known.get(id(r))
      if got is None: continue
      c = list(r)
      for at, v in got.items():
        if at < len(c): c[at] = v
      if _scored(self.names, c): out.append(c)
    return out

  def ruler(self):
    "One table to score both arms by (decision 2)."
    seen = self.tasted()
    return Tbl([self.names] + seen) if len(seen) >= 2 else None


#-- the two arms -------------------------------------------
def _best(names: list[str], seen: list, lab=None):
  "The tasted batch with the smallest ydist, over its own ys."
  ok = [r for r in seen if r is not None and _scored(names, r)]
  if not ok: return None
  tbl = Tbl([names] + ok)
  return min(ok, key=lambda r: ydist(tbl, r))


def _guided(cellar: _Cellar, budget: int):
  "step5's pick: a search, inside BUDGET tastings."
  blind, lab = cellar.blind()
  return step5.choose(blind, lab, budget)


def _random(cellar: _Cellar, budget: int, rnd) -> list:
  """The straw man's pick: BUDGET batches at random, then the
  best of them -- named exactly as `choose` names its own."""
  blind, lab = cellar.blind()
  data = blind[1:]
  if not data: return None
  got = [lab(r) for r in rnd.sample(data, min(budget, len(data)))]
  return _best(cellar.names, got)


def _score(cellar: _Cellar, picks: list) -> list:
  "Each named batch's ydist, under the one ruler."
  ref = cellar.ruler()
  if ref is None: return []
  return [ydist(ref, p) for p in picks
          if p is not None and _scored(cellar.names, p)]


#-- remembered, so the demo need not re-run the trial ------
_last = ezr.o(mine=[], dumb=[], xs=[], ys=[], spent=0,
              err=[], base=[], mu=0.0, cellar=None)


#-- the two answers ----------------------------------------
def vs_random(rows: list[list], label, budget: int = BUDGET) -> str:
  """'better', 'same' or 'worse': are this trial's `choose`
   picks better than BUDGET random tastings?

  Both arms are run several times, each run allowed the same
  BUDGET tastings and each naming its best batch from its own
  tastings alone.  The named batches are then compared under one
  ruler -- smallest ydist over Quality+ and Alcohol- at once --
  and the verdict comes from a statistical test on those two
  piles, not from one lucky comparison.  'same' means the piles
  do not separate by enough to call: with too few repeats, or
  nothing tasted, that is the answer."""
  if not _header(rows) or len(rows) < 2 or budget < 1:
    return "same"
  rnd    = random.Random(ezr.the.Seed)     # repeatable draws
  cellar = _Cellar(rows, label)
  mine, dumb = [], []
  for _ in range(max(1, REPEATS)):
    mine.append(_guided(cellar, budget))
    for _ in range(max(1, DRAWS)):
      dumb.append(_random(cellar, budget, rnd))
  xs, ys = _score(cellar, mine), _score(cellar, dumb)
  _last.update(mine=mine, dumb=dumb, xs=xs, ys=ys,
               spent=cellar.spent, cellar=cellar)
  return _decide(xs, ys)


def vs_baseline(train: list[list], test: list[list]) -> str:
  """'better', 'same' or 'worse': is this trial's `guess` more
  accurate on TEST than always predicting the mean Quality+ of
  TRAIN?

  The off-the-shelf model is the one every regression is scored
  against: a constant, the train mean.  Both are asked for every
  scored batch in TEST, giving one absolute error per batch per
  method, and the verdict comes from a statistical test on those
  two piles of errors.  Only each batch's lab readings are read,
  so the comparison is honest; unscored batches are skipped,
  since nobody can be right or wrong about them."""
  if not train or len(train) < 2 or not test: return "same"
  at = step2._model(train).at
  ys = [r[at] for r in train[1:] if at < len(r) and _num(r[at])]
  if not ys: return "same"
  mu = adds(ys).mu
  err, base = [], []
  for r in _data(test):
    if at >= len(r) or not _num(r[at]): continue
    err  += [abs(step2.guess(train, r) - r[at])]
    base += [abs(mu - r[at])]
  _last.update(err=err, base=base, mu=mu)
  return _decide(err, base)


#-- demo ---------------------------------------------------
def _single(xs: list, ys: list) -> str:
  "The straw man: two means, eyeballed, no test at all."
  if not xs or not ys: return "same"
  mx, my = adds(xs).mu, adds(ys).mu
  return "better" if mx < my else "worse" if mx > my else "same"


def _tests(xs: list, ys: list) -> None:
  "What each of ezr's three tests said about these two piles."
  if len(xs) < MIN_N or len(ys) < MIN_N:
    print("  too few samples to test"); return
  p, q = sorted(xs), sorted(ys)
  for name, noise in (
      (f"cliff's delta (rank gap > {CLIFF})",
       cliffs(p, q, d=CLIFF)),
      (f"kolmogorov-smirnov (95%)", ks(p, q, a=ALPHA)),
      (f"cohen's d (mean gap > {EFFECT} sd)",
       cohen(p, q, d=EFFECT))):
    print(f"  {name:<36} "
          f"{'could be noise' if noise else 'a real gap'}")


def report(rows: list[list]) -> None:
  "Judge the picks, then judge the scoring."
  names = rows[0]
  goals = [s for s in names if s[-1] in "+-!"]
  t0    = time.perf_counter()

  # the demo holds the whole lab book, so it can also say where
  # each named batch really sits.  The answers never see this.
  full = Tbl(rows)
  ally = sorted(ydist(full, r) for r in full.rows)
  def pct(row: list) -> float:
    y = ydist(full, row)
    return 100.0 * sum(1 for v in ally if v <= y) / len(ally)

  #-- question one: the picks
  blind, label, _ = step5._mask(rows)
  print(f"\n# are the panel picks better than random? "
        f"({len(rows)-1} batches, goals hidden)")
  print(f"  {REPEATS} guided picks, {REPEATS*DRAWS} random, "
        f"{BUDGET} tastings each, goals: {', '.join(goals)}")
  said = vs_random(blind, label, BUDGET)
  xs, ys = _last.xs, _last.ys
  print(f"\n  {'arm':<14} {'n':>4} {'ydist, mean':>12} "
        f"{'best':>7} {'worst':>7}   (lower is better)")
  for tag, vs in (("choose", xs), ("random", ys)):
    if not vs: continue
    print(f"  {tag:<14} {len(vs):>4} {say(adds(vs).mu,3):>12} "
          f"{say(min(vs),3):>7} {say(max(vs),3):>7}")
  _tests(xs, ys)
  print(f"\n  vs_random says                       {said}")
  print(f"  one comparison of the means would say  "
        f"{_single(xs, ys)}   (the straw man)")
  mine = [pct(p) for p in _last.mine if p is not None]
  dumb = [pct(p) for p in _last.dumb if p is not None]
  if mine and dumb:
    print(f"\n  where they really landed, among all "
          f"{len(rows)-1} batches (the demo's own cheat)")
    print(f"    choose, mean percentile   "
          f"{say(adds(mine).mu,1):>6}%")
    print(f"    random, mean percentile   "
          f"{say(adds(dumb).mu,1):>6}%")
  print(f"  tastings paid for, all {REPEATS*(1+DRAWS)} picks: "
        f"{_last.spent} (a batch is bought once)")

  #-- the test, turned on a case whose answer we know
  cellar = _Cellar(*step5._mask(rows)[:2])
  rnd    = random.Random(ezr.the.Seed + 1)
  a = [_random(cellar, BUDGET, rnd) for _ in range(REPEATS)]
  b = [_random(cellar, BUDGET, rnd)
       for _ in range(REPEATS * DRAWS)]
  print(f"\n# does the test cry wolf? random against random, "
        f"where the answer is known")
  print(f"  _decide says                         "
        f"{_decide(_score(cellar, a), _score(cellar, b))}"
        "   (it should say 'same')")

  #-- question two: the scoring
  data  = random.sample(rows[1:], len(rows) - 1)
  n     = len(data) // 2
  train, test = [names] + data[:n], data[n:]
  at    = step2._model(train).at
  seen  = [r for r in test if at < len(r) and _num(r[at])]
  print(f"\n# how the scoring stacks up ({len(train)-1} train, "
        f"{len(seen)} unseen batches, {names[at]})")
  said = vs_baseline(train, test)
  err, base = _last.err, _last.base
  print(f"  {'model':<30} {'n':>4} {'mean error':>11}")
  print(f"  {'guess (a bag of trees)':<30} {len(err):>4} "
        f"{say(adds(err).mu,3):>11}")
  print(f"  {'always say '+say(_last.mu,2):<30} "
        f"{len(base):>4} {say(adds(base).mu,3):>11}"
        "   (off the shelf)")
  _tests(err, base)
  print(f"\n  vs_baseline says                     {said}")
  print(f"  one comparison of the means would say  "
        f"{_single(err, base)}   (the straw man)")

  print(f"\n  all of the above took "
        f"{time.perf_counter()-t0:.1f}s (budget: 90s)")


def main(args: list[str]) -> None:
  "step10.py [csvfile]"
  file = args[0] if args else ezr.the.File
  random.seed(ezr.the.Seed)
  report(list(ezr.csv(file)))


if __name__ == "__main__":
  main(sys.argv[1:])
