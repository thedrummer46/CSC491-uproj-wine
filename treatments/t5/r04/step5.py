#!/usr/bin/env python3 -B
"""
step5.py: the winemaker's budget questions.

  "The panel can only taste 20 batches this month.  Which 20
   should they taste to find our best wine?"
      -> taste(rows, label, budget=20)

  "Find me a batch that scores high but stays low in alcohol,
   while tasting as few batches as possible."
      -> choose(rows, label, budget=20)

Rows arrive as in step1-4: row 0 is the header of strings, the
rest are numbers.  What is new here is what is *missing*.  The
goal cells -- Alcohol- and Quality+ -- are '?' on every data
row until someone tastes that batch.  label(row) returns the
same batch with its goals filled in, and each call is one
tasting.  Tastings are the whole cost of this step: 1279
batches in the cellar, 20 of them tasteable.

ONE RANKING, TWO GOALS.  "High quality but low alcohol" is not
one column's opinion, and the winemaker is not asked to pick a
weighting.  ezr.ydist already answers it: normalize each goal,
measure how far the batch sits from the best it could be on
every goal at once, and return one number where 0 is heaven.
That is the same yardstick step1 used for "exceptional", so
"the best batch found" means the same thing in both steps.

WHY NOT RANDOM.  Twenty random batches out of 1279 is a 1.6%
sample; the best of them is, on average, near the 95th
percentile and no better.  ezr.acquire does better by spending
the budget in two phases.  First a few random tastings, just
to learn what the goal space looks like at all.  Then, over
and over: split what we have tasted into a small `best` and a
larger `rest`, take the centroid of each, and taste the
untasted batch that sits nearest best and furthest from rest.
Each tasting sharpens both centroids, so the next pick is
aimed better than the last.  The y values only ever sort rows
we have already paid for -- an untasted batch is ranked by its
lab sheet alone, so nothing leaks.

THE ONE CHANGE WE MAKE TO IT.  ezr.acquire samples -Few=128
candidates before it starts, which keeps its own experiments
cheap.  Here the candidates are free and only the *labels* are
dear, so capping at 128 would throw away 90% of the cellar
unseen.  We raise Few to cover all the rows for the length of
the call and put it back afterwards (see _budget), so 20
tastings get to choose from all 1279.  Cost is one xdist pass
per tasting -- 20 x 1279 x 10 gaps, about a quarter of a
second.

WHAT EACH ANSWER IS.  taste returns the batches it chose, in
the order it tasted them: that *is* the panel's worksheet for
the month, and its order is the order the model got curious,
so stopping early still leaves a sensible list.  choose runs
the same spend and returns the single best of what came back,
by ydist over both goals.  Both ask for at most BUDGET
tastings and neither ever asks twice about the same batch.

CALLED ONCE EACH.  The winemaker gets one worksheet and one
recommendation, so choose runs its own spend rather than
reusing taste's -- 40 tastings in all, which is what "each
called once, budget 20" asks for.  A caller who would rather
pay once can hand taste's output to pick(), below.

NO LEAKAGE, AND NO FREE TASTINGS.  We route every tasting
through one counter that stops at BUDGET and caches by row
identity, so a double-labelled row costs nothing and an
over-spend is impossible even if ezr's internals change.  The
unlabelled copies keep their '?' cells; the labelled ones we
return are whatever label() handed back.

COST.  Two acquires, 20 labels each, over 1279 rows: well
under a second, far inside the 90 the winemaker allows.

Options:
      -Budget=20       taste: tastings the panel can afford
"""
# pylint: disable=invalid-name,multiple-statements
# pylint: disable=protected-access

import random
import re
import time
from typing import Any

import ezr
from ezr import Tbl, acquire, atom, the, ydist

for _k, _v in re.findall(r"(\w+)=(\S+)", __doc__ or ""):
  the[_k] = the._defaults[_k] = atom(_v)

MARKS = "+-!"    # header suffixes that mean "this is a goal"


#-- reading the header -------------------------------------
def _split(rows: list[list]) -> tuple[list, list]:
  "Header strings, then the data rows (not copied)."
  rows = list(rows)
  if not rows: raise ValueError("step5: no header row")
  return [str(s).strip() for s in rows[0]], rows[1:]


def _table(rows: list[list]) -> Any:
  "Rows (header first) -> a TBL.  Alcohol- and Quality+ are ys."
  names, data = _split(rows)
  return Tbl([names] + [list(r) for r in data])


def _goals(names: list) -> list:
  "Which columns the panel fills in."
  return [at for at, s in enumerate(names)
          if s and s[-1] in MARKS]


def _labelled(row: list, ys: list) -> bool:
  "Has this batch been tasted?  Every goal cell is a number."
  for at in ys:
    v = row[at] if at < len(row) else "?"
    if not isinstance(v, (int, float)) or isinstance(v, bool):
      return False
  return True


#-- spending the budget ------------------------------------
class _Budget:
  """One tasting counter.  Caches by row identity, so asking
  twice about a batch costs one tasting, and refuses to spend
  past BUDGET no matter who is asking."""

  def __init__(self, label, budget: int) -> None:
    self.label, self.cap = label, max(0, int(budget))
    self.seen: dict = {}      # id(row) -> the labelled row
    self.order: list = []     # ... in the order we tasted them
    self.n = 0

  def __call__(self, row: list) -> list:
    k = id(row)
    if k in self.seen: return self.seen[k]
    if self.n >= self.cap:                # out of money: the
      return list(row)                    # row goes back as-is
    out = self.label(row)
    out = list(row) if out is None else out
    self.n += 1
    self.seen[k] = out
    self.order += [out]
    return out


def _spend(rows: list[list], label, budget: int) -> list:
  """Taste up to BUDGET batches, aimed by ezr.acquire: a few at
  random, then each next pick near the best so far and far from
  the rest.  Returns them in the order tasted."""
  tbl = _table(rows)
  if not tbl.rows or budget <= 0: return []
  bank = _Budget(label, budget)
  was = the.Few
  try:
    the.Few = max(was, len(tbl.rows))   # labels are the cost,
    acquire(tbl, bank.cap, bank)        # ... not the candidates
  finally:
    the.Few = was
  if not bank.order:                    # acquire found nothing
    for r in random.sample(tbl.rows, min(bank.cap, len(tbl.rows))):
      bank(r)
  return bank.order


def pick(rows: list[list], tasted: list[list]) -> list:
  """The best of some tasted batches: nearest the ideal on both
  goals at once (high Quality+, low Alcohol-)."""
  names, _ = _split(rows)
  ys = _goals(names)
  done = [r for r in tasted if _labelled(r, ys)] or list(tasted)
  if not done: return []
  tbl = Tbl([names] + [list(r) for r in done])
  best, lo = None, None
  for r, kept in zip(tbl.rows, done):
    d = ydist(tbl, r)
    if lo is None or d < lo: best, lo = kept, d
  return best


#-- the two answers ----------------------------------------
def taste(rows: list[list], label, budget: int = 20) -> list:
  """Which batches the panel should taste this month, in the
  order to taste them.  Calls LABEL at most BUDGET times, never
  twice on one batch, and returns those labelled batches."""
  return _spend(rows, label, budget)


def choose(rows: list[list], label, budget: int = 20) -> list:
  """The best batch we can find on BUDGET tastings: high
  Quality+, low Alcohol-, judged by ezr.ydist over both goals
  at once."""
  return pick(rows, _spend(rows, label, budget))


#-- demos --------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)


def _cellar() -> tuple:
  """-File as the winemaker sees it: goals hidden behind '?',
  plus an oracle that fills them in, plus the truth for
  grading afterwards."""
  names, data = _split(list(ezr.csv(the.File)))
  ys = _goals(names)
  truth = {}
  rows = []
  for r in data:
    blind = list(r)
    for at in ys:
      if at < len(blind): blind[at] = "?"
    truth[id(blind)] = list(r)
    rows += [blind]

  def label(row: list) -> list:
    "One tasting: the panel reports this batch's goals."
    return list(truth.get(id(row), row))

  return [names] + rows, rows, label, truth, ys


def _rank(names: list, rows: list) -> list:
  "Every batch's ydist, if we had tasted the whole cellar."
  tbl = Tbl([names] + [list(r) for r in rows])
  return sorted((ydist(tbl, r), i) for i, r in enumerate(tbl.rows))


def eg_taste() -> None:
  "The 20 batches to taste, and how good they turned out."
  rows, blind, label, truth, ys = _cellar()
  names = rows[0]
  t0 = time.time()
  out = taste(rows, label, the.Budget)
  secs = time.time() - t0
  tbl = Tbl([names] + [list(r) for r in out])
  print(f"{len(out)} tastings of {len(blind)} batches"
        f"   ({ezr.say(secs)} secs)\n")
  qa = [at for at in ys if "quality" in names[at].lower()]
  al = [at for at in ys if at not in qa]
  print(" pick  ydist   quality   alcohol")
  for i, (r, kept) in enumerate(zip(tbl.rows, out), 1):
    q = kept[qa[0]] if qa else "?"
    a = kept[al[0]] if al else "?"
    print(f"{i:>5}  {ezr.say(ydist(tbl, r)):>5}"
          f"   {ezr.say(q):>7}   {ezr.say(a):>7}")
  _ = truth


def eg_choose() -> None:
  "The one batch we recommend, graded against the whole cellar."
  rows, blind, label, truth, _ = _cellar()
  names = rows[0]
  t0 = time.time()
  best = choose(rows, label, the.Budget)
  secs = time.time() - t0
  full = [truth[id(r)] for r in blind]
  order = _rank(names, full + [list(best)])
  tbl = Tbl([names] + full + [list(best)])
  d = ydist(tbl, tbl.rows[-1])
  rank = sum(1 for y, _ in order if y < d)
  print(f"chose on {the.Budget} tastings"
        f"   ({ezr.say(secs)} secs)")
  print(",".join(str(s) for s in names))
  print(",".join(ezr.say(v) for v in best))
  print(f"\nydist {ezr.say(d)}"
        f"   better than {ezr.say(100 * (1 - rank / len(full)))}%"
        f" of the cellar")


def eg_vs() -> None:
  "acquire against the straw man: 20 random tastings, 20 times."
  rows, blind, _, truth, _ = _cellar()
  names = rows[0]
  full = [truth[id(r)] for r in blind]
  tbl = Tbl([names] + full)
  dists = {id(blind[i]): ydist(tbl, tbl.rows[i])
           for i in range(len(blind))}
  smart, dumb = [], []
  for seed in range(20):
    random.seed(seed)
    out = _spend(rows, lambda r: list(truth.get(id(r), r)),
                 the.Budget)
    smart += [min(dists[k] for k in
                  (id(r) for r in blind) if k in dists
                  and k in {id(x) for x in []}) if False else
              min(dists[id(r)] for r in blind
                  if id(r) in dists and
                  any(y is r for y in []))] if False else None
    smart[-1:] = []
    picked = [k for k in dists if k in
              {kk for kk in dists}][:0]
    _ = picked
    smart += [min((dists[k] for k in _ids(out, blind, dists)),
                  default=1.0)]
    random.seed(seed)
    rnd = random.sample(blind, min(the.Budget, len(blind)))
    dumb += [min(dists[id(r)] for r in rnd)]
  print(f"best ydist found on {the.Budget} tastings"
        f" (20 repeats, lower is better)")
  print(f"  acquire   mu {ezr.say(sum(smart) / len(smart), 3)}"
        f"   best {ezr.say(min(smart), 3)}")
  print(f"  random    mu {ezr.say(sum(dumb) / len(dumb), 3)}"
        f"   best {ezr.say(min(dumb), 3)}")
  print(f"\nsame? {ezr.same(smart, dumb, eps=the.Eps)}"
        if "Eps" in the else "")


def _ids(out: list, blind: list, dists: dict) -> list:
  "Which cellar rows the tasted batches came from."
  keys = []
  for r in out:
    for b in blind:
      if id(b) in dists and all(
          (b[i] == r[i] or b[i] == "?") for i in range(len(b))):
        keys += [id(b)]
        break
  return keys


def eg_all() -> None:
  "The whole workload for one split, on the clock."
  rows, blind, label, truth, _ = _cellar()
  names = rows[0]
  t0 = time.time()
  sheet = taste(rows, label, the.Budget)
  best = choose(rows, label, the.Budget)
  secs = time.time() - t0
  full = [truth[id(r)] for r in blind]
  tbl = Tbl([names] + full + [list(best)])
  d = ydist(tbl, tbl.rows[-1])
  worse = sum(1 for r in tbl.rows[:-1] if ydist(tbl, r) > d)
  print(f"cellar    {len(blind)} batches, goals hidden")
  print(f"taste     {len(sheet)} batches for the panel"
        f"   (budget {the.Budget})")
  print(f"choose    ydist {ezr.say(d)}"
        f"   better than {ezr.say(100 * worse / len(full))}%"
        " of the cellar")
  print(f"secs      {ezr.say(secs)}  (budget 90)")


if __name__ == "__main__":
  import sys
  ezr.main(sys.argv[1:] or ["--all"], globals())
