#!/usr/bin/env python3 -B
"""
step10.py: two more answers for the winemaker, built on ezr.py,
step1.py, step2.py, step3.py and step5.py.

  "Are your picks for the panel any better than just tasting
   batches at random?"
      -> vs_random(rows, label, budget=20)

  "How does your scoring stack up against a standard
   off-the-shelf model?"
      -> vs_baseline(train, test)

Both hand back one word: 'better', 'same' or 'worse' -- us
against the straw man, never a number the reader has to
interpret.

How vs_random works.  One race proves nothing: with 20 tastings
out of 1279 batches, luck alone can hand either side the win.
So we run the race REPEATS (20) times.  Each round, step5's
`choose` spends the budget its own way and names one batch; then
the same budget is spent by ezr's `grabs` -- the straw man, same
number of tastings, taken at random -- and the best of those is
its champion.  Rounds differ because `-Seed` is moved between
them (and put back afterwards), which is the one knob that makes
step5's panel deterministic.

The two champions are then scored by `ydist`, distance to the
best possible corner of goal space (high Quality+, low Alcohol-),
measured on one table built from every batch either side tasted,
so both are judged on the same scale.  The 20 pairs of scores go
to ezr's `same`: Cliff's delta (rank imbalance), the 95%
Kolmogorov-Smirnov test (shape) and Cohen's d (means within 0.35
pooled standard deviations).  Agree on all three and the honest
answer is 'same'; otherwise the side with the smaller mean
distance wins.

What this costs in tastings.  REPEATS rounds, two sides, BUDGET
each: 800 calls to LABEL.  That is the price of an answer about
the *method* rather than about one lucky month, and it is paid
only by this question -- `choose` itself still spends 20.  Each
round starts from a blind cellar: the goal cells LABEL fills in
are snapshotted first and put back between rounds, so no round
inherits another's answers, and the rows are left exactly as
they arrived.

How vs_baseline works.  The off-the-shelf model every statistics
course starts with is "always predict the mean".  So for each
scored batch in TEST we take two absolute errors -- step2's
`guess`, and TRAIN's mean Quality+ -- and compare the two
columns of errors with the same three tests.  Nothing in TEST's
goal cells is read except to mark the answers, and `guess`
itself reads lab readings only.

Both are deliberately conservative.  Saying 'better' when it was
noise tells the winemaker to trust a method that has not earned
it; saying 'same' when there is a faint real edge costs only a
missed opportunity.  'same' is also the answer when there is too
little to test (an empty cellar, no scored test batches).

Cost.  vs_baseline is one cached model plus one `guess` per test
batch: well under a second on 320 rows.  vs_random is 40 panels
over 1279 batches, each a table build plus BUDGET passes over
the cellar -- a few seconds in all.  Far inside the 90s budget.
"""
# pylint: disable=bad-indentation,invalid-name,multiple-statements

import sys, random, time
import ezr
from ezr import Tbl, ydist, grabs, same, csv, say
import step1
from step1 import _table
import step2
from step2 import guess, _model
import step3
from step3 import _data
import step4
from step4 import _cell
import step5
from step5 import choose, BUDGET

REPEATS = 20     # how many times we run the race
COHEN   = 0.35   # effect size: means this close count as noise
WORST   = 1.0    # ydist of a batch with no scores at all

#-- blinding and unblinding the cellar ---------------------
def _goalAts(tbl: "ezr.TBL") -> list:
  "Where the goals live."
  return [c.at for c in tbl.y]

def _snap(rows: list, ats: list) -> list:
  "The goal cells of ROWS, as they are right now."
  return [[_cell(r, at) for at in ats] for r in rows]

def _restore(rows: list, ats: list, snap: list) -> None:
  "Put those goal cells back, so the next round starts blind."
  for r, vs in zip(rows, snap):
    for at, v in zip(ats, vs):
      if at < len(r): r[at] = v

def _watched(label, bag: list):
  "LABEL, keeping a copy of every batch it hands back."
  out: list = []
  def wrapped(row: list) -> list:
    got = label(row)
    copy = list(got)
    out.append(copy)
    bag.append(copy)
    return got
  return wrapped, out

#-- scoring a champion -------------------------------------
def _scored(row: list, ats: list) -> bool:
  "Are all of ROW's goals filled in with numbers?"
  return all(not isinstance(_cell(row, at), str) for at in ats)

def _ydist(ref: "ezr.TBL", row: list, ats: list) -> float:
  "Distance to the ideal corner; an unscored batch is the worst."
  if row is None or not _scored(row, ats): return WORST
  return ydist(ref, row)

#-- the one judgement both requests share ------------------
def _verdict(ours: list, theirs: list) -> str:
  """'better', 'same' or 'worse', on two columns of numbers where
  smaller is better.  'same' unless all three tests say the two
  columns are telling different stories."""
  if len(ours) < 2 or len(theirs) < 2: return "same"
  if same(ours, theirs, eps=COHEN): return "same"
  a = sum(ours) / len(ours)
  b = sum(theirs) / len(theirs)
  if a == b: return "same"
  return "better" if a < b else "worse"

#-- the two requests ---------------------------------------
def vs_random(rows: list[list], label, budget: int = BUDGET) -> str:
  """Are `choose`'s picks better than the same number of random
  tastings?  'better', 'same' or 'worse'.

  ROWS is [header, *data] with the goal cells blank; LABEL(row)
  tastes one batch.  The race is run REPEATS times a side, so
  LABEL is called up to 2*REPEATS*BUDGET times.  ROWS is handed
  back as it arrived: whatever LABEL writes into a row is put
  back between rounds."""
  if not rows: raise ValueError("step10: no header row")
  head = rows[0]
  tbl  = _table(rows)
  data = tbl.rows
  if not data or budget <= 0: return "same"
  budget = min(budget, len(data))
  ats    = _goalAts(tbl)
  if not ats: return "same"
  snap  = _snap(data, ats)
  seen: list = []                     # every batch either side tasted
  mine, yours, seed0 = [], [], ezr.the.Seed
  try:
    for i in range(REPEATS):
      seed = seed0 + 7919 * (i + 1)   # a different month each round
      bite, _ = _watched(label, seen) # our panel
      try:
        ezr.the.Seed = seed
        pick = choose(rows, bite, budget)
      finally:
        ezr.the.Seed = seed0
      mine += [None if pick is None else list(pick)]
      _restore(data, ats, snap)
      bite, got = _watched(label, seen)   # the straw man
      st = random.getstate()
      try:
        random.seed(seed)
        grabs(tbl, budget, bite)
      finally:
        random.setstate(st)
      yours += [list(got)]
      _restore(data, ats, snap)
  finally:
    ezr.the.Seed = seed0
    _restore(data, ats, snap)
  good = [r for r in seen if _scored(r, ats)]
  if not good: return "same"
  ref = Tbl([head] + good)            # one scale for both sides
  xs  = [_ydist(ref, r, ats) for r in mine]
  ys  = [min((_ydist(ref, r, ats) for r in rs), default=WORST)
         for rs in yours]
  return _verdict(xs, ys)

def vs_baseline(train: list[list], test: list) -> str:
  """Is `guess` more accurate on TEST than always predicting
  TRAIN's mean Quality+?  'better', 'same' or 'worse'.

  TRAIN is [header, *data]; TEST is a list of batches (a repeated
  header row is ignored).  Unscored test batches are skipped, and
  'same' comes back if fewer than two are scored."""
  m  = _model(train)
  at = m.at
  xs, ys = [], []
  for r in _data(train, test):
    y = _cell(r, at)
    if isinstance(y, str): continue         # "?": nothing to grade
    xs += [abs(guess(train, r) - y)]
    ys += [abs(m.mu - y)]
  return _verdict(xs, ys)

#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)

def eg_step10() -> None:
  "Read -File, then settle both arguments."
  rows = list(csv(ezr.the.File))
  head, data = rows[0], rows[1:]

  print(f"\n# vs_random: {REPEATS} races, {BUDGET} tastings a side")
  blind, label, n = step5.hide(rows)
  t0  = time.time()
  out = vs_random(blind, label, BUDGET)
  dt  = time.time() - t0
  full = Tbl(rows)
  print(f"  our picks are '{out}' than tasting at random")
  print(f"  ({n.calls} label calls, {say(dt)}s)")
  blanks = sum(1 for r in blind[1:] for c in full.y
               if r[c.at] != "?")
  print(f"  goal cells left filled in by the race: {blanks}")

  rng  = random.Random(ezr.the.Seed)
  shuf = rng.sample(data, len(data))
  k    = len(shuf) // 2
  train, test = [head] + shuf[:k], shuf[k:]
  m, at = (mm := _model(train)), mm.at
  t0  = time.time()
  out = vs_baseline(train, test)
  dt  = time.time() - t0
  err = base = cnt = 0
  for r in test:
    y = _cell(r, at)
    if isinstance(y, str): continue
    cnt  += 1
    err  += abs(guess(train, r) - y)
    base += abs(m.mu - y)
  cnt = max(1, cnt)
  print(f"\n# vs_baseline ({head[at]}): trained on {k}, "
        f"tested on {cnt}")
  print(f"  our scoring is '{out}' than always-the-mean")
  print(f"  mean abs error = {say(err/cnt)} "
        f"(the mean itself = {say(base/cnt)})")
  print(f"  ({say(dt)}s)")

if __name__ == "__main__":
  ezr.main(sys.argv[1:] or ["--step10"], globals())
