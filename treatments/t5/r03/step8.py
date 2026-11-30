#!/usr/bin/env python3 -B
"""
step8.py: the smallest change to the chemistry that lifts a batch.

  "This batch is heading for a poor score.  What's the
   smallest change to its chemistry that would lift it?"
                                   -> fix(train, row)

  "If we can only adjust sulphates and acidity, how should we
   change them to move this batch up a grade?"
          -> fix(train, row, only=["Sulphates", "acidity"])

Rows arrive as a list of lists: row[0] of TRAIN is the header
of strings, the rest are numbers.  In the header a name ending
in "+" is a goal to maximize, "-" one to minimize, everything
else a lab reading.  The score under discussion is Quality+,
the panel's mark, found the way step2 finds it.

fix() returns a plan: {reading: the value to move it to}, for
the few readings that need to move.  An empty dict means "we
can find no change to the lab sheet that this model expects
to lift the batch" -- the honest answer when it happens, and
better than inventing a dose.

What may move.  Lab readings only.  Quality+ is the thing we
are trying to lift, and Alcohol- is the other goal, so
neither is ever returned: a plan that says "add alcohol" is
one goal paid for with another, and no winemaker can act on
"raise the panel's score" at the press.  Symbolic readings
are left alone too ("more north-facing" is not a dose).  ONLY
narrows that set further, by name: a name is matched exactly
first, and then loosely, so "acidity" reaches both
Fixedacidity and Volatileacidity, while "Alcohol-" reaches
nothing, being a goal.

How the plan is found.  The judge is step2's fitted model --
the same model step2, step3 and step7 answer with, so a plan
that lifts the number here lifts the number they report.
Around the batch as it stands, each allowed reading is moved
up and down by half, one, and two standard deviations of what
the cellar has actually seen, and never outside the middle
96% of past readings: the plan stays inside chemistry this
cellar has made before.  The move with the best lift per unit
of change is kept, then the next, up to MAX_COLS (3) readings
-- a plan that touches everything is not a plan.  The search
stops as soon as the batch is up one grade, where a grade is
the finest step the panel records (whole marks, here, read
from the training scores, not typed in).

Then the plan is pulled back in: every change is shrunk
towards zero, and dropped entirely if that still holds the
lift.  That is what makes the answer the *smallest* change
rather than the first one found.  Finally the doses are
rounded to three figures (0.66, not 0.6583333) and the
rounded plan is re-checked, so what comes back is both
writable and tested.

Costs.  One fit of step2's model is shared by every call and
cached on the train rows; each candidate dose is one guess,
cached per plan, and every search is held to PER_ROW seconds
with a whole-split ceiling of BUDGET seconds.  So 50 plans
plus the fit run in well under 90 seconds, and if the laptop
is slow the searches get shorter rather than the deadline
getting missed.
"""
import math
import random
import sys
import time

import ezr
import step2

GOOD      = 6.0   # at or above this, a batch scored well
FIT_SECS  = 18    # cap on step2's fitting, for one split
TUNE_SECS = 5     # ... of which this much may go to tuning
MAX_COLS  = 3     # most readings one plan may touch
STEPS     = (.5, 1, 2)          # moves to try, in sds
SHRINK    = (0, .25, .5, .75)   # ... then pull them back
KEEP_COLS = 4     # readings still in play after round one
PENALTY   = .25   # the price of touching one more reading
EDGE      = .02   # stay inside this quantile of past batches
PER_ROW   = .8    # seconds of searching, per fix call
LEAN      = .15   # ... once the whole budget is spent
BUDGET    = 50    # seconds of searching, per train rows


#-- misc ---------------------------------------------------
def _num(v):
  "Is V a number we can do arithmetic on?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _bare(s):
  "A column name, with any goal mark taken off."
  s = str(s).strip()
  return s[:-1].strip() if s and s[-1] in "+-!" else s


def _better(names, at):
  "+1 if a bigger score is the better score, -1 if smaller."
  s = str(names[at]).strip()
  return -1 if s and s[-1] == "-" else 1


def _key(s):
  "A column name, squashed, for matching what the user asked for."
  return _bare(s).lower().replace(" ", "").replace("_", "")


def _nice(v):
  "A dose the cellar would write down: three figures."
  v = float(v)
  if v == 0: return 0.0
  p = min(6, max(0, 2 - math.floor(math.log10(abs(v)))))
  return round(v, p)


#-- the readings we may move -------------------------------
def _col(rows, j):
  "Column J's scale and its plausible range; None if unmovable."
  vs = sorted(r[j] for r in rows if len(r) > j and _num(r[j]))
  if len(vs) < 8 or vs[0] == vs[-1]: return None
  col = ezr.adds(vs)
  sd  = ezr.div(col) or (vs[-1] - vs[0]) / 6
  q   = lambda p: vs[min(len(vs) - 1, max(0, int(p * len(vs))))]
  return ezr.o(at=j, mu=col.mu, sd=sd,
               lo=q(EDGE), hi=q(1 - EDGE))


def _grade(rows, at):
  "One grade: the finest step the panel ever recorded."
  vs   = sorted({r[at] for r in rows
                 if len(r) > at and _num(r[at])})
  gaps = [b - a for a, b in zip(vs, vs[1:]) if b > a]
  if not gaps: return 1.0
  return max(min(gaps), (vs[-1] - vs[0]) / 10)


def _cur(row, c):
  "Where this reading sits now; typical, when it is unknown."
  v = row[c.at] if len(row) > c.at else "?"
  return float(v) if _num(v) else c.mu


#-- the model, fit once ------------------------------------
def _fitted(train):
  "step2's model, on a budget that leaves us time to answer."
  old = (step2.FIT_SECS, step2.TUNE_SECS)
  step2.FIT_SECS  = min(step2.FIT_SECS,  FIT_SECS)
  step2.TUNE_SECS = min(step2.TUNE_SECS, TUNE_SECS)
  try:              return step2._model(train)
  except Exception: return None
  finally: step2.FIT_SECS, step2.TUNE_SECS = old


_INFO = ezr.o(key=None, val=None)


def _build(train):
  "Everything a plan needs, built one time only."
  if not train or len(train) < 2: return None
  names = [str(s) for s in train[0]]
  at    = step2._target(names)
  if not 0 <= at < len(names): at = len(names) - 1
  goals = {i for i, s in enumerate(names)
           if s.strip() and s.strip()[-1] in "+-!"} | {at}
  rows = []
  for r in train[1:]:
    if not isinstance(r, (list, tuple)): continue
    q = list(r) + ["?"] * (len(names) - len(r))
    if _num(q[at]): rows += [q]
  if not rows: return None
  cols, order = {}, []
  for j in range(len(names)):
    if j in goals: continue
    if (c := _col(rows, j)):
      cols[j] = c
      order  += [j]
  if not order: return None
  return ezr.o(train=train, names=names, at=at, rows=rows,
               better=_better(names, at), cols=cols, order=order,
               grade=_grade(rows, at), spent=0.0,
               model=_fitted(train))


def _info(train):
  "Cache on TRAIN: one fit, one set of scales, per split."
  key = (id(train), len(train), id(train[0]) if train else 0)
  if _INFO.key != key: _INFO.key, _INFO.val = key, _build(train)
  return _INFO.val


def _eval(info, row, cells, cache):
  """Expected Quality+ for ROW with CELLS changed.

  Remembered per plan, so the greedy rounds and the pull-back
  never pay twice for the same chemistry."""
  key = tuple(sorted(cells.items()))
  if key in cache: return cache[key]
  q = list(row)
  for j, v in cells.items():
    if len(q) > j: q[j] = v
  try:              y = float(step2.guess(info.train, q))
  except Exception: y = None
  cache[key] = y
  return y


#-- which readings the winemaker will allow ----------------
def _wanted(info, only):
  "The movable readings, narrowed to ONLY if ONLY was given."
  if only is None:
    return [info.cols[j] for j in info.order]
  if not isinstance(only, (list, tuple, set)): only = [only]
  picks = []
  for s in only:
    q = _key(s)
    if not q: continue
    hit = [j for j in info.order if _key(info.names[j]) == q]
    if not hit:                       # 'acidity' -> both acidities
      hit = [j for j in info.order
             if q in _key(info.names[j])
             or _key(info.names[j]) in q]
    picks += [j for j in hit if j not in picks]
  return [info.cols[j] for j in sorted(picks)]


#-- the search ---------------------------------------------
def _round(info, row, chg, imp, y0, pool, cache, dl):
  "The one move, over POOL, with the best lift per unit of change."
  best, seen = None, []
  for c in pool:
    if c.at in chg: continue
    cur, top = _cur(row, c), None
    for s in (1, -1):
      for f in STEPS:
        if time.time() > dl: return best, seen
        v = min(c.hi, max(c.lo, cur + s * f * c.sd))
        if abs(v - cur) <= 1e-12: continue
        cells = dict(chg)
        cells[c.at] = v
        y = _eval(info, row, cells, cache)
        if y is None: continue
        got = (y - y0) * info.better
        if top is None or got > top: top = got
        gain = got - imp
        if gain <= 1e-9: continue
        rate = gain / (abs(v - cur) / c.sd + PENALTY)
        if best is None or rate > best[0]:
          best = (rate, c, v, got)
    if top is not None: seen += [(top, c)]
  return best, seen


def _polish(info, row, chg, y0, keep, cache, dl):
  "Shrink every move as far as it will go without losing the lift."
  for j in list(chg):
    cur = _cur(row, info.cols[j])
    for f in SHRINK:
      if time.time() > dl: return chg
      trial = dict(chg)
      if f == 0: trial.pop(j)
      else:      trial[j] = cur + f * (chg[j] - cur)
      if j in trial and abs(trial[j] - cur) <= 1e-12:
        trial.pop(j)
      y = _eval(info, row, trial, cache) if trial else y0
      if y is None: continue
      if (y - y0) * info.better >= keep - 1e-9:
        chg = trial
        break
  return chg


def _tidy(info, row, chg, y0, cache):
  "Round the plan to numbers the cellar would write down."
  if not chg: return {}
  y   = _eval(info, row, chg, cache)
  imp = 0.0 if y is None else (y - y0) * info.better
  nice = {}
  for j, v in chg.items():
    w = _nice(v)
    if abs(w - _cur(row, info.cols[j])) > 1e-12: nice[j] = w
  if nice and imp > 0:
    y2 = _eval(info, row, nice, cache)
    if y2 is not None and (y2 - y0) * info.better >= .8 * imp:
      chg = nice
  return {info.names[j]: round(float(v), 6)
          for j, v in sorted(chg.items())}


#-- the answer ---------------------------------------------
def fix(train, row, only=None):
  """The smallest change to ROW's chemistry that lifts its score.

  Returns {the header's name for a reading: the value to move
  it to}, for the few readings that must move -- at most
  MAX_COLS (3) of them, each held inside the range this
  cellar has already seen, and each shrunk as far as it will
  go while keeping the lift.  The search stops once the batch
  is up one grade (the finest step the panel records).

  ONLY, if given, is a list of column names: nothing outside
  that list is touched.  Goal columns (Quality+, Alcohol-)
  are never returned, with or without ONLY, since they are
  not chemistry the cellar can set.

  An empty dict means no change we tried is expected to lift
  this batch -- which is the honest answer, and the one to
  give rather than a dose we cannot stand behind."""
  info = _info(train)
  if info is None or not isinstance(row, (list, tuple)): return {}
  pool = _wanted(info, only)
  if not pool: return {}
  t0    = time.time()
  dl    = t0 + (PER_ROW if info.spent < BUDGET else LEAN)
  cache = {}
  y0    = _eval(info, row, {}, cache)
  if y0 is None: return {}
  chg, imp, target = {}, 0.0, info.grade
  for rnd in range(min(len(pool), MAX_COLS)):
    if imp >= target - 1e-9 or time.time() > dl: break
    best, seen = _round(info, row, chg, imp, y0, pool, cache, dl)
    if best is None: break
    _, c, v, imp = best
    chg[c.at] = v
    if rnd == 0 and len(pool) > KEEP_COLS:
      rank = {}
      for got, cc in seen:
        rank[cc.at] = max(rank.get(cc.at, -1e30), got)
      pool = sorted(pool,
                    key=lambda z: -rank.get(z.at, -1e30))[:KEEP_COLS]
      if c not in pool: pool = [c] + pool[:KEEP_COLS - 1]
  out = {}
  if imp > 1e-9:
    chg = _polish(info, row, chg, y0, min(imp, target), cache, dl)
    out = _tidy(info, row, chg, y0, cache)
  info.spent += time.time() - t0
  return out


#-- demo ---------------------------------------------------
def _lift(train, row, plan):
  "What the model says this plan is worth, in marks."
  if not plan: return 0.0
  info = _info(train)
  q    = list(row)
  for name, v in plan.items():
    q[info.names.index(name)] = v
  try:
    return ((step2.guess(train, q) - step2.guess(train, row))
            * info.better)
  except Exception:
    return 0.0


def _size(train, row, plan):
  "How big the plan is, in standard deviations of the cellar."
  info = _info(train)
  tot  = 0.0
  for name, v in plan.items():
    c    = info.cols[info.names.index(name)]
    tot += abs(v - _cur(row, c)) / c.sd
  return tot


def _words(train, row, plan):
  "The plan as one line: 'Sulphates 0.56 -> 0.78'."
  info = _info(train)
  if not plan: return "no change we tried is expected to help"
  bits = []
  for name, v in plan.items():
    c = info.cols[info.names.index(name)]
    bits += [f"{_bare(name)} {ezr.say(_cur(row, c), 3)}"
             f" -> {ezr.say(v, 3)}"]
  return ", ".join(bits)


def _demo(file):
  "Plan 50 poorly scoring held out batches, then a limited plan."
  rows = list(ezr.csv(file))
  hdr, data = rows[0], rows[1:]
  random.seed(ezr.the.Seed)
  data  = random.sample(data, len(data))
  n     = min(320, max(1, len(data) // 5))
  test, train = data[:n], [hdr] + data[n:]
  info  = _info(train)
  at, mark = info.at, info.better
  poor  = [r for r in test
           if ((r[at] < GOOD) if mark > 0 else (r[at] > GOOD))][:50]
  t0    = time.time()
  plans = [(r, fix(train, r)) for r in poor]
  said  = [(r, p) for r, p in plans if p]
  print(f"\n-- fixing {len(poor)} poorly scoring batches "
        f"(of {len(test)} held out) --")
  print(f"  grade (panel step) : {ezr.say(info.grade, 2)}")
  print(f"  plans found        : {len(said)} of {len(plans)}")
  if said:
    print(f"  readings per plan  : "
          f"{ezr.say(sum(len(p) for _, p in said)/len(said), 2)}")
    print(f"  predicted lift     : "
          f"{ezr.say(sum(_lift(train, r, p) for r, p in said)/len(said), 2)}"
          f" marks")
    print(f"  size of the change : "
          f"{ezr.say(sum(_size(train, r, p) for r, p in said)/len(said), 2)}"
          f" sds")
  print(f"  seconds            : {ezr.say(time.time() - t0, 1)}")

  print("\n-- a few plans in full ---------------------------")
  for r, p in said[:3]:
    print(f"\n  panel said {hdr[at]} = {ezr.say(r[at], 2)}, "
          f"we expect {ezr.say(step2.guess(train, r), 2)}")
    print(f"    anything    : {_words(train, r, p)}")
    q = fix(train, r, only=["Sulphates", "acidity"])
    print(f"    sulphates +"
          f" acidity only : {_words(train, r, q)}")
    g = fix(train, r, only=["Alcohol-", "Quality+"])
    print(f"    goals only  : {_words(train, r, g)}"
          f"   (goals are not chemistry)")
  print(f"\n  seconds, all answers : "
        f"{ezr.say(time.time() - t0, 1)}")


if __name__ == "__main__":
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
