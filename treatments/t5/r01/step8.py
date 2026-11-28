#!/usr/bin/env python3 -B
"""
step8.py: two more answers for the winemaker, built on ezr and
step2.

  fix(train, row, only=None) -> {reading: new value}

Two requests, one function.

  "This batch is heading for a poor score.  What is the smallest
   change to its chemistry that would lift it?"
        fix(train, row)

  "If we can only adjust sulphates and acidity, how should we
   change them to move this batch up a grade?"
        fix(train, row, ["Sulphates", "acidity"])

Rows arrive as before: train[0] is the header (strings) and the
rest are numbers; `+` marks what to maximize, `-` what to
minimize, everything else is a lab reading.  step2.goalAt finds
the panel's score (Quality+).

Whose opinion is this?  step2's forest -- the same number we
quote in step2, step3 and step7 -- so this layer can never
contradict the earlier ones.  `fix` asks it the one question it
can answer honestly: if this batch had arrived with *that* lab
sheet instead, what would we have expected?  Everything below is
a search over those what-ifs.

What may change.  Lab readings only.  We rewrite the header the
way step2 does -- Quality+ the only goal, Alcohol- marked X and
so skipped -- and then the table's own x columns *are* the
readings, by construction.  So no answer here can ask the
winemaker to change a goal: not the score itself, and not the
alcohol they are also trying to hold down.  `only` narrows that
set further; a name in `only` that is a goal, or that we do not
recognize, is simply dropped.  Names are matched loosely (case
and punctuation ignored, then by substring), so "acidity" picks
up both acidity columns and "sulphates" finds Sulphates.

What "smallest" means.  Two things at once, because a winemaker
feels both: how far a dial has to move, and how many dials have
to move at all.  Distance is measured in standard deviations of
that reading across past batches -- the only scale that lets
chlorides and free SO2 be compared -- and each extra reading
touched adds a flat PEN on top.  So one modest move beats two,
and a move inside the normal spread beats a heroic one.

What "up a grade" means.  The panel writes whole points, and we
read that step size out of the training scores rather than
assuming it.  For a batch under the cellar's line of 6, the aim
is whichever comes first: one grade up, or over the line.  If
the aim is out of reach with the readings we are allowed, we
return the best real lift we found instead of nothing, and the
demo reports how often that happens.

How the search goes.  New values are not invented: each reading
offers a grid of values taken from past batches (quantiles, plus
the two extremes), so every answer is a chemistry the cellar has
actually seen, not an extrapolation.  Then a forward beam search
-- add one reading at a time, keep only steps that raise the
expected score, keep the BEAM best partial answers, at most MAXK
readings deep.  Whatever it finds is then trimmed: drop any
reading the answer does not need, pull every remaining value
back toward where it started as far as the lift survives, and
round the numbers to something a person would say.  Nothing is
rounded or trimmed unless the model still predicts the same
lift afterwards, so the dict we hand back is a change we can
stand behind.

Speed.  The forest is grown at most once per train set (with a
cap on the clock) and every what-if after that is eight tree
walks.  One `fix` is a few thousand of those, and carries its
own clock: MOST seconds, after which it stops deepening and
returns the best it has.  So 50 poor batches cost a few seconds
of forest plus at most 50*MOST of search -- comfortably inside
the 90 the winemaker allows.
"""
import sys, time, random
import ezr, step2

LINE  = 6.0    # the cellar's line: at this score or better, good
MAXK  = 3      # fix: most readings to touch in one answer
BEAM  = 6      # fix: partial answers kept while searching
CUTS  = 12     # fix: new values to try, per reading
PEN   = 0.35   # fix: cost of touching one more reading, in sds
W     = 0.05   # fix: how much the beam cares about cost
TOL   = 0.15   # fix: round a value within this much of a sd
MOST  = 1.2    # fix: seconds any one answer may spend searching
SHARE = 20.0   # seconds any one forest may spend growing
KEEP  = 512    # most batches to cache an answer for
HOW   = 50     # demo: poor batches to fix

#-- small things -------------------------------------------
def _num(v: ezr.ATOM) -> bool:
  "Is this cell a usable number?"
  return not isinstance(v, bool) and isinstance(v, (int, float))

def _clean(s: str) -> str:
  "A column name, stripped down to what a person would type."
  s = s[:-1] if s and s[-1] in "+-!X" else s
  return "".join(ch for ch in s.lower() if ch.isalnum())

def _patch(row: ezr.ROW, move: dict) -> ezr.ROW:
  "This batch, as if its lab sheet had said MOVE instead."
  out = list(row)
  for at, v in move.items(): out[at] = v
  return out

#-- the train set ------------------------------------------
def _key(train: ezr.ROWS) -> tuple:
  "A cheap fingerprint for one train set."
  return (len(train), tuple(str(s) for s in train[0]),
          tuple(train[1]) if len(train) > 1 else (),
          tuple(train[-1]))

_SEEN: dict = {}

def _seen(train: ezr.ROWS) -> ezr.o:
  "All we know about one train set, built once."
  if not train or not train[0]:
    raise ValueError("step8: no train rows given")
  if not all(isinstance(s, str) for s in train[0]):
    raise ValueError("step8: train[0] must be the header")
  k = _key(train)
  if k not in _SEEN:
    _SEEN.clear()                   # one train set at a time
    _SEEN[k] = _setup(train)
  return _SEEN[k]

def _capped(fn, *args):
  "Run FN with a cap on how long a new forest may grow."
  old = step2.BUDGET
  try:
    step2.BUDGET = min(old, SHARE)
    return fn(*args)
  finally:
    step2.BUDGET = old

def _setup(train: ezr.ROWS) -> ezr.o:
  "The readings we may touch, the values to try, the panel scale."
  names = list(train[0])
  at    = step2.goalAt(names)
  m     = _capped(step2._model, train)      # what `guess` uses
  tbl   = ezr.Tbl([step2.xnames(names, at)] + m.data)
  if not tbl.x: raise ValueError("step8: no lab readings")
  grid, sd, ats = {}, {}, []
  for col in tbl.x:
    if type(col) is not ezr.Num: continue   # readings are nums
    xs = sorted(float(r[col.at]) for r in m.data
                if col.at < len(r) and _num(r[col.at]))
    if len(xs) < 2 or xs[0] == xs[-1]: continue
    k  = max(1, len(xs)//(CUTS+1))
    vs = sorted(set(xs[k-1:-1:k] + [xs[0], xs[-1]]))
    if len(vs) < 2: continue
    ats       += [col.at]
    grid[col.at] = vs
    sd[col.at]   = (col.sd or (xs[-1]-xs[0])/4) or 1.0
  if not ats: raise ValueError("step8: no readings we may change")
  ys   = sorted({float(r[at]) for r in m.data})
  gaps = [b-a for a, b in zip(ys, ys[1:])]
  return ezr.o(train=train, names=names, at=at, m=m, tbl=tbl,
               ats=ats, grid=grid, sd=sd,
               grade=(min(gaps) if gaps else 0.5),
               forests={}, outs={})

#-- what the forest expects --------------------------------
def _trees(c: ezr.o, row: ezr.ROW) -> list:
  """The trees `guess` would use for ROW.  Mirrors the choice
  inside step2.guess; we never change a goal cell, so every
  what-if about this batch reads the same forest."""
  m  = c.m
  ex = tuple(sorted(a for a in m.ok if row[a] != "?"))
  if ex not in m.forests and len(m.forests) >= 2: ex = ()
  return _capped(step2.forest, m, ex)

def _of(c: ezr.o, ts: list, row: ezr.ROW) -> float:
  "The Quality+ to expect for one lab sheet.  step2.guess's own."
  y = sum(ezr.leaf(t, row).q for t in ts) / len(ts)
  return float(min(c.m.hi, max(c.m.lo, y)))   # stay in range

#-- which readings we may touch ----------------------------
def _cols(c: ezr.o, only) -> list:
  "The readings ONLY asks for.  A goal can never get in."
  if only is None: return list(c.ats)
  if isinstance(only, str): only = [only]
  out = []
  for s in only:
    k   = _clean(str(s))
    hit = [at for at in c.ats if _clean(c.names[at]) == k]
    if not hit and k:
      hit = [at for at in c.ats if k in _clean(c.names[at])]
    for at in hit:
      if at not in out: out += [at]
  return out

#-- the search ---------------------------------------------
def _rank(y: float, cost: float, aim: float, y0: float) -> tuple:
  "Better answers reach the aim, then cost less, then lift more."
  if y >= aim - 1e-9: return (2, -cost, y - y0)
  return (1, round(y - y0, 2), -cost)

def _search(c: ezr.o, row: ezr.ROW, ats: list, ts: list,
            y0: float, aim: float, stop: float) -> tuple:
  """Forward beam search: add one reading at a time, and only
  when it raises the expected score."""
  best, beam, done = (y0, 0.0, {}), [(y0, 0.0, {})], 0
  for _ in range(MAXK):
    nxt, late = [], False
    for y, cost, move in beam:
      if time.time() > stop: late = True; break
      for at in ats:
        if at in move: continue
        orig, sd = float(row[at]), c.sd[at]
        for v in c.grid[at]:
          if abs(v - orig) < 1e-12: continue
          m2 = dict(move); m2[at] = v
          y2 = _of(c, ts, _patch(row, m2))
          if y2 <= y + 1e-9: continue     # a step must help
          c2 = cost + abs(v - orig)/sd + PEN
          nxt += [(y2, c2, m2)]
          if _rank(y2, c2, aim, y0) > _rank(best[0], best[1],
                                            aim, y0):
            best = (y2, c2, m2)
    if not nxt or late: break
    nxt.sort(key=lambda z: -(z[0] - W*z[1]))
    beam = nxt[:BEAM]
    if best[0] >= aim - 1e-9:
      done += 1                  # one more look for a cheaper way
      if done >= 2: break
  return best

#-- trim it back -------------------------------------------
def _needed(c: ezr.o, row: ezr.ROW, ts: list, move: dict,
            need: float) -> dict:
  "Drop any reading the answer can do without."
  out = dict(move)
  for at in sorted(out, key=lambda a: abs(out[a]-float(row[a]))
                                      / c.sd[a]):
    if len(out) < 2: break
    cand = {k: v for k, v in out.items() if k != at}
    if _of(c, ts, _patch(row, cand)) >= need: out = cand
  return out

def _pulled(c: ezr.o, row: ezr.ROW, ts: list, move: dict,
            need: float) -> dict:
  "Pull every value back toward where it started, as far as it goes."
  out = dict(move)
  for at in list(out):
    orig = float(row[at])
    opts = [v for v in c.grid[at]
            if (v - orig)*(out[at] - orig) > 0
            and abs(v - orig) < abs(out[at] - orig)]
    opts.sort(key=lambda v: abs(v - orig))
    for v in opts:
      cand = dict(out); cand[at] = v
      if _of(c, ts, _patch(row, cand)) >= need:
        out = cand; break
  return out

def _tidy(c: ezr.o, row: ezr.ROW, ts: list, move: dict,
          need: float) -> dict:
  "Numbers a cellar hand would say, if the lift survives them."
  out = dict(move)
  for at in list(out):
    v, orig, tol = out[at], float(row[at]), TOL * c.sd[at]
    for p in (0, 1, 2, 3):
      w = round(v, p)
      if abs(w - v) <= tol and (w - orig)*(v - orig) > 0:
        cand = dict(out); cand[at] = w
        if _of(c, ts, _patch(row, cand)) >= need:
          out = cand; break
  return out

#-- fix ----------------------------------------------------
def _fix(c: ezr.o, row: ezr.ROW, ats: list) -> dict:
  "One answer, worked out once."
  ts   = _trees(c, row)
  y0   = _of(c, ts, row)
  aim  = (y0 + c.grade if y0 >= LINE
          else min(y0 + c.grade, LINE))      # a grade, or the line
  stop = time.time() + MOST
  y, _, move = _search(c, row, ats, ts, y0, aim, stop)
  if not move or y <= y0 + 1e-9: return {}
  need = (aim - 1e-9) if y >= aim - 1e-9 else (y - 1e-9)
  move = _needed(c, row, ts, move, need)
  move = _pulled(c, row, ts, move, need)
  move = _tidy(c, row, ts, move, need)
  if _of(c, ts, _patch(row, move)) <= y0 + 1e-9: return {}
  ups  = sorted(move, key=lambda a: -abs(move[a]-float(row[a]))
                                     / c.sd[a])
  return {c.names[at]: float(move[at]) for at in ups}

def fix(train: ezr.ROWS, row: ezr.ROW, only=None) -> dict:
  """The smallest change to this batch's chemistry that we expect
  to raise its Quality+: a dict from lab-reading column name to
  the new value.  ONLY, if given, limits which readings may
  change (goal columns never may).  An empty dict means nothing
  we are allowed to touch is predicted to help."""
  c   = _seen(train)
  ats = _cols(c, only)
  if not ats: return {}
  k = (tuple(row), tuple(ats))
  if k not in c.outs:
    if len(c.outs) > KEEP: c.outs.clear()
    c.outs[k] = _fix(c, row, ats)
  return dict(c.outs[k])

#-- demo ---------------------------------------------------
def _after(names: list, row: ezr.ROW, out: dict) -> ezr.ROW:
  "The batch as the answer would have it."
  r = list(row)
  for name, v in out.items(): r[names.index(name)] = v
  return r

def _words(names: list, row: ezr.ROW, out: dict) -> str:
  "One answer, as the cellar would say it."
  if not out: return "(nothing we may change is predicted to help)"
  return ", ".join(f"{k} {ezr.say(float(row[names.index(k)]),3)}"
                   f" -> {ezr.say(v,3)}" for k, v in out.items())

def _report(train: ezr.ROWS, rows: ezr.ROWS, outs: list,
            secs: float, tag: str) -> None:
  "How the answers came out, measured with step2.guess itself."
  c, names = _seen(train), _seen(train).names
  n    = max(1, len(rows))
  got  = sum(1 for o in outs if o)
  dials = sum(len(o) for o in outs)
  lift = move = grade = 0.0
  for row, out in zip(rows, outs):
    y0 = step2.guess(train, row)
    y1 = step2.guess(train, _after(names, row, out)) if out else y0
    lift += y1 - y0
    grade += y1 >= min(y0 + c.grade, LINE) - 1e-9 and bool(out)
    for k, v in out.items():
      at = names.index(k)
      move += abs(v - float(row[at])) / c.sd[at]
  print(f"# {tag}: {len(rows)} batches in {secs:.1f}s")
  print(f"  we found a lift for          {got}/{len(rows)}")
  print(f"  readings touched, mean       {ezr.say(dials/n,2)}")
  print(f"  move per reading, in sds     {ezr.say(move/max(1,dials),2)}")
  print(f"  expected lift, mean          {ezr.say(lift/n,2)}")
  print(f"  reached a grade (or the line) {int(grade)}/{len(rows)}")

def main(args: list[str]) -> None:
  "step8.py [file.csv] -- fix the batches heading for a poor score."
  rows = list(ezr.csv(args[0] if args else ezr.the.File))
  random.seed(ezr.the.Seed)
  data = rows[1:]
  random.shuffle(data)
  n     = max(1, len(data)//5)
  test  = data[:n]
  train = [rows[0]] + data[n:]
  c     = _seen(train)
  print(f"# {len(train)-1} past batches, one grade ="
        f" {ezr.say(c.grade,2)} points")
  poor = [r for r in test if step2.guess(train, r) < LINE][:HOW]
  if not poor: poor = test[:HOW]

  t0   = time.time()
  outs = [fix(train, r) for r in poor]
  _report(train, poor, outs, time.time()-t0, "fix, any reading")
  print("# a few answers")
  for row, out in list(zip(poor, outs))[:4]:
    y0 = step2.guess(train, row)
    y1 = step2.guess(train, _after(c.names, row, out)) if out else y0
    print(f"  {ezr.say(y0,2)} -> {ezr.say(y1,2)}:"
          f" {_words(c.names, row, out)}")

  pair = ["Sulphates", "acidity"]
  t1   = time.time()
  few  = poor[:12]
  outs = [fix(train, r, pair) for r in few]
  _report(train, few, outs, time.time()-t1,
          "fix, sulphates and acidity only")
  for row, out in list(zip(few, outs))[:4]:
    y0 = step2.guess(train, row)
    y1 = step2.guess(train, _after(c.names, row, out)) if out else y0
    print(f"  {ezr.say(y0,2)} -> {ezr.say(y1,2)}:"
          f" {_words(c.names, row, out)}")
  goals = [s for s in rows[0] if s[-1] in "+-!"]
  print(f"  (goals, never touched: {', '.join(goals)})")

if __name__ == "__main__": main(sys.argv[1:])
