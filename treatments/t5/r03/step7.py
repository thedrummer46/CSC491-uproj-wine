#!/usr/bin/env python3 -B
"""
step7.py: says good or poor, and says why in words.

  "This batch was flagged as poor.  Explain why in words my
   cellar staff will understand."   -> explain(train, row)

  "If a buyer asks why we rated this batch premium, give me a
   short reason I can defend."      -> explain(train, row)

  verdict(train, row)   'good' if the expected Quality+ reaches 6
  why(train, row)       the few readings that put it there
  explain(train, row)   both, in a sentence or two

Rows arrive as a list of lists: row[0] of TRAIN is the header
of strings, the rest are numbers.  In the header a name ending
in "+" is a goal to maximize, "-" one to minimize, everything
else a lab reading.  The score under discussion is Quality+,
the panel's mark, found the way step2 finds it.

verdict() asks step2's fitted model for the batch's expected
Quality+ and calls it 'good' at or above GOOD (6).  The row's
own score, if it carries one, is never read.

why() returns a rule: two or three conditions, each one true
of this batch, such that the past batches which meet all of
them mostly ended up with this batch's verdict.  It is grown
greedily -- take the condition that leaves the purest group,
then the next -- over conditions of the form "reading at or
below v" and "reading above v", where v is a rounded quantile
of that reading.  So the rule is in the cellar's own numbers
(0.66, 11.6), not in 0.6583333.

Two honesty rules.  A group is never allowed to shrink below
COVER of the training batches (and, only if nothing purer can
be found that way, SMALL of them), so a reason never rests on
three past batches.  And the purity quoted is measured on the
panel's recorded scores, not on the model's own guesses -- a
buyer can check it against the cellar's books.  When no rule
clears half, why() returns nothing rather than inventing a
reason.

Which columns may appear in a reason: every column but the
score itself, including Alcohol-.  Alcohol is a goal here,
but it is also a number the lab knows long before the panel
sits (so step2 guesses with it), and "alcohol above 11.6" is
something cellar staff and buyers both understand.

Costs.  One fit of step2's model is shared by every answer and
cached per train rows, and every batch's guess and rule are
cached per row.  Each candidate condition is kept as a bitmask
over the training batches, so growing a rule is a few hundred
integer ANDs: 320 verdicts plus 320 whys are well under a
second once the model is fit, and one train/test split stays
inside 90 seconds.
"""
import math
import random
import re
import sys
import time

import ezr
import step2

GOOD      = 6.0    # at or above this, a batch is good
FIT_SECS  = 20     # cap on step2's fitting, for one split
TUNE_SECS = 6      # ... of which this much may go to tuning
CUTS      = 12     # thresholds tried, per column
MAX_TERMS = 3      # most conditions in one reason
PURE      = .85    # pure enough: stop adding conditions
MOSTLY    = .6     # below this, try harder for a reason
HALF      = .5     # at or below this, say nothing
COVER     = .05    # smallest group a reason may rest on
SMALL     = .01    # ... and the fallback, when pushed


#-- misc ---------------------------------------------------
def _num(v):
  "Is V a number we can do arithmetic on?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _better(names, at):
  "+1 if a bigger score is the better score, -1 if smaller."
  s = str(names[at]).strip()
  return -1 if s and s[-1] == "-" else 1


_POP = getattr(int, "bit_count", None) or \
       (lambda x: bin(x).count("1"))


def _nice(v):
  "A threshold the cellar would write down: three figures."
  v = float(v)
  if v == 0: return 0.0
  p = min(6, max(0, 2 - math.floor(math.log10(abs(v)))))
  return round(v, p)


#-- plain English ------------------------------------------
_SAYS = {"<": "below", "<=": "at or below",
         ">": "above", ">=": "at or above"}

_WORDS = {"fixedacidity": "fixed acidity",
          "volatileacidity": "volatile acidity",
          "citricacid": "citric acid",
          "residualsugar": "residual sugar",
          "cl": "chloride", "chlorides": "chlorides",
          "freeso2": "free SO2", "totalso2": "total SO2",
          "totals02": "total SO2", "density": "density",
          "ph": "pH", "sulphates": "sulphates",
          "sulfates": "sulphates", "alcohol": "alcohol",
          "quality": "panel score"}


def _bare(s):
  "A column name, with any goal mark taken off."
  s = str(s).strip()
  return s[:-1].strip() if s and s[-1] in "+-!" else s


def _words(name):
  "A column name as cellar staff would say it."
  t = _bare(name) or "reading"
  k = t.lower().replace(" ", "").replace("_", "")
  if k in _WORDS: return _WORDS[k]
  parts = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", t).split()
  return " ".join(p if p.isupper() else p.lower()
                  for p in parts) or t


def _phrase(info, j, op, v):
  "One condition, in words: 'volatile acidity above 0.66'."
  return f"{_words(info.names[j])} {_SAYS[op]} {ezr.say(v, 3)}"


#-- the model, fit once ------------------------------------
def _fitted(train):
  "step2's model, on a budget that leaves us time to answer."
  old = (step2.FIT_SECS, step2.TUNE_SECS)
  step2.FIT_SECS  = min(step2.FIT_SECS,  FIT_SECS)
  step2.TUNE_SECS = min(step2.TUNE_SECS, TUNE_SECS)
  try:              return step2._model(train)
  except Exception: return None
  finally: step2.FIT_SECS, step2.TUNE_SECS = old


#-- candidate conditions, as bitmasks ----------------------
def _cands(rows, j):
  """Conditions on column J: (v, op, mask of rows that meet it).

  One mask per rounded quantile, each way round.  Rows whose
  cell is unknown meet neither condition: an unknown reading
  can never be part of a reason."""
  pairs = sorted((r[j], i) for i, r in enumerate(rows)
                 if _num(r[j]))
  if len(pairs) < 2 or pairs[0][0] == pairs[-1][0]: return []
  thrs = []
  for k in range(1, CUTS):
    v = _nice(pairs[(k * len(pairs)) // CUTS][0])
    if not thrs or v > thrs[-1]: thrs += [v]
  out, mask, p = [], 0, 0
  for v in thrs:
    while p < len(pairs) and pairs[p][0] <= v:
      mask |= 1 << pairs[p][1]
      p += 1
    if mask: out += [(v, "<=", mask)]
  known = mask
  while p < len(pairs):
    known |= 1 << pairs[p][1]
    p += 1
  for v, _, m in list(out):
    if (g := known ^ m): out += [(v, ">", g)]
  return out


#-- what both answers share, built once --------------------
_INFO = ezr.o(key=None, val=None)


def _build(train):
  "Everything the answers need, built one time only."
  if not train or len(train) < 2: return None
  names = [str(s) for s in train[0]]
  at    = step2._target(names)
  if not 0 <= at < len(names): at = len(names) - 1
  rows = []
  for r in train[1:]:
    if not isinstance(r, (list, tuple)): continue
    q = list(r) + ["?"] * (len(names) - len(r))
    if _num(q[at]): rows += [q]
  if not rows: return None
  better, good = _better(names, at), 0
  for i, r in enumerate(rows):
    y = r[at]
    if (y >= GOOD) if better > 0 else (y <= GOOD):
      good |= 1 << i
  n    = len(rows)
  info = ezr.o(train=train, names=names, at=at, rows=rows,
               better=better, n=n, good=good, all=(1 << n) - 1,
               cands={}, guesses={}, whys={},
               cover=max(12, int(COVER * n)),
               small=max(6, int(SMALL * n)))
  for j in range(len(names)):
    if j == at: continue
    if (cs := _cands(rows, j)): info.cands[j] = cs
  info.model = _fitted(train)
  return info


def _info(train):
  "Cache on TRAIN: one fit, one set of masks, per split."
  key = (id(train), len(train), id(train[0]) if train else 0)
  if _INFO.key != key: _INFO.key, _INFO.val = key, _build(train)
  return _INFO.val


def _guess(info, row):
  "step2's expected Quality+ for ROW, remembered per row."
  hit = info.guesses.get(id(row))      # the row is kept too, so
  if hit and hit[0] is row: return hit[1]   # no id gets reused
  try:              y = float(step2.guess(info.train, row))
  except Exception: y = None
  info.guesses[id(row)] = (row, y)
  return y


def _label(info, row):
  "(verdict, expected score) for ROW; 'poor' when we cannot say."
  y = _guess(info, row)
  if y is None: return "poor", None
  ok = (y >= GOOD) if info.better > 0 else (y <= GOOD)
  return ("good" if ok else "poor"), y


#-- growing one reason -------------------------------------
def _share(info, mask, label):
  "Of the batches in MASK, what share earned this verdict?"
  c = _POP(mask)
  if not c: return 0, 0.0
  p = _POP(mask & info.good)
  return c, (p if label == "good" else c - p) / c


def _grow(info, row, label, floor):
  "Greedily add conditions, keeping the group above FLOOR."
  cur, terms = info.all, []
  n, pure    = _share(info, cur, label)
  for _ in range(MAX_TERMS):
    if pure >= PURE: break
    best = None
    for j, cands in info.cands.items():
      x = row[j] if len(row) > j else "?"
      if not _num(x): continue
      for v, op, mask in cands:
        if x <= v if op == "<=" else x > v:
          m    = cur & mask
          c, q = _share(info, m, label)
          if c < floor: continue
          key = (round(q, 4), c)
          if best is None or key > best[0]:
            best = (key, j, v, op, m, c, q)
    if best is None or best[6] <= pure + 1e-9: break
    _, j, v, op, m, n, pure = best
    terms += [(j, op, v)]
    cur    = m
  return ezr.o(terms=terms, label=label, n=n, pure=pure)


def _reason(info, row):
  "ROW's rule, remembered per row: one grow, many readings."
  hit = info.whys.get(id(row))
  if hit and hit[0] is row: return hit[1]
  label = _label(info, row)[0]
  out   = _grow(info, row, label, info.cover)
  if out.pure < MOSTLY:                # push for something purer
    alt = _grow(info, row, label, info.small)
    if alt.pure > out.pure: out = alt
  if out.pure <= HALF: out = ezr.o(terms=[], label=label,
                                   n=out.n, pure=out.pure)
  info.whys[id(row)] = (row, out)
  return out


#-- the three answers --------------------------------------
def verdict(train, row):
  """'good' or 'poor', on the score we expect the panel to give.

  'good' when the expected Quality+ reaches GOOD (6), in the
  direction the header asks for.  Uses ROW's lab sheet only,
  never its own score.  With nothing to learn from, 'poor':
  we do not call a batch premium on no evidence."""
  info = _info(train)
  if info is None: return "poor"
  return _label(info, row)[0]


def why(train, row):
  """The conditions that put this batch where verdict() put it.

  Each is (the header's name for a column, one of '<', '<=',
  '>', '>=', a number).  Every condition is true of ROW, and
  the past batches meeting all of them mostly earned ROW's
  verdict -- "mostly" measured on the panel's own recorded
  scores, over a group never smaller than SMALL of the
  training batches.  Empty when no such group can be found,
  which is the honest answer when it happens."""
  info = _info(train)
  if info is None: return []
  return [(info.names[j], op, v)
          for j, op, v in _reason(info, row).terms]


def explain(train, row):
  """The verdict and its reason, in one or two plain sentences.

  Safe to read out to cellar staff, or to a buyer asking why
  a batch was rated premium: the numbers in it are the
  cellar's own readings, and the share quoted is the share of
  past batches like this one that the panel scored that way."""
  info = _info(train)
  if info is None:
    return ("There are no past batches to learn from, so this "
            "one cannot be judged yet.")
  label, y = _label(info, row)
  r        = _reason(info, row)
  mark     = ezr.say(GOOD, 1)
  how      = "" if y is None else (
    f", and we expect the panel to score it about "
    f"{ezr.say(y, 1)}")
  head = (f"We rate this batch {label}{how} "
          f"({'at or above' if label == 'good' else 'under'} "
          f"the {mark} we call good).")
  if not r.terms:
    return (head + " Nothing in the lab sheet singles it out, "
            "so that call rests on the sheet as a whole rather "
            "than on one or two readings.")
  bits = " and ".join(_phrase(info, j, op, v)
                      for j, op, v in r.terms)
  did  = (f"scored {mark} or better" if label == "good"
          else f"scored under {mark}")
  return (head + f" The reason is {bits}: of the {r.n} past "
          f"batches like that, {ezr.say(100 * r.pure, 1)}% "
          f"{did}.")


#-- demo ---------------------------------------------------
def _demo(file):
  "One split: judge 320 held out batches, then explain a few."
  rows = list(ezr.csv(file))
  hdr, data = rows[0], rows[1:]
  random.seed(ezr.the.Seed)
  data  = random.sample(data, len(data))
  n     = min(320, max(1, len(data) // 5))
  test, train = data[:n], [hdr] + data[n:]
  info  = _info(train)
  at, mark = info.at, info.better
  t0    = time.time()
  hits = terms = pure = said = 0
  for r in test:
    v   = verdict(train, r)
    was = ("good" if ((r[at] >= GOOD) if mark > 0 else
                      (r[at] <= GOOD)) else "poor")
    hits  += v == was
    rule   = _reason(info, r)
    terms += len(rule.terms)
    if rule.terms: said += 1; pure += rule.pure
  print(f"\n-- judging {hdr[at]} on {len(test)} held out "
        f"batches (of {len(data)}) --")
  print(f"  good/poor right  : "
        f"{ezr.say(100 * hits / len(test), 1)}%")
  print(f"  reasons given    : {said} of {len(test)}")
  print(f"  conditions each  : "
        f"{ezr.say(terms / len(test), 2)}")
  if said:
    print(f"  their purity     : "
          f"{ezr.say(100 * pure / said, 1)}%")
  print(f"  seconds          : {ezr.say(time.time() - t0, 1)}")

  print("\n-- a few in words --------------------------------")
  shown = {"good": 0, "poor": 0}
  for r in test:
    v = verdict(train, r)
    if shown[v] >= 2: continue
    shown[v] += 1
    print(f"\n  panel said {hdr[at]} = {ezr.say(r[at], 2)}")
    print("  " + explain(train, r))
    for name, op, v2 in why(train, r):
      print(f"      {name:>16} {op:>2} {ezr.say(v2, 3)}")
  print(f"\n  seconds, all answers : "
        f"{ezr.say(time.time() - t0, 1)}")


if __name__ == "__main__":
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
