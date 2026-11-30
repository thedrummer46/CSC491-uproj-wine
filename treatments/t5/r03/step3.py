#!/usr/bin/env python3 -B
"""
step3.py: tells a real score gap from tasting noise, and keeps score.

  "When you say batch A will beat batch B, tell me whether
   that's a real difference or just tasting noise."
                                  -> certify(train, a, b)

  "How often are your score estimates right on batches
   you've never seen before?"     -> accuracy(train, test)

Rows arrive as a list of lists: row[0] of TRAIN is the header
of strings, the rest are numbers.  A header name ending in "+"
is a goal to maximize, "-" one to minimize, everything else a
lab reading.  The score under discussion is Quality+, the
panel's mark, found the same way step2 finds it.

certify() asks step2's fitted model for both batches, then puts
the gap between them through two filters, and only calls a
winner if the gap survives both:

  * the panel's own resolution.  Scores are recorded in steps
    (whole marks, for Quality+), so we read the smallest step
    ever seen in the training scores and refuse to call any
    gap smaller than half of it.  That number is measured
    from the data, not typed in here.
  * the model's own confidence.  Each tree in step2's forest
    votes a score for A and a score for B.  Those two vote
    sets go to ezr.same (Cliff's delta, then Kolmogorov-
    Smirnov), which asks whether the trees really put the two
    batches in different places or merely scattered.  If the
    two vote sets are indistinguishable, the answer is 'same'.

So 'same' means "we cannot tell these apart", not "they are
equal", which is the honest thing to tell a winemaker.

accuracy() is the plain hit rate: the share of test batches
whose guessed score rounds to the true Quality+.

Costs.  Both answers share step2's one cached fit, and every
batch's guess and votes are cached by row, so 500 certify calls
over 320 test batches do a few hundred lookups, not 1000.  The
fit is also held to a budget tighter than step2's default, so
one train/test split (fit + 500 certifies + 320 guesses) stays
well inside 90 seconds.
"""
import random
import sys
import time

import ezr
import step2

FIT_SECS  = 20     # cap on step2's fitting, for one split
TUNE_SECS = 6      # ... of which this much may go to tuning
VOTES     = 3      # fewest tree votes worth testing
EFFECT    = 0      # eps for ezr.same: 0 = cliffs + ks only
SHY       = 2      # with no votes, need SHY steps of gap


#-- misc ---------------------------------------------------
def _num(v):
  "Is V a number we can do arithmetic on?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _better(names, at):
  "+1 if a bigger score is the better score, -1 if smaller."
  s = str(names[at]).strip()
  return -1 if s and s[-1] == "-" else 1


def _half_step(rows, at):
  """Half the finest step the panel ever recorded.

  Whole-mark scores give .5: anything finer than that is
  below the resolution of the score sheet."""
  vs   = sorted({r[at] for r in rows
                 if len(r) > at and _num(r[at])})
  gaps = [b - a for a, b in zip(vs, vs[1:]) if b > a]
  return min(gaps) / 2 if gaps else .5


#-- the model, fit once ------------------------------------
def _fitted(train):
  "step2's model, on a budget that leaves us time to answer."
  old = (step2.FIT_SECS, step2.TUNE_SECS)
  step2.FIT_SECS  = min(step2.FIT_SECS,  FIT_SECS)
  step2.TUNE_SECS = min(step2.TUNE_SECS, TUNE_SECS)
  try:                   return step2._model(train)
  except Exception:      return None
  finally: step2.FIT_SECS, step2.TUNE_SECS = old


_INFO = ezr.o(key=None, val=None)


def _build(train):
  "Everything both answers need, built one time only."
  if not train or len(train) < 2: return None
  names = [str(s) for s in train[0]]
  at    = step2._target(names)
  rows  = [r for r in train[1:] if len(r) > at and _num(r[at])]
  if not rows: return None
  return ezr.o(train=train, at=at, names=names,
               better=_better(names, at),
               step=max(1e-9, _half_step(rows, at)),
               model=_fitted(train),
               guesses={}, votes={})


def _info(train):
  "Cache on TRAIN: one fit, and one cache of answers, per split."
  key = (id(train), len(train), id(train[0]) if train else 0)
  if _INFO.key != key: _INFO.key, _INFO.val = key, _build(train)
  return _INFO.val


def _guess(info, row):
  "step2's blended guess for ROW, remembered per row."
  hit = info.guesses.get(id(row))     # value holds the row, so
  if hit and hit[0] is row: return hit[1]   # no id gets reused
  try:                y = float(step2.guess(info.train, row))
  except Exception:   y = None
  info.guesses[id(row)] = (row, y)
  return y


def _votes(info, row):
  "What each tree in the forest says about ROW."
  hit = info.votes.get(id(row))
  if hit and hit[0] is row: return hit[1]
  out = []
  for node in (info.model.forest if info.model else []):
    try: out += [float(ezr.leaf(node, row).yhat)]
    except Exception: pass        # a row this tree cannot read
  info.votes[id(row)] = (row, out)
  return out


#-- the two answers ----------------------------------------
def certify(train, a, b):
  """Which batch scores better: 'A', 'B', or 'same' for noise.

  'same' is returned when the gap is finer than the score
  sheet's own resolution, or when step2's trees do not agree
  that the two batches sit apart (ezr.same, on the trees'
  votes).  Otherwise the batch the model puts ahead -- in the
  direction the header asks for -- is named."""
  info = _info(train)
  if info is None or a is b: return "same"
  ya, yb = _guess(info, a), _guess(info, b)
  if ya is None or yb is None: return "same"
  if abs(ya - yb) < info.step: return "same"   # below the sheet
  xs, ys = _votes(info, a), _votes(info, b)
  if len(xs) >= VOTES and len(ys) >= VOTES:
    if ezr.same(xs, ys, eps=EFFECT): return "same"
  elif abs(ya - yb) < SHY * info.step:
    return "same"                  # no votes to ask: stay shy
  return "A" if (ya - yb) * info.better > 0 else "B"


def accuracy(train, test):
  """Share of TEST batches whose guessed score rounds to the truth.

  TEST may be bare data rows, or may repeat the header as its
  first row (that row is skipped).  Rows with no readable
  score are skipped too; 0.0 if that leaves nothing to
  score."""
  info = _info(train)
  if info is None or not test: return 0.0
  at   = info.at
  rows = list(test)
  if rows and any(isinstance(v, str) for v in rows[0]):
    rows = rows[1:]                     # a repeated header row
  hits = n = 0
  for r in rows:
    if len(r) <= at or not _num(r[at]): continue
    n += 1
    y = _guess(info, r)
    if y is not None and round(y) == round(r[at]): hits += 1
  return hits / n if n else 0.0


#-- demo ---------------------------------------------------
def _truth(a, b, at, better):
  "What the panel actually said, in certify's language."
  if a[at] == b[at]: return "same"
  return "A" if (a[at] - b[at]) * better > 0 else "B"


def _demo(file):
  "One split: 320 held out batches, then 500 certified pairs."
  rows = list(ezr.csv(file))
  hdr, data = rows[0], rows[1:]
  random.seed(ezr.the.Seed)
  data  = random.sample(data, len(data))
  n     = min(320, max(1, len(data) // 5))
  test, train = data[:n], [hdr] + data[n:]
  at    = step2._target([str(s) for s in hdr])
  mark  = _better([str(s) for s in hdr], at)
  t0    = time.time()
  acc   = accuracy(train, test)
  print(f"\n-- guessing {hdr[at]} on {len(test)} held out "
        f"batches (of {len(data)}) --")
  print(f"  accuracy       : {ezr.say(100 * acc, 1)}%")
  print(f"  seconds        : {ezr.say(time.time() - t0, 1)}")
  tally = {"A": 0, "B": 0, "same": 0}
  right = wrong = tied = 0
  for _ in range(500):
    a, b = random.choice(test), random.choice(test)
    said = certify(train, a, b)
    tally[said] += 1
    if said != "same":
      was = _truth(a, b, at, mark)
      if   was == said: right += 1
      elif was == "same": tied += 1
      else: wrong += 1
  called = right + wrong + tied
  print("\n-- certifying 500 pairs ---------------------------")
  for k, v in tally.items():
    print(f"  said {k:>4}      : {v}")
  print(f"  of the {called} calls: {right} right, {wrong} wrong, "
        f"{tied} on a real tie")
  if right + wrong:
    print(f"  right, when a winner was named : "
          f"{ezr.say(100 * right / (right + wrong), 1)}%")
  print(f"  seconds, both answers : "
        f"{ezr.say(time.time() - t0, 1)}")


if __name__ == "__main__":
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
