#!/usr/bin/env python3 -B
"""
step7.py: the winemaker's two questions about reasons.

  "This batch was flagged as poor.  Explain why in words my
   cellar staff will understand."
      -> explain(train, row)

  "If a buyer asks why we rated this batch premium, give me a
   short reason I can defend."
      -> verdict(train, row), why(train, row), explain(train, row)

Rows arrive as in step1-6: row 0 of TRAIN is the header of
strings, the rest are numbers.  As in step2-4 and step6,
Quality+ is the panel's verdict and the only thing we predict.
Alcohol- is something the winemaker wants low, but it is
printed on the lab sheet before the panel sits, so here it is a
reading like any other -- it may appear in a reason, never as
the answer.

THREE ANSWERS, ONE MODEL.

  verdict  is step2's bag of trees, rounded into a word: good
           if the expected panel score clears -Good, else poor.
  why      is the reason behind that word: a handful of
           conditions on lab readings, every one of them true
           of this batch, that between them pick out a group of
           past batches that mostly got the same verdict.
  explain  is the two of them, said out loud.

WHY A RULE, NOT A WEIGHT LIST.  A list of coefficients is not
a reason a cellar hand can act on, and it is not a reason a
buyer can check.  A rule is both: "total SO2 above 118 and
volatile acidity above 0.56 -- of the 41 past batches like
that, 85% came out poor" names the evidence, names how much of
it there is, and can be audited against the cellar book by
hand.

HOW THE RULE IS FOUND.  One tree, read as a path.  We label
every training batch with the verdict this same model gives it
and grow an ezr tree whose single goal is that label, so each
split is chosen to separate good from poor, and each leaf is a
group of batches the lab sheet could not tell apart.  Walking
the batch in hand down that tree gives a chain of conditions
that are, by construction, all true of it.

A whole root-to-leaf path is more than anyone needs to hear,
so we read it back shortest first: take the first condition,
then the first two, and stop at the first prefix whose group is
both big enough (-Least of the cellar) and clean enough
(-Pure of it sharing the verdict).  Short reasons are the ones
staff remember and buyers accept.

If even the full path is not clean enough -- a corner of the
cellar where good and poor batches genuinely mingle -- we ask
up to a couple of extra questions, chosen greedily from the
readings that most tidy up that group, and if nothing reaches
the bar we hand back the cleanest group we found rather than
overclaim.  Every condition still holds for the batch; what
moves is only how confident the wording is.

THRESHOLDS THAT CAN BE SAID ALOUD.  Each cut is rounded to
three decimals, and then re-checked against the batch: if the
rounding would make the condition untrue we keep the exact
number.  A reason you cannot repeat accurately is not a reason.

NO LEAKAGE.  The score is the one goal column of every table
we build, so it is never in tbl.x and no split can test it;
no condition can ever mention it.  We also blank that cell in
our copy of any row before walking any tree, so a batch is
judged, and explained, by trees that never saw its score.

COST.  One fit per train rows -- a bag of trees plus one more
tree -- then every call is a walk down a shallow tree and a
few hundred comparisons, cached per batch so verdict, why and
explain share one answer.  320 verdicts, 320 reasons and a
handful of explanations land in a couple of seconds, far
inside the 90 the winemaker allows.

Options:
      -Good=6          verdict: the score that counts as good
      -Pure=0.67       why: share of a group that must agree
      -Least=0.05      why: smallest group, as a share of train
      -Terms=4         why: most conditions in one reason
"""
# pylint: disable=invalid-name,multiple-statements
# pylint: disable=protected-access

import random
import re
import time
from typing import Any

import ezr
from ezr import Sym, Tbl, atom, candidates, o, the, tree

import step3
from step2 import _at, _names, _scored, _split
from step3 import _guess

for _k, _v in re.findall(r"(\w+)=(\S+)", __doc__ or ""):
  the[_k] = the._defaults[_k] = atom(_v)

MARKS = "+-!"      # header suffixes that mean "this is a goal"

OPS = {"<=": "no more than", "<": "below",
       ">": "above", ">=": "at least"}

WORDS = {"fixedacidity": "fixed acidity",
         "volatileacidity": "volatile acidity",
         "citricacid": "citric acid",
         "residualsugar": "residual sugar",
         "cl": "chloride", "chlorides": "chloride",
         "freeso2": "free SO2", "frees02": "free SO2",
         "totalso2": "total SO2", "totals02": "total SO2",
         "density": "density", "ph": "pH",
         "sulphates": "sulphates", "alcohol": "alcohol",
         "quality": "quality"}


#-- small change ------------------------------------------
def _cell(row: list, at: int) -> Any:
  "One cell, or '?' if the row is short."
  return row[at] if at < len(row) else "?"


def _num(v: Any) -> bool:
  "Is this cell a measured number?"
  return isinstance(v, (int, float)) and not isinstance(v, bool)


def _holds(x: Any, op: str, v: float) -> bool:
  "Is this one condition true of this one cell?"
  if not _num(x): return False          # unmeasured: not shown
  if op == "<=": return x <= v
  if op == "<": return x < v
  if op == ">=": return x >= v
  return x > v


def _tidy(op: str, v: float, x: Any) -> float:
  "A threshold rounded for human ears, but still true of X."
  r = round(float(v), 3)
  return r if _holds(x, op, r) else float(v)


def _plain(name: Any) -> str:
  "A reading's name, as the cellar floor says it."
  s = str(name).strip()
  if s and s[-1] in MARKS + "X": s = s[:-1]
  key = re.sub(r"[^a-z0-9]", "", s.lower())
  if key in WORDS: return WORDS[key]
  return re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", s).lower()


def _and(items: list) -> str:
  "A list, said out loud."
  if not items: return ""
  if len(items) == 1: return items[0]
  return ", ".join(items[:-1]) + " and " + items[-1]


#-- the model, grown once ----------------------------------
# step2 bags the trees and step3 caches that bag; we add the
# one thing a reason needs -- a tree grown on the verdicts
# themselves, so its leaves are groups that agree.
_CACHE: list = []


def _key(train: list) -> tuple:
  "A cheap stand-in for TRAIN, if it was rewrapped."
  return (len(train), id(train[0]), id(train[-1]))


def _fit(train: list[list]) -> Any:
  "One bag for the verdicts, one tree for the reasons."
  names, data = _split(train)
  bag = step3._model(train)
  ty = bag.ty
  rows = [list(r) for r in data if _scored(r, ty)]
  rows = rows or [list(r) for r in data]
  lab = [1 if _guess(bag, r) >= the.Good else 0 for r in rows]
  least = max(the.Leaf, int(the.Least * len(rows)))
  was = the.Leaf
  try:                      # groups big enough to mean something
    the.Leaf = least
    copy = []
    for r, y in zip(rows, lab):
      r2 = list(r)
      if ty < len(r2): r2[ty] = float(y)   # the goal is the word
      copy += [r2]
    tbl = Tbl([_names(names, ty)] + copy)
    node = tree(tbl, tbl.rows)
  finally:
    the.Leaf = was
  return o(names=names, ty=ty, bag=bag, tbl=tbl, node=node,
           rows=tbl.rows, lab=lab, least=least, said={})


def _model(train: list[list]) -> Any:
  "The model for TRAIN, grown at most once."
  key = _key(train)
  for i, (src, k, m) in enumerate(_CACHE):   # src keeps k valid
    if src is train or k == key:
      if i: _CACHE.insert(0, _CACHE.pop(i))
      return m
  m = _fit(train)
  _CACHE.insert(0, (train, key, m))
  del _CACHE[3:]
  return m


def _blind(m: Any, row: list) -> list:
  "A copy of ROW, padded, with the panel's cell hidden."
  r = list(row)
  if len(r) < len(m.names):
    r += ["?"] * (len(m.names) - len(r))
  if m.ty < len(r): r[m.ty] = "?"      # never peek at the answer
  return r


#-- from a tree to a reason --------------------------------
def _path(m: Any, row: list) -> list:
  "The conditions this batch meets on its way to its leaf."
  r, node, out = _blind(m, row), m.node, []
  while node.kids:
    at, v, yes = node.at, node.v, node.go(r)
    node = node.kids[0 if yes else 1]
    col = m.tbl.cols.get(at)
    if col is None or type(col) is Sym: continue  # no high/low
    x = _cell(row, at)
    if not _num(x): continue             # unmeasured: say nothing
    op = "<=" if yes else ">"
    t = _tidy(op, v, x)
    if _holds(x, op, t): out += [(at, op, t)]
  return _merge(out)


def _merge(conds: list) -> list:
  "One bound per reading per direction: keep the tightest."
  out: list = []
  for at, op, v in conds:
    for i, (a, o2, b) in enumerate(out):
      if a == at and o2 == op:
        tight = min(v, b) if op in ("<", "<=") else max(v, b)
        out[i] = (at, op, tight)
        break
    else:
      out += [(at, op, v)]
  return out


def _share(m: Any, idx: Any, want: int) -> float:
  "Share of a group that got the verdict we are explaining."
  idx = list(idx)
  if not idx: return 0.0
  return sum(1 for i in idx if m.lab[i] == want) / len(idx)


def _keep(m: Any, idx: list, c: tuple) -> list:
  "Those of IDX that also meet condition C."
  at, op, v = c
  return [i for i in idx if _holds(_cell(m.rows[i], at), op, v)]


def _extra(m: Any, row: list, want: int, idx: list,
           conds: list, now: float) -> tuple | None:
  "One more question, if one would tidy up this group."
  if len(idx) < 4: return None
  rows = [m.rows[i] for i in idx]
  floor = max(2, m.least // 2)
  out = None
  for col in m.tbl.x:
    if type(col) is Sym: continue
    x = _cell(row, col.at)
    if not _num(x): continue
    for v, _ in candidates(col, rows):
      op = "<=" if x <= v else ">"
      c = (col.at, op, _tidy(op, v, x))
      if c in conds: continue
      kid = _keep(m, idx, c)
      n = len(kid)
      if n < floor or n == len(idx): continue
      p = _share(m, kid, want)
      if p <= now: continue              # no cleaner: no point
      if out is None or (p, n) > (out[2], len(out[1])):
        out = (c, kid, p)
  return out


def _reason(m: Any, row: list, want: int) -> tuple:
  "(conditions, group size, share agreeing).  Shortest first."
  conds, idx = [], list(range(len(m.rows)))
  least, best = max(2, m.least), None
  for c in _path(m, row):
    kid = _keep(m, idx, c)
    if len(kid) < 2: break               # nothing left to say
    conds, idx = conds + [c], kid
    p = _share(m, idx, want)
    if best is None or (p, len(idx)) > (best[2], best[1]):
      best = (list(conds), len(idx), p)
    if len(idx) >= least and p >= the.Pure:
      return list(conds), len(idx), p
  now = best[2] if best else _share(m, idx, want)
  while len(conds) < the.Terms + 2:      # the leaf was muddy
    add = _extra(m, row, want, idx, conds, now)
    if not add: break
    c, idx, now = add
    conds = conds + [c]
    if best is None or (now, len(idx)) > (best[2], best[1]):
      best = (list(conds), len(idx), now)
    if now >= the.Pure: return list(conds), len(idx), now
  if best: return best
  n = len(m.rows)
  return [], n, _share(m, range(n), want)


def _why(m: Any, row: list, want: int) -> tuple:
  "The reason for ROW, worked out at most once."
  k = (tuple(row), want)
  if k in m.said: return m.said[k]
  out = _reason(m, row, want)
  if len(m.said) > 10000: m.said.clear()
  m.said[k] = out
  return out


def _words(m: Any, conds: list) -> list:
  "The conditions, as plain English phrases."
  ats, out = [], []
  for at, _, _ in conds:
    if at not in ats: ats += [at]
  for at in ats:
    cs = [(op, v) for a, op, v in conds if a == at]
    name = _plain(m.names[at])
    lo = [v for op, v in cs if op in (">", ">=")]
    hi = [v for op, v in cs if op in ("<", "<=")]
    if len(cs) == 2 and len(lo) == 1 and len(hi) == 1:
      out += [f"{name} between {ezr.say(lo[0], 3)}"
              f" and {ezr.say(hi[0], 3)}"]
    else:
      for op, v in cs:
        out += [f"{name} {OPS[op]} {ezr.say(v, 3)}"]
  return out


#-- the three answers --------------------------------------
def verdict(train: list[list], row: list) -> str:
  """'good' or 'poor': good when the score we expect the panel
  to give this batch is 6 or more."""
  m = _model(train)
  return "good" if _guess(m.bag, row) >= the.Good else "poor"


def why(train: list[list], row: list) -> list:
  """The reason behind that word: conditions on lab readings,
  each one (name, operator, number).  Every condition is true
  of ROW, and the past batches that meet all of them mostly
  got ROW's verdict.  No condition ever names the score."""
  m = _model(train)
  want = 1 if _guess(m.bag, row) >= the.Good else 0
  conds, _, _ = _why(m, row, want)
  return [(m.names[at], op, float(v)) for at, op, v in conds]


def explain(train: list[list], row: list) -> str:
  """The verdict and its reason, in one or two sentences the
  cellar staff can act on and a buyer can check."""
  m = _model(train)
  y = _guess(m.bag, row)
  good = y >= the.Good
  v = "good" if good else "poor"
  conds, n, p = _why(m, row, 1 if good else 0)
  head = ("We rate this batch premium" if good else
          "This batch is flagged poor")
  out = (f"{head}: from its lab sheet alone we expect a panel"
         f" score near {ezr.say(y, 1)},"
         f" {'at or over' if good else 'under'} the"
         f" {ezr.say(the.Good)} we call good.")
  if not conds:
    return out + (" No single reading stands out -- this is the"
                  " overall read of the whole lab sheet.")
  how = ("mostly" if p >= the.Pure else "more often than not"
         if p > 0.5 else "the nearest group we have")
  return out + (f" The reason: {_and(_words(m, conds))}"
                f" -- of the {n} past batches that match,"
                f" {ezr.say(100 * p)}% came out {v}"
                f" ({how}).")


#-- demos --------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)


def _halves() -> tuple:
  "Split -File into train (header first) and test."
  names, data = _split(list(ezr.csv(the.File)))
  ty = _at(names)
  data = [r for r in data if _scored(r, ty)]
  random.shuffle(data)
  n = len(data) // 2
  return [names] + data[:n], data[n:], ty


def eg_verdict() -> None:
  "Train on half of -File; call the other half good or poor."
  train, test, ty = _halves()
  t0 = time.time()
  calls = [verdict(train, r) for r in test]
  secs = time.time() - t0
  tp = fp = fn = tn = 0
  for r, c in zip(test, calls):
    good = r[ty] >= the.Good
    if c == "good" and good: tp += 1
    elif c == "good": fp += 1
    elif good: fn += 1
    else: tn += 1
  m = _model(train)
  print(f"good = expected {m.names[ty]} >= {the.Good}"
        f"   ({len(test)} unseen batches)")
  print(f"called good   {tp + fp}"
        f"   of {tp + fn} that scored well")
  if tp + fp:
    print(f"of those      {ezr.say(100 * tp / (tp + fp))}%"
          " really did")
  print(f"agreed        {ezr.say(100 * (tp + tn) / len(test))}%"
        " of the time")
  print(f"secs          {ezr.say(secs)}")


def eg_why() -> None:
  "A reason for every unseen batch: how short, how solid?"
  train, test, _ = _halves()
  t0 = time.time()
  outs = [why(train, r) for r in test]
  secs = time.time() - t0
  m = _model(train)
  ns, ps, terms = [], [], []
  for r in test:
    want = 1 if _guess(m.bag, r) >= the.Good else 0
    conds, n, p = _why(m, r, want)
    ns += [n]; ps += [p]; terms += [len(conds)]
  mostly = sum(1 for p in ps if p >= the.Pure)
  half = sum(1 for p in ps if p > 0.5)
  print(f"{len(outs)} reasons, {ezr.say(secs)} secs\n")
  print(f"conditions each   mu {ezr.say(sum(terms) / len(terms))}"
        f"   most {max(terms)}")
  print(f"group size        mu {ezr.say(sum(ns) / len(ns))}"
        f"   smallest {min(ns)}")
  print(f"group agreed      mu {ezr.say(100 * sum(ps) / len(ps))}%")
  print(f"met the bar       {mostly} of {len(ps)}"
        f"   (over half: {half})")
  print("\nthree examples")
  for r in test[:3]:
    print("  " + "; ".join(f"{n} {op} {ezr.say(v, 3)}"
                           for n, op, v in why(train, r)))


def eg_explain() -> None:
  "What the winemaker reads out: one poor, one premium."
  train, test, ty = _halves()
  m = _model(train)
  ranked = sorted(test, key=lambda r: _guess(m.bag, r))
  t0 = time.time()
  for tag, r in (("worst", ranked[0]),
                 ("middle", ranked[len(ranked) // 2]),
                 ("best", ranked[-1])):
    print(f"{tag} (the panel said {ezr.say(r[ty])})")
    print("  " + explain(train, r) + "\n")
  print(f"secs  {ezr.say(time.time() - t0)}")


def eg_all() -> None:
  "The whole workload for one split, on the clock."
  train, test, ty = _halves()
  t0 = time.time()
  calls = [verdict(train, r) for r in test]
  outs = [why(train, r) for r in test]
  said = [explain(train, r) for r in test[:3]]
  secs = time.time() - t0
  m = _model(train)
  ok = sum((c == "good") == (r[ty] >= the.Good)
           for r, c in zip(test, calls))
  ps = []
  for r in test:
    want = 1 if _guess(m.bag, r) >= the.Good else 0
    ps += [_why(m, r, want)[2]]
  print(f"verdict   {len(calls)} calls,"
        f" {ezr.say(100 * ok / len(test))}% agreed with the panel")
  print(f"why       {len(outs)} reasons,"
        f" {ezr.say(sum(len(o2) for o2 in outs) / len(outs))}"
        " conditions each,")
  print(f"          groups agreed"
        f" {ezr.say(100 * sum(ps) / len(ps))}% of the time")
  print(f"explain   {len(said)} sentences")
  print(f"secs      {ezr.say(secs)}  (budget 90)")


if __name__ == "__main__":
  import sys
  ezr.main(sys.argv[1:] or ["--explain"], globals())
