#!/usr/bin/env python3 -B
"""
step7.py: two more answers for the winemaker, built on ezr.py,
step1.py, step2.py and step4.py.

  "This batch was flagged as poor.  Explain why in words my
   cellar staff will understand."
      -> explain(train, row)

  "If a buyer asks why we rated this batch premium, give me a
   short reason I can defend."
      -> explain(train, row)      # same sentence, other verdict

and, underneath those, the two pieces they are made of:

      verdict(train, row)  -> 'good' or 'poor'
      why(train, row)      -> [(column, op, number), ...]

TRAIN is ROWS = [header, *data]; the header names the columns
(`+` maximize, `-` minimize, the rest are lab readings).  ROW is
one batch: only its lab readings are ever read, so a batch with
no panel score yet (or one whose score we are pretending not to
know) is explained the same way as any other.

How verdict works.  It is step2's bagged trees, nothing new:
`guess` estimates Quality+ from the lab readings alone, and
PANEL (6, step4's threshold) splits 'good' from 'poor'.  So the
explanation can never disagree with the estimate it explains.

How why works.  The verdict comes out of eight trees at once,
which is no use to a cellar hand, so we re-describe it with a
short rule.  Every data row in TRAIN is first given *our own*
verdict -- not the panel's -- because the job here is to explain
what the model did.  Then we hunt for a handful of plain
threshold tests on the lab readings whose region of the cellar
is dominated by ROW's verdict:

  * candidate tests are `reading <= v` and `reading >= v`, with v
    taken from the reading's own quantiles (so each test splits
    real batches) plus every value the bagged trees actually
    split on, so the model's own thresholds are on offer;
  * tests are added greedily, each one chosen to purify the
    surviving batches as much as possible while still covering
    at least COVER of the cellar, stopping at PURE agreement or
    MAX tests;
  * the set is then pruned: any test that can be dropped without
    losing agreement is dropped, so what comes back is short.

Each candidate's batches are held as one big integer, a bit per
train row, so narrowing a rule is a single `&` and counting it a
single popcount.  That is what keeps 320 explanations cheap.

Every condition handed back is true of ROW, and the train
batches meeting all of them mostly carry ROW's verdict -- the
rule is a local description, honest about this batch's
neighbourhood, not a claim about the whole cellar.  Readings
alone are named: Alcohol- is a goal here, so it is not available
to split on, and "Quality+ explains Quality+" would help nobody.

Both are read-only: no input row or list is modified.

Cost.  One model per TRAIN, cached by step2, plus one index of
candidate tests per TRAIN, cached here -- a few hundred
milliseconds, paid once for the whole test set.  After that each
verdict is eight tree walks and each why is a few thousand
integer ANDs: well under a second for 320 batches, far inside
the 90s budget.
"""
# pylint: disable=bad-indentation,invalid-name,multiple-statements

import sys, re, random, time
import ezr
from ezr import Sym, csv, say
import step1
from step1 import _tidy
import step2
from step2 import guess, _model, _fingerprint
import step4
from step4 import PANEL, _cell

PLACES = 3      # decimals kept in a reported threshold
CUTS   = 16     # quantile thresholds offered per reading
MAX    = 4      # most conditions in one reason
PURE   = 0.9    # agreement that counts as reason enough
COVER  = 0.05   # a rule must still cover this share of TRAIN
CACHE  = 4      # how many indexed train sets to remember

WORDS  = {"<": "below", "<=": "no more than",
          ">": "above", ">=": "at least"}

NICE   = {"fixedacidity": "fixed acidity", "cl": "chloride",
          "volatileacidity": "volatile acidity",
          "citricacid": "citric acid", "ph": "pH",
          "residualsugar": "residual sugar",
          "freeso2": "free SO2", "totals02": "total SO2",
          "totalso2": "total SO2", "density": "density",
          "sulphates": "sulphates", "alcohol": "alcohol",
          "quality": "quality"}

try:
  (0).bit_count()
  def _bits(x: int) -> int: return x.bit_count()
except AttributeError:
  def _bits(x: int) -> int: return bin(x).count("1")

#-- names, in the cellar's words ---------------------------
def _nice(name: str) -> str:
  "Header name -> something to say out loud."
  s = name.rstrip("+-!X")
  return NICE.get(s.lower(),
                  re.sub(r"(?<=[a-z])(?=[A-Z])", " ", s).lower())

def _phrases(conds: list) -> str:
  "Conditions -> 'a, b and c'."
  ps = [f"{_nice(n)} {WORDS[op]} {say(v)}" for n, op, v in conds]
  if len(ps) == 1: return ps[0]
  return ", ".join(ps[:-1]) + " and " + ps[-1]

#-- indexing the candidate tests ---------------------------
def _label(train: list[list], row: list) -> int:
  "1 if we would call ROW good, else 0."
  return 1 if guess(train, row) >= PANEL - 1e-9 else 0

def _splits(m: "ezr.o") -> dict:
  "Every value the bagged trees split on, per column."
  out: dict = {}
  def walk(z: "ezr.NODE") -> None:
    if z.kids:
      out.setdefault(z.at, set()).add(z.v)
      for k in z.kids: walk(k)
  for t in m.trees: walk(t)
  return out

def _cuts(col: "ezr.COL", rows: list, extra) -> list:
  "Thresholds to offer for COL: its quantiles, plus tree splits."
  xs = sorted(v for v in (_cell(r, col.at) for r in rows)
              if v != "?")
  if len(xs) < 2: return []
  vs = set()
  k  = max(1, len(xs) // CUTS)
  for v in xs[k-1:-1:k]: vs.add(round(v, PLACES))
  for v in extra:
    if isinstance(v, (int, float)) and xs[0] <= v <= xs[-1]:
      vs.add(round(v, PLACES))
  vs = sorted(v for v in vs if xs[0] <= v <= xs[-1])
  if len(vs) > 2 * CUTS:                   # thin, by even ranks
    step = len(vs) / (2 * CUTS)
    vs = [vs[min(len(vs)-1, int(i*step))] for i in range(2*CUTS)]
  return vs

def _masks(col: "ezr.COL", rows: list, cuts: list) -> list:
  "Per threshold: (cut, bits of rows <= cut, bits of rows >= cut)."
  known, pairs = 0, []
  for i, r in enumerate(rows):
    v = _cell(r, col.at)
    if v != "?":
      known |= 1 << i
      pairs += [(v, i)]
  pairs.sort()
  out, le, lt, i, j = [], 0, 0, 0, 0
  for c in cuts:                        # cuts ascend, so one pass
    while i < len(pairs) and pairs[i][0] <= c:
      le |= 1 << pairs[i][1]; i += 1
    while j < len(pairs) and pairs[j][0] < c:
      lt |= 1 << pairs[j][1]; j += 1
    out += [(c, le, known & ~lt)]
  return out

def _Rules(train: list[list]) -> "ezr.o":
  "Label TRAIN with our own verdicts, then index every test."
  m    = _model(train)
  rows = m.tbl.rows
  pos  = 0
  for i, r in enumerate(rows):
    if _label(train, r): pos |= 1 << i
  sp, conds, mask = _splits(m), [], {}
  for c in m.tbl.x:
    if type(c) is Sym: continue          # no up or down to report
    for cut, le, ge in _masks(c, rows, _cuts(c, rows,
                                             sp.get(c.at, ()))):
      for op, bs in (("<=", le), (">=", ge)):
        if 0 < _bits(bs) < len(rows):    # a test that tells us something
          conds += [(c.at, op, cut)]
          mask[(c.at, op, cut)] = bs
  return ezr.o(tbl=m.tbl, at=m.at, rows=rows, n=len(rows),
               pos=pos, all=(1 << len(rows)) - 1,
               conds=conds, mask=mask, names=list(train[0]))

#-- one index per train set, kept across calls -------------
_CACHE: list = []            # [(train, fingerprint, rules)]
_WHY:   dict = {}            # (rules, lab readings) -> reason

def _rules(train: list[list]) -> "ezr.o":
  "Index TRAIN once; later calls with the same rows reuse it."
  if not train: raise ValueError("step7: no header row")
  for t, _, R in _CACHE:
    if t is train: return R
  fp = _fingerprint(train)
  for _, f, R in _CACHE:
    if f == fp: return R
  R = _Rules(train)
  _CACHE.insert(0, (train, fp, R))
  del _CACHE[CACHE:]
  _WHY.clear()                     # stale ids, cheap to rebuild
  return R

#-- growing one short rule ---------------------------------
def _score(R: "ezr.o", cov: int, target: int) -> tuple:
  "Share of COV's batches carrying TARGET, and how many there are."
  n = _bits(cov)
  if not n: return 0.0, 0
  g = _bits(cov & R.pos)
  return (g if target else n - g) / n, n

def _test(R: "ezr.o", keys: list, target: int) -> tuple:
  "Agreement and coverage of a whole rule."
  cov = R.all
  for k in keys: cov &= R.mask[k]
  return _score(R, cov, target)

def _grow(R: "ezr.o", row: list, target: int,
          mincov: int, maxlen: int) -> tuple:
  "Add tests, best first, while they purify and stay big enough."
  cov       = R.all
  pur, ncov = _score(R, cov, target)
  out: list = []
  while len(out) < maxlen and pur < PURE:
    best = None
    for key in R.conds:
      at, op, cut = key
      v = _cell(row, at)
      if v == "?": continue              # cannot test what we lack
      if op == "<=":
        if v > cut: continue
      elif v < cut: continue             # every test must hold for ROW
      c2 = cov & R.mask[key]
      n2 = _bits(c2)
      if n2 < mincov or n2 >= ncov: continue
      g2 = _bits(c2 & R.pos)
      p2 = (g2 if target else n2 - g2) / n2
      if out and p2 <= pur + 1e-9: continue
      if best is None or (p2, n2) > (best[0], best[1]):
        best = (p2, n2, key, c2)
    if best is None: break
    pur, ncov, cov = best[0], best[1], best[3]
    out += [best[2]]
  return out, pur, ncov

def _prune(R: "ezr.o", keys: list, target: int) -> list:
  "Drop any test the rule does not need."
  out, i = list(keys), 0
  while i < len(out) and len(out) > 1:
    p0, _  = _test(R, out, target)
    trial  = out[:i] + out[i+1:]
    p1, n1 = _test(R, trial, target)
    if n1 and p1 >= min(PURE, p0) - 1e-9: out = trial
    else: i += 1
  return out

def _whyFull(train: list[list], row: list) -> tuple:
  "The reason for ROW, plus its agreement and its coverage."
  R = _rules(train)
  if not R.rows: return [], 0.0, 0
  key = (id(R), tuple(_cell(row, c.at) for c in R.tbl.x))
  if key in _WHY: return _WHY[key]
  target = 1 if verdict(train, row) == "good" else 0
  best   = None
  for mincov, maxlen in ((max(ezr.the.Leaf, int(COVER * R.n)), MAX),
                         (max(2, R.n // 100), MAX + 1)):
    keys, pur, _ = _grow(R, row, target, mincov, maxlen)
    if not keys: continue
    keys      = _prune(R, keys, target)
    pur, ncov = _test(R, keys, target)
    if best is None or (round(pur, 4), ncov) > (round(best[1], 4),
                                                best[2]):
      best = (keys, pur, ncov)
    if pur >= PURE: break
  out = ([] if best is None else
         [(R.names[at], op, _tidy(cut)) for at, op, cut in best[0]])
  got = (out, 0.0 if best is None else best[1],
         0 if best is None else best[2])
  if len(_WHY) > 4096: _WHY.clear()
  _WHY[key] = got
  return got

#-- the three requests -------------------------------------
def verdict(train: list[list], row: list) -> str:
  """'good' if we expect the panel to score this batch PANEL (6)
  or better, else 'poor'.

  TRAIN is [header, *data]; only ROW's lab readings are read, so
  an unscored batch is fine."""
  return "good" if guess(train, row) >= PANEL - 1e-9 else "poor"

def why(train: list[list], row: list) -> list:
  """The short reason behind that verdict: (column name, operator,
  number) conditions, most telling first.

  Every condition is true of ROW, and the TRAIN batches meeting
  all of them mostly carry ROW's verdict.  Operators are '<=' and
  '>='.  Only lab readings are named."""
  return list(_whyFull(train, row)[0])

def explain(train: list[list], row: list) -> str:
  """The verdict and its reason, in one or two sentences for the
  cellar floor (or for a buyer)."""
  v = verdict(train, row)
  yhat = guess(train, row)
  conds, pur, ncov = _whyFull(train, row)
  side = "at or above" if v == "good" else "below"
  out  = (f"This batch looks {'premium' if v == 'good' else 'poor'}: "
          f"from its lab sheet we expect the panel to score it about "
          f"{say(yhat, 1)}, {side} the {PANEL} we call premium.")
  if not conds:
    return (out + " Nothing in the readings stands out on its own, "
            "so that rests on the cellar's overall pattern.")
  hits = int(round(pur * ncov))
  tail = ("also rated 6 or better" if v == "good"
          else "also came in under 6")
  return (out + f" The reason is {_phrases(conds)}: of the {ncov} "
          f"past batches that match that, {hits} "
          f"({100*pur:.0f}%) {tail}.")

#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)

def eg_step7() -> None:
  "Read -File, split it in half, then explain the held-out half."
  rows = list(csv(ezr.the.File))
  head, data = rows[0], rows[1:]
  rng   = random.Random(ezr.the.Seed)
  shuf  = rng.sample(data, len(data))
  n     = len(shuf) // 2
  train, test = [head] + shuf[:n], shuf[n:]
  at    = _model(train).at
  ats   = {s: i for i, s in enumerate(head)}
  t0    = time.time()

  hits = k = bad = good = 0
  cs = pur = cov = 0.0
  for r in test:
    v     = verdict(train, r)
    good += v == "good"
    conds, p, c = _whyFull(train, r)
    cs, pur, cov = cs + len(conds), pur + p, cov + c
    for name, op, num in conds:            # must hold for this row
      x = _cell(r, ats[name])
      if x == "?" or (x > num if op == "<=" else x < num): bad += 1
    y = _cell(r, at)
    if y == "?": continue
    k    += 1
    hits += v == ("good" if y >= PANEL else "poor")

  m = max(1, len(test))
  print(f"\n# verdict: trained on {n}, tested on {len(test)}")
  print(f"  called good = {good}, poor = {len(test)-good}")
  print(f"  matched the panel's own good/poor on "
        f"{say(100*hits/max(1,k))}% of {k} scored batches")
  print("\n# why")
  print(f"  conditions per reason = {say(cs/m)}")
  print(f"  batches covered       = {say(cov/m)} of {n}")
  print(f"  they agree with us    = {say(100*pur/m)}%")
  print(f"  conditions false of their own batch = {bad}")

  print("\n# explain")
  for r in rng.sample(test, min(4, len(test))):
    print("  - " + explain(train, r))
  print(f"\n  elapsed = {say(time.time()-t0)}s")

if __name__ == "__main__":
  ezr.main(sys.argv[1:] or ["--step7"], globals())
