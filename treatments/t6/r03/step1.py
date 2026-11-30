#!/usr/bin/env python3 -B
"""
step1.py: two answers for the winemaker, built on ezr.py.

  "Show me the handful of past batches that were truly exceptional."
      -> remember(rows)

  "Give me a quick picture of a normal batch: what each lab
   reading usually looks like."
      -> summary(rows)

Both take ROWS = [header, *data]; the header names the columns
(names ending in `+` are maximized goals, `-` minimized, the rest
are lab readings).  Both are read-only: the input rows are never
modified, and the rows handed back by `remember` are the very same
list objects that came in, so the caller can trace a pick back to
its batch.

"Exceptional" means close to the best possible corner of goal
space, which is exactly ezr's `ydist` (0 = perfect, 1 = awful).
Here every batch is already labelled -- these are *past* batches --
so no label budget is needed: we rank everything and keep the top
few.  `summary` reports each column's middle (ezr's `mid`: the mean
of a Num, the mode of a Sym).

Cost on 320 rows: one Tbl build plus one ydist per row, i.e. well
under a second per call.
"""
# pylint: disable=bad-indentation,invalid-name,multiple-statements

import sys
import ezr
from ezr import Tbl, ydist, mids, csv, say

TOP = 0.05            # keep at most this fraction of the batches
DECIMALS = 3          # rounding for reported typical values

#-- helpers ------------------------------------------------
def _table(rows: list[list]) -> "ezr.TBL":
  "ROWS (header first) -> a summarized ezr table."
  if not rows: raise ValueError("step1: no header row")
  return Tbl(rows)

def _tidy(v):
  "Numbers get rounded; everything else passes through."
  if isinstance(v, bool): return v
  if isinstance(v, float):
    v = round(v, DECIMALS)
    return int(v) if v == int(v) else v
  return v

#-- the two requests ---------------------------------------
def remember(rows: list[list]) -> list[list]:
  """The exceptional batches: at most 5% of the data rows, those
  whose goals (max Quality, min Alcohol) land nearest the ideal.

  Returns them best-first, so rows[0] is the standout batch."""
  tbl  = _table(rows)
  data = tbl.rows
  if not data: return []
  k = max(1, int(TOP * len(data)))             # 320 rows -> 16
  return sorted(data, key=lambda r: ydist(tbl, r))[:k]

def summary(rows: list[list]) -> dict:
  """A normal batch from the cellar: every column name mapped to
  its typical value (mean for numbers, mode for symbols).

  Columns the header told us to skip (names ending in X) report
  "?", so the dict always has one entry per header name."""
  tbl  = _table(rows)
  mus  = mids(tbl) if tbl.rows else {}
  return {name: _tidy(mus.get(at, "?"))
          for at, name in enumerate(tbl.names)}

#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)

def eg_step1() -> None:
  "Read -File, then answer both questions."
  rows = list(csv(ezr.the.File))
  head, data = rows[0], rows[1:]
  print("\n# a normal batch")
  for name, v in summary(rows).items():
    print(f"  {name:>16} = {say(v)}")
  print(f"\n# exceptional batches ({len(data)} seen)")
  print("  " + ", ".join(f"{h}" for h in head))
  for r in remember(rows):
    print("  " + ", ".join(say(v) for v in r))

if __name__ == "__main__":
  ezr.main(sys.argv[1:] or ["--step1"], globals())
