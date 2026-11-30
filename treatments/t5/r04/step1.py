#!/usr/bin/env python3 -B
"""
step1.py: a winemaker's first two questions.

  "Out of all our past batches, show me the handful that
   were truly exceptional."
      -> remember(rows)

  "Give me a quick picture of a normal batch from our cellar:
   what each lab reading usually looks like."
      -> summary(rows)

Rows arrive as a list of lists: row 0 is the header of strings,
the rest are numbers.  The header tells ezr everything it needs:

  Alcohol-   minimize   (a goal)
  Quality+   maximize   (a goal)
  the rest              (lab readings, the x columns)

"Exceptional" is not one column's opinion.  A batch is good when
it is close to the best it could be on *every* goal at once, so
we rank by ezr.ydist: 0 = heaven, 1 = the far corner.  That keeps
the two goals in their own units and still returns one number.

"Normal" is the median for a lab reading (the mode for anything
symbolic).  Wine chemistry is skewed -- a few batches carry huge
residual sugar or total SO2 -- and a mean follows those tails
away from any batch the winemaker has ever actually seen.  The
median stays inside the crowd.

Both functions are O(n log n) on 320 rows: milliseconds.
"""
# pylint: disable=invalid-name,multiple-statements

from typing import Any

import ezr
from ezr import Sym, Tbl, mid, ydist

BEST = 0.05     # the most of the cellar we will ever call great
HANDFUL = 5     # ... and "a handful" means a handful


#-- helpers ------------------------------------------------
def _table(rows: list[list]) -> Any:
  "Rows (header first) -> a TBL.  Header cells get tidied."
  rows = list(rows)
  if not rows: raise ValueError("step1: no header row")
  names = [str(s).strip() for s in rows[0]]
  return Tbl([names] + [list(r) for r in rows[1:]])


def _median(vs: list) -> Any:
  "Middle of a sorted list; the mean of the two middles if even."
  n = len(vs)
  if not n: return "?"
  if n % 2: return vs[n // 2]
  return (vs[n // 2 - 1] + vs[n // 2]) / 2


#-- the two answers ----------------------------------------
def remember(rows: list[list]) -> list[list]:
  """The exceptional batches: those nearest the ideal on all
  goals at once.  At most 5% of the data rows, and never more
  than a handful -- a shortlist you can taste in an afternoon."""
  tbl = _table(rows)
  if not tbl.rows: return []
  k = max(1, min(HANDFUL, int(BEST * len(tbl.rows))))
  ranked = sorted(tbl.rows, key=lambda r: ydist(tbl, r))
  return ranked[:k]


def summary(rows: list[list]) -> dict:
  """A typical batch: every column name -> its usual value.
  Medians for numbers, most common value for symbols, '?' for
  a column that was never measured."""
  tbl = _table(rows)
  out = {}
  for at, name in enumerate(tbl.names):
    col = tbl.cols.get(at)            # None if the header said X
    if col is not None and type(col) is Sym:
      out[name] = mid(col)
    else:
      vs = sorted(r[at] for r in tbl.rows
                  if at < len(r) and r[at] != "?")
      out[name] = _median(vs)
  return out


#-- demo ---------------------------------------------------
def eg_h() -> None:
  "Show help."
  print(__doc__)


def eg_remember() -> None:
  "Print the exceptional batches of -File."
  rows = list(ezr.csv(ezr.the.File))
  tbl = _table(rows)
  print(",".join(str(s) for s in tbl.names))
  for r in remember(rows):
    print(",".join(ezr.say(v) for v in r), f"  # ydist="
          f"{ezr.say(ydist(tbl, r))}")


def eg_summary() -> None:
  "Print the typical batch of -File."
  for name, v in summary(list(ezr.csv(ezr.the.File))).items():
    print(f"{name:>20} : {ezr.say(v, 3)}")


if __name__ == "__main__":
  import sys
  ezr.main(sys.argv[1:] or ["--summary"], globals())
