#!/usr/bin/env python3 -B
"""
step1.py: the winemaker's two questions.

  remember(rows) -> the handful of truly exceptional batches
                    (at most 5% of the data rows)
  summary(rows)  -> what a normal batch looks like, column by column

`rows` is always [header, *numeric_rows].  The header names the roles:
a trailing "+" is a goal to maximize, "-" a goal to minimize, and
everything else is a lab reading.  ezr already reads that convention
(see `Cols`), so we hand the header straight to it and let `ydist`
decide what "exceptional" means: distance from the ideal corner of
goal space, with every goal weighted equally.

Cost: one pass to build the table, one ydist per row, one sort.
At 320 rows that is milliseconds -- far inside the 90s budget.
"""
# pylint: disable=invalid-name

from typing import Any

import ezr
from ezr import Tbl, mid, ydist

type ATOM = ezr.ATOM
type ROW = ezr.ROW
type ROWS = ezr.ROWS

#-- how many count as "a handful" --------------------------
ELITE = 0.05            # keep no more than this fraction
MOST = 5                # ...and no more than this many


#-- helpers ------------------------------------------------
def _split(rows: ROWS) -> tuple[list[str], ROWS]:
  "Header off the top; the rest are batches."
  if not rows: return [], []
  return [str(s) for s in rows[0]], list(rows[1:])


def _nums(data: ROWS, at: int) -> list[float]:
  "Known numbers in column AT."
  out = []
  for r in data:
    v = r[at] if at < len(r) else "?"
    if v != "?" and isinstance(v, (int, float)) and not isinstance(v, bool):
      out.append(v)
  return out


def _median(vs: list[float]) -> ATOM:
  "The middle reading.  Robust: sugar, chlorides and SO2 are skewed,"
  "so a mean would report a batch nobody has ever seen."
  if not vs: return "?"
  vs = sorted(vs)
  n = len(vs)
  return vs[n//2] if n % 2 else (vs[n//2 - 1] + vs[n//2]) / 2


#-- question 1: the exceptional batches --------------------
def remember(rows: ROWS) -> ROWS:
  """The best batches we ever made, ranked best-first.

  "Best" is `ydist`: how close a batch sits to the ideal on every
  goal at once (here: high Quality, low Alcohol).  We return the
  original row objects, so the caller can match them back to source.
  """
  _, data = _split(rows)
  if not data: return []
  tbl = Tbl(rows)                       # Tbl keeps our row objects
  k = min(MOST, max(1, int(ELITE * len(data))))
  return sorted(tbl.rows, key=lambda r: ydist(tbl, r))[:k]


#-- question 2: a normal batch -----------------------------
def summary(rows: ROWS) -> dict[str, ATOM]:
  """One typical value per column, keyed by the header name.

  Numbers get their median, symbols their most common value, and a
  column with nothing to report gets "?".  Goal columns are included
  too, so the picture of a normal batch is complete.
  """
  names, data = _split(rows)
  if not names: return {}
  out: dict[str, ATOM] = {}
  if not data:
    return {name: "?" for name in names}
  tbl = Tbl(rows)
  for at, name in enumerate(names):
    col = tbl.cols.get(at)
    if col is not None and type(col) is ezr.Sym:
      out[name] = mid(col)              # most common symbol
    else:
      out[name] = _median(_nums(data, at))
  return out


#-- demo ---------------------------------------------------
def _show(rows: ROWS) -> None:
  "Answer both questions out loud."
  names, data = _split(rows)
  print(f"\n# {len(data)} batches, {len(names)} columns\n")

  print("## a normal batch")
  for name, v in summary(rows).items():
    print(f"  {name:>18} : {ezr.say(v, 3)}")

  elite = remember(rows)
  print(f"\n## {len(elite)} exceptional batches (best first)")
  print("  " + ",".join(f"{n:>8}" for n in names))
  for r in elite:
    print("  " + ",".join(f"{ezr.say(v, 3):>8}" for v in r))


def main(args: list[str]) -> None:
  "Read a CSV (default: ezr's -File) and show both answers."
  rows = list(ezr.csv(args[0] if args else ezr.the.File))
  _show(rows)


if __name__ == "__main__":
  import sys
  main(sys.argv[1:])
