#!/usr/bin/env python3 -B
"""
step1.py: two answers for the winemaker, built on ezr.py.

  "Show me the handful of past batches that were truly exceptional."
      -> remember(rows)   at most 5% of the data rows

  "Give me a quick picture of a normal batch from our cellar."
      -> summary(rows)    column name -> typical value

Both take ROWS as a list of lists: row[0] is the header of
strings, the rest are numbers.  The header names the roles, so
ezr does the role-reading for us: names ending in "+" or "-" are
goals (here Quality+ and Alcohol-), the rest are lab readings.

"Exceptional" is not any one column.  It is closeness to the
best a batch could be on ALL goals at once, which is exactly
ezr's ydist: each goal normalized to 0..1, distance to its ideal
corner, root-mean-squared.  So the exceptional batches are the
ones with the smallest ydist.

All y values are already in hand here (these are past batches,
already in the lab book), so there is no label budget to spend
and no need for `acquire`.  We rank every row directly.

Cost: one pass to build the table, one ydist per row, one sort.
At 320 rows that is milliseconds -- far inside the 90s budget.
"""
# pylint: disable=bad-indentation,invalid-name

import sys

import ezr
from ezr import Tbl, mids, say, ydist

#-- how many count as "a handful" --------------------------
FRACTION = 0.05   # never return more than this share of rows


def remember(rows: list[list]) -> list[list]:
  """The exceptional batches: the rows closest to the ideal on
  every goal at once.  At most 5% of the data rows, best first.

  Returns the caller's own row objects (not copies), so these
  can be matched back against the original data."""
  tbl  = Tbl(rows)
  data = tbl.rows
  if not data: return []
  # floor(5%), so we stay under the cap; but a non-empty cellar
  # always yields at least one answer -- an empty "handful"
  # would answer nothing.
  k = int(FRACTION * len(data)) or 1
  return sorted(data, key=lambda r: ydist(tbl, r))[:k]


def summary(rows: list[list]) -> dict:
  """A normal batch: each column name -> its typical value.

  Typical = the column's middle (the mean, for these numeric
  readings), skipping any "?" cells.  Keyed by the header name
  exactly as given, in header order, and it covers the goal
  columns (Alcohol-, Quality+) too, so the picture of a normal
  batch includes how good a normal batch actually is."""
  tbl = Tbl(rows)
  if not tbl.rows: return {}
  return {tbl.names[at]: v for at, v in mids(tbl).items()}


#-- demo ---------------------------------------------------
def report(rows: list[list]) -> None:
  "Print both answers for ROWS."
  names = rows[0]
  goals = [s for s in names if s[-1] in "+-"]

  print("\n# a normal batch")
  for name, v in summary(rows).items():
    tag = "  (goal)" if name in goals else ""
    print(f"  {name:<16} {say(v, 3):>10}{tag}")

  picks = remember(rows)
  print(f"\n# exceptional batches ({len(picks)} of "
        f"{len(rows)-1} past batches)")
  tbl = Tbl(rows)
  print("  " + "".join(f"{s:>16}" for s in names) + f"{'ydist':>10}")
  for r in picks:
    print("  " + "".join(f"{say(v,3):>16}" for v in r)
          + f"{say(ydist(tbl,r),3):>10}")


def main(args: list[str]) -> None:
  "step1.py [csvfile]"
  file = args[0] if args else ezr.the.File
  report(list(ezr.csv(file)))


if __name__ == "__main__":
  main(sys.argv[1:])
