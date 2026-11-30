#!/usr/bin/env python3 -B
"""
step1.py: answers two questions about past wine batches.

  "Out of all our past batches, show me the handful that
   were truly exceptional."        -> remember(rows)

  "Give me a quick picture of a normal batch from our
   cellar: what each lab reading usually looks like."
                                   -> summary(rows)

Rows arrive as a list of lists: row[0] is the header of
strings, the rest are numbers.  In the header, a name ending
in "+" is a goal to maximize, "-" a goal to minimize, and
everything else is a lab reading.  ezr reads those marks for
us, so "exceptional" here means "closest to the best any
batch could be", measured over the goal columns only
(ezr.ydist), with no hand-written weights.
"""
import math
import sys

import ezr

# At most this fraction of the data rows may be called exceptional.
EXCEPTIONAL = 0.05


def _tbl(rows):
  "Header plus data rows -> an ezr table."
  return ezr.Tbl(rows)


def _score(tbl, row):
  "Distance from the ideal corner of goal space; lower is better."
  try:
    return ezr.ydist(tbl, row)
  except (TypeError, ValueError):
    return 1e30            # a row with unreadable goals is not exceptional


def remember(rows):
  """The standout batches: the best few by their goal columns.

  Returns the original row objects, best first, keeping at
  most EXCEPTIONAL of the data rows (and never more than
  there are rows to give)."""
  if not rows or len(rows) < 2: return []
  tbl  = _tbl(rows)
  data = tbl.rows
  keep = min(len(data), max(1, math.floor(EXCEPTIONAL * len(data))))
  return sorted(data, key=lambda r: _score(tbl, r))[:keep]


def summary(rows):
  """A sketch of a normal batch: each column's typical value.

  Numeric columns report their mean, symbolic ones their most
  common value (ezr.mid decides which).  Keyed by the column
  name exactly as it appears in the header, goal marks and
  all, in header order."""
  if not rows: return {}
  tbl = _tbl(rows)
  if not tbl.rows:
    return {name: "?" for name in tbl.names}
  middles = ezr.mids(tbl)
  return {tbl.names[at]: middles[at] for at in sorted(middles)}


def _demo(file):
  "Read a CSV and print both answers."
  rows = list(ezr.csv(file))
  print("\n-- a normal batch ---------------------------------")
  for name, v in summary(rows).items():
    print(f"  {name:>16} : {ezr.say(v, 3)}")
  best = remember(rows)
  print(f"\n-- {len(best)} exceptional batches "
        f"(of {len(rows) - 1}) --------")
  print("  " + ", ".join(f"{n}" for n in rows[0]))
  for row in best:
    print("  " + ", ".join(ezr.say(v, 3) for v in row))


if __name__ == "__main__":
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
