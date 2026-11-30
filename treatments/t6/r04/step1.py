#!/usr/bin/env python3 -B
"""
step1.py: two quick answers for the winemaker, built on ezr.py.

  "Out of all our past batches, show me the handful that were
   truly exceptional."
      -> remember(rows)

  "Give me a quick picture of a normal batch from our cellar:
   what each lab reading usually looks like."
      -> summary(rows)

Rows arrive as a list of lists: row[0] is the header of column
names (a name ending in `+` is a goal to maximize, `-` a goal to
minimize, anything else is a lab reading), and the rest are
numbers.

"Exceptional" is read off the goal columns only: ezr.ydist scores
how far a batch sits from the best it could be on every goal at
once (0 = perfect, 1 = awful), so sorting by it ranks batches
without us having to pick a favourite goal.

"Normal" is read off every column: the mean of a numeric column,
the most common value of a symbolic one (ezr.mid).
"""
from typing import Any

import ezr
from ezr import ROW, ROWS, Tbl

# The winemaker asked for a handful, and no more than 5% of the
# batches may be called exceptional.  HANDFUL is the handful;
# MOST is the cap.  On the 320-row splits we run against, 5% is
# 16 rows, so the handful is what binds.
HANDFUL = 5
MOST = 0.05


def remember(rows: ROWS) -> ROWS:
  "The exceptional batches, best first, at most 5% of the data."
  head, data = _split(rows)
  if not data:
    return []
  tbl = Tbl([head] + data)
  ranked = sorted(tbl.rows, key=lambda r: ezr.ydist(tbl, r))
  return ranked[:_how_many(len(data))]


def summary(rows: ROWS) -> dict[str, Any]:
  "Each column name -> its typical value in a normal batch."
  head, data = _split(rows)
  out: dict[str, Any] = {}
  if not data:
    return {name: "?" for name in head}
  tbl = Tbl([head] + data)
  middles = ezr.mids(tbl)
  for at, name in enumerate(head):
    # `at in tbl.cols` for every column we are given here; the
    # fallback covers a header that asks ezr to skip a column.
    out[name] = (middles[at] if at in tbl.cols
                 else ezr.mid(ezr.adds((r[at] for r in data),
                                       ezr.Col(name, at))))
  return out


#-- helpers ------------------------------------------------
def _split(rows: ROWS) -> tuple[list[str], ROWS]:
  "Header off the front, data rows behind it."
  if not rows:
    return [], []
  return [str(s) for s in rows[0]], list(rows[1:])


def _how_many(n: int) -> int:
  """How many batches may we call exceptional?  A handful, but
  never more than 5% of them (so fewer than 20 batches earns no
  exceptional label at all: 5% of 19 rounds down to nothing)."""
  return min(HANDFUL, int(n * MOST))


#-- demo ---------------------------------------------------
def _demo(file: str) -> None:
  "Read FILE, then answer both questions about it."
  rows = list(ezr.csv(file))
  head = rows[0]
  print("\n# a normal batch")
  for name, v in summary(rows).items():
    print(f"  {name:<16} {ezr.say(v)}")
  print(f"\n# exceptional batches ({_how_many(len(rows)-1)} of "
        f"{len(rows)-1})")
  print("  " + ", ".join(f"{s}" for s in head))
  for row in remember(rows):
    print("  " + ", ".join(ezr.say(v) for v in row))


if __name__ == "__main__":
  import sys
  _demo(sys.argv[1] if len(sys.argv) > 1 else ezr.the.File)
