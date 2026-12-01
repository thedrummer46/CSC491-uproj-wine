# CSC491-uproj-wine

CSC491 shrinking-code project. Does a well-factored symbolic library (ezr) mean each new AI skill needs less new code? We test this on one client, a winemaker, using one MOOT dataset, [`data/Wine_quality.csv`](data/Wine_quality.csv).

**Teammates, start here: [docs/workflow.md](docs/workflow.md)** has the rules, who does what, and how to do a step.

- Requirements (20 winemaker asks, tagged by skill): [docs/requirements.md](docs/requirements.md)
- How each skill is scored: [docs/assessment.md](docs/assessment.md)
- Project record (decisions, fixes, measured facts, AI disclosure): [docs/findings.md](docs/findings.md)
- Treatments T1–T7: [treatments/](treatments/)
- The one test suite (5 fixed 80/20 splits, shared by every treatment): `data/splits.json`, rebuilt with `python scripts/make_splits.py`
- Stats (the lecturer's `same` and `ranks`): [harness/stats.py](harness/stats.py)
- ezr (the lecturer's library, Python version, pinned copy): [lib/ezr.py](lib/ezr.py)
- Steps are git tags `step1` … `step10`, one skill per step.

## Setup

Needs Python 3.12 or later (`lib/ezr.py` uses the `type` statement).

```sh
pip install -r requirements.txt
```

## Demos

Each demo runs with one command, from the repo root. The demos run our T7. `python scripts/demo.py T STEP --repeat N` runs an LLM treatment's step instead, but those were written to the scored interface, not as demos: many print nothing when run directly (T2, T3, T4 and T6 at step 1, repeat 1), and some want arguments (T1 wants the data file: `python scripts/demo.py 1 1 data/Wine_quality.csv`). The scorer, `python -m harness.score STEP`, runs them all.

| Step | Skill | Command |
|------|-------|---------|
| —    | all tests | `pytest` |
| 1    | remember: the exceptional batches, and a normal batch | `python scripts/demo.py 7 1` |
| 2    | guess: kinds of batch, and Quality guesses for unseen batches | `python scripts/demo.py 7 2` |
| 3    | certify: is batch A really better than B, and how often guesses are right | `python scripts/demo.py 7 3` |
| 4    | flow: learn as batches arrive, and flag which are worth tasting | `python scripts/demo.py 7 4` |
| 5    | choose: taste only 20 batches, pick the best (high Quality, low alcohol) | `python scripts/demo.py 7 5` |
| 6    | blame: which readings matter most, and what's off in poor batches | `python scripts/demo.py 7 6` |
| 7    | justify: a plain-English reason for each verdict | `python scripts/demo.py 7 7` |
| 8    | fix: the smallest chemistry change that lifts a poor batch | `python scripts/demo.py 7 8` |
| 9    | spot: flag a lab sheet with a typo, and a batch unlike any before | `python scripts/demo.py 7 9` |
| 10   | race: are our picks better than random tasting, and our guesses better than the mean? | `python scripts/demo.py 7 10` |

## Scoring

```sh
python -m harness.score 1      # or 2, ...
```

Each treatment and split is scored in its own process, several at a time. Anything that uses more than 90 CPU seconds on one split is stopped and scores blank. Each job runs single-threaded and is timed on its own CPU use, so jobs running side by side don't push each other over. This scores every treatment's step N on the shared test splits, using the methods in [docs/assessment.md](docs/assessment.md), and writes the results to `results/scores/stepN.csv`.

## Measuring new code

```sh
python scripts/newcode.py > results/newcode.csv
```

For each `stepN` tag, this counts the lines of code (no blank lines, comments or docstrings, as cloc counts them) in every treatment's `stepN.py` as it was at that tag ("cloc per tag"), averaged over repeats, along with that step's share of the treatment's whole ladder (steps 1–10), the spec's "% new code".

## Results figures and tables

```sh
python scripts/histogram.py        # results/newcode.png, .pdf: % new code per step
python scripts/ranks.py > results/ranks.md   # `same` rank tables, every step
python scripts/report_tables.py    # report/tables.tex
```

The report is `report/report.tex` (ACM `acmart`); build it with `latexmk -pdf report.tex` in `report/`.

## License

MIT. See [LICENSE](LICENSE).
