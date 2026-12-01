# Project record

A running log of **facts and decisions**: what was done, why, and what was measured about the setup. These entries are final. Comparisons *between treatments* are not recorded here until all 5 repeats are scored and checked with `same`. Until then, they're observations, not findings.

Each entry says where it belongs in the report: **[Methods]**, **[Results]**, **[Discussion]** or **[AI disclosure]**.

---

## Setup and test suite

- **[Methods] One shared test suite.** `data/splits.json` holds 5 seeded 80/20 splits (seed 1; 1279 training / 320 test batches). Every treatment is scored on these exact rows. LLM repeat *r* is scored on split *r*. T7 is written once and scored on all 5. The lecturer confirmed 5 repeats earns full credit for this group (Nov 22). The splits were reduced from 20 to 5 by regenerating with the same seed, so they're identical to the first 5 of the original 20.
- **[Methods] Statistics.** `same` is used unchanged from the lecturer's `ezr.py` (Cliff's delta + Kolmogorov–Smirnov, no Cohen test: `eps=0`). `ranks` follows gloss6: sort by median, and a new rank starts only when a treatment is not `same` as the rank's leader.
- **[Discussion] `same` is unreliable at 5 values per side.** In 2000 simulated pairs drawn from the *same* distribution, it said "different" **69%** of the time at n=5 (51% at n=10, 29% at n=20, 9% at n=50). It caught a real 1-SD gap 90% of the time at n=5. So differences found with 5 repeats need cautious wording.
- **[Methods] ezr version.** The lecturer's Python `ezr.py`, copied unchanged into `lib/ezr.py` from `timm/ezr` at commit `e2d95ae`. The repo's Python `.gitignore` template ignored `lib/`, so that line was commented out.

## The interface (skills.json)

- **[Methods] Who wrote it.** Steps 1–3 were written by Tyler and used for T5/T6 repeat 1 *before* T7 existed. That departs from the lecturer's advice to do T7 first. Steps 4–10 were drafted by Claude and agreed by the group. Each step's interface is frozen once T7 has built and scored it, and never changed after any trial has run it.
- **[Methods] Step order changed for reuse** (Nov 22): choose moved from step 7 to step 5, right after flow, because choosing is flow's learn-one-at-a-time loop plus a selection rule. Final order: remember → guess → certify → flow → choose → blame → justify → fix → spot → race.
- **[Methods] "Good" means Quality+ of 6 or more** (53% of batches). Used by `worth`, `dragging` and `verdict`.
- **[Methods] In choose, both goal cells are hidden (`'?'`) until `label(row)` is called.** Each call counts as one tasting, and the scorer enforces the 20-tasting budget.
- **[Methods] "Off-the-shelf model" in ask 20** means always predicting the average Quality+ of the training batches. That's a baseline every treatment can build, including T1/T2 without scikit-learn.

## Scoring decisions and fixes

- **[Methods] Step 1** was first planned as the average `wins` of 5 returned batches. On Nov 22 it changed to *all* batches `remember` returns (at most 5%), because the interface says "at most 5%" without saying "best first."
  - **[Methods] Loophole found and closed (Nov 23).** Averaging `wins` over what's returned rewarded returning fewer batches: old T1 repeat 1 returned 5 and scored 84.7, against 79.4 for 16; the restarted T5 did the same (87.8). "Top 5 of what's returned" was considered and rejected, because T1–T4 don't return batches best first. Step 1 is now scored as the **share of returned batches that are in the test pool's true top 5% by `wins`**, which doesn't depend on how many are returned or in what order.
- **[Methods] Scorer fix (Nov 23):** the step 1 `summary` check accepted only the mean as "typical." T1 and T2 report the median, which is valid, so they were wrongly marked "WRONG." The check now accepts the mean or median, and step 1 was re-scored.
- **[Methods] Step 2:** Quality+ is hidden in every test batch passed to `guess` ("from its lab sheet alone"). Alcohol stays visible, since it's on the lab sheet.
- **[Methods] Step 3:** of 500 random test pairs, the share `certify` gets right among those it calls different. Calling a winner between two batches with equal true Quality counts as wrong. A coin flip scores about **28%** under this rule, since about 40% of pairs are ties.
- **[Methods] Step 4:** batches are fed one at a time; every 100 batches, the test error is measured; the score is the average over that curve.
- **[Methods] Step 6:** a plain ezr tree refit on only the 3 blamed readings, scored by test error. Benchmarks on split 1: 3 arbitrary readings (sugar, chlorides, pH) give 0.68; all 10 readings give 0.50.
- **[Methods] Step 7 interface change, before any trial ran it (Nov 28):** `why` first promised conditions using `'<'` or `'>='`, but ezr's tree splits on `<=` / `>`, and readings such as pH repeat often, so a `<` condition could be false for its own batch. The api now accepts any of `<`, `<=`, `>`, `>=`, so no library's convention is favoured.
- **[Methods] Step 7:** fidelity. For each test batch (Quality hidden), every `why` condition must hold for the batch, and over half the train batches meeting all of them must share its `verdict` (good = true Quality 6+). An empty reason, or one no train batch meets, counts as wrong. A column name not in the header breaks the interface.
- **[Methods] Step 8:** the 50 lowest-Quality test batches. Score = Quality of the nearest real train batch to the fixed batch, *minus* that of the nearest to the unchanged one (distance over every column but Quality, Alcohol included). Without the subtraction, poor batches gain about 0.5 anyway (regression to the mean: 0.46–0.54 over the 5 splits with no change at all). Ask 16 is checked on 10 more calls with `only` = sulphates and the three acids.
- **[Methods] Step 9:** 5% of test batches (16 of 320) get one planted error: a reading ×10, a reading made negative, or two readings with different values swapped (lab readings only). Score = F1 of `odd`, 0..1. `novel` is checked, not scored: the note gives how many clean batches it flags, and whether it flags an alien batch (every reading far past anything in train).
- **[Methods] Step 10:** % of the two verdicts that match the harness's own verdict, worked out with the trial's *own* step 5 and step 2 code: 20 `choose` picks against the best of 20 random tastings, 20 times, judged by `wins` over the whole train pool; and `guess`'s per-batch test error against predicting the train mean. Both go through `same`, then the median. `label` has no budget cap here. The harness's CPU time for this isn't charged to the trial's 90 s.
- **[Methods] `label` matches copies (Nov 29).** The harness's `label` looked batches up by object identity, so T2 repeat 2 step 10, which passed `label` a *copy* of a batch, raised `KeyError` inside the harness. The interface says only "label(row) -> the same batch with its goals filled in", and a copy is the same batch, so `label` now also matches on the batch's non-goal cells. Each call still counts as one tasting. Re-scoring changed no other score; T2 r02 step 10 went from blank to 50.
- **[Methods] Threat: the prompt doesn't say goals can be `'?'` outside choose.** The scorer hides Quality+ as `'?'` in the batches it passes to steps 2, 3, 4 and 7–9 (and both goals in steps 5 and 10). But every prompt's header says rows are "the header (strings), the rest are numbers", and only step 5's interface mentions `'?'`. Kept as is: changing the prompt now would make repeat 3 differ from repeats 1–2. Effect so far: 1 of 108 LLM steps failed because of it (T2 repeat 2 step 3, `float('?')`); the other 107 coped.
- **[Discussion] Step 10's harness verdict knows more than a trial can:** it judges picks by `wins` over every train batch, which needs every label. A trial can only judge the batches it tasted.

## Line counts

- **[Methods] "New code per step"** = non-blank lines in each treatment's `stepN.py` as of tag `stepN`, averaged over repeats (`scripts/newcode.py`, "cloc per tag"). This approach was chosen because T5/T6 steps 1–3 were committed together, so `git diff step1..step2` couldn't separate them. Tags may be placed after the fact on any commit that has every treatment's `stepN.py`.
- **[Methods] Where the tags sit (Nov 29).** `step1`–`step10` are all on commit `f5950f7` ("T1-T6 r03, scored"): the first and only commit holding all 19 copies of each `stepN.py` (T1–T6 × repeats 1–3, plus T7), since repeat 3 was committed in one go. Checked before tagging: every copy there is identical to the latest version, and no LLM trial file was edited after its first commit (the only multi-commit histories are repeat 1's documented restart). So `git diff step2..step3` is empty; the histogram uses "cloc per tag" (`scripts/newcode.py` → `results/newcode.csv`), which the spec allows.
- **[Methods] Lines are functional code only (Nov 30).** `newcode.py` counts a line only if it holds code: blank lines, `#` comments and docstrings (any statement that is just a string) are left out, as cloc's "code" column does. Commenting habits don't change what code does, and the LLM files carry long docstrings. Applies to every treatment, T7 included (T7: 380 → 337 lines; the LLM totals drop 30–40%). The `loc` column in `cost.csv` is the older non-blank count, kept as logged.
- **[Methods] Failed runs (Nov 30).** Ranks use the runs that worked, but every failure is reported: the `ran` column in `results/ranks.md`, a $\dagger k$ on each external-metric cell in the report (k runs failed), and a blank-score row per treatment. Counting a failure as the step's worst score was considered and not adopted.
- **[Methods] Rank tables (Nov 29).** `scripts/ranks.py` → `results/ranks.md`: for every step, all seven treatments ranked by `ranks` twice, on score and on lines of new code (fewer is better). A blank score is left out and shown in a `ran` column (e.g. 2/3), not counted as zero. LLM treatments have 3 values each, T7 has 5 scores and 1 line count.
- **[Methods] `ranks` tiebreak (Nov 29).** Sorting by median alone left ties in arbitrary order. In step 7, T3's [100, 100, 90.6] led T4's [100, 100, 100], so T4 was split off from an identical T1. Equal medians are now ordered by mean. This changes only the order of the sort, not `same`. The rank tables were generated after the change; nothing earlier used `ranks`.
- **[Methods] The histogram follows the spec (Nov 29).** `scripts/histogram.py` → `results/newcode.png`/`.pdf`: x = step, y = % new code, one line per treatment. A step's % is its lines as a share of the treatment's *whole ladder* (steps 1–10), averaged over repeats, as in the spec's car-yard table (150 of 333 lines = 45%). Under the rival every step costs the same, so lines sit flat near 10%; falling lines support the Timm hypothesis. `newcode.py` first divided by the code *so far* (steps 1..N), which falls as 1/N even when every step costs the same; that was corrected before any result used it. Absolute lines per step are in the rank tables and `report/tables.tex` (`scripts/report_tables.py`).
- **[Methods] The report's numbers are generated (Nov 29).** `report/report.tex` (ACM `acmsmall`, 3 pages) reads its tables from `report/tables.tex`, written by `scripts/report_tables.py` from `results/`. After new repeats: re-tag, rerun `newcode.py`, `histogram.py`, `ranks.py` and `report_tables.py`, then rebuild the PDF. The prose quotes some numbers (totals, ×1.2–1.8, blank counts) and must be checked by hand.
- **[Methods] Repeat 4 (Nov 30), the last.** Tyler ran T1–T6 repeat 4 with the same runner, prompts, ezr and pinned model (`claude-opus-5`); checked: all 60 step files match their raw replies, and the 4 failed calls ($0, a usage limit) were each retried once and logged. Cost $32.49; team total $159.06 of $300. N = 4. The `step1`–`step10` tags were moved to `90bfdcc` (all 25 copies of every step; the old tags were never pushed).
- **[Results] Some LLM code gives load-dependent answers (Nov 30).** That's a reliability defect in the LLM code, not just a scoring condition; T7's answers don't depend on load. Some LLM steps budget their own work by the wall clock (e.g. T3's `vs_random` adds repeats until 50 s have passed; T1 r03's `fix` and T5 r03's `guess` stop at deadlines), so their scores depend on machine load. Re-scoring every step to add repeat 4 while Zoom, Discord and Firefox were running blanked 6 old scores as "too slow" (T3/T4 step 10, T3 r03 step 3) and changed 3 others. Re-scored with those closed: 229 of the 230 old scores reproduced exactly; T5 r03 step 3 moved 76.28 → 76.0 (its step 2 has a deadline loop). That run is the one kept. `python -m harness.score STEP [LIMIT [WORKERS]]` now takes a worker count; fewer workers did not help, so the cause was outside load, not the scorer's own parallelism.
- **[Methods] ezr was not tuned.** T5/T6 got the pinned `lib/ezr.py` with its default controls, the same for every repeat. There's no simulator for wine, so the oracle is the dataset: `label` reveals a held batch's true goals, one tasting per call. Self-tuning ezr (a csv of random control settings, scored by ezr) wasn't done, for lack of time with a one-person crew.

## Trial setup

- **[Methods]** Each LLM step is one `claude -p` call: model `opus`, which resolved to **Claude Opus 5** (`claude-opus-5`, not Opus 5.5: checked in every saved reply's `modelUsage`; Claude Code 2.1.241), effort left at the CLI default, no tools, one turn, a $2 cap per call, run in a fresh empty temp folder outside the repo (no CLAUDE.md, no history). The prompt contains:
  - the CSV header and column conventions
  - the background (plain Python / scikit-learn / the full text of `ezr.py`)
  - that trial's own earlier steps, each marked "importable as `import stepK`"
  - the step's two asks and its interface

  T2/T4/T6 also get "Reuse the library and the earlier steps wherever you can" from step 2 on.
- **[Methods] Limit:** the saved replies (`results/raw/`) don't include the prompt sent. Prompts can only be rebuilt from `scripts/run_trial.py` as committed.
- **[Methods] Workload and speed requirement (added Nov 23).** Each step in skills.json now states the scorer's workload (`calls`). The prompt says everything for one split must finish within **90 seconds** on an ordinary laptop. It states the workload and the limit, not *how* to meet them: no hint to cache. The scorer runs each (treatment, repeat, split) in its own process and stops it at 90 s, recording it blank as "too slow". **Revised the same day:** the limit is now on each job's own *CPU time*, with every job single-threaded. The first version used wall-clock time, and with 19 jobs on 20 cores (and scikit-learn using several threads each) T7's flow step slowed from 38 s to 85 s, nearly failing because of its neighbours. Under CPU time it uses about 56 s. There's a 10-minute wall-clock backstop for code that hangs. Requires `psutil`. Why: T1's and T6's repeat 1 rebuilt their models on every call (up to 28 min per split), which nothing in the original interface ruled out. T7's slowest step uses 38 s. Repeat 1 of T1, T2, T5 and T6 was run under the old prompt; it's kept in git history (commit "T1 and T2 repeat 1, steps 1-6 (before workload requirement)", and `a06232e` for T5/T6), then deleted and re-run under the new prompt so every repeat sees the same interface. The old runs' costs stay in `cost.csv`.
- **[Methods] Model pinned (Nov 28).** All 60 repeat 1 calls ran on `claude-opus-5`. The runner's default is now that exact id rather than the `opus` alias, so a CLI update (or a teammate's newer CLI) can't switch later repeats to a different model.
- **[Methods] Prompt files read as UTF-8 (Nov 29).** The runner read earlier step files (and ezr.py, skills.json) with Windows' default encoding (cp1252) instead of UTF-8. Only 2 of 168 saved step files contain non-ASCII characters, and ezr.py and skills.json have none: T3 repeat 2 step 4 (`λ` and a superscript T, so T3 r02's prompts for steps 5–10 showed those as garbled characters), and T6 repeat 3 step 4 (one stray CJK character, which made building T6 r03's step 5 prompt crash before any call). The runner now reads UTF-8, so every other prompt, past or future, is byte-for-byte what it was.
- **[Methods] Never re-run or edit an existing step.** The runner overwrites without asking, and later steps were built on the original.
- **[Methods] Extractor fix (Nov 28).** T4 repeat 1 step 9's reply ended with a lone closing ` ``` ` (no opening fence) despite the prompt's "no markdown fences", so the saved file failed with a SyntaxError. `code_of` in `run_trial.py` stripped only matched fence pairs; it now also drops a lone opening or closing fence line. T4 step 9 was re-extracted from its saved raw reply (`results/raw/`), with no new LLM call and no edit to the code. Every other saved reply was checked and comes out byte-identical under the new rule. T4 step 10's prompt had already been built from the file with the stray fence in it; T4 step 10 doesn't import step 9.

## Facts about the code (repeat 1)

- **[Discussion] Treatments not told to reuse still do.** The prompt shows earlier steps as importable. T5 step 3 imports step 2 (`guess`, `_fit`, `_at`, `_known`). T1 imports earlier steps from step 2 on. The reuse instruction is therefore a weaker treatment than its name suggests.
- **[Discussion] T6 reuses real functions:** step 2 imports step 1's header helpers; step 3 imports step 2's `scored`, `expected` and `guess`.
- **[Results] Some LLM code rebuilds its model on every call:**

  | Treatment | Slow call | Scoring time per split |
  |---|---|---|
  | T6 | `guess` | about 322 s for step 2 |
  | T1 | `certify` | about 3.4 s per call, so about 28 min for step 3 |
  | T7, T5 | — | about 1 s |

  The time is spent on local computing, not plan usage. *Open decision:* add a stated calling pattern and a time limit to skills.json, and re-run repeat 1.
- **[Discussion] Density stands in for alcohol.** `blame` may not name a goal column, so Alcohol is excluded. But Density correlates with alcohol (r = −0.50), against r = −0.17 with Quality, so a treatment that blames Density brings alcohol's predictive power in through the side door. T1 repeat 1 blamed Density.

## About the data

- **[Discussion] The two goals conflict.** Alcohol and Quality correlate at +0.48, but `Alcohol-` is to be minimized. Quality 7–8 batches have a median alcohol of 11.6%, against 10.2% overall.
- **[Discussion] Quality is coarse:** 3: 10, 4: 53, **5: 681, 6: 638**, 7: 199, 8: 18. So 83% of batches score 5 or 6, and 14% score 7 or more.
- **[Discussion] Random tasting is a strong baseline.** The best of 20 random tastings has a median `wins` of 68, better than 98% of batches. Only 4 of 1599 batches score `wins` of 90 or more.

## T7 design decisions

- **[Methods] Alcohol is treated as a lab reading** in the steps that predict Quality alone (guess, certify, flow, blame), by renaming `Alcohol-` to `Alcohol` in step 2's `table`. Split 1 prediction error: 0.50, against 0.54 with alcohol as a goal (baseline 0.68). Alcohol is never *named* by `blame`, because the interface forbids goal columns.
- **[Methods] Both goals are kept in choose** (and race, which builds on it), because ask 14 names both. Tested and rejected on 25 runs (median `wins`):

  | Design | Median `wins` |
  |---|---|
  | Plain `acquire` | 67 |
  | ezr `holdout` as is | 62 |
  | Alcohol visible, search on Quality alone | 45–65 |
  | Scoring on Quality alone | best Quality 7.24, against 7.12 for random |
  | **Chosen: `acquire` 15 tastings (`Start=8`), then the tree's top 5, then the best of all 20** | **73 (mean 78)** |

  Random tasting gives 69.
- **[Methods] Flow uses nearest neighbours** (ezr `xdist` + `heapq`, k=10): curve average 0.54, final 0.49, about 38 s per split. Rejected: a tree grown once at 100 batches (0.59), and one average batch per Quality level (0.61).
- **[Methods] Leaf size 32 for certify.** Leaf sizes 4–128 all gave 55–57% accuracy; 32 made the fewest confident calls. At ezr's default leaf of 4, `same` called 72% of neighbouring leaves "different."
- **[Methods] Remember ranks every batch** (`ydist` on all rows), because past labels are already paid for. Only choose spends a tasting budget.
- **[Methods] Justify walks step 2's tree.** `why` is the tests on the batch's path to its leaf, keeping the tightest bound per reading, so the reason and `verdict` come from the same leaf.
- **[Methods] Fix moves into the cheapest leaf predicted Quality 6+** of a leaf-32 tree (step 3's `SIZE`), setting each reading that fails the leaf's tests to the leaf's median. Cost = change in standard deviations. Gain over no change (scorer's earlier draft, 5 splits): about +0.1 at leaf 4, +0.3 at leaf 32.
- **[Methods] Spot's `odd`:** a reading negative, or outside train's range widened by 25%. z-scores did worse (F1 0.6–0.86) because real wines have extreme readings (chlorides reaches z ≈ 11). **The 25% margin was picked by testing against corruptions we designed ourselves, an advantage the LLM treatments didn't get.** Plain range with no margin scored F1 0.82–0.94 in that test. `novel`: farther from the nearest train batch than 95% of a 100-batch sample of train is from its own nearest.
- **[Methods] Race:** `same` on 20 `choose` picks against 20 best-of-random tastings (by `ydist` on one table of all the picks), and on `guess`'s per-batch errors against the train mean.

## Cost

- **[Results] Spend so far:** $44.83, as of Nov 28, with repeat 1 complete for all 10 steps of T1–T6 (includes the repeat 1 runs made before the workload restart). One 10-step trial costs $5.55–$7.29.
- **[Discussion] Cost per step rises,** because each prompt carries all earlier steps:

  | Step | 1 | 2 | 3 | 4 | 5 | 6 |
  |---|---|---|---|---|---|---|
  | Average cost | $0.22 | $0.29 | $0.30 | $0.43 | $0.60 | $0.71 |

  Projected: about $6.50 per 10-step trial, about $200–220 for all 30 trials (about $65–75 per person, under the $100 cap). The trial runner's `--cap` adds up the shared `cost.csv`, so it's a team total, not per person.

## AI disclosure

- **[AI disclosure] Claude built the harness:** the splits, the stats wrapper, every scorer, the tests, `demo.py`, `newcode.py`, the skills.json interface for steps 4–10, and the docs.
- **[AI disclosure] Claude designed T7 with Brett.** For every step it gave outlines and pseudocode, tested design options against the splits (all the comparisons above), and reviewed each version. Its experiments drove T7's key choices: alcohol as an input, leaf sizes, nearest neighbours, and choose's 15 + 5 plan.
- **[AI disclosure] Who wrote T7's code:**

  | Step | Written by |
  |---|---|
  | 1–4 | Brett, with fixes Claude suggested and explained. Claude also tidied step 4's demo output. |
  | 5 | Brett and Claude: Claude fixed `taste`'s last lines, wrote `main`, and added the budget cap. |
  | 6 | Claude entirely, at Brett's request, from a plan Brett approved. |
  | 7–10 | Brett, from Claude's outlines and pseudocode, with fixes Claude suggested and explained. Claude tested the design options (leaf size 32 for fix, the range-plus-margin rule for spot) against the splits. |

- **[AI disclosure] So T7 is human-directed, AI-assisted development** by an assistant that knew all ten steps in advance and could test designs. It isn't unaided human coding, and that's part of why its code is small.

---

## Observations (provisional, n = 1, untested)

*Comparisons between treatments go here once all 5 repeats are scored and checked with `same`. Until then they're kept out of this record on purpose.*
