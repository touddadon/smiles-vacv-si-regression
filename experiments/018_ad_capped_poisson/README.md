# 018 – Applicability-domain cap for 017's Poisson regressor, validated inside CV

**Date:** 2026-11-07  **Status:** done. Cap validated as free; candidate built but **superseded by 019**
**Derives from:** 017  **Run:** `.venv/bin/python experiments/018_ad_capped_poisson/run.py | tee experiments/018_ad_capped_poisson/stdout.txt`

## Hypothesis
017's Poisson model predicts up to 33,996 on test while its CV predictions never approached that. If CV never
produced a prediction above some level `C`, then clipping at `C` **cannot change anything we validated** — so the
clip is a free applicability-domain statement rather than post-hoc fiddling. The question is what `C` is, measured
rather than eyeballed. Caps declared before running: 2500, 5000, none.

## Setup
017's Poisson config exactly (same pool, folds, leakage guard, weights, evaluation on v2's 320 rows), but recording
the distribution of **individual** per-fold, per-seed OOF predictions (960 per scheme) instead of only the
seed-averaged ones, and re-scoring under each cap.

## Results
### What CV actually validated (individual OOF predictions, n=960 per scheme)
| CV | p99 | p99.9 | max | above 2500 | above 5000 |
|---|---|---|---|---|---|
| random | 965 | 2381 | 5000 | 1 | 0 |
| scaffold-grouped | 940 | 2118 | **2160** | 0 | 0 |
| source-grouped (headline) | 615 | 1861 | **2022** | 0 | 0 |

### Does the cap cost anything?
| CV | cap 2500 | cap 5000 | no cap | OOF predictions clipped at 2500 |
|---|---|---|---|---|
| random (excl. outlier) | 2.086 | 2.404 | 2.404 | 1 |
| scaffold-grouped | 1.590 | 1.590 | 1.590 | 0 |
| **source-grouped (headline)** | **1.711** | 1.711 | 1.711 | **0** |

## Findings
1. **Under both grouped schemes the cap at 2500 is a literal no-op** — 0 of 960 OOF predictions clipped, headline
   ratio identical to four digits. It therefore removes the 9 test rows holding 2,239,184 of unvalidated risk at
   zero measured cost. That is the cleanest form this kind of decision can take: not a judgement about what the
   model *should* predict, but a statement that we have no evidence about predictions above 2500 either way.
2. **One contrary data point, worth stating.** Under *random* CV a single prediction exceeded 2500, and clipping it
   made the score **worse** (2.404 → 2.086). So the one time CV ventured into that range it was right. It is one
   instance, under the scheme we have twice shown to be the least trustworthy (003, 005), against 1,920 grouped-CV
   predictions that never went there. Not enough to justify a bet that could double our score, but it is evidence
   *against* the cap and should not be buried.
3. **The cap fixes the risk and exposes a worse problem.** Capped, the model has `E[pred] = 79.9` against the LB
   target mean of 323.4 and `E[pred²] = 119,252`, so its worst case falls from 4.39e6 to 2.24e6 — but it would now
   need a raw-scale correlation of 0.398 to match 016's realised score, which 016 beat us to with only 0.343. The
   cap makes the candidate *safe* without making it *good*. See 017 Finding 5 and experiment 019.

## Candidate produced (not submitted)
`submission_018_capped.csv` — 017's Poisson clipped at 2500. mean 79.9, median 10.2, max 2500, `E[pred²]` 119,252,
9 rows changed by the cap. **Prediction on record: 1.75–2.2e6**, i.e. plausibly worse than our current 1,811,387.
Held back in favour of 019, which addresses the bias rather than the risk.

## Chemical rationale
An applicability domain is standard QSAR practice and we already use two forms of it: 010 clips substituent
descriptors to the fitted range, and 016 caps predictions at the organizers' observed maximum. This is the same
principle applied to the prediction itself — a model may only assert a selectivity index of a magnitude it has been
shown to get right. The test molecules triggering the cap are analogs of potent external nucleoside phosphonates
measured in other laboratories (HEL, BSC-1/40 cells) at SI up to 50,000; declining to transfer that magnitude onto
competition molecules is the conservative and defensible reading.

## Disclosure of inputs
As 017. Reuses 016's cached feature matrix. `data/test.csv` is not read by this script at all (the capped submission
is built by clipping 017's existing prediction file). 007's LB moments appear only in Finding 3's arithmetic, after
fitting, never inside a model.

## Limitations
- Finding 2 is a genuine counter-example and the cap level 2500 is the most conservative of the three declared.
- The cap is a blunt instrument: a per-molecule similarity-based applicability domain (shrink toward the constant
  where the nearest training neighbours are external rather than organizer-provenance) would be better and is
  logged as the next refinement.
- Validated range is specific to this feature set, pool and hyperparameters.

## Outputs
`run.py`, `stdout.txt`, `cv_results.csv`, `submission_018_capped.csv` (not submitted).
Leaderboard score: not submitted.
