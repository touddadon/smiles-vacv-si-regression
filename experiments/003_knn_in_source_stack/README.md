# 003 – Analog-in-source features + stacker

**Date:** 2026-11-07  **Status:** done, submitted — **FAILED on LB**  **Derives from:** 001, motivated by 002
**Run:** `.venv/bin/python experiments/003_knn_in_source_stack/run.py | tee experiments/003_knn_in_source_stack/stdout.txt`
(then `error_breakdown.py` → `error_breakdown.txt`)

## Hypothesis
Test is close to train (002) and sources are mostly label-pure, so the label of the nearest *same-source* train analog,
plus its similarity, should give sharp, correct probabilities where 001's shrunk RF/LR did not.

## Setup
- Features per row (leave-one-out against the reference set, so no self-leakage): smoothed source target-encoding (m=2), source count,
  sim³-weighted kNN label over top-5 (all) and top-3 (same source), max similarity, top-1 label, top-1-same-source × sim. Morgan r=2 / 2048 bit Tanimoto.
- Stackers: LogReg (standardised) and RandomForest(300, leaf 3) on those 9 features. **Final declared a priori = mean of the two.** Same prediction rule `p·10000+(1−p)·285.7`.
- CV: random stratified 5-fold × 3 seeds (primary) and scaffold-grouped (reference). Only SMILES/strain/Culture used.

## Results (OOF, n=320; × = const-mean MSE 2.208e7 / model MSE)
| scheme | model | AUC | Brier | MSE | MSE w/o SI=36067 | × |
|---|---|---|---|---|---|---|
| random | 001 blend (reference) | 0.953 | – | 1.30e7 | 9.52e6 | 1.70 |
| random | **003 final (LR+RF avg)** | **0.965** | 0.055 | **9.44e6** | **5.64e6** | **2.34** |
| random | 003 LR / RF | 0.963 / 0.965 | | 9.63e6 / 9.45e6 | | 2.29 / 2.34 |
| grouped | 001 blend (reference) | 0.880 | – | 1.59e7 | 1.27e7 | 1.39 |
| grouped | 003 final | 0.868 | 0.103 | 1.38e7 | 1.02e7 | 1.60 |

Confidence (random CV): mean p = 0.76 on no-IC50 rows, 0.07 on others; 75% of rows have p<0.1 or p>0.9 with 98% accuracy there.
Test: mean p 0.198, 80 rows p>0.9, 423 rows p<0.1; correlation with 001's test probabilities 0.91.

## Where the remaining error is (`error_breakdown.txt`, random CV)
- **40%** of total OOF squared error is the single SI=36067 row (a regression miss, not classification) – irreducible by any classifier.
- Of the rest, **92% comes from "mixed" sources** (10–90% no-IC50: 114/320 rows). Two sources — *Copenhagen/Vero + cowpox (Grishak)* (30 rows, 43% no-IC50) and *Copenhagen/Vero* (38 rows, 29%) — carry ~78% of it.
- In those sources the source tells us nothing and near analogs disagree: label seems to depend on actual activity (inactive ⇒ no IC50), i.e. real SAR on ~70 compounds, mostly terpene/adamantane-type amides/esters.
- False negatives (true no-IC50, p<0.5) = 31% of error, false positives = 15%.

## Takeaways / caveats
- Large gain from analog features; the order of magnitude we need (≈8e5) is **not** reached: expected LB ≈ 5–9e6 if test behaves like random-CV (cannot be verified before submitting).
- Gain under scaffold-grouped CV is smaller (RF stacker AUC drops), as expected: the method relies on close analogs, which test has (53% have NN ≥ 0.7).
- Remaining error needs information that SMILES + source do not give on 114 mixed-source rows: more SAR data on those chemotypes, or better activity-related features.

## Outputs
`submission_003.csv`, `test_probabilities.csv`, `cv_results.csv`, `stdout.txt`, `error_breakdown.{py,txt}`. Leaderboard score: **15,793,206.86** — WORSE than 001 (10,803,209) and close to a zero-information constant prediction (~1.8e7).
My prediction before submitting was 5–9e6; it was wrong. See 004 (postmortem) and 005 (which CV schemes would have warned us).
Lesson: sharp probabilities built from source-label purity and same-source analogs did not transfer to test. 003 expected MSE 4.1e6 under its own beliefs, got 1.58e7 (3.9× overconfident). Do not resubmit as is.
