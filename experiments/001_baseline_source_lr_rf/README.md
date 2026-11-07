# 001 – Baseline: "has IC50?" classifier → MSE-optimal SI

**Date:** 2026-11-07  **Status:** done  **Run:** `.venv/bin/python experiments/001_baseline_source_lr_rf/run.py`

## Hypothesis
`SI VACV == 10000` ⇔ IC50 missing (81/320 train rows, 25%). Those rows carry 60% of the squared
error of a constant-mean prediction, so a calibrated classifier `p(no IC50)` should capture most of
the achievable MSE gain via `pred = p·10000 + (1−p)·C`, `C` = mean SI of rows with IC50 (285.7).

## Setup
- Features: only SMILES, `strain`, `Culture` (via `useful_files/features.py`, unchanged). `CC50_uM` / `IC50_uM_VACV` are never used.
- CV: `StratifiedGroupKFold(5)` grouped by Murcko scaffold, 3 seeds, OOF predictions averaged.
- Grid: {LightGBM, RandomForest} × {raw, Platt} × {meta, structure, structure+meta, +Title}.
- Extra: LogReg on one-hot of exact `strain | culture` string ("source"), and a fixed 50/50 blend of source-LR and RF(structure+meta).

## Results (OOF, n=320; "×" = baseline MSE / model MSE, baseline = constant mean 2.208e7)
| model | AUC | Brier | MSE × |
|---|---|---|---|
| **BLEND 0.5·sourceLR + 0.5·RF(structure+meta)** (final) | **0.880** | 0.127 | **1.39** |
| LogReg, source one-hot | 0.869 | 0.132 | 1.38 |
| RF meta only (culture+strain flags) | 0.810 | 0.139 | 1.33 |
| RF structure+meta | 0.828 | 0.135 | 1.31 |
| RF structure only | 0.823 | 0.136 | 1.30 |
| LightGBM structure+meta | 0.803 | 0.142 | 1.25 |
| oracle classifier + const C (ceiling) | 1.0 | 0 | 5.2 |

Full grid: `cv_results.csv`; raw log: `stdout.txt`.

## Findings
- The label is dominated by **source/assay** (paper-level) effects: 195/320 rows sit in sources where IC50 is missing for all or none of the rows. Culture alone gives AUC 0.81.
- Structure adds little *within* a source (weighted within-source AUC ≈ 0.58, only 3 sources testable).
- Title-style features: no gain (excluded; they only encode the naming convention). Platt scaling: slightly worse. LightGBM < RF at this size.
- MSE is insensitive to `C` in 50–286; worse above ~600.
- Test looks like train: 79% of test rows are from a source with ≥5 train rows; nearest-neighbour Tanimoto to train median 0.71 (train↔train 0.68); predicted test no-IC50 rate 23.7% vs train 25.3%.
- Gaps between the top models are within CV noise (320 rows, one SI=36067 outlier).

## Outputs
`submission_baseline.csv` (index, SI VACV; 9 exact-SMILES train matches overwritten with their train value), `test_probabilities.csv`, `cv_results.csv`, `stdout.txt`.
Leaderboard score: **10,803,209.35** (MSE; rank 21 at submission time; honest top-10 teams ≈ 0.81–1.6e6).
