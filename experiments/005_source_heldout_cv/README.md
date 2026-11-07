# 005 – Which CV scheme would have predicted the LB behaviour?

**Date:** 2026-11-07  **Status:** done  **Run:** `.venv/bin/python experiments/005_source_heldout_cv/run.py | tee …/stdout.txt`
001 blend and 003 stack re-run under random / scaffold-grouped / source-grouped (grouped by exact strain|culture string) CV, 5 folds × 3 seeds.
"ratio" = realised OOF MSE (no outlier) / MSE the model expects from its own probabilities (>1 = overconfident).

| CV | model | AUC | MSE (no outlier) | ratio |
|---|---|---|---|---|
| random | 001 | 0.953 | 9.5e6 | 0.67 |
| random | 003 | 0.965 | 5.6e6 | 1.05 |
| scaffold-grouped | 001 | 0.880 | 1.27e7 | 0.86 |
| scaffold-grouped | 003 | 0.868 | 1.02e7 | 1.78 |
| source-grouped | 001 | 0.651 | 1.88e7 | 1.33 |
| source-grouped | 003 | 0.565 | 2.29e7 | 8.83 |
| **LB** | 001 / 003 | | 1.08e7 / 1.58e7 | 0.81 / 3.90 |

## Findings
- Random CV (and scaffold-grouped) rank 003 above 001; LB ranks it below. Only source-grouped CV gets the order right, but it is far too pessimistic in absolute terms (001 worse than a constant; test sources are 98.5% seen in train).
- The real test sits **between scaffold-grouped and source-grouped**. 001's LB (0.81) is consistent with scaffold-grouped/random; 003's (3.9) lies between scaffold-grouped (1.8) and source-grouped (8.8).
- Random CV is NOT a safe proxy (this reverses the 002 recommendation). The calibration ratio under grouped schemes is the useful warning signal: a ratio well above 1 under scaffold- or source-grouped CV predicted 003's LB failure.
- Source-label information is what breaks (source-grouped AUC 0.57 for 003).

## Consequence
Selection rule going forward: a candidate must (a) beat 001 under scaffold-grouped CV and (b) have ratio ≲ 1.3 there and not collapse under source-grouped CV, before it is submitted.
