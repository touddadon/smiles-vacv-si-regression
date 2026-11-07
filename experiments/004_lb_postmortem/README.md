# 004 – Postmortem: 003 scored 1.58e7 on LB (001: 1.08e7)

**Date:** 2026-11-07  **Status:** done  **Run:** `.venv/bin/python experiments/004_lb_postmortem/run.py | tee …/stdout.txt`
Uses only our own test predictions + SMILES/strain/Culture. No test labels, no restricted columns.

## Findings
- Calibration check (expected MSE if the model's own probabilities were correct on test = mean p(1−p)·(1e4−C)²):
  **001: 1.33e7 expected vs 1.08e7 actual (0.81×) → calibrated. 003: 4.05e6 expected vs 1.58e7 actual (3.9×) → badly overconfident.**
  A constant prediction at the train prior costs ≈1.8e7, so 003 is barely better than knowing nothing.
- 001 never exceeds p=0.9 (RF/LR shrinkage); 003 has 80 test rows at p>0.9 and 423 at p<0.1.
- 47 of 003's 80 confident rows come from three small sources that are ~all no-IC50 in train: HeLa (train 11 rows, 100%; test 21), MT-4 (train 8, 100%; test 13), lung fibroblast (train 13, 85%; test 13). The rest are mostly in the mixed Copenhagen/Vero(+cowpox) papers, where 003 jumped from ≈0.45 (001) to ≈0.95 on 48 rows.
- Back-of-envelope from the two LB scores: the +5e6 gap would be explained if most rows where 003 moved confidently toward "no IC50" actually have an IC50. This is an inference from two scores, not verified, and I am not going to probe the LB further.
- Two hypotheses (cannot be separated without more labels): (H1) source label-purity seen in train does not hold on test for small sources; (H2) near-analog labels in mixed sources are less informative on test than in train.

## Consequence
Sharpness is only good if it transfers. Prefer models whose *calibration ratio* is ≈1 under both scaffold- and source-grouped CV (see 005).
