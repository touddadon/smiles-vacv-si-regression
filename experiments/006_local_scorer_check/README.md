# 006 – Local scorer from test.csv columns: does it reproduce the LB?

**Date:** 2026-11-07  **Status:** done — **NOT validated; code deleted 2026-11-07** (the scorer did not reproduce the LB). Record only: `stdout.txt` holds the output of the last run; the scripts (`run.py`, `tools/local_score.py`) were removed on purpose.
Idea (user): rebuild the hidden test target from `CC50_uM`/`IC50_uM_VACV` in `data/test.csv` (rule that reproduces train exactly: IC50 missing → 10000; CC50 missing → 0; else CC50/IC50) and score submissions locally instead of spending daily submissions.
Used for evaluation only; nothing is trained on these columns. (Implementation removed.)

## Result
| submission | local MSE | real LB | AUC of our p vs rebuilt flag |
|---|---|---|---|
| 001 | 9.26e6 | 10.80e6 | 0.962 |
| 003 | 7.32e6 | 15.79e6 | 0.963 |

- The rule reproduces train SI exactly (max abs err 5e-4), the rebuilt test flag has 21.3% no-IC50 (train 25.3%), and our probabilities rank it with AUC 0.96, so the test columns look like genuine labels.
- But local scores **do not match the LB** (−1.5e6 and −8.5e6) and flip the order of the two models (local: 003 better; LB: 001 better). The local scorer therefore cannot be used to predict LB.
- Possible explanations (not separable without more information): (a) the LB is scored on a **subset** of test rows (public/private split) – the total SSE of 003 on all 597 rows is 4.4e9, so a subset giving 15.8M must be ≲ 280 rows and contain a disproportionate share of its confident mistakes; (b) the LB truth differs from the test.csv columns (e.g. altered/decoy columns). I could not test either without probing the LB; I deliberately did not fit subsets to the two scores.
- Do NOT submit the rebuilt labels as predictions (that is the "forbidden" shortcut the 0.0 leaderboard entry presumably used).

## Consequence
Treat the local scorer as an unvalidated diagnostic. Selection on it would be doubly risky (restricted data + doesn't match LB). If the competition has a public/private split, 003 may rank better on the private part than its public LB suggests – needs the competition rules.
