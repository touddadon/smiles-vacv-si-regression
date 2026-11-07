# 002 – Diagnostic: why is LB 1.08e7 while the top teams are at ~8e5?

**Date:** 2026-11-07  **Status:** done (diagnostic only, no submission)  **Derives from:** 001
**Run:** `.venv/bin/python experiments/002_cv_vs_lb_diagnostic/run.py | tee experiments/002_cv_vs_lb_diagnostic/stdout.txt`

## Hypotheses
1. Scaffold-grouped CV (001) is not the right proxy: test may share scaffolds/analogs with train.
2. Under MSE, ranking quality (AUC) is not enough; probabilities must be *confident*.

## Results
- Test rows whose Murcko scaffold is in train: **66.8%** (train↔train: 65.6%). Median nearest-neighbour Tanimoto to train: test **0.71**, scaffold-grouped-CV validation rows **0.52**; share with NN ≥ 0.7: test 53% vs grouped-CV 15%. → Test looks like a *random* split of the same pool; grouped CV is far too pessimistic about analog availability.
- 001's blend under random stratified CV: AUC **0.953** (vs 0.880 grouped), MSE 1.30e7 (vs 1.59e7). The raw-SI MSE improves little despite the AUC jump, because RF/LR probabilities are shrunk.
- One row (SI=36067) contributes 4.0e6 to the oracle-classifier MSE (4.24e6). **Without it the classifier-only ceiling is 2.4e5**, not 4.2e6 as in 001's README. A classifier-only model is not capped near 5× if test has no such outlier.
- Closed form MSE ≈ π(1−a)²·1e8 + (1−π)b²·1e8 (a = p on no-IC50 rows, b = p on the rest, π=25%): MSE 8e5 ⇒ roughly a≈0.9, b≈0.05, i.e. AUC well above 0.95 *and* sharp probabilities. We (1.08e7) are at about a≈0.5, b≈0.17.

## Consequences
- Use **random stratified CV as the primary LB proxy** and scaffold-grouped as a robustness check (CLAUDE.md updated).
- The lever is sharper, analog-based probabilities → experiment 003.
