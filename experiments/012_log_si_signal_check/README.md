# 012 – Is there learnable structure signal in log10(SI)? (ceiling check before deep models)

**Date:** 2026-11-07  **Status:** done  **Run:** `.venv/bin/python experiments/012_log_si_signal_check/run.py | tee …/stdout.txt`
239 real-SI train molecules (10000 placeholders excluded). ECFP4 Tanimoto kNN and RandomForest (ECFP + MACCS + RDKit descriptors). 5-fold × 3 seeds. Metrics on log10 SI: Spearman, R² vs in-fold mean. Paper identity (strain|culture) is used ONLY to build the source-grouped folds, never as a feature.

| CV | model | Spearman | R² |
|---|---|---|---|
| random | kNN / RF | 0.71 / 0.70 | 0.43 / 0.45 |
| scaffold-grouped | kNN / RF | 0.67 / 0.68 | 0.44 / 0.43 |
| source-grouped | kNN / RF | 0.51 / 0.56 | 0.14 / 0.28 |

## Findings
- **Correction to 008:** on the *raw* SI scale generic regressors showed no gain because ~7 rows dominate the MSE; on the *log* scale simple fingerprint models explain ~44% of the variance (scaffold-grouped) – there is a lot of ordinal structure signal in the 239 labels (low-SI nucleoside/phosphonate/azole families vs. high-SI series, etc.).
- Under source-grouped CV the signal drops to R² 0.14–0.28: roughly half of it is paper/assay-level, the rest is transferable chemistry.
- Rank skill ≠ raw-MSE skill: the competition metric is raw MSE of a heavy-tailed target, so the log-scale signal must be converted to a conditional mean (smearing/variance model) and shrunk; not yet done for the generic model.
- Implication for deep models: the baseline to beat is ECFP+RF/kNN at Spearman ≈ 0.68 (scaffold-grouped) / 0.5–0.56 (source-grouped) on log SI, with n = 239.
