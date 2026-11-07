# 008 – Can a generic structure/source regressor beat a constant on raw SI?

**Date:** 2026-11-07  **Status:** done  **Run:** `.venv/bin/python experiments/008_si_regression_cv/run.py | tee …/stdout.txt`
Setup: the 239 train rows with a real SI (10000 rows excluded – not in the LB target), RF raw / RF log→exp / ExtraTrees / median, shrink 1/0.5/0.25 toward the in-fold mean; random, scaffold-grouped, source-grouped CV; MSE ratio vs in-fold mean.

## Results
- Raw-SI regressors: ratio 0.99–1.04, correlation with truth ≈ 0 or negative in every scheme. Only "improvements" come from the median/log models being less affected by the single SI=36067 training row (ratio ≈ 0.82–0.92 without the outlier row), not from signal.
- Train non-sentinel SI is extremely heavy-tailed: mean 286, median 5.8, 7 rows > 1000, 21 rows > 200 carry 95.7% of the variance.
- ⇒ A generic model can't find the tail with 239 rows. The tail is chemotype-driven (see 009): the top train rows are tecovirimat-class N-aroylamino imides (SI 2000–5000), plus bornyl amides and 2 nucleosides.
