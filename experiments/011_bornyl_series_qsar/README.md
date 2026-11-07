# 011 – Second series: N-(bornan-2-yl) benzamides (negative result)

**Date:** 2026-11-07  **Status:** done — **not applied** (pre-declared decision rule failed)  **Derives from:** 010  **Run:** `.venv/bin/python experiments/011_bornyl_series_qsar/run.py | tee …/stdout.txt`

## Hypothesis
After 010's series model was correctly scaled on the LB (β = 0.97), extend the same approach (Hansch π / Hammett σ / ring-N ridge on log SI, applicability-domain clip) to the next-highest-SI train chemotype, the bornyl amides (train real-SI SI up to 36067, 2325, 223 …).
**Decision rule fixed before running:** override 010 only if leave-one-out beats the constant by ≥ 20% (raw-SI MSE).

## Results
- Only **7** real-SI aroyl members in train (4-NO2 36067, 4-Cl 2325, 4-Br 223, 4-CF3 62.5, 3-/4-pyridyl 15/15, 4-OMe 7.3); 7 aroyl members in test (+6 non-aroyl, 4 + 2 train). 16 of the bornyl rows in train are 10000 placeholders (IC50 missing) and excluded.
- LOO raw-SI MSE: constant 1.85e8 | shrunk class mean 1.99e8 (1.08×) | ridge QSAR 1.93e8 (1.04×). **No gain ⇒ rule says: change nothing.** `submission_011.csv` would equal 010, so it was not kept.
- Why: SAR is non-monotone in σ/π (4-NO2 36067 vs 4-CF3 62), n = 7, diastereomers (bornyl vs isobornyl) are not distinguished by our descriptors. The 36067 row alone dominates the series' variance.

## Variance decomposition of the train labels (outlier row excluded, around the mean)
tecovirimat-core series 79.7% (n=19) · bornyl amides 7.9% (n=10) · nucleoside-like 5.1% (n=12; trifuridine 1812, 4'-thio-thymidine 967, rest < 150).
So 010 already covers the one chemotype train can support; the leaderboard variance (std 1421) is mostly elsewhere or in rows our 19-point SAR can't resolve.

## Consequence
Mining the 239 train labels further is unlikely to pay. Next gains need **more SAR data** (tecovirimat-class aryl ureas/hydrazides — 16 non-aroyl test members have only 3 train analogues —, bornyl amides, nucleosides) from public sources, with the same viability rules.
