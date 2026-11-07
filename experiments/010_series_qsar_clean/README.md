# 010 – Clean, chemistry-based replacement of 009 (series QSAR)

**Date:** 2026-11-07  **Status:** done, submitted  **Supersedes:** 009  **Run:** `.venv/bin/python experiments/010_series_qsar_clean/run.py | tee …/stdout.txt` → `submission_010.csv`, `test_predictions_detail.csv`

## Chemical rationale
The large-SI train compounds are N-aroylamino tricyclo[3.2.2.0(2,4)]nonene-dicarboximides, i.e. the **tecovirimat chemotype** (tecovirimat = para-CF3 benzoyl member; it targets the orthopoxvirus envelope-wrapping protein VP37/F13L). Within the series, potency/selectivity depends on the benzoyl ring. We model that with an interpretable QSAR on standard **Hansch π (lipophilicity)** and **Hammett σ (electronic)** substituent constants, an **ortho (steric)** count and a ring-N flag, fitted on log10(SI) with ridge shrinkage, back-transformed to the mean (Duan smearing) because we're scored on raw MSE. Descriptors of new molecules are clipped to the training range (applicability domain). Fitted coefficients (standardized): σ +0.46, π +0.22, ortho −0.77, ring-N −0.07 → electron-poor, lipophilic meta/para-substituted benzoyl rings are better, ortho substitution is detrimental (steric twist). This direction agrees with tecovirimat itself being a para-CF3 benzamide; I did not check it against the literature in this session.
Everything outside the series, and series members with no train analogue, gets one constant: the plain mean SI of the real-SI train rows outside the series (238.3, MSE-optimal under train). Series members with a different linker (ureas, oxamides; 3 train rows) get a shrunk (k=2) train mean (185).

## Disclosure of inputs (nothing non-chemical)
SMILES only for test molecules; train labels only. **Not used:** Title/names, strain/culture/source strings, CC50/IC50 columns, rebuilt test labels, leaderboard-probe constants (009 used the LB mean 323.38 for its intercept – removed here), any exact-SMILES lookup. Rows with SI = 10000 (IC50 missing → a placeholder, not a measurement) are excluded from fitting; the SI=36067 row IS included (009 dropped it by a filter bug `SI < 10000`).

## Results
- LOO inside the 16 aroyl-hydrazide real-SI train rows (model refitted without the held-out row, raw-SI MSE): constant 3.37e6; descriptor-class means 1.16e6 (0.34×); **ridge QSAR 1.51e6 (0.45×)**, corr(log10) 0.87. Optimistic in that the descriptor set was chosen after looking at these rows; n is tiny.
- Test: 16 aroyl members predicted 5 … 4243 (median 1273, 9 rows > 1000; tecovirimat and the other para-CF3 analog highest, para/meta halogens 1300–2500, ortho/donor/pyridyl < 40); 16 non-aroyl members 185; 4 five-ring heteroaroyl members and everything else 238.3. Mean test prediction 266.
- Applicability-domain clipping matters: without it a decyloxy-benzoyl row (π = 4.5, far outside the train range) was predicted 5674 by linear extrapolation.
- Correlation with 009's predictions 0.83.

## Limitations (say these in the pitch)
19 series measurements from ~2–3 papers (assay conditions differ); SI = CC50/IC50 amplifies noise; 16 non-aroyl and 4 heteroaroyl test members are only weakly constrained; one constant for ~560 other molecules means the model says nothing about them.

## A-priori LB prediction
Best constant scores 2.02e6; 238 vs the true mean 323 costs ≈ 7e3. Expect **≈ 1.5–2.0e6, central 1.85e6**; ≥ 2.02e6 ⇒ the series SAR does not transfer.

## Leaderboard score
**1,946,704.62** (my a-priori range was 1.5–2.0e6, central 1.85e6: inside, at the high end). Best constant = 2,018,937 → gain 72k = 3.6% of the target variance; leaders (8.1e5) explain ~60%.
From LB + our own predictions only (E[t], E[t²] known from 007): implied cov(pred, t) = 77.6k, var(pred) = 79.7k → **optimal linear rescaling of our deviations β = 0.97, corr = 0.19**. So direction and magnitude of the series predictions transferred (no over/under-prediction); the series just carries ~4% of the variance. The other ~96% sits in other chemotypes/rows → extend the series approach (011).
