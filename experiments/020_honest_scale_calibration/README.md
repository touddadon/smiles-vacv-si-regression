# 020 (backlog A3) – Can the prediction scale be estimated honestly? No.

**Date:** 2026-11-07  **Status:** done, **gate not passed, nothing submitted — and this is the right answer**
**Derives from:** 017/018 (two LB points on one parabola), 019 (why the intercept was the error)
**Run:** `.venv/bin/python experiments/020_honest_scale_calibration/run.py | tee experiments/020_honest_scale_calibration/stdout.txt`

## Hypothesis
017 and 018 are the same model at two prediction scales (σ_pred 336 → LB 1,621,044; σ_pred 1496 → LB 1,733,628)
with identical implied correlation (0.597, 0.600). Both put the optimum at σ_pred ≈ 850 → MSE ≈ 1.33e6, and the
parabola is flat enough that any `k ∈ [2,3]` is within 4% of optimal. The LB-optimal `k = 2.61` is forbidden in-model,
so: **can `k` be estimated from our own data?** Diagnosis going in: every link in 013/016/019 was calibrated on v2
minus the SI=36067 row (σ 475 vs the target's 1421), and 019's link had an intercept, which raises the mean while
compressing the spread.

## Setup
Estimator declared a priori, no intercept: `k̂ = Σ(y·p) / Σ(p²)` over inner-OOF predictions. Five candidate
calibration sets, also declared a priori with their dispersions measured beforehand (C1 v2 all σ 2063; C2 v2 excl.
outlier σ 475; C3 pool all σ 7028; C4 pool winsorised σ 503; C5 pool actives σ 9040).

**The evaluation deliberately avoids MSE on a mis-dispersed proxy.** No local set has the target's dispersion, so
instead of trusting one, the primary metric tests the *estimator*: for each held-out slice compute that slice's
realised optimum `k_opt = Σ(y·p)/Σ(p²)`, and score candidates by median `|log(k̂/k_opt)|`. 30 slices, two
leakage-safe grouping schemes (InChIKey skeleton; provenance = `doi` for external, `strain|Culture` for v2).
Model unchanged from 017/018 (LightGBM Poisson). Gate: `k̂ > 1.15`, fold IQR factor < 2, test σ_pred > 336.

## Results
### Every honest estimator says k ≈ 1
| calibration set | k̂ median | IQR factor | transferability (median \|log k̂/k_opt\|) |
|---|---|---|---|
| **C1 v2, all rows** | **1.171** | 1.24 | **0.877** (best) |
| C2 v2, excl. outlier | 1.049 | 1.19 | 0.991 |
| C3 pool, all | 1.034 | 1.09 | 0.999 |
| C5 pool, actives | 1.034 | 1.09 | 0.999 |
| C4 pool, winsorised | 0.354 | **8.03** | 2.347 (worst) |

Refitted on all data: C1 **1.098**, C2 1.059, C3/C5 1.015, C4 0.139. Selected by the a-priori rule: **C1, k̂ = 1.098**.
**Gate failed** (`k̂ = 1.098 < 1.15`). No submission written.

### Why: the quantity is not estimable
Realised optimum across the 30 held-out slices: **median 2.343, IQR 0.93–9.05, min 0.42, max 80.2**, geometric mean
2.99. Winsorise each slice's top 0.5% and the median optimum collapses to **0.961**. The two CV schemes disagree by
2.5× (skeleton-grouped 2.94, provenance-grouped 1.16). 57% of slices want `k > 2`, 30% want `k < 1`.

Held-out MSE at each k̂ was 1.000 ± 0.005 in every view (all / winsorised / v2 / v2-minus-outlier) — scaling by
~1.1 changes nothing measurable.

## Findings
1. **The optimal scale is not estimable from our data, and that is the result.** Every a-priori estimator lands at
   `k̂ ≈ 1.0–1.17` against a true value of 2.61. The reason is visible in the spread: `k_opt` is decided almost
   entirely by whichever handful of extreme rows falls into a slice — with them a slice wants `k ≈ 2.3`, winsorised
   it wants `k ≈ 0.96`, and across slices the IQR spans a factor of ten. There is no stable quantity here to
   estimate. This is the same wall as 013/014, now in its sharpest form: **we cannot pin the magnitude of rare
   extreme compounds, and that magnitude is exactly what sets both the metric and the optimal scale.**
2. **The root-cause hypothesis was right in sign and far too small in magnitude.** C1 (v2 *including* the SI=36067
   row) does give the largest k̂ and the best transferability, confirming that excluding the outlier compresses the
   scale. But the effect is 1.171 vs 1.049 — nowhere near the 2.6 needed. Excluding the outlier was a contributing
   error in 019, not the explanation.
3. **My pre-registered expectation was wrong again, and the declared fallback is what happened.** I predicted
   `k̂ ≈ 1.5–2.5` (worth 1.36–1.46e6) and wrote in advance: *"if k̂ comes back near 1.0, that tells us the honest
   estimate simply cannot see the test set's dispersion, and the right conclusion is that 1,621,044 is where we stop
   rather than reaching for a number we can only get from the leaderboard."* That is the situation. Recording it
   because this is now the third prediction of mine in this project that the data overturned (018 wrong, 017
   conditional right, 020 wrong).
4. **C4 behaved as the control it was meant to be**: winsorising the pool made the estimate both absurd (0.354) and
   unstable (IQR factor 8), with the worst transferability. Good evidence that the a-priori candidate list was
   usefully constructed rather than cherry-picked.
5. **`k = 2.61` stays out.** It is obtainable only by fitting to leaderboard feedback, which CLAUDE.md's viability
   rules forbid in a final model, and it is precisely the sort of thing that loses a pitch invitation. Knowing it
   bounds the prize (≈1.31e6) is useful; using it is not available to us.

## Where the remaining gain actually is
At the optimal scale, `MSE_min ≈ Var(t)·(1−ρ²)`, so with `Var(t) = 2,018,937`:
| correlation ρ | best attainable MSE |
|---|---|
| 0.60 (where we are) | ≈1.29e6 |
| 0.70 | ≈1.03e6 |
| 0.80 | ≈0.73e6 |

Scale is a dead end; **correlation is the whole game**, and raising ρ pays twice (better ranking *and* a larger
justifiable scale). The two leads aimed at ρ are unchanged and now clearly top priority: **A2** (per-source random
intercept so the π/σ series QSAR can use the 16 new tecovirimat rows that naive pooling destroyed at 0.53×) and
**A00c** (censored IC50 regression using the 460 `ic50_censored` bounds, roughly doubling the potency training set).

## Chemical rationale
Calibrating a predicted conditional mean by a scalar fitted on training data is textbook QSAR — the same device as
010's Duan smearing factor. The finding here is that for a selectivity index whose variance is carried by a handful
of nanomolar-IC50 compounds, that scalar is not identifiable from a few hundred measurements: the estimate is a
function of which rare potent compounds happen to be in your calibration sample. Honest reporting of that
non-identifiability is more defensible than a tuned constant, and it is a genuine result about the assay data.

## Disclosure of inputs
SMILES only as model input; v2 `SI VACV` and external `si` as training targets; provenance (`doi`,
`strain|Culture`) only to build folds. `data/test.csv` is never read by this script. 007's probe moments and the
`k=2.61` figure appear only as post-hoc readouts in the text above, never inside any model or estimator.

## Limitations
- 30 held-out slices; `k_opt` is so variable that its median is itself uncertain.
- The estimator is restricted to a single multiplicative scalar. A per-chemotype or per-confidence scale might be
  more estimable, though with the same underlying data limitation.
- Conclusions are specific to the Poisson model's prediction distribution; a model with higher ρ would have a
  differently-shaped parabola.

## Outputs
`run.py`, `stdout.txt`, `cv_results.csv`, `k_estimates.csv`. No submission (gate not passed).
Best submission remains **018, LB 1,621,044**.
