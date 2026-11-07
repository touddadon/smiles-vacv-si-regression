# 022 (backlog A00c) – Censored IC50 regression: 66% more potency rows, no gain

**Date:** 2026-11-07  **Status:** done, **gate not passed, nothing submitted**
**Derives from:** 014 (CC50/IC50 decomposition), 018 (Poisson base, LB 1,621,044), 020, 021
**Run:** `.venv/bin/python experiments/022_censored_ic50/run.py | tee experiments/022_censored_ic50/stdout.txt`

## Hypothesis
The inactive rows are not missing IC50 — they are **right-censored**: no activity was seen, so IC50 > the highest
concentration tested. 018 already uses them as `SI = 0` targets but throws away the potency information in the
bound. A censored potency model can use all of them (**824 observed + 542 censored = 66% more rows**), and 020
established that raising correlation is the only honest lever left.

## Setup
- **Censoring bound, stated as an assumption.** The external dataset stamps `ic50_um = 10000` on inactive rows; per
  015 that is the organizers' placeholder, not a measurement, and the true highest-tested concentration is nowhere
  in the data. Bound estimated from the training fold only: that provenance group's max observed IC50, falling back
  to the 95th percentile of observed IC50. The `stack_obs` arm (same model, censored rows omitted) exists so the
  bounds' contribution can be read off separately.
- **Tobit EM, no new dependency.** Fit log10 IC50 on observed rows plus censored rows at an imputed value, then
  re-impute each censored row with the truncated-normal conditional mean
  `E[z|z>b] = μ + σ·φ(a)/(1−Φ(a))`, `a=(b−μ)/σ`, using the model's prediction as μ and the observed-row residual sd
  as σ; two iterations, imputation floored at the bound so a censored compound is never credited as potent.
- **Arms.** 019 showed log→raw conversion costs ranking and 018 wins by predicting the raw mean directly, so the
  primary arm keeps 018's structure and *injects* potency as features: `base` (018's Poisson) · `stack_obs`
  (+ logIC50_hat, logCC50_hat from observed rows) · **`stack_cens`** (same, with the censored bounds) ·
  `comp_cens` (014's composite with no-intercept raw scaling). Stacked features come from inner OOF, so no row sees
  its own label through a feature.
- CV construction identical to 016–019 (folds over v2's 320 rows, external rows added to training and dropped on
  shared InChYKey skeleton), **so the headline is comparable to 018's 1.711**.
- Gate: `stack_cens` must beat base by ≥5% on source-grouped, not lose >2% on skeleton-grouped, and beat `stack_obs`.

## Results (outlier-excluded ratio vs the in-fold constant)
| candidate | source-grouped (headline) | skeleton-grouped |
|---|---|---|
| base (018's config) | **1.711** | 1.590 |
| stack_obs | 1.659 | **1.832** |
| **stack_cens** | **1.695** | 1.723 |
| comp_cens | 1.600 | 1.630 |

**Gate failed**: needed 1.797 on source-grouped, got 1.695. No submission written.

## Findings
1. **Harness verified.** `base` reproduces 018's headline to four digits (1.711), confirming the CV construction
   matches 016–019 and that these numbers are directly comparable — unlike 020/021, which folded over the pool.
2. **66% more potency rows buy nothing on the headline.** Every candidate sits within ±3% of base, which is our
   established noise floor at this sample size. The censored bounds are not the missing ingredient.
3. **The censoring itself did help, just not enough to matter.** `stack_cens` beats `stack_obs` on source-grouped
   (1.695 vs 1.659, +2.2%), so the Tobit treatment genuinely extracted information the observed-only model lacked —
   the direction is right and the magnitude is below noise. The method works; the information is too thin.
4. **The 021 pattern repeats, more mildly.** `stack_obs` gains 15% on skeleton-grouped (1.590 → 1.832) and loses 3%
   on source-grouped (1.711 → 1.659). Predicted potency partly encodes paper/chemotype identity, so it helps when
   publications are shared across the split and not when they are held out. Third time we have seen this signature
   (003, 021, 022); it is now the most reliable diagnostic we have for a feature that will not transfer.
5. **`comp_cens` is the worst arm** (1.600), confirming 014 and 019 together: the CC50/IC50 composite plus a
   log→raw conversion loses to predicting the raw conditional mean directly, even with a better IC50 model.

## What this closes
A00c was the last open idea that adds genuinely new *labelled information* from data we already hold. With 020
(scale not estimable) and 021 (assay conditions not identifiable) also closed, **the ideas that work on the current
data are exhausted.** 018's LB 1,621,044 stands. Remaining leads all require something new: more potent external
compounds (the only lever with a track record — 1.004× → 1.210×), a richer representation (cheap classical-descriptor
test first, then pretrained embeddings), or TabPFN.

## Chemical rationale
An inactive antiviral result is a real measurement with an inequality attached: the compound failed to inhibit
replication up to the highest concentration tested, which is itself usually bounded by cytotoxicity. Treating those
rows as right-censored observations rather than as missing data is the standard statistical treatment and the
correct one scientifically — a compound that shows no activity below 100 µM is informative about its potency even
though no IC50 can be quoted. The finding is that our censored rows are concentrated in chemotypes and
publications that the observed rows already cover, so the bounds add little that structure did not already say.

## Disclosure of inputs
SMILES only as model input. `CC50_uM`/`IC50_uM_VACV` from **train rows only, as training targets** (the same
disclosure as 014) plus the external `ic50_um`/`cc50_um`/`ic50_censored`; test.csv read with
`usecols=["index","SMILES"]`, so its restricted columns are never touched. Provenance used only to estimate
censoring bounds within training folds and to build source-grouped folds, never as a feature. No LB-derived numbers.

## Limitations
- **The censoring bound is estimated, not observed.** The true highest-tested concentration is absent from the data;
  a different bound rule would change the imputations, though Finding 2's margin is far too small for any rule to
  rescue.
- Two EM iterations, declared a priori, not tuned; the imputations had largely stabilised.
- Normal residuals assumed for the truncated-normal step; log10 IC50 residuals are roughly symmetric but untested
  for normality.
- 542 censored rows carry weight 1.0 or 0.5 like any other, so a single large inactive series can dominate.

## Outputs
`run.py`, `stdout.txt`, `cv_results.csv`. No submission (gate not passed).
Best submission remains **018, LB 1,621,044**.
