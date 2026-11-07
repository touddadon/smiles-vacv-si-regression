# 014 – Model log CC50 and log IC50 separately and recombine, instead of modelling log SI directly

**Date:** 2026-11-07  **Status:** done, **no submission (a-priori gate not passed)**  **Derives from:** 012, 013
**Run:** `.venv/bin/python experiments/014_cc50_ic50_decomposition/run.py | tee experiments/014_cc50_ic50_decomposition/stdout.txt`
**Origin:** team question — "we predicted log(SI); have we tried log(CC) and log(IC) separately?"

## Restricted-column disclosure (read this first)
`CC50_uM` / `IC50_uM_VACV` are used **only as training targets on train.csv rows**. They are never model inputs, so
a prediction needs nothing but SMILES, and this script never reads test.csv's copies of those two columns
(`usecols` is explicit) — reading them would reveal which test rows are placeholders, the mistake of 006.
If the team's restriction on those columns is absolute rather than "not as features", delete this experiment.

## Hypothesis
`SI = CC50/IC50` is a ratio of two noisy measurements and inherits noise from both, so modelling the components
should denoise the target. Measured decomposition on the 237 rows with both values:

```
var log10 CC50 0.415  +  var log10 IC50 1.242  −  2·cov 0.628  =  var log10 SI 1.031      corr = 0.436
```

SI variance is mostly **potency** variance, and every top-SI compound gets there through a very low IC50
(z = −2.2…−2.5), not a high CC50 (z = −0.1…+1.6). A CC50 model also gets 81 extra rows: the placeholders have
CC50 but no IC50, and the SI model discards them entirely.

## Setup
- Targets: `log10 CC50` (318 rows), `log10 IC50` (239), `log10 SI` (239, the direct comparator).
- Learners (identical for all three targets): Tanimoto kNN (ECFP4, k=5, sim³), RF(ECFP2048+MACCS+RDKit desc), AVG.
- `composite = logCC_hat − logIC_hat`.
- Stage B: 013's shrinking link `a + b·10**ŷ`, fitted on **inner** OOF of the training fold, AD-clipped.
- CV: outer 5-fold × 3 seeds, random / scaffold-grouped / source-grouped. **Folds are built over all 320 rows** so
  the CC50-only rows are grouped honestly; each metric is computed on validation rows that have that target.
- Headline metric (per CLAUDE.md after 013): source-grouped, SI=36067-excluded raw-MSE ratio.
- Gate declared in the script header: composite must reach ≥1.10× on the headline **and** beat the direct model there.

## Results

### Stage A — log-scale skill (R² vs the in-fold mean of that target)
| CV | log10 CC50 (n=318) | log10 IC50 (n=239) | log10 SI direct | log10 SI composite |
|---|---|---|---|---|
| random | 0.342 (ρ 0.56) | 0.456 (ρ 0.66) | 0.467 (ρ 0.718) | 0.475 (ρ 0.715) |
| scaffold-grouped | 0.248 (ρ 0.47) | 0.443 (ρ 0.63) | 0.450 (ρ 0.682) | 0.455 (ρ 0.681) |
| **source-grouped** | **−0.098** (ρ 0.21) | 0.110 (ρ 0.29) | 0.182 (ρ 0.453) | **0.246 (ρ 0.484)** |

(AVG learner shown; `cv_results_log.csv` has kNN and RF separately.)

### Stage B — raw-SI MSE (ratio = constant MSE / model MSE, >1 better)
| CV | const | 010 | direct-AVG | composite-AVG | blend 010+composite |
|---|---|---|---|---|---|
| random, excl. outlier | 1.000 | **1.740** | 1.079 | 1.082 | 1.458 |
| scaffold, excl. outlier | 1.000 | **1.326** | 1.163 | 1.232 | 1.338 |
| **source, excl. outlier (headline)** | 1.000 | **1.065** | 1.010 | 1.035 | 1.066 |
| source, full set | 1.000 | 1.002 | 1.001 | 1.004 | 1.004 |

Calibration ratios 0.99–1.02 everywhere — honest, like 013. **Gate: NOT passed** (1.035× vs the required 1.10×).
No submission file written.

## Findings
1. **The decomposition does help, but only where it is hardest.** Under source-grouped CV the composite beats the
   direct log-SI model: R² 0.246 vs 0.182 (≈8% less residual error) and Spearman 0.484 vs 0.453. The direction holds
   for **all three** learners independently (kNN 0.200 vs 0.105, RF 0.213 vs 0.178, AVG 0.246 vs 0.182), which is what
   makes it worth believing at n=239. Under random and scaffold CV the two are tied. So the gain is specifically in
   **transfer to unseen assay/paper blocks** — exactly the regime the real test sits in.
2. **Surprise: cytotoxicity is the *harder* half.** log CC50 scores R² 0.248 (scaffold) and **−0.098** (source-grouped),
   worse than log IC50's 0.443 / 0.110, despite 79 more training rows. Chemically this is sensible: CC50 depends on cell
   line, passage, exposure time and viability readout, so it is dominated by assay protocol, while antiviral potency
   against a defined target is more structure-determined. Grouping by `strain|Culture` removes exactly the assay
   context CC50 needs, so its R² goes negative.
3. **The ratio is self-normalising, and that is worth more than the noise it adds.** Under source-grouped CV, log SI is
   *more* predictable than either component (0.18–0.25 vs 0.11 and −0.10). This inverts the hypothesis: a lab-level
   offset in absolute concentrations shifts CC50 and IC50 **together** (hence corr 0.436), and the ratio cancels it.
   That is precisely why selectivity index is the quantity reported in the literature — it is internally controlled.
   The composite works at all for the same reason: the two component models' errors are correlated, and the
   subtraction cancels them. The decomposition is therefore worth keeping not because the components are cleaner,
   but because it makes that cancellation explicit and lets the CC half use 81 extra rows.
4. **Raw MSE still does not move** (1.035× vs 010's 1.065×). This is the third independent confirmation of 013's
   conclusion: the barrier is the *magnitude of the few large-SI compounds*, and neither a better representation (013)
   nor a better target decomposition (014) supplies it. Target choice is not the bottleneck either.
5. **Best model for ranking new molecules** (the team's second goal — screening compounds outside this competition) is
   now `composite-AVG`: Spearman 0.48 / R² 0.25 across unseen assay blocks, 0.68 / 0.46 across unseen scaffolds. It is
   a better screening tool than anything we have submitted, even though it cannot win the MSE metric.

## Open next step (not done here)
The 81 placeholder rows are not missing IC50 — they are **right-censored**: the compound was inactive, so
IC50 > the highest concentration tested. That is real potency information, and censored (Tobit-style) regression is
the standard way to use it. It would roughly double the IC50 training set and is the only idea left that adds
*labelled potency information* without external data. Logged as backlog A00c.

## Chemical rationale
The selectivity index is a ratio of a general property (cytotoxicity, driven by lipophilicity, electrophilic/reactive
groups, membrane effects) to a target-specific one (antiviral potency, driven by SAR at the viral protein — for the
tecovirimat chemotype, VP37/F13L). Separating them is the standard medicinal-chemistry decomposition, and the
measured variance split (potency 1.24 vs cytotoxicity 0.42) says selectivity in this dataset is won by potency, not by
being less toxic. Finding 3 is the experimental counterpart: SI is reported as a ratio because it is internally
controlled against assay-to-assay variation.

## Disclosure of inputs
SMILES only as model input. `CC50_uM` / `IC50_uM_VACV` as **training targets on train rows only** (see the disclosure
section above); test.csv's copies never read. `strain`/`Culture` only to construct source-grouped folds, never a
feature. No Titles, names, indices or provenance strings. No test labels. No leaderboard-derived numbers.

## Limitations
- 239 rows with both measurements, 42 sources; the Finding 1 gain (R² 0.246 vs 0.182) is consistent across learners
  but rests on one dataset and 5 source-held-out folds.
- CC50's negative source-grouped R² means the CC half contributes mainly through error cancellation, not skill.
- Units of CC50/IC50 are assumed homogeneous (µM as the column name states); no per-source unit audit was done.
- The full-set raw-MSE column remains nearly blind (the SI=36067 row is ~94% of the constant model's MSE).

## Outputs
`run.py`, `stdout.txt`, `cv_results_log.csv`, `cv_results_raw.csv`. **No `submission_014.csv`** — gate blocked it.
Leaderboard score: not submitted.
