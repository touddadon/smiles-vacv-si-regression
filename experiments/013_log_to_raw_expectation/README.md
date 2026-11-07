# 013 – Log-scale signal → raw-scale conditional mean: does it add anything over 010?

**Date:** 2026-11-07  **Status:** done, **no submission (a-priori gate not passed)**  **Derives from:** 010 (series QSAR) + 012 (log-signal ceiling)
**Run:** `.venv/bin/python experiments/013_log_to_raw_expectation/run.py | tee experiments/013_log_to_raw_expectation/stdout.txt`

## Hypothesis
012 found real structure signal on `log10(SI)` (Spearman ≈ 0.68, R² ≈ 0.44 scaffold-grouped). We are scored on raw-SI
MSE, where the optimal prediction is `E[SI|x]`, not `10**E[log SI|x]`. A proper log→raw link (smearing + shrinkage)
should therefore convert that rank skill into MSE gain on top of the 010 series QSAR, and apply to *all* molecules
(010 only moves 19/597 test rows).

## Setup
- Rows: the 239 real-SI train molecules (`SI != 10000`, keeps the SI=36067 row). SMILES + train SI only.
- Stage 1 (log10 SI): Tanimoto kNN (ECFP4, k=5, sim³ weights), RF(ECFP2048+MACCS+RDKit descriptors), **AVG** = mean (a-priori final).
- Stage 2 (log→raw link), fitted on **inner** 5-fold OOF log-predictions of the training fold only:
  - `smear`: `pred = 10**ŷ · mean(10**residual)` (Duan smearing).
  - `lincal`: `pred = a + b·10**ŷ`, least squares on inner OOF, `b ≥ 0` — smearing and shrinkage in one step.
  - `10**ŷ` clipped to the inner-OOF range (applicability domain); prediction clipped to `[0.5, max train SI of the fold]`.
- Comparators: in-fold constant mean; the 010 policy refit in-fold; a-priori **50/50 blend** of 010 and AVG-lincal.
- CV: outer 5-fold × 3 seeds, random / scaffold-grouped (Murcko) / source-grouped (`strain|Culture`). Source identity
  builds folds only, never a feature.
- **Gate declared in the script header before running:** submit only if the blend reaches ≥1.10× the constant under
  **both** scaffold- and source-grouped CV and the log part's calibration ratio is ≤1.5.

## Results (OOF raw-SI MSE, n=239; ratio = constant MSE / model MSE, >1 is better)
| CV | model | MSE | ratio | MSE w/o SI=36067 | ratio w/o | calib. ratio |
|---|---|---|---|---|---|---|
| random | const | 5.727e6 | 1.000 | 326,276 | 1.000 | – |
| random | 010 | 5.623e6 | 1.018 | 201,806 | **1.617** | – |
| random | AVG-lincal | 5.676e6 | 1.009 | 307,484 | 1.061 | 1.02 |
| random | blend 010+AVGlincal | 5.631e6 | 1.017 | 236,564 | 1.379 | – |
| scaffold | const | 5.725e6 | 1.000 | 326,217 | 1.000 | – |
| scaffold | 010 | 5.684e6 | 1.007 | 261,950 | **1.245** | – |
| scaffold | RF-smear | 5.638e6 | 1.015 | 281,563 | 1.159 | 0.98 |
| scaffold | AVG-lincal | 5.671e6 | 1.009 | 292,026 | 1.117 | 1.01 |
| scaffold | blend | 5.671e6 | 1.010 | 270,114 | 1.208 | – |
| **source** | const | 5.735e6 | 1.000 | 333,068 | 1.000 | – |
| **source** | 010 | 5.742e6 | 0.999 | 315,723 | 1.055 | – |
| **source** | RF-lincal | 5.724e6 | 1.002 | 316,594 | 1.052 | 1.02 |
| **source** | AVG-lincal | 5.734e6 | 1.000 | 322,546 | 1.033 | 1.02 |
| **source** | blend | 5.731e6 | 1.001 | 312,145 | 1.067 | – |

Full grid (kNN/RF/AVG × smear/lincal × 3 schemes): `cv_results.csv`, `stdout.txt`.

**Gate: NOT passed** (scaffold 1.010× and source 1.001× vs the required 1.10×). No submission file was written.

## Findings
1. **The log-scale signal does not convert into raw-MSE gain at n=239.** Best honest gain from the structure model
   is ~1.05× (source-grouped, outlier excluded) — within the ±3% noise band for this sample size.
2. **Why, structurally.** The fitted links are informative: `lincal` lands on `a ≈ 150–260`, `b ≈ 2–8` with `10**ŷ`
   mostly in 0–500. After honest shrinkage the prediction is "a large constant plus a small structural term", because
   the inner OOF says that is what minimises squared error. Rank skill on log SI tells you *which* compound is better,
   not *how large* its SI is, and raw MSE only pays for the latter.
3. **Calibration is honest.** Every calibration ratio is 0.91–1.03 (vs 3.9× for the failed 003). The two-stage link is
   not overconfident — it is correctly confident that it knows little about magnitude. This is the check working as intended.
4. **Duan smearing alone is dangerous**, `lincal` is not: `kNN-smear` is *worse than the constant* (0.48–0.51× without
   the outlier) because a ×5–14 smearing factor multiplies every kNN error. The shrinkage in `lincal` removes that.
5. **Which CV scheme matches the leaderboard.** 010's realised LB ratio is 2,018,937/1,946,705 = **1.037**. Its
   outlier-excluded ratios are 1.617 (random), 1.245 (scaffold), **1.055 (source-grouped)**. So on this metric the real
   test behaves like the **source-grouped, outlier-excluded** column — the most pessimistic one. One LB point is weak
   evidence, but it is the first direct calibration we have of a CV scheme against the board, and it says the
   outlier-excluded column is the informative one (train's SI=36067 row distorts the full-set MSE).
6. 010 remains the only model with a defensible gain, and it is the series QSAR doing the work, not the fingerprints.

## What this means for ChemBERTa / GNNs
This was the cheap test of the premise behind them. A better molecular *representation* raises log-scale R²; it does
not tell you the magnitude of the few large-SI compounds that set raw MSE. Unless more data makes the tail learnable,
a stronger embedding would hit the same ceiling as the fingerprints here. Representation is not the bottleneck; the
number of labelled large-SI compounds is.

## Chemical rationale
Stage 1 is read-across: similar structures have similar selectivity, which is why a Tanimoto-weighted neighbour
average and a fingerprint/descriptor forest both work on log SI. Stage 2 is the standard back-transformation problem in
QSAR — potency is modelled on a log scale because the underlying free-energy relationships are additive there, but a
selectivity index reported on a linear scale has a skewed error distribution, so the conditional mean needs smearing.
The applicability domain is enforced twice: neighbour-range clipping of `10**ŷ` and a cap at the largest training SI.

## Disclosure of inputs
SMILES and train `SI VACV` only. `strain`/`Culture` used **solely** to construct source-grouped folds, never as a
feature. No Titles, names, indices or provenance strings. No `CC50_uM` / `IC50_uM_VACV`. No test labels. No
leaderboard-derived constant inside any model — the LB number in Finding 5 is used only to judge which CV scheme is
realistic, after the fact.

## Limitations
- 239 labelled molecules, 127 scaffolds, 42 sources; differences below ~3% MSE are noise.
- One train row (SI=36067) carries ~94% of the constant-model MSE, so the full-set MSE column is nearly blind to
  everything else. We report both columns for this reason, and Finding 5 argues the outlier-excluded one is the proxy.
- Whether the LB target contains a comparable extreme row is unknown; 007's moments do not exclude one.
- Source-grouped CV holds out whole assay/paper blocks and is probably slightly pessimistic for this test set.

## Outputs
`run.py`, `stdout.txt`, `cv_results.csv`. **No `submission_013.csv`** — the a-priori gate blocked it.
Leaderboard score: not submitted.
