# 019 – Poisson/Tweedie ranking + mean-calibration link: the trade-off is direct

**Date:** 2026-11-07  **Status:** done, **gate not passed, nothing submitted**
**Derives from:** 016 (link), 017 (losses), 018 (cap)
**Run:** `.venv/bin/python experiments/019_poisson_linked/run.py | tee experiments/019_poisson_linked/stdout.txt`

> ## ⚠️ RETRACTION (after 018's leaderboard result, same day)
> `submission_018_capped.csv` — which is this experiment's `poisson_none` configuration — scored **LB 1,621,044**,
> beating 016's 1,811,387 by 10.5% and becoming our best submission. Its implied raw-scale correlation is **0.597**
> against 016's 0.342.
>
> **Therefore the "mean OOF prediction within 25% of the training mean" criterion declared below is WRONG and is
> retracted.** It rejected the best model we have. The reasoning behind it — that the bias term would dominate —
> is quantitatively false here: the mean deficit costs 59,292 while the correlation advantage is worth ~233,000.
>
> Findings 1 and 2 below stand as measurements (the link really does trade ranking for mean calibration). **Finding
> 4 is wrong**: the outlier-excluded headline did *not* point the wrong way — it ranked `poisson_none` first and the
> board agreed. **Finding 3's under-dispersion diagnosis is confirmed and is now the main lead**, but its conclusion
> that "the remaining gain is in correlation, not calibration" is backwards: at ρ=0.597 the optimal spread is 848
> versus our 336, so *scale* is exactly where the remaining gain is — just not scale fitted on v2's narrow
> distribution. See 018's README and backlog A3.

## Hypothesis
017's Poisson/Tweedie models rank far better than 016's hurdle (headline 1.711 vs 1.210) but their mean prediction is
~45 against a target mean of 213 (train) / 323 (LB probes), and `MSE = Var(t−p) + (E[t]−E[p])²` charges that bias in
full. 016's hurdle avoided it by ending in a linear link `a + b·p` fitted on inner OOF; 017 has no such step.
Adding it should give us 017's ranking *and* 016's calibration.

**New a-priori criterion** (derived from the bias² term, not from any result): a candidate's mean OOF prediction must
lie within 25% of the training mean, i.e. in [160, 267]. Gate: beat 017's 1.711 on the headline, pass that criterion,
calibration ratio ≤ 1.5.

## Results (headline = source-grouped, SI=36067 excluded; cap 2500 throughout)
| model | headline | mean pred | E[pred²] | criterion |
|---|---|---|---|---|
| poisson_none | **1.811** | 44.6 | 28,520 | FAILS |
| tweedie11_none | 1.698 | 32.6 | 19,150 | FAILS |
| tweedie15_none | 1.407 | 24.8 | 6,751 | FAILS |
| poisson_lincal | 1.215 | 170.4 | 42,173 | OK |
| tweedie11_lincal | 1.270 | 175.2 | 40,349 | OK |
| tweedie15_lincal | **1.276** | 177.2 | 41,480 | OK |
| *016 hurdle_aug (LB 1,811,387)* | *1.210* | *187* | — | *OK* |

Fitted links across folds: poisson `a≈162–194, b≈0.86–1.41`; tweedie15 `a≈174–204, b≈1.28–1.43`. Calibration ratios
0.99–1.03 throughout. **Gate not passed** (best qualifying candidate 1.276 vs the required >1.711).

## Findings
1. **The link does exactly what it was designed to do — and the cost is immediate.** It moves the mean prediction
   from 44.6 to 170.4, inside the declared band, while the headline ratio falls 1.811 → 1.215. Across all three
   objectives the pattern is identical: every `_none` variant fails the mean criterion, every `_lincal` variant
   passes it and lands at 1.215–1.276. **Ranking quality and mean calibration are in direct conflict here**, and no
   configuration gets both.
2. **Every linked variant is statistically indistinguishable from 016's hurdle** (1.215–1.276 vs 1.210; our noise
   floor is ~3%, and the three objectives spread by 5% among themselves). So the Poisson/Tweedie family, once
   honestly mean-calibrated, reproduces the hurdle rather than beating it. 016 remains the best submission, and the
   apparent 1.711 was the bias in disguise. The gate caught this; the headline ratio alone would not have.
3. **We are systematically under-dispersed, and both of our safety devices make it worse.** For a predictor with
   correlation ρ against the target, the MSE-optimal prediction spread is `σ_p = ρ·σ_t`. With `σ_t = 1421` (007's
   probes) and 016's achieved `ρ = 0.343`, the optimum is `σ_p ≈ 487`. Actual spreads: 016 hurdle **346**, 018 capped
   Poisson **336**, 019 linked Poisson **≈253**. Every model we have is too timid, and the AD cap (018) and the
   shrinking link (019) each reduce spread further. **The remaining gain is in correlation, not in calibration** —
   more calibration now costs us.
4. **Metric caveat worth recording: the outlier-excluded headline rewards timid predictions.** On v2 minus the
   SI=36067 row the target's spread is small, so a model predicting ~45 everywhere scores 1.811×. At leaderboard
   scale that same behaviour approaches the constant-0 score (E[t²] = 2,123,511), which is *worse* than our best
   constant (2,018,937). The headline column is still the right proxy for *ranking* candidates — it ordered 010 and
   016 correctly — but it must always be read alongside the mean prediction and `E[pred²]`, never alone. This is the
   second time in three experiments the headline number pointed the wrong way (017, 019).

## Where this leaves the project
016's `hurdle_aug` (LB 1,811,387, ratio 1.115) stands. Three independent attacks on the raw-MSE metric — better
representation (013), target decomposition (014), heavy-tail losses (017/019) — have now all converged on the same
ceiling, and Finding 3 says why: we have ρ ≈ 0.34 against the raw target and no amount of recalibration raises it.
The open leads that could raise ρ, in priority order:
1. **A2, per-source random intercept for the π/σ series QSAR** (016 Finding 3). Shared slopes, shrunk random
   intercept per `doi`/cell line, predicted at the organizers' level. Recovers the 16 new tecovirimat rows that naive
   pooling destroyed (0.53×), and is the strongest pitch story available.
2. **A00c, censored IC50 regression** — the 460 external inactive rows carry `ic50_censored = 1` and are genuine
   bounds, roughly doubling the potency training set.
3. **Similarity-based applicability domain** instead of 018's blunt cap: shrink toward the constant per molecule
   according to whether its nearest training neighbours are organizer- or external-provenance.
4. **TabPFN** as a benchmark on the ~210 RDKit descriptors (needs ~2.6 GB of downloads, and this venv is Python 3.14
   so torch may require a separate 3.12 environment).

## Chemical rationale
Unchanged from 017: Poisson/Tweedie encode a point mass at "inactive" plus a skewed positive selectivity index.
The link is the standard two-step of fitting on a convenient scale and then calibrating the conditional mean against
observed data — the same device as 013's smearing correction, and like it, it shrinks because the honest inner-OOF
estimate says magnitude is only weakly identified. Finding 3 is the quantitative version of that statement.

## Disclosure of inputs
SMILES only as model input; v2 `SI VACV` and external `si` as training targets; `strain`/`Culture` only to build
source-grouped folds. Reuses 016's cached feature matrix. `data/test.csv` not read at all (no submission was built).
007's LB moments appear only in Findings 3 and 4 as post-hoc arithmetic, never inside a model.

## Limitations
- Finding 3's optimal-spread argument uses `σ_t` from LB probes; it is a diagnostic, not a correction we applied,
  and rescaling predictions to that spread would put an LB-derived constant inside the model (forbidden).
- The 25% mean criterion is a blunt proxy for the bias term and was declared, not validated.
- LightGBM hyperparameters fixed a priori, never tuned.

## Outputs
`run.py`, `stdout.txt`, `cv_results.csv`. No submission (gate not passed). Leaderboard score: not submitted.
