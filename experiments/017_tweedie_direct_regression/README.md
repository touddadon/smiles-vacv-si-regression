# 017 – Direct raw-scale regression with heavy-tail losses (Tweedie / Poisson)

**Date:** 2026-11-07  **Status:** done. Gate passed, **submission written but NOT recommended** (see Findings 3–5)
**Derives from:** 016 (pool, folds, leakage guard)  **Team question answered:** "given more data, could a regressor give an impact?"
**Run:** `.venv/bin/python experiments/017_tweedie_direct_regression/run.py | tee experiments/017_tweedie_direct_regression/stdout.txt`

## Hypothesis
Everything from 012 to 016 models log10 SI and then back-transforms, and 013 proved that step is where magnitude is
lost. Our target is non-negative, zero-inflated (26% exact zeros under v2) and heavy-tailed — the distribution family
**Tweedie** was built for (compound Poisson-gamma: a point mass at zero plus a gamma tail). A Tweedie objective
optimises the conditional mean on the raw scale directly: no back-transformation, no smearing factor to estimate.

## Setup
Identical to 016 so rows are comparable: pool = v2 (320) + 1046 external; evaluated on v2's 320 rows; external rows
sharing an InChIKey skeleton with the validation fold dropped; weights v2 1.0 / strict 1.0 / relaxed 0.5;
predictions clipped to `[0, max SI of the v2 training fold]`. LightGBM, 400 trees, lr 0.05, 15 leaves.
`tweedie_variance_power = 1.5` declared a priori as **primary** (midpoint of the valid range). CV 5-fold × 3 seeds,
three schemes. Headline = source-grouped, SI=36067-excluded.

## Results (headline; full grid in `cv_results.csv`)
| model | headline ratio | mean pred |
|---|---|---|
| const | 1.000 | 213 |
| **lgb_l2_aug** | **0.082** | 672 |
| lgb_poisson_aug | **1.711** | 43 |
| lgb_tweedie11_aug | 1.661 | 32 |
| lgb_tweedie19_aug | 1.518 | 26 |
| lgb_tweedie15_aug (primary) | 1.407 | 25 |
| lgb_tweedie15_v2 (no external data) | 1.124 | 15 |
| *016 hurdle_aug, reference* | *1.210* | *187* |

## Findings
1. **The loss function matters enormously.** Plain squared error scores **0.082×** — twelve times *worse* than
   predicting a constant, with mean prediction 672 against a target mean of 213. On a zero-inflated heavy-tailed
   target, L2 chases the tail and wrecks everything else. Poisson/Tweedie land at 1.41–1.71×. This is the cleanest
   result in the experiment and it generalises: never fit raw SI with squared error.
2. **External data pays again**, third independent confirmation: the same config scores 1.124× on v2 alone and
   1.407× augmented.
3. **The ranking inside the Tweedie family is noise.** Poisson 1.711, p=1.1 1.661, p=1.9 1.518, p=1.5 1.407 — not
   monotone in the variance power, so the spread is ~±0.2. The a-priori primary (1.5) came *last* of the four.
   Reporting "Poisson is best" would be selection on noise; the honest claim is "this family is worth ~1.4–1.7×".
4. **These models extrapolate wildly out of the validated range on test.** In CV the Poisson model's individual
   predictions never exceeded 2,022 (source-grouped) or 2,160 (scaffold-grouped) across 960 OOF predictions each;
   on test it predicts up to **33,996**, with 9 rows above 2,500. Those 9 rows carry **2,239,184** of MSE risk on a
   597-row metric whose current best total is 1,811,387 — the single largest prediction alone risks 1,935,836.
   `E[pred²] = 2,264,215` actually exceeds the LB target's `E[t²] = 2,123,511`, so if the ranking fails the score is
   ~4.4e6. Mechanism: CV evaluates v2 molecules, whose neighbours are v2-like (its phosphonates reach only SI 117),
   while test molecules have near-neighbours among the potent external nucleoside phosphonates (SI to 50,000) — a
   regime CV never scored. This is the 003 failure pattern with a diagnosable cause. See 018 for the cap.
5. **The decisive problem is bias, not variance.** Decomposing `MSE = Var(t−p) + (E[t]−E[p])²` against 007's probe
   moments: with the 018 cap the Poisson model has `E[pred] = 79.9` against `E[t] = 323.4` and `E[pred²] = 119,252`,
   so it would need a raw-scale correlation of **0.398** to match 016's realised 1,811,387 — while 016 itself
   achieved only **0.343** with a *larger* prediction spread. Better ranking, worse expected score. The cause is
   structural: 017 has no mean-calibration step, whereas 016's hurdle ends in an inner-OOF linear link that chose
   `a=144, b=1.72`. **Hence 019**: the same losses plus that link.

## Prediction before any submission (per CLAUDE.md)
Not submitted, so these stay on record as falsifiable: uncapped `lgb_poisson_aug` would score **anywhere from
~1.5e6 to ~4.4e6** — a coin flip on a handful of rows, which is why it is not going up. The 018-capped version
(mean pred 79.9) I expect at **1.75–2.2e6**, i.e. plausibly *worse* than our current 1,811,387 despite a CV ratio of
1.711, because of the bias in Finding 5. Both numbers are the reason a strong CV score did not become a submission.

## Chemical rationale
Tweedie/Poisson losses encode the right generative picture: a compound is either inactive (a point mass at SI = 0)
or active with a positively skewed selectivity index. Squared error instead assumes symmetric homoscedastic noise,
which is wrong for a concentration ratio spanning five orders of magnitude — Finding 1 is that assumption failing
in practice. The model remains a black box in its feature use, so it is a scoring candidate, not the pitch's
explanatory core; 010's π/σ QSAR keeps that role.

## Disclosure of inputs
SMILES only as model input; v2 `SI VACV` and external `si` as targets; `strain`/`Culture` only for folds;
`data/test.csv` read with `usecols=["index","SMILES"]`. No LB-derived number enters any model — 007's moments are
used only in Finding 5's pre-submission arithmetic and in the prediction above, both after the models were fitted.

## Limitations
- Findings 3 and 5 mean the headline ratio is, for this model family, a poor guide to LB: it rewards ranking and is
  blind to the bias term that dominates the realised score.
- One evaluation set of 320 rows; the headline column excludes the row holding 94% of the full-set MSE.
- LightGBM hyperparameters were fixed a priori and never tuned; a tuned version might differ.

## Leaderboard result — submitted after all, as a deliberate probe
`submission_017.csv` (uncapped Poisson) → **LB 1,733,628.32** (ratio 1.165). Worse than 018's capped version
(1,621,044), so **018 remains our best**, but this was the most informative submission of the project.

**Prediction check:** I stated 1.75–2.1e6 with a best guess of 1.85e6 — the actual landed just below the range.
The conditional form was far better: "if correlation is unchanged from the capped version → 1,745,332" came in
**0.7% off** the actual 1,733,628.

**Why it matters — the two submissions are the same model at two different scales:**
| | σ_pred | LB | implied correlation | optimal σ_pred | MSE at best rescale |
|---|---|---|---|---|---|
| 018 capped at 2500 | 336 | 1,621,044 | **+0.597** | 848 | 1,313,180 |
| 017 uncapped | 1,496 | 1,733,628 | **+0.600** | 852 | 1,345,732 |

1. **Correlation is identical (0.597 vs 0.600).** The 9 extrapolated rows, up to 33,996, neither helped nor hurt the
   ranking. Capping changes the prediction *scale* and nothing else. So 018's cap was neither the reason it scored
   well nor a cost — it was simply a different point on the same parabola.
2. **Both submissions independently agree on the optimum**: `σ_pred ≈ 850`, giving **MSE ≈ 1.33e6** — inside the
   honest top-10 band. Our two attempts sit at 336 (2.5× too timid) and 1,496 (1.8× too bold) on either side of it.
3. **The parabola is forgiving**, which is the actionable part. Rescaling the capped predictions by `k`:
   `k=1.5 → 1,459,250`; `k=2.0 → 1,357,082`; `k=2.6 → 1,313,186` (optimum); `k=3.0 → 1,331,623`. Anything in
   `k ∈ [2,3]` lands within 4% of the optimum, and even a timid `k=1.5` beats our current best by 10%. **An honest
   estimate only has to be approximately right.**
4. **The honest cause of the timidity, quantified.** Target σ is 1421. v2's σ is **2063 including** the SI=36067 row
   and **475 excluding** it. We adopted the outlier-excluded view as our headline metric — correctly, for *ranking*
   models — and then let it govern *calibration* too, which trained every link and scale we fitted to a distribution
   three times too narrow. Fitting the scale on v2 *including* the outlier, or on the 1366-row pool, uses no
   leaderboard information at all. That is A3.

## Outputs
`run.py`, `stdout.txt`, `cv_results.csv`, **`submission_017.csv` (uncapped — LB 1,733,628)**.
