# 023 – Is representation the bottleneck? The free classical test

**Date:** 2026-11-07  **Status:** done, **gate not passed** (one near-miss), nothing submitted
**Derives from:** 018 (Poisson base, LB 1,621,044), 020 (only ρ is left), 022
**Run:** `.venv/bin/python experiments/023_classical_feature_enrichment/run.py | tee experiments/023_classical_feature_enrichment/stdout.txt`

## Hypothesis
020 established that raising correlation is the only honest lever (ρ = 0.60; at the optimal scale
`MSE ≈ Var(t)(1−ρ²)`, so 0.60 → 1.29e6 and 0.70 → 1.03e6). Pretrained embeddings are a candidate but cost ~2.6 GB
of downloads and this venv is Python 3.14. There is a **free test of the same hypothesis**: if representation is the
bottleneck, enriching the *classical* representation should show something. Our F0 discards substructure
multiplicity (binary bits), long-range topology (ECFP4 sees only radius-2 environments) and whole-molecule
autocorrelation/eigenvalue summaries — all recoverable from the installed RDKit.

## Setup
Five nested-ish feature sets, **model and CV held fixed** (LightGBM Poisson with 017/018's exact hyperparameters —
retuning per set would confound a representation ablation), folds over v2's 320 rows, external pool added to
training and dropped on shared InChIKey skeleton, 5-fold × 3 seeds, source-grouped (headline, comparable to 018's
1.711) and skeleton-grouped.

Gate: ≥5% over F0 on the source-grouped headline, no more than 2% lost on skeleton-grouped, **plus the divergence
diagnostic as a hard veto** — any set gaining on skeleton-grouped while losing on source-grouped is rejected
regardless of its numbers (that pattern cost us a submission in 003 and was caught in 021 and 022).

## Results (outlier-excluded ratio vs the in-fold constant)
| set | width | source-grouped (headline) | skeleton-grouped | verdict |
|---|---|---|---|---|
| **F0 base** (ECFP4+MACCS+desc) | 2,432 | **1.711** | 1.590 | reference — reproduces 018 exactly |
| F1 + Morgan counts | 4,480 | 1.590 | 1.738 | **rejected** — divergence |
| F2 + atom-pair/torsion/RDKitFP/Avalon | 9,600 | **1.412** | 1.589 | worst; simply worse |
| F3 + AUTOCORR2D/BCUT2D/MQN | 2,674 | 1.677 | **2.001** | **rejected** — divergence |
| F4 everything | 11,890 | **1.784** | 1.732 | gains on both; **misses gate by 0.7%** (needed 1.797) |

## Findings
1. **No feature set clears the bar.** F4 is the only one that improves on *both* schemes — the one thing none of the
   others manage — but its 4.3% gain falls short of the declared 5%. An honest near-miss, not a pass.
2. **The read-across to embeddings, which is why this experiment existed: don't spend the 2.6 GB.** Adding four
   fingerprint families, count-based Morgan, and 242 extra descriptors — information that genuinely is absent from
   F0 — produced at best a marginal gain. A learned representation is the same hypothesis at ~100× the setup cost,
   and this is evidence against it paying off. Revisit only if the dataset grows substantially.
3. **The individual families show the paper-identity signature.** F1 and F3 both gain on skeleton-grouped and lose
   on source-grouped, F3 dramatically (2.001 vs 1.677). Count-based and whole-molecule-property features apparently
   help identify which publication a molecule came from more than they help predict its selectivity. The diagnostic
   fired for the fourth time; it is now the single most reliable filter we have.
4. **My prediction was wrong, for the fourth time in this project.** I expected F2 (long-range topology) to be the
   most promising, because our hardest failure is cross-chemotype generalisation. It was the **worst** (1.412). I
   have no clean mechanism for why F2 fails while F4, which contains F2, is the best — see Finding 5.
5. **The uncomfortable meta-finding: our noise floor is worse than we assumed.** F0 ⊂ F1, F3, F4, yet supersets
   score both below (F1 1.590) and above (F4 1.784) their own subset, spanning **1.41–1.78 (±13%)** with no coherent
   ordering. Some of that is real — LightGBM's `feature_fraction=0.3` samples informative ECFP bits less often as
   width grows, so nested sets are genuinely non-monotone — but a 13% spread across configurations that differ only
   by added information looks substantially like noise. We have been quoting ~3% as the noise floor from n=320;
   **for between-configuration comparisons at fixed folds it is evidently larger.** That tempers how confidently any
   single sub-10% difference in this project should be read, including F4's 4.3%.

## Post-hoc: F4's submission was built on request, and it should not be uploaded
`make_submission_f4.py` refits F4 on all 1,366 rows and scores the test set (an explicit override of the gate, at
the team's request). Building it revealed why F4's CV gain is not bankable:

| submission | mean | σ_pred | max | E[pred²] | corr with 018 |
|---|---|---|---|---|---|
| 018 capped (LB 1,621,044) | 79.9 | 336.0 | 2,500 | 119,252 | — |
| F4 **uncapped** | 174.3 | 1,588.2 | 34,765 | 2,552,645 | 0.646 |
| F4 **capped at 2500** | 78.6 | 337.8 | 2,500 | 120,324 | **0.994** |

1. **Capped, F4 is a near-duplicate of what we already submitted** (ρ = 0.994 with 018, mean and σ_pred identical to
   two digits). Implied LB at 018's own correlation: **1,619,803** vs the actual 1,621,044. Submitting it would buy
   a ~1k difference — pure slot waste. Only 9 rows differ at all.
2. **Uncapped, it is the bet we already lost.** 017 showed the uncapped regime costs 112k on the board
   (1,733,628 vs 1,621,044); F4 uncapped would need correlation ≥ ~0.64 merely to match 018, against the 0.597 the
   same model family actually achieved.
3. **Therefore F4's 4.3% CV gain lives entirely in the extreme-prediction regime.** In CV, predictions are clipped
   at the training fold's max (36,067) and 018 established that a 2500 cap is a no-op there — so the CV comparison
   between F0 and F4 took place *uncapped*, in the one regime our validation cannot assess and where the leaderboard
   has already told us we lose. Capping removes the gain and the risk together, leaving a duplicate.
   This is the cleanest illustration in the project of 018's lesson: **check what CV actually validated.**

Both files are kept (`submission_023_f4.csv`, `submission_023_f4_capped.csv`) with the recommendation **not to
upload either**. Prediction on record if the capped one is uploaded anyway: 1.60–1.65e6, indistinguishable from
our current best.

## Original assessment (written before the files were built)
It gains on both schemes with no divergence, so it is not disqualified — just sub-gate. At the measured ~30% CV→LB
transfer rate, 4.3% CV ≈ 1.3% LB ≈ **1.60e6**, against our current 1,621,044. That is a ~20k improvement, inside
leaderboard noise and well inside Finding 5's uncertainty. **Prediction if submitted: 1.57–1.68e6**, i.e. most
likely indistinguishable from what we already have. Low value for a daily slot; worth bundling only if something
else arrives that is worth submitting anyway.

## Chemical rationale
The four added fingerprint families encode genuinely different structural information: atom pairs and topological
torsions capture through-bond distance relationships between pharmacophoric atoms, the RDKit path fingerprint
captures linear fragments, Avalon captures a curated substructure set, and AUTOCORR2D/BCUT2D/MQN summarise how
properties (charge, polarisability, logP contributions) are distributed over the molecular graph. For a selectivity
index driven by a compound's balance of target engagement against general cytotoxicity, these are reasonable things
to want. The finding is that at 1,366 labelled molecules spanning several unrelated chemotypes, none of them adds
usable signal over circular fingerprints plus standard descriptors.

## Disclosure of inputs
SMILES only as model input. v2 `SI VACV` and external `si` as training targets. `strain`/`Culture` only to build
source-grouped folds. `data/test.csv` not read (the gate failed, so no submission was built). No LB-derived numbers
inside any model; 007's moments and the transfer rate appear only in the post-hoc arithmetic above.

## Limitations
- Finding 5 is the main one: the between-set spread suggests this ablation cannot resolve differences below ~10%.
- Hyperparameters were deliberately not retuned per set; a wider set might do better with a lower
  `feature_fraction`, which this design cannot see. That is a real confound for F2 and F4 specifically.
- 3D descriptors (requiring conformer generation) and MHFP6 (needs the `mhfp` package) were not tested.

## Outputs
`run.py`, `stdout.txt`, `cv_results.csv`, cached feature blocks in `.cache/`. No submission (gate not passed).
Best submission remains **018, LB 1,621,044**.
