# 021 (backlog A2, generalised) – Parsed assay descriptors: the effect is real, large, and not identifiable

**Date:** 2026-11-07  **Status:** done, **gate not passed, nothing submitted**
**Derives from:** 018 (Poisson base, LB 1,621,044), 016 Finding 3, 014 (assay offsets exist), 020 (scale not estimable)
**Run:** `.venv/bin/python experiments/021_assay_random_effects/run.py | tee experiments/021_assay_random_effects/stdout.txt`

## Hypothesis
SI is measured under conditions that shift it multiplicatively: CC50 depends on host cell type, IC50 on VACV strain
susceptibility. Our main model ignores this. 014 gave independent evidence the effect is real
(`corr(logCC,logIC) = 0.436`; CC50's source-grouped R² = −0.098). Modelling it as a shrunk, **scale-neutral**
multiplicative offset per *parsed* condition should raise correlation on all 597 test rows — unlike series-only A2,
which touches 32 of 597.

## Setup
- Conditions used, parsed only, each with a stated reason — **never** the raw `strain|Culture` string (003's
  shortcut), never the co-reported-virus pattern (a "cowpox + ectromelia" mention is a paper signature, not a
  condition of the VACV measurement), never their interaction.
- Offset per level `c`: `R_c = exp(mean log(y/p))` over active training rows (geometric mean — 020 showed the
  arithmetic ratio-of-sums is unstable), shrunk as `r_c = R_c^(n_c/(n_c+20))`, then **normalised to a row-weighted
  geometric mean of 1** so the offsets redistribute without changing the global scale (020 proved the global scale
  is not estimable; this keeps the two questions separate). Unseen level → `r = 1`, exact fallback to base.
- Offsets fitted on inner-OOF residuals of the training fold only. Base model, pool, weights, leakage guard all
  identical to 016–020. CV 5-fold × 3 seeds, evaluated on v2 rows.
- Gate: beat base by ≥5% on **both** source-grouped and skeleton-grouped, and ≥0.98× base under cellline-grouped.
  No mean-prediction veto (018's lesson).

## Results (outlier-excluded ratio vs the in-fold constant)
| candidate | source-grouped | skeleton-grouped | cellline-grouped |
|---|---|---|---|
| base (018's Poisson) | **7.940** | 2.743 | 1.803 |
| +cell | **4.797** | **3.272** | 1.803 |
| +cell+strain | **1.324** | 2.669 | 1.810 |
| +cell as LightGBM feature | 7.676 | 2.843 | 1.884 |

**Gate failed** for both offset candidates. `+cell` needed 8.337 on source-grouped and scored 4.797.

> **Note on comparability:** this experiment's CV groups over the whole pool and scores only the v2 rows landing in
> each validation fold, so the absolute ratios are **not** comparable to 016–020's headline numbers (base here is
> 7.940, 018's was 1.711). Only the base-vs-candidate comparison *within* a scheme is meaningful.

## Findings
1. **The failure pattern is the result: `+cell` helps where papers are shared and hurts where they are held out.**
   Skeleton-grouped CV splits by structure, so the same publication appears on both sides of the split — there the
   offset gains 19% (2.743 → 3.272). Source-grouped CV holds out whole papers — there it loses 40% (7.940 → 4.797).
   That divergence is the textbook signature of shortcut learning, and it is **exactly the 003 failure**, caught this
   time by a pre-declared gate instead of by the leaderboard.
2. **Why: in this corpus cell line is nearly collinear with paper and with chemotype.** The clearest case is
   `HEL ×0.46` on n=330 — a large, well-estimated effect, but HEL is the cell line of the external
   nucleoside-phosphonate literature, so "HEL" is very nearly synonymous with "that research group's compound
   series". Each laboratory uses its own cell line *and* its own chemotype, so the assay effect is not separately
   identifiable from provenance. 014 was right that the effect exists; 021 shows we cannot isolate it.
3. **Adding strain makes it strictly worse** (source-grouped 1.324). `Copenhagen + Vero` is close to a unique paper
   signature, so the pair behaves as an ID. This is the predicted consequence of Finding 2 and a useful confirmation.
4. **The implementation is verified sound.** Under cellline-grouped CV, base and `+cell` are *identical* to the digit
   (MSE 4,220,468.893 and no-outlier 173,852.172 for both), confirming the offsets vanish for unseen levels and
   nothing leaks. The negative result is about the data, not a bug.
5. **Even handing cell line straight to LightGBM gains nothing** (source 7.676 vs 7.940, skeleton 2.843 vs 2.743).
   So the ceiling is not an artefact of insisting on the interpretable offset form.

## The fitted offsets — keep these for the pitch
Refitted on all 1366 rows, scale-neutral, shrunk (×, relative to the corpus geometric mean):

| cell line | offset | n | | cell line | offset | n |
|---|---|---|---|---|---|---|
| BHK-21 | ×2.30 | 3 | | HFF | ×1.35 | 94 |
| A549 | ×2.21 | 11 | | BSC-40 | ×1.34 | 35 |
| CV-1 | ×2.15 | 3 | | PRK | ×1.27 | 15 |
| HeLa | ×1.72 | 28 | | Vero | ×1.05 | 421 |
| BSC-1 | ×1.47 | 99 | | LungFib | ×0.95 | 23 |
| E6SM | ×1.45 | 43 | | **HEL** | **×0.46** | **330** |

VACV strain: WR ×2.80, Tiantan ×1.64, Copenhagen ×1.47, IHD ×1.30, Lister ×0.96, unspecified ×0.82.

A **5-fold spread** between HEL and A549, and the ordering is chemically sensible: continuous transformed lines
(A549, HeLa, BSC-1, CV-1, BHK-21) tolerate cytotoxic compounds and so report higher CC50 and higher SI, while
HEL — primary-like human embryonic lung fibroblasts — reports the lowest. This is a real and quantified
assay-dependence of the selectivity index, worth stating in the pitch as a limitation of comparing SI across
publications, even though we cannot exploit it predictively.

## Does this kill series-only A2 too? No — the use is different
021 used offsets to **transfer** a correction onto rows from unseen sources, which fails. Series-A2 would use a
per-source intercept to **clean the π/σ slope estimates** (removing the assay offset that dragged `qsar010_aug` to
0.53×) and then predict at the organizers' own level — no offset has to transfer to an unseen source. That remains
viable, and after this result it is the better-posed version of A2. It is still only 32 of 597 test rows, so its
value is mostly the pitch.

## Chemical rationale
The selectivity index is a ratio of two measurements made in one cell type against one virus strain, so it is not a
property of the molecule alone. Vero cells (p53-deficient, rapidly dividing monkey kidney) tolerate antiproliferative
compounds that primary human fibroblasts do not, raising CC50 and therefore SI. Hence the attempt to model condition
as a shrunk multiplicative offset — standard batch-effect treatment, and the same mathematics as a random intercept
in a mixed model. The finding is that in a corpus assembled from ~109 publications, each contributing its own cell
line and its own compound class, condition and provenance are confounded beyond separation.

## Disclosure of inputs
SMILES, plus parsed `cell_line` and parsed `vacv_strain` as the only non-structural descriptors. No raw provenance
string, no co-reported-virus flags, no DOI as a feature (DOI builds folds only). Targets: v2 `SI VACV` and external
`si`. `data/test.csv` read with `usecols=["index","SMILES","strain","Culture"]`. No LB-derived numbers. No test labels.

## Limitations
- Absolute ratios are not comparable to 016–020 (different CV construction); see the note above.
- Shrinkage `M = 20` was declared a priori, not tuned; a different value changes the offsets' magnitude but cannot
  fix the source-grouped divergence, which is a confounding problem.
- 223 pool rows parse to `cell = unknown` (external rows with no cell line recorded); they form their own level.
- Strain is `unspecified` for 969 of 1366 rows, so its offsets rest on little data.

## Outputs
`run.py`, `stdout.txt`, `cv_results.csv`. No submission (gate not passed).
Best submission remains **018, LB 1,621,044**.
