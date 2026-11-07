# VACV selectivity index — key discoveries and project state

Written 2026-11-07, after experiments 001–022. For idea generation: this is the *compressed* version of
`EXPERIMENTS.md`, organised by what we know rather than by what we did.

---

## 1. Where we stand

| submission | LB (MSE) | ratio vs best constant | implied corr. with raw SI |
|---|---|---|---|
| best constant (323.4) | 2,018,937 | 1.000 | — |
| 010 π/σ series QSAR | 1,946,705 | 1.037 | — |
| 016 hurdle, augmented | 1,811,387 | 1.115 | 0.342 |
| 017 Poisson, uncapped | 1,733,628 | 1.165 | 0.600 |
| **018 Poisson, capped at 2500** | **1,621,044** | **1.245** | **0.597** |

Honest leaders were 8.1e5–1.6e6, so we sit **at the edge of the top 10**. Submissions used: 7.

**Current best model (018):** LightGBM with a **Poisson** objective on raw SI, trained on `train_v2` (320 rows) plus
1,046 external rows, features = ECFP4(2048) + MACCS + RDKit descriptors, predictions clipped at 2500.

---

## 2. The five facts that shape everything

**① The labels were wrong until v2.** `SI = 0` whenever CC50 *or* IC50 is missing. v1's `SI = 10000` on 81 rows was
a bug. Consequence: against the best constant, the 83 zero rows carry **0.3%** of the squared error and the single
SI=36067 row carries **94.4%**. A *perfect* inactive-classifier is worth 1.004× — and 0.944×, worse than a constant,
with that row excluded. **Classification is irrelevant to this metric.** Experiments 001–004 optimised a label that
never existed.

**② The metric is entirely about tail magnitude.** Not ranking, not accuracy on the typical molecule. Median SI is
~6; the score is decided by a handful of compounds with SI in the thousands.

**③ Our model's correlation with raw SI is ρ ≈ 0.60, and the only thing wrong with it is the scale.** Two
submissions proved this: the same model at σ_pred 336 and σ_pred 1496 gave implied correlation 0.597 and 0.600 —
identical. At the optimal scale `MSE ≈ Var(t)(1−ρ²)`:

| ρ | best attainable MSE |
|---|---|
| 0.60 (now) | ≈1.29e6 |
| 0.70 | ≈1.03e6 |
| 0.80 | ≈0.73e6 |

**④ We are 2.5× too timid, and we cannot honestly fix it.** Optimal σ_pred is ~850; ours is 336. The
leaderboard-optimal rescale is k=2.61 → ≈1.31e6, but it is LB-derived and banned. Every honest estimator returns
**k̂ ≈ 1.1**, because the optimal scale is set by whichever rare extreme compounds land in the calibration sample
(per-slice optimum: median 2.34, **IQR 0.93–9.05**, max 80; winsorise and it collapses to 0.96).

**⑤ More data was the one thing that ever worked.** Identical model and folds: 1.004× on `train_v2` alone,
**1.210×** with 1,046 external rows. Every other lever failed.

---

## 3. What is dead, and why (don't re-try these)

| idea | result | why |
|---|---|---|
| Classifying "has IC50" | retired | ① — the label doesn't exist |
| Squared-error loss on raw SI | **0.082×** | 12× worse than a constant; L2 chases the tail and wrecks everything |
| Log-SI models + back-transformation | ~1.0× | Rank skill ≠ magnitude skill; the honest link collapses to a constant |
| Separate CC50/IC50 → ratio | ~1.0× | **SI is self-normalising**: the ratio cancels lab offsets, so it's *more* predictable than either half |
| Naive pooling into the π/σ QSAR | **0.53×** | External series rows come from assays reaching SI 127,600; the ridge intercept is dragged up |
| Mean-calibration link on Poisson | 1.215× vs 1.811× | Fixes the mean, gives the ranking straight back; the *intercept* is what compresses |
| Honest estimation of the scale | k̂ ≈ 1.1 vs true 2.61 | ④ |
| Cell-line / strain offsets | +19% / **−40%** | Helps when papers are shared across the split, hurts when they're held out: condition is confounded with paper *and* chemotype |
| Source identity as a feature | LB 15,793,207 | 003 — shortcut learning, near-zero information on test |
| Rebuilding test labels from test.csv | deleted | Banned, and it didn't reproduce the LB anyway |

---

## 4. Hard-won methodology (this is what protects us)

- **Random CV is useless here.** 003 topped it and failed on the board. Headline metric is the **source-grouped,
  SI=36067-excluded OOF MSE ratio**.
- **The CV→LB transfer rate is ~30%**, measured over three points (010, 016, 018). It has outperformed *every*
  mechanism argument offered, including three of mine that the data overturned. A 10% CV gain ≈ 3% on the board.
- **The headline ratio rewards ranking and is blind to bias** — but do *not* use that as a veto. A bias argument
  nearly cost us our best submission (I predicted 1.75–2.2e6 for what scored 1,621,044).
- **Check what CV actually validated** before trusting a test prediction. 017's grouped-CV max prediction was
  2,022; its test max was 33,996.
- **Pre-declare the gate in the script header.** It has blocked four submissions that looked good in CV, and
  caught a 003 repeat (021) before the leaderboard did.
- **Viability rules** (we want the pitch, not just the board): no LB-derived constants in a model, no molecule
  names or provenance strings as features, no reconstructing test labels, assay conditions only as parsed
  interpretable descriptors.

---

## 5. Chemistry worth knowing (and worth putting in the pitch)

- **The tecovirimat series** (N-aroylamino tricyclo[3.2.2.0]nonene-dicarboximides, targeting VP37/F13L) carries
  ~80% of train's variance. Its SAR is clean and interpretable: meta/para Cl, Br, CF₃ → SI 2000–5000;
  *ortho*-substitution → ~30; electron donors (NH₂, NMe₂, OMe) → ~35. Fitted π/σ coefficients: σ **+0.46**,
  π **+0.22**, n_ortho **−0.77**, ring-N −0.07. Only 32 of 597 test rows, so it is a pitch asset, not a score play.
- **Selectivity in this dataset is won by potency, not by low toxicity.** Variance split on log scale:
  IC50 **1.24** vs CC50 **0.42**. Every top-SI compound gets there through a very low IC50 (z −2.2 to −2.5), not a
  high CC50.
- **Cytotoxicity is the harder half to predict** (source-grouped R² −0.10 vs IC50's +0.11) — CC50 is dominated by
  assay protocol, not structure.
- **SI is not comparable across publications.** Measured, shrunk, scale-neutral cell-line offsets span **5×**:
  HEL ×0.46 → LungFib ×0.95 → Vero ×1.05 → HFF ×1.35 → BSC-1 ×1.47 → HeLa ×1.72 → A549 ×2.21. The ordering is
  chemically sensible — continuous transformed lines tolerate cytotoxic compounds, so they report higher CC50 and
  higher SI, while primary-like human fibroblasts report the lowest.
- **The assay-to-assay noise floor:** of 67 molecules measured in more than one publication, median spread is 0.17
  log units but **11 differ by more than a decade**. No model can beat that.

---

## 6. The data we hold

- `data/train_v2.csv` — 320 rows, organizers', authoritative labels. 83 zeros, 237 actives, max SI 36,067.
- `data/test.csv` — 597 rows. Its `CC50_uM`/`IC50_uM_VACV` columns are **off limits** (banned, and 006 showed
  reconstruction doesn't match the LB).
- `data/vacv-si-dataset/vacv_si_train_ready.csv` — 1,404 rows / 1,224 structures from ChEMBL + PubChem, audited in
  015. **Zero exact-InChIKey overlap with test.** Independently agrees with the organizers (median
  log₁₀ ratio +0.00, 91% of 278 shared molecules within 3×). Brings **956 new molecules**, including **27 above SI
  1000** where we had 7. 556 inactive rows carry `ic50_censored = 1` (genuine bounds). 74 test molecules share an
  InChIKey *skeleton* with a dataset molecule → **group folds by skeleton**.
- `vacv_si_dataset.csv` — 7,207 rows including IC50-only and CC50-only rows, for auxiliary models.

---

## 7. Open leads, and the honest assessment of each

**Still untried:**
1. ~~**Censored IC50 regression**~~ — **done (022), closed negative.** Tobit EM added 542 censored rows (+66% potency
   data); every candidate landed within ±3% of base. The censoring itself worked (+2.2% over observed-only) but the
   information was too thin. **With 020, 021 and 022 all closed, the ideas that work on the current data are
   exhausted** — everything left needs new data or a new representation.
2. **TabPFN** on the ~210 RDKit descriptors — built for tables under ~10k rows, which is our regime. Needs ~2.6 GB
   of downloads and this venv is Python 3.14, so torch may need a separate 3.12 environment.
3. **Series-only A2** — per-source intercept to *clean* the π/σ slopes (not to transfer an offset, which 021 showed
   fails), then predict at the organizers' level. Recovers the 16 new tecovirimat rows. Pitch centrepiece; ~32 rows.
4. **Similarity-based applicability domain** replacing 018's blunt cap — shrink per molecule by whether its nearest
   training neighbours are organizer- or external-provenance.

**Where the leverage actually is, given ③ and ④:** correlation, and it pays twice — a better ρ both ranks better
*and* justifies a larger scale. Ideas that raise ρ are worth far more than any further calibration work.

**Representation: tested and effectively negative (023).** Adding count-based Morgan, atom-pair, topological-torsion, RDKit path FP, Avalon and 242 extra descriptors — real
information absent from our current features — produced at best **4.3%**, below the pre-declared 5% gate, and two
of the four families showed the paper-identity divergence. Since a learned embedding is the same hypothesis at
~100× the setup cost, **the 2.6 GB download is not justified on current evidence.** Revisit if the dataset grows.
F4, the one near-miss, turned out not to be bankable: capped to our actual submission configuration it correlates
**0.994** with 018 (implied LB 1,619,803 vs the actual 1,621,044), and uncapped it is the bet 017 already lost. Its
CV gain lived entirely in the extreme-prediction regime that CV clips at the training max. 023 also revised our noise floor: nested feature supersets spanned ±13% on identical folds, so **sub-10%
between-configuration differences are unresolved** — which tempers how firmly several earlier conclusions should be
read.

**Untested thought worth considering:** more *external tail data*. Fact ⑤ says data was the only lever that ever
worked, and fact ② says the tail is the whole metric. The dataset currently has 27 new molecules above SI 1000.
Deliberately harvesting more potent anti-orthopoxvirus compounds — tecovirimat analogs, cidofovir-type
nucleoside phosphonates, brincidofovir-like lipid conjugates — would attack ρ at exactly the point that matters,
and it is the one approach that has already been shown to work here.
