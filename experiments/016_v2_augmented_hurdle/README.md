# 016 – v2 labels + external data, hurdle model: does more data finally move the metric?

**Date:** 2026-11-07  **Status:** done. Gate passed, **submission written but NOT recommended as is** (see Findings 3–4)
**Derives from:** 010, 013, 014, 015  **Run:** `.venv/bin/python experiments/016_v2_augmented_hurdle/run.py | tee experiments/016_v2_augmented_hurdle/stdout.txt`

## Hypothesis
Under the corrected v2 labels the metric is *only* tail magnitude (zeros = 0.3% of the squared error, the SI=36067
row = 94.4%, a perfect inactive-classifier = 1.004×). 013/014 concluded we lacked labelled large-SI compounds;
015's dataset supplies 27 new molecules above SI 1000 against our 7. So augmenting with external data should,
for the first time, produce a real raw-MSE gain.

## Setup
- **Evaluated on v2's 320 rows only.** External rows are extra *training* data, so `*_v2` vs `*_aug` isolates the
  effect of the new data under identical folds.
- Pool: v2 (320) + 1046 external rows kept (586 actives, 460 convention-zeros) after dropping molecules already in
  v2 and collapsing duplicates by median. Tecovirimat-core aroyl6 rows: 16 from v2 + 16 new.
- **Hurdle model:** `E[SI] = P(active) · E[SI|active]`, with `P(active)` an RF classifier on `1[SI>0]`, `E[SI|active]`
  from kNN+RF on log10 SI over actives, and 013's shrinking link `a + b·(p·z)` fitted on **inner** OOF of the
  training fold against raw SI *including* zeros. Predictions capped at the v2 training fold's max SI (36067), not
  the external max (157026) — declared a priori as the applicability domain.
- **Leakage guard:** external rows whose InChIKey *skeleton* appears in the validation fold are dropped from that
  fold's training pool. Weights a priori: v2 1.0, external strict 1.0, external relaxed_cell_line 0.5.
- CV: 5-fold × 3 seeds, random / scaffold-grouped / source-grouped. Headline = source-grouped, outlier-excluded.
- Gate declared in the script header: ≥1.10× the constant, ≥10% better than `qsar010_v2`, calibration ≤1.5.

## Results (raw-SI MSE on v2's 320 rows; ratio = constant MSE / model MSE, >1 better)
| CV | const | qsar010_v2 | qsar010_aug | hurdle_v2 | **hurdle_aug** | blend_aug |
|---|---|---|---|---|---|---|
| random, excl. outlier | 1.000 | 1.552 | 0.431 | 1.075 | **1.395** | 1.019 |
| scaffold, excl. outlier | 1.000 | 1.211 | 0.252 | 1.136 | **1.776** | 0.869 |
| **source, excl. outlier (headline)** | 1.000 | 0.967 | 0.530 | 1.004 | **1.210** | 1.260 |
| source, full set | 1.000 | 0.998 | 0.976 | 1.001 | 1.010 | 1.027 |

Calibration ratios: hurdle_v2 1.01–1.03, hurdle_aug 1.01–1.03 — honest. Full grid in `cv_results.csv`.

## Findings
1. **More data works. This is the first genuine raw-MSE gain we have measured.** `hurdle_aug` beats `hurdle_v2`
   under *every* scheme: 1.395 vs 1.075 (random), 1.776 vs 1.136 (scaffold), **1.210 vs 1.004** (source-grouped).
   Same model, same folds, same link — the only difference is 1046 external training rows. It answers the question
   013 and 014 left open: the barrier really was missing tail examples, not representation or target choice, and
   adding them converts into magnitude skill.
2. **The hurdle shape is sound.** Calibration ratio ~1.02 means realised error matches what the model's own inner
   OOF predicted. The fitted link is `a = 144.3, b = 1.716` — a modest expansion of `p·z`, not a collapse to a
   constant as in 013, which is what a model that has learned real magnitude looks like.
3. **Augmenting the π/σ series QSAR fails badly — a domain-shift result worth keeping.** `qsar010_aug` scores
   0.43/0.25/0.53×, far *worse* than a constant, with mean prediction 713 against the target mean 213. The 16 new
   tecovirimat-core rows come from different assays whose SI reaches 127600, so the ridge's intercept and slope are
   pulled up and every series member is over-predicted. Lesson: a tight, interpretable QSAR on standard substituent
   constants does **not** tolerate naive pooling across assay provenances. If we want the series model to use the
   new points it needs a per-source offset (random intercept per DOI/cell line), not pooling.
4. **`blend_aug` passed the gate but must not be submitted as written.** It scores 1.260× on the headline, the best
   number in the table, but it is `0.5·qsar010_aug + 0.5·hurdle_aug` — half of it is the broken model from Finding 3.
   Its mean prediction is 447 against a train mean of 213, so it over-predicts systematically and only scores well
   because one component's upward bias partly cancels the other's shrinkage. That is luck, not design, and it is the
   same failure mode as 003 (a number that looked good for a reason that would not transfer). The a-priori weight of
   0.5 was fixed before we knew the series augmentation would break, so the gate is honest but the candidate is not.
   **`hurdle_aug` (1.210×) is the defensible candidate**; `submission_016.csv` currently holds `blend_aug` and should
   be regenerated before any submission.
5. Note the data shift this exposes: v2's mean SI is 213.4 while the LB target's mean is 323.4 (007's probes). The
   test set is richer in active/selective compounds than train. We are not correcting for that — it would be an
   LB-derived constant inside the model — but it means `hurdle_aug`'s mean prediction of 187 is probably
   conservative, and that `qsar010_aug`'s 707 is badly over-scaled rather than boldly right.

## Prediction before any submission (per CLAUDE.md)
`hurdle_aug` on the headline is 1.210× the constant, and the realised LB ratio of 010 (1.037) came in close to its
own headline figure (1.055). On that precedent **I expect `hurdle_aug` to score roughly 1.6–1.9e6** (vs the best
constant 2,018,937 and 010's 1,946,705), i.e. a real but not dramatic improvement. I expect `blend_aug` to score
**worse than the constant**, around 2.5–4e6, because of its systematic over-prediction. Recording both so the
diagnosis in Finding 4 is falsifiable.

## Chemical rationale
A hurdle model matches how selectivity actually arises: a compound either has measurable antiviral activity against
VACV or it does not, and only if it does is a selectivity index defined. `P(active)` is a structure-activity question
(does the scaffold engage the target at all), `E[SI|active]` is a potency/cytotoxicity-balance question. The 460
external inactive rows are genuine censored observations (`ic50_censored = 1`) and enter as classifier negatives,
which is the honest use of them — never as `SI = 0` regression targets. The prediction cap at the organizers' own
maximum is an applicability-domain statement: we decline to extrapolate another laboratory's concentration scale
onto molecules from this competition's provenance.

## Disclosure of inputs
SMILES only as model input. Training targets: v2 `SI VACV` and the external `si`. `strain`/`Culture` used only to
build source-grouped folds. `data/test.csv` read with `usecols=["index","SMILES"]` — the restricted CC50/IC50
columns are never read. No Titles, names, indices or provenance strings as features. No LB-derived numbers in the
model (Finding 5 is a diagnostic note, not a correction applied). No test labels.

## Limitations
- One evaluation set of 320 rows, 94% of whose full-set MSE is a single row; the headline column excludes it.
- External data carries its own assay provenance; Finding 3 shows how sharply that can bite. The hurdle model is
  more robust to it than the ridge QSAR only because it shrinks harder, not because it models the shift.
- Weights (1.0 / 1.0 / 0.5) and the blend weight were declared a priori but never validated; the blend weight is
  precisely what Finding 4 shows to be wrong in hindsight.
- `relaxed_cell_line` rows pair IC50 and CC50 across imperfectly matched cell lines; their SI is noisier.

## Leaderboard result — prediction confirmed
`submission_016_hurdle.csv` (hurdle_aug) → **LB 1,811,386.92**. Best constant 2,018,937, so **LB ratio 1.115**.
Our best submission (010 was 1,946,705 = 1.037). **The a-priori prediction of 1.6–1.9e6 came true.**

**New CV→LB calibration (two points now, both on the headline metric):**
| model | headline CV ratio | realised LB ratio |
|---|---|---|
| qsar010_v2 | 0.967 | 1.037 |
| hurdle_aug | 1.210 | 1.115 |

The headline metric is within ±8% of LB in absolute terms and **ranked the two models correctly**, which is what we
need from a proxy. But the *gain* shrinks: CV said +25.1% (0.967→1.210) and LB delivered +7.5% (1.037→1.115), so
roughly **30% of a CV improvement materialises**. Two points is a weak rule, but it is the first transfer rate we
have, and it says a 10% CV gain is worth ~3% on the board. Budget future gates accordingly.

Finding 4 remains untested: we did not spend a submission on `blend_aug`, so the prediction that it would score
2.5–4e6 stands unfalsified. Submitting it would cost one daily slot and would test whether the headline metric can
be fooled by a bias-cancelling blend — a methodologically useful probe, not a scoring attempt.

## Outputs
`run.py`, `stdout.txt`, `cv_results.csv`, **`submission_016_hurdle.csv` (hurdle_aug — LB 1,811,386.92, our best)**,
`submission_016.csv` (**blend_aug — do not submit, see Finding 4**), `test_predictions_detail.csv` (holds
`p_hurdle` and `p_qsar` separately, so either candidate can be regenerated without a re-run).
