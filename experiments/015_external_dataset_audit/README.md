# 015 – Audit of the externally collected dataset before any modelling use

**Date:** 2026-11-07  **Status:** done (audit only, no model, no submission)
**Run:** `.venv/bin/python experiments/015_external_dataset_audit/run.py | tee experiments/015_external_dataset_audit/stdout.txt`
**Subject:** `data/vacv-si-dataset/` (teammate-collected: ChEMBL + PubChem BioAssay + organizers' train)

## Verdict
**Usable, and it supplies exactly what 013/014 said we were missing.** Three things must be handled first: a
rewritten copy of the organizers' `train.csv`, a submission recipe in its README that our rules forbid, and
stereo-level overlap with test molecules that changes how we must build CV folds.

## What the data is
| | rows | unique structures |
|---|---|---|
| `vacv_si_train_ready.csv` | 1404 | 1224 |
| `vacv_si_dataset.csv` (everything collected) | 7207 | 2619 |
| organizers' `data/train.csv` | 320 | 312 |

All 1404 SMILES parse in RDKit. `pairing`: 753 `strict` (IC50 and CC50 from the same publication and cell line),
95 `relaxed_cell_line`, 556 `inactive`. Metadata: `cell_line` 84%, `doi` 77%, `strain` 33%, `assay_description` 17%.
Concentrations are sane (IC50 0.0011–10⁴ µM, CC50 0.002–4.8·10³ µM). Censoring flags are present — the thing
014 asked for.

## ✅ What checks out
1. **No label leakage from test.** Exact-InChIKey overlap with the 597 test molecules is **0**, for both files. Her
   block-list worked.
2. **Internally consistent.** `si == cc50/ic50` to within 1% on all 848 rows with `si > 0`.
3. **Independently agrees with the organizers.** On 278 row pairs sharing a molecule, median
   `log10(ours/organizers) = +0.00`, 91% within 3×. Her pipeline reproduces the organizers' numbers without having
   seen how they were made — the strongest evidence her curation is sound.
4. **It brings the compounds we actually need.** 956 genuinely new molecules, and in the tail that sets raw MSE:

   | | new molecules | organizers' train had |
   |---|---|---|
   | SI > 1000 | 27 | 7 |
   | SI > 2000 | 21 | 5 |
   | SI > 5000 | 7 | 1 |

   Plus 124 rows with IC50 < 1 µM and 59 with IC50 < 0.1 µM. 013 and 014 both concluded the barrier was "not enough
   labelled large-SI compounds"; this is a ~4× increase in exactly those.

## ⚠️ Three things to handle before modelling
1. **`data/vacv-si-dataset/train.csv` is the organizers' file with 81 labels rewritten** (`SI 10000 → 0` on every
   missing-IC50 row; `SI == 10000` count goes 81 → 0). The *hypothesis* behind it is probably right — our own LB
   probes (007) showed the LB target cannot contain 10000 for those rows, since 129 such rows at 10000 would force a
   mean ≥ 2161 against the measured 323.4 — but it is an inference, not the organizers' label, and it is sitting in a
   file named `train.csv`. **Rule: all our code reads `data/train.csv` only.** Our experiments are unaffected (verified
   by diff: our copy is untouched; `test.csv` is byte-identical).
2. **The `si = 0` rows are a convention, not a measurement.** 556 of 1404 rows (40%) are `pairing = inactive` with
   `ic50_um = 10000, si = 0`, assembled from ChEMBL (447), PubChem (34) and the organizers' train (75). Only 122 of
   them have a real measured CC50; for the other 434 there is no cytotoxicity value at all, so `si = 0` encodes
   "inactive by convention". All 556 carry `ic50_censored = 1`, meaning the source reported a `>` bound — so the
   honest use of these rows is **censored regression** (A00c) or an activity classifier, not regression on 0. Setting
   `ic50 = 10000` also throws away the actual censoring bound, which is the information worth having.
3. **74 test molecules share a constitutional skeleton with a dataset molecule** (exact InChIKey 0, first-block
   InChIKey 74; 87 in the full file). These are stereoisomer/salt/protonation variants. That is *not* label leakage —
   it is public literature about close analogs, which is legitimate external knowledge — but random or
   exact-key-grouped CV will overestimate our skill. **Fold grouping must use the InChIKey skeleton (first block),
   and source-grouped CV must group by `doi`.** Also note only 570 of 597 test SMILES yielded an InChIKey; 27 need a
   look before they are used in any similarity calculation.

## ❌ One recommendation in the dataset README that we must not follow
Its "Про сабмит" section states that test.csv's `CC50_uM` / `IC50_uM_VACV` columns determine all 597 answers
arithmetically (468 by division, 129 as 0 by convention), and that the convention "must be applied when building the
submission", with the model kept only because the rules demand one.

That is the shortcut our own rules ban twice (CLAUDE.md: never use those columns as features; **never reconstruct or
use test labels from them — not for features, not for tuning, not for local scoring**), and it is the single fastest
way to lose the pitch invitation, which is the stated goal. It is also the thing experiment 006 already tried: a
rebuilt test target did not reproduce the leaderboard, and the scorer was deleted.

Worth recording honestly: 006 assigned 10000 to the missing-IC50 rows, and if the true convention is 0, that is
*why* it failed. We are not acting on it, not testing it, and not reconstructing the target — it is noted so nobody
re-opens 006 believing it was tried properly. The decision to stay off this path is the team's to confirm.

## Residual data-quality notes
- 12 of 278 shared molecule pairs still disagree with the organizers by >30× inside `train_ready` (the
  `provenance/train_conflicts.csv` file documents 47 such cases overall, mostly assays for other viruses).
- Of 67 molecules measured more than once, median spread is 0.17 log units but **11 differ by more than a decade**.
  That is the assay-to-assay noise floor: no model can beat it, and it caps attainable R² on log SI.
- 23 duplicate `(inchikey, doi, cell_line)` rows remain — collapse by median before training.
- 2619 unique structures in the full file vs 1224 in `train_ready`: the extra IC50-only / CC50-only rows are the
  natural training set for 014's component models and for the censored IC50 model.

## Recommended next step (not done here)
Refit on `train_ready` with `pairing in (strict, relaxed_cell_line)` for SI regression, skeleton-grouped and
DOI-grouped CV, with the 556 inactive rows entering as censored observations rather than as `si = 0`. Headline metric
stays the source-grouped, outlier-excluded ratio, and the pre-declared gate stays in the script header. First
question to answer: are the 27 new high-SI molecules in chemotypes 010 already models (tecovirimat-like), which would
let the π/σ QSAR be refit on many more points, or new series needing their own treatment.

## Disclosure of inputs
Reads `data/vacv-si-dataset/*`, `data/train.csv`, and `data/test.csv` with `usecols=["index","SMILES"]` — test's
`CC50_uM`/`IC50_uM_VACV` are never read by this script. No submission produced.

## Outputs
`run.py`, `stdout.txt`. No submission, no model.
